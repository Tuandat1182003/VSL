import argparse
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
from hf_cache_env import ensure_o_drive_cache
ensure_o_drive_cache(_SCRIPT_DIR)

from dataclasses import dataclass
from typing import Any, Dict, List, Union

import evaluate
import librosa
import numpy as np
import torch
from datasets import DatasetDict, load_dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    BitsAndBytesConfig,
)
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model

_DEFAULT_CSV = os.path.join(_SCRIPT_DIR, "dataset_train.csv")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune Whisper Large-v3 (QLoRA) tối ưu cho RTX 5060 Ti.",
    )
    parser.add_argument("--csv_path", default=_DEFAULT_CSV)
    parser.add_argument("--model_id", default="openai/whisper-large-v3", help="Base checkpoint tốt nhất hiện tại.")
    parser.add_argument("--output_dir", default="o:/VSL/training/outputs/whisper-vi-5060ti")
    parser.add_argument("--language", default="vi")
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    
    # LoRA cần Learning Rate cao hơn Full Fine-Tuning
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    
    # --- TỐI ƯU CHO RTX 5060 Ti ---
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8) # Effective Batch = 32
    parser.add_argument("--max_audio_seconds", type=float, default=25.0)
    # -------------------------------
    
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--generation_max_length", type=int, default=200)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], np.ndarray]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def normalize_text(s: str) -> str:
    return " ".join(str(s).strip().lower().split())

def resolve_audio_path(csv_path: str, audio_path: str) -> str:
    p = str(audio_path).strip()
    if os.path.isabs(p):
        return os.path.normpath(p)
    base = os.path.dirname(os.path.abspath(csv_path))
    return os.path.normpath(os.path.join(base, p))


def build_dataset(csv_path: str, max_audio_seconds: float) -> DatasetDict:
    raw = load_dataset("csv", data_files=csv_path)["train"]

    print("Building dataset with multiprocessing...")
    raw = raw.map(
        lambda x: {
            "audio_path": resolve_audio_path(csv_path, x["audio_path"]),
            "split": str(x["split"]).strip().lower(),
            "text": normalize_text(x["text"]),
        },
        num_proc=os.cpu_count() 
    )

    train_ds = raw.filter(lambda x: x["split"] == "train")
    valid_ds = raw.filter(lambda x: x["split"] in {"valid", "validation"})

    if len(train_ds) == 0 or len(valid_ds) == 0:
        raise ValueError("CSV must include both train and validation rows.")

    ds = DatasetDict({"train": train_ds, "validation": valid_ds})

    def load_audio(example):
        path = example["audio_path"]
        arr, sr = librosa.load(path, sr=16000, mono=True)
        return {"audio": {"array": arr.astype(np.float32), "sampling_rate": int(sr)}}

    print("Loading audio files into RAM...")
    ds = ds.map(load_audio, remove_columns=["audio_path"], num_proc=os.cpu_count())

    def add_duration(example):
        audio = example["audio"]
        return {"duration_sec": float(len(audio["array"]) / audio["sampling_rate"])}

    ds = ds.map(add_duration, num_proc=os.cpu_count())
    ds = ds.filter(lambda x: x["duration_sec"] <= max_audio_seconds)
    return ds


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Bật TF32 cho NVIDIA 5060 Ti (tăng tốc độ tính toán ma trận)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    dataset = build_dataset(args.csv_path, args.max_audio_seconds)

    print("Initializing Processor...")
    processor = WhisperProcessor.from_pretrained(args.model_id, language=args.language, task=args.task)
    processor.tokenizer.set_prefix_tokens(language=args.language, task=args.task)

    def prepare_example(batch):
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids
        return batch

    print("Extracting acoustic features...")
    dataset = dataset.map(
        prepare_example,
        remove_columns=dataset["train"].column_names,
        num_proc=os.cpu_count(),
    )

    print("Loading Model Large-v3 with 4-bit Quantization...")
    # Cấu hình Bfloat16 cực kỳ quan trọng cho RTX 5000 series
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 
    )

    model = WhisperForConditionalGeneration.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )

    model.generation_config.language = args.language
    model.generation_config.task = args.task
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    
    # Bắt buộc tắt cache để dùng Gradient Checkpointing
    model.config.use_cache = False

    print("Injecting LoRA Adapters...")
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
        cer = 100 * cer_metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer, "cer": cer}

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        num_train_epochs=args.num_train_epochs,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        predict_with_generate=True,
        generation_max_length=args.generation_max_length,
        fp16=False,
        bf16=True, # Bật Bfloat16 cho 5060 Ti
        dataloader_num_workers=os.cpu_count() // 2,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        seed=args.seed,
        remove_unused_columns=False, # Quan trọng: Bắt buộc False khi dùng PEFT
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=processor.tokenizer,
    )

    print("Bắt đầu huấn luyện...")
    trainer.train()
    
    print("Saving PEFT Adapters...")
    # Chỉ lưu các trọng số LoRA (rất nhẹ, khoảng vài chục MB)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)

    metrics = trainer.evaluate()
    with open(os.path.join(args.output_dir, "final_metrics.txt"), "w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
            
    print(f"Hoàn tất! Model (Adapter) lưu tại: {args.output_dir}")
    print(metrics)

if __name__ == "__main__":
    main()