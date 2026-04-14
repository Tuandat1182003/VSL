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
from datasets import DatasetDict, Dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Full Fine-tune Whisper MEDIUM trực tiếp từ VIVOS (Tối ưu sinh tồn cho GPU).",
    )
    parser.add_argument("--vivos_dir", default=_SCRIPT_DIR, help="Thư mục chứa 'train' và 'test' của VIVOS")
    
    # 1. ĐÃ ĐỔI SANG MÔ HÌNH MEDIUM
    parser.add_argument("--model_id", default="openai/whisper-medium") 
    parser.add_argument("--output_dir", default="o:/VSL/training/outputs/whisper-vi-vivos-medium")
    parser.add_argument("--language", default="vi")
    parser.add_argument("--task", default="transcribe")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    
    # Full Fine-tuning giữ nguyên Learning rate thấp
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    
    # 2. CHẾ ĐỘ SINH TỒN CHO VRAM (Ép Batch Size xuống 1)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16) # Bù lại batch size nhỏ
    parser.add_argument("--max_audio_seconds", type=float, default=25.0)
    # -------------------------------
    
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--logging_steps", type=int, default=10)
    
    # 3. GIÃN CÁC BƯỚC LƯU MÔ HÌNH ĐỂ MÁY ĐỠ NẶNG
    parser.add_argument("--eval_steps", type=int, default=500)
    parser.add_argument("--save_steps", type=int, default=500)
    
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

def build_dataset_from_vivos(vivos_dir: str, max_audio_seconds: float) -> DatasetDict:
    data = {"train": [], "validation": []}
    print(f"Đang quét thư mục VIVOS tại: {vivos_dir}")
    
    for split in ["train", "test"]:
        mapped_split = "validation" if split == "test" else "train"
        prompts_file = os.path.join(vivos_dir, split, "prompts.txt")
        waves_dir = os.path.join(vivos_dir, split, "waves")
        
        if not os.path.exists(prompts_file):
            print(f"BỎ QUA: Không tìm thấy {prompts_file}")
            continue

        with open(prompts_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(" ", 1)
                if len(parts) != 2:
                    continue
                    
                utterance_id, text = parts
                speaker_id = utterance_id.split("_")[0] 
                audio_path = os.path.abspath(os.path.join(waves_dir, speaker_id, f"{utterance_id}.wav"))
                
                if os.path.exists(audio_path):
                    data[mapped_split].append({
                        "audio_path": audio_path,
                        "text": normalize_text(text)
                    })

    if not data["train"] or not data["validation"]:
        raise ValueError("Lỗi: Không tìm thấy file dữ liệu VIVOS.")

    train_ds = Dataset.from_list(data["train"])
    valid_ds = Dataset.from_list(data["validation"])
    ds = DatasetDict({"train": train_ds, "validation": valid_ds})
    print(f"Đã nạp {len(train_ds)} mẫu train, {len(valid_ds)} mẫu validation.")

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

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    dataset = build_dataset_from_vivos(args.vivos_dir, args.max_audio_seconds)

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

    print(f"Loading Model {args.model_id} in full precision (No LoRA)...")
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model_id,
        device_map="auto"
    )

    model.generation_config.language = args.language
    model.generation_config.task = args.task
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    
    # Bắt buộc tắt cache để dùng Gradient Checkpointing (Sống còn với mô hình Medium)
    model.config.use_cache = False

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
        gradient_checkpointing=True, # Tính năng này giúp tiết kiệm 40% VRAM
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        num_train_epochs=args.num_train_epochs,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=2, # Chỉ giữ lại 2 checkpoint tốt nhất để tiết kiệm ổ cứng
        logging_steps=args.logging_steps,
        predict_with_generate=True,
        generation_max_length=args.generation_max_length,
        fp16=False,
        bf16=True, 
        optim="adamw_torch_fused", 
        dataloader_num_workers=os.cpu_count() // 2,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        seed=args.seed,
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

    print("Bắt đầu huấn luyện MEDIUM FULL FINE-TUNING...")
    trainer.train()
    
    print("Đang lưu toàn bộ mô hình...")
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    metrics = trainer.evaluate()
    with open(os.path.join(args.output_dir, "final_metrics.txt"), "w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
            
    print(f"Hoàn tất! Model Medium hoàn chỉnh lưu tại: {args.output_dir}")
    print(metrics)

if __name__ == "__main__":
    main()