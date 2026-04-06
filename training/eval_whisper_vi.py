"""
Đánh giá checkpoint Whisper đã train: so sánh WER/CER giữa các split trong CSV (train / valid / test).

CSV giống train_whisper_vi.py: cột audio_path, text, split.
Hiện dataset_train.csv thường chỉ có train + valid — cột valid ~ tập kiểm tra hold-out.
Tập test riêng: chạy build_test_csv.py (training/test/prompts.txt + test/waves/) rồi truyền thêm CSV:

  o:/VSL/.venv/Scripts/python.exe o:/VSL/training/eval_whisper_vi.py ^
    --model_dir o:/VSL/training/outputs/whisper-vi-50w ^
    --csv_path o:/VSL/training/dataset_train.csv o:/VSL/training/dataset_test.csv ^
    --splits valid,test ^
    --max_samples 300
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_SCRIPT_DIR_EVAL = os.path.dirname(os.path.abspath(__file__))
from hf_cache_env import ensure_o_drive_cache

ensure_o_drive_cache(_SCRIPT_DIR_EVAL)

from typing import Any, Dict, List

import evaluate
import torch
from datasets import load_dataset
from transformers import pipeline

_SCRIPT_DIR = _SCRIPT_DIR_EVAL
_DEFAULT_CSV = os.path.join(_SCRIPT_DIR, "dataset_train.csv")


def parse_args():
    p = argparse.ArgumentParser(
        description="WER/CER per split for a fine-tuned Whisper checkpoint (same CSV format as training).",
    )
    p.add_argument("--model_dir", required=True, help="Thư mục checkpoint (config + model.safetensors)")
    p.add_argument(
        "--csv_path",
        nargs="+",
        default=[_DEFAULT_CSV],
        help="Một hoặc nhiều file CSV (cùng thư mục cha cho audio_path tương đối, thường là training/).",
    )
    p.add_argument("--language", default="vi")
    p.add_argument("--task", default="transcribe")
    p.add_argument(
        "--splits",
        default="valid,train",
        help="Các split cần đo, cách nhau bởi dấu phẩy. Ví dụ: valid,train,test",
    )
    p.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Giới hạn số mẫu mỗi split (random, có seed). 0 = dùng hết (train lớn sẽ rất lâu).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output_json",
        default="",
        help="Ghi kết quả JSON (WER/CER từng split). Để trống = không ghi file.",
    )
    return p.parse_args()


def normalize_text(s: str) -> str:
    return " ".join(str(s).strip().lower().split())


def resolve_audio_path(csv_base_dir: str, audio_path: str) -> str:
    p = str(audio_path).strip()
    if os.path.isabs(p):
        return os.path.normpath(p)
    return os.path.normpath(os.path.join(csv_base_dir, p))


def run_evaluation(
    model_dir: str,
    csv_paths: List[str],
    splits_csv: str,
    *,
    max_samples: int = 0,
    seed: int = 42,
    language: str = "vi",
    task: str = "transcribe",
) -> Dict[str, Any]:
    """
    Chạy ASR trên từng split, trả về dict split -> {n_samples, n_errors, wer_percent, cer_percent}.
    """
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"model_dir not found: {model_dir}")

    csv_paths_abs = [os.path.abspath(p) for p in csv_paths]
    csv_base = os.path.dirname(csv_paths_abs[0])
    raw = load_dataset("csv", data_files=csv_paths_abs)["train"]

    def norm_split(s: str) -> str:
        t = str(s).strip().lower()
        return "valid" if t == "validation" else t

    raw = raw.map(
        lambda x: {
            "audio_path": resolve_audio_path(csv_base, x["audio_path"]),
            "split": norm_split(x["split"]),
            "text": normalize_text(x["text"]),
        }
    )

    device = 0 if torch.cuda.is_available() else -1
    torch_dtype = torch.float16 if device == 0 else torch.float32

    asr = pipeline(
        "automatic-speech-recognition",
        model=model_dir,
        tokenizer=model_dir,
        feature_extractor=model_dir,
        device=device,
        torch_dtype=torch_dtype,
    )

    wer_m = evaluate.load("wer")
    cer_m = evaluate.load("cer")

    want: List[str] = []
    for s in splits_csv.split(","):
        s = s.strip().lower()
        if not s:
            continue
        if s == "validation":
            s = "valid"
        want.append(s)

    results: Dict[str, Any] = {}

    for split_name in want:
        ds = raw.filter(lambda x: x["split"] == split_name)
        n = len(ds)
        if n == 0:
            print(f"[{split_name}] no rows — skip.")
            continue

        use = ds
        if max_samples and n > max_samples:
            use = ds.shuffle(seed=seed).select(range(max_samples))
            print(f"[{split_name}] eval {max_samples}/{n} samples (seed={seed})")
        else:
            print(f"[{split_name}] eval all {n} samples")

        preds: List[str] = []
        refs: List[str] = []
        errors = 0

        for i in range(len(use)):
            row = use[i]
            path = row["audio_path"]
            ref = row["text"]
            refs.append(ref)
            if not os.path.isfile(path):
                preds.append("")
                errors += 1
                continue
            try:
                out = asr(
                    path,
                    generate_kwargs={"language": language, "task": task},
                )
                preds.append(normalize_text(out.get("text", "") or ""))
            except Exception as ex:
                print(f"  error {path}: {ex}", file=sys.stderr)
                preds.append("")
                errors += 1

        wer = 100.0 * wer_m.compute(predictions=preds, references=refs)
        cer = 100.0 * cer_m.compute(predictions=preds, references=refs)

        results[split_name] = {
            "n_samples": len(preds),
            "n_errors": errors,
            "wer_percent": round(wer, 4),
            "cer_percent": round(cer, 4),
        }
        print(f"[{split_name}] WER={wer:.2f}% CER={cer:.2f}% (n={len(preds)}, errors={errors})")

    return results


def main():
    args = parse_args()
    if not os.path.isdir(args.model_dir):
        print(f"model_dir not found: {args.model_dir}", file=sys.stderr)
        sys.exit(1)

    results = run_evaluation(
        args.model_dir,
        list(args.csv_path),
        args.splits,
        max_samples=args.max_samples,
        seed=args.seed,
        language=args.language,
        task=args.task,
    )

    if args.output_json:
        out_path = os.path.abspath(args.output_json)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {"model_dir": args.model_dir, "csv_paths": args.csv_path, "splits": results},
                f,
                ensure_ascii=False,
                indent=2,
            )
        print("wrote:", out_path)

    if not results:
        print("no splits evaluated (check --splits and CSV).", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
