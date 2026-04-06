"""
Đánh giá model trên các split rồi vẽ biểu đồ cột WER % / CER % và ghi tỉ lệ so sánh (vd. test vs train).

Chạy (có dataset_test.csv sau build_test_csv.py):
  o:/VSL/.venv/Scripts/python.exe o:/VSL/training/plot_eval_splits.py ^
    --model_dir o:/VSL/training/outputs/whisper-vi-50w ^
    --csv_path o:/VSL/training/dataset_train.csv o:/VSL/training/dataset_test.csv ^
    --splits train,valid,test ^
    --max_samples 400

Chỉ train + valid (chưa có test):
  ... --csv_path o:/VSL/training/dataset_train.csv --splits train,valid --max_samples 400
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
from hf_cache_env import ensure_o_drive_cache

ensure_o_drive_cache(_SCRIPT_DIR)

from typing import Any, Dict, List, Tuple
_DEFAULT_MODEL = os.path.join(_SCRIPT_DIR, "outputs", "whisper-vi-50w")
_DEFAULT_CSV = os.path.join(_SCRIPT_DIR, "dataset_train.csv")
_DEFAULT_PNG = os.path.join(_SCRIPT_DIR, "outputs", "eval_split_comparison.png")
_DEFAULT_JSON = os.path.join(_SCRIPT_DIR, "outputs", "eval_split_metrics.json")


def parse_args():
    p = argparse.ArgumentParser(description="Biểu đồ WER/CER theo split (train / valid / test).")
    p.add_argument("--model_dir", default=_DEFAULT_MODEL, help="Checkpoint Whisper đã train")
    p.add_argument(
        "--csv_path",
        nargs="+",
        default=[_DEFAULT_CSV],
        help="Một hoặc nhiều CSV (vd. dataset_train.csv + dataset_test.csv)",
    )
    p.add_argument(
        "--splits",
        default="train,valid,test",
        help="Thứ tự hiển thị trên trục X (split không có dữ liệu sẽ bỏ qua)",
    )
    p.add_argument(
        "--max_samples",
        type=int,
        default=400,
        help="Giới hạn mẫu/split (random). Train lớn: nên giữ 200–800. 0 = hết.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_png", default=_DEFAULT_PNG, help="File PNG biểu đồ")
    p.add_argument("--out_json", default=_DEFAULT_JSON, help="File JSON metrics")
    return p.parse_args()


def _order_splits(requested: str, present: List[str]) -> List[str]:
    order = []
    for s in requested.split(","):
        s = s.strip().lower()
        if s == "validation":
            s = "valid"
        if s and s in present and s not in order:
            order.append(s)
    for s in present:
        if s not in order:
            order.append(s)
    return order


def _ratio_lines(results: Dict[str, Any]) -> List[str]:
    lines: List[str] = []

    def ratio(a: str, b: str, label: str) -> None:
        if a not in results or b not in results:
            return
        wa = float(results[a]["wer_percent"])
        wb = float(results[b]["wer_percent"])
        ca = float(results[a]["cer_percent"])
        cb = float(results[b]["cer_percent"])
        if wa > 0:
            lines.append(f"{label} WER {b}/{a} = {wb / wa:.2f}x")
        if ca > 0:
            lines.append(f"{label} CER {b}/{a} = {cb / ca:.2f}x")

    ratio("train", "test", "Test vs train")
    ratio("train", "valid", "Valid vs train")
    ratio("valid", "test", "Test vs valid")
    return lines


def _plot(labels: List[str], wer: List[float], cer: List[float], ratio_text: str, out_png: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise SystemExit("Need matplotlib: pip install matplotlib\n" + str(e)) from e

    x = range(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("ASR errors by split (lower WER/CER is better)", fontsize=12)

    bars0 = axes[0].bar(x, wer, color=["#2e7d32", "#1565c0", "#c62828"][: len(labels)], edgecolor="#333", linewidth=0.6)
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("WER %")
    axes[0].set_title("Word Error Rate")
    axes[0].grid(axis="y", alpha=0.35)
    for b, v in zip(bars0, wer):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(wer) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    bars1 = axes[1].bar(x, cer, color=["#2e7d32", "#1565c0", "#c62828"][: len(labels)], edgecolor="#333", linewidth=0.6)
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("CER %")
    axes[1].set_title("Character Error Rate")
    axes[1].grid(axis="y", alpha=0.35)
    for b, v in zip(bars1, cer):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(cer) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    if ratio_text.strip():
        fig.text(0.5, 0.02, ratio_text, ha="center", va="bottom", fontsize=8)

    plt.tight_layout(rect=(0, 0.14 + 0.03 * ratio_text.count("\n"), 1, 0.95))
    os.makedirs(os.path.dirname(os.path.abspath(out_png)) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print("saved chart:", os.path.abspath(out_png))


def main() -> None:
    args = parse_args()
    if _SCRIPT_DIR not in sys.path:
        sys.path.insert(0, _SCRIPT_DIR)

    from eval_whisper_vi import run_evaluation

    max_s = args.max_samples
    results = run_evaluation(
        args.model_dir,
        list(args.csv_path),
        args.splits,
        max_samples=max_s,
        seed=args.seed,
    )

    if not results:
        raise SystemExit("No splits evaluated (missing data or CSV).")

    ordered = _order_splits(args.splits, list(results.keys()))
    labels = [s.upper() for s in ordered]
    wer = [float(results[s]["wer_percent"]) for s in ordered]
    cer = [float(results[s]["cer_percent"]) for s in ordered]

    ratio_lines = _ratio_lines(results)
    ratio_block = "\n".join(ratio_lines) if ratio_lines else ""

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)) or ".", exist_ok=True)
    payload = {
        "model_dir": args.model_dir,
        "csv_paths": args.csv_path,
        "max_samples_per_split": max_s,
        "splits": results,
        "ratios_text": ratio_lines,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("saved metrics:", os.path.abspath(args.out_json))

    if ratio_lines:
        print("\nRatios (x = factor; >1 means more errors on the second split):")
        for line in ratio_lines:
            print(" ", line)

    _plot(labels, wer, cer, ratio_block, args.out_png)


if __name__ == "__main__":
    main()
