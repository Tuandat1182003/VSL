"""
Build dataset_train.csv from train/prompts.txt + existing files in train/waves.

Each line in prompts.txt: "<utterance_id> <transcript text>"
Expected audio: train/waves/<utterance_id>.wav (or .flac if --prefer_flac).
"""

from __future__ import annotations

import argparse
import csv
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
from hf_cache_env import ensure_o_drive_cache

ensure_o_drive_cache(_SCRIPT_DIR)

import random
from typing import List, Optional, Tuple

def parse_prompt_line(line: str) -> Optional[Tuple[str, str]]:
    line = line.strip()
    if not line:
        return None
    parts = line.split(maxsplit=1)
    if len(parts) < 2:
        return None
    return parts[0].strip(), parts[1].strip()


def find_wave(waves_dir: str, utterance_id: str) -> Optional[str]:
    # os.walk will search the main folder AND all speaker subfolders
    for root, dirs, files in os.walk(waves_dir):
        for ext in (".wav", ".flac", ".mp3"):
            filename = utterance_id + ext
            if filename in files:
                # Find exactly where the file is and return the relative path
                full_path = os.path.join(root, filename)
                return os.path.relpath(full_path, waves_dir)
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Build CSV for train_whisper_vi.py from prompts + waves.")
    p.add_argument(
        "--prompts",
        default=os.path.join(_SCRIPT_DIR, "train", "prompts.txt"),
        help="Prompts file (format: utterance_id transcript...).",
    )
    p.add_argument(
        "--waves_dir",
        default=os.path.join(_SCRIPT_DIR, "train", "waves"),
        help="Folder containing audio named <utterance_id>.wav (or .flac/.mp3).",
    )
    p.add_argument(
        "--out_csv",
        default=os.path.join(_SCRIPT_DIR, "dataset_train.csv"),
        help="Output CSV path (audio paths relative to this file's directory).",
    )
    p.add_argument("--valid_ratio", type=float, default=0.05, help="Fraction of rows for valid split.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not os.path.isfile(args.prompts):
        raise SystemExit(f"Missing prompts file: {args.prompts}")
    if not os.path.isdir(args.waves_dir):
        raise SystemExit(f"Missing waves folder: {args.waves_dir}")

    rows: List[Tuple[str, str]] = []
    with open(args.prompts, "r", encoding="utf-8") as f:
        for line in f:
            parsed = parse_prompt_line(line)
            if not parsed:
                continue
            utt_id, text = parsed
            rel_name = find_wave(args.waves_dir, utt_id)
            if not rel_name:
                continue
            # Use os.path.join with the relative path found by find_wave
            rel_audio = os.path.join("train", "waves", rel_name).replace("\\", "/")
            rows.append((rel_audio, text))

    if len(rows) == 0:
        raise SystemExit(
            "No matching audio files. Check that train/waves contains <id>.wav for lines in prompts.txt."
        )
    if len(rows) < 2:
        raise SystemExit("Need at least 2 utterances with matching audio (one train, one valid).")

    random.seed(args.seed)
    random.shuffle(rows)
    n_valid = max(1, int(len(rows) * args.valid_ratio))
    n_valid = min(n_valid, len(rows) - 1)

    valid_set = set(range(len(rows) - n_valid, len(rows)))
    out_dir = os.path.dirname(os.path.abspath(args.out_csv))
    os.makedirs(out_dir, exist_ok=True)

    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audio_path", "text", "split"])
        for i, (audio_path, text) in enumerate(rows):
            split = "valid" if i in valid_set else "train"
            w.writerow([audio_path, text, split])

    print(f"Wrote {len(rows)} rows ({len(rows) - n_valid} train, {n_valid} valid) -> {args.out_csv}")


if __name__ == "__main__":
    main()