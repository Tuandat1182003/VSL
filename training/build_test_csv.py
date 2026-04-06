"""
Tạo dataset_test.csv từ training/test/prompts.txt + training/test/waves/
(định dạng giống build_train_csv.py: mỗi dòng "<id> <transcript>").

Mọi hàng có split=test để dùng với eval_whisper_vi.py (không dùng để train).

Cần có thư mục:  test/waves/  chứa file <id>.wav | .flac | .mp3

Chạy:
  o:/VSL/.venv/Scripts/python.exe o:/VSL/training/build_test_csv.py
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import List, Optional, Tuple

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_prompt_line(line: str) -> Optional[Tuple[str, str]]:
    line = line.strip()
    if not line:
        return None
    parts = line.split(maxsplit=1)
    if len(parts) < 2:
        return None
    return parts[0].strip(), parts[1].strip()


def find_wave(waves_dir: str, utterance_id: str) -> Optional[str]:
    for root, _dirs, files in os.walk(waves_dir):
        for ext in (".wav", ".flac", ".mp3"):
            filename = utterance_id + ext
            if filename in files:
                full_path = os.path.join(root, filename)
                return os.path.relpath(full_path, waves_dir)
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Build dataset_test.csv (split=test) from test/prompts + test/waves.")
    p.add_argument(
        "--prompts",
        default=os.path.join(_SCRIPT_DIR, "test", "prompts.txt"),
        help="File prompts (utterance_id transcript...).",
    )
    p.add_argument(
        "--waves_dir",
        default=os.path.join(_SCRIPT_DIR, "test", "waves"),
        help="Thư mục chứa audio đặt tên <utterance_id>.wav ...",
    )
    p.add_argument(
        "--out_csv",
        default=os.path.join(_SCRIPT_DIR, "dataset_test.csv"),
        help="CSV output (đường dẫn âm thanh relative tới thư mục training/).",
    )
    args = p.parse_args()

    if not os.path.isfile(args.prompts):
        raise SystemExit(f"Không thấy prompts: {args.prompts}")
    if not os.path.isdir(args.waves_dir):
        raise SystemExit(
            f"Không thấy thư mục waves: {args.waves_dir}\n"
            "Tạo test/waves/ và đặt file .wav/.flac/.mp3 trùng id trong prompts.txt."
        )

    rows: List[Tuple[str, str]] = []
    missing: List[str] = []
    with open(args.prompts, "r", encoding="utf-8") as f:
        for line in f:
            parsed = parse_prompt_line(line)
            if not parsed:
                continue
            utt_id, text = parsed
            rel_name = find_wave(args.waves_dir, utt_id)
            if not rel_name:
                missing.append(utt_id)
                continue
            rel_audio = os.path.join("test", "waves", rel_name).replace("\\", "/")
            rows.append((rel_audio, text))

    if len(rows) == 0:
        raise SystemExit(
            "Không ghép được dòng nào (không tìm thấy file âm thanh cho id trong prompts).\n"
            f"Đã thử: {args.waves_dir}"
        )

    out_dir = os.path.dirname(os.path.abspath(args.out_csv))
    os.makedirs(out_dir, exist_ok=True)

    with open(args.out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audio_path", "text", "split"])
        for audio_path, text in rows:
            w.writerow([audio_path, text, "test"])

    print(f"Đã ghi {len(rows)} dòng (split=test) -> {args.out_csv}")
    if missing:
        print(f"Cảnh báo: {len(missing)} id trong prompts không có file tương ứng (bỏ qua).")


if __name__ == "__main__":
    main()
