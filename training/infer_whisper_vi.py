import argparse
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
from hf_cache_env import ensure_o_drive_cache

ensure_o_drive_cache(_SCRIPT_DIR)

import torch
from transformers import pipeline


def parse_args():
    p = argparse.ArgumentParser(description="Inference with a fine-tuned Whisper checkpoint.")
    p.add_argument("--model_dir", required=True, help="Path to fine-tuned model directory")
    p.add_argument("--audio", required=True, help="Audio path for testing")
    p.add_argument("--language", default="vi")
    return p.parse_args()


def main():
    args = parse_args()
    device = 0 if torch.cuda.is_available() else -1

    asr = pipeline(
        "automatic-speech-recognition",
        model=args.model_dir,
        tokenizer=args.model_dir,
        feature_extractor=args.model_dir,
        device=device,
    )

    result = asr(
        args.audio,
        generate_kwargs={"language": args.language, "task": "transcribe"},
    )
    print(result.get("text", ""))


if __name__ == "__main__":
    main()
