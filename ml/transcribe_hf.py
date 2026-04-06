"""
Transcribe with a Hugging Face Whisper checkpoint (fine-tuned with transformers).
Output JSON matches ml/transcribe.py for backend compatibility.
Requires: transformers, torch, soundfile (or torchaudio).
"""
import argparse
import json
import os
import sys
import time

_ML_DIR = os.path.dirname(os.path.abspath(__file__))
_TRAINING_DIR = os.path.normpath(os.path.join(_ML_DIR, "..", "training"))
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)
from hf_cache_env import ensure_o_drive_cache  # noqa: E402

ensure_o_drive_cache(_TRAINING_DIR)


def eprint(*args):
    print(*args, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Speech-to-text with a local HF Whisper model directory.")
    parser.add_argument("--audio", required=True, help="Path to WAV (16 kHz mono recommended).")
    parser.add_argument("--model", required=True, help="Directory with config + model.safetensors (fine-tuned checkpoint).")
    parser.add_argument("--language", default="vi")
    args = parser.parse_args()

    audio_path = args.audio
    if not os.path.exists(audio_path):
        eprint(f"Audio file not found: {audio_path}")
        sys.exit(2)

    if not os.path.isdir(args.model):
        eprint(f"Model directory not found: {args.model}")
        sys.exit(2)

    try:
        import torch
        from transformers import pipeline
    except Exception as ex:
        eprint("Missing transformers/torch. Install: pip install transformers torch soundfile")
        eprint(str(ex))
        sys.exit(3)

    t0 = time.time()

    env_dev = (os.environ.get("WHISPER_DEVICE") or "").strip().lower()
    if env_dev == "cpu":
        device = -1
    elif env_dev == "cuda":
        device = 0 if torch.cuda.is_available() else -1
    else:
        device = 0 if torch.cuda.is_available() else -1

    torch_dtype = torch.float16 if device == 0 else torch.float32

    asr = pipeline(
        "automatic-speech-recognition",
        model=args.model,
        tokenizer=args.model,
        feature_extractor=args.model,
        device=device,
        torch_dtype=torch_dtype,
    )

    result = asr(
        audio_path,
        return_timestamps=True,
        generate_kwargs={"language": args.language, "task": "transcribe"},
    )

    text = (result.get("text") or "").strip()
    segments = []
    for ch in result.get("chunks") or []:
        ts = ch.get("timestamp")
        part = (ch.get("text") or "").strip()
        if ts is not None and hasattr(ts, "__len__") and len(ts) >= 2:
            segments.append({"start": float(ts[0]), "end": float(ts[1]), "text": part})
        elif part:
            segments.append({"start": 0.0, "end": 0.0, "text": part})

    if not segments and text:
        segments.append({"start": 0.0, "end": 0.0, "text": text})

    t1 = time.time()

    dev_label = "cuda" if device == 0 else "cpu"
    out = {
        "text": text,
        "segments": segments,
        "meta": {
            "language": args.language,
            "language_probability": 0.0,
            "duration": 0.0,
            "model": args.model,
            "device": dev_label,
            "compute_type": str(torch_dtype).replace("torch.", ""),
            "elapsed_sec": t1 - t0,
            "backend": "transformers",
        },
    }
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
