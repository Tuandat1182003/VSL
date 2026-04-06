import argparse
import json
import os
import subprocess
import sys
import time


def eprint(*args):
    print(*args, file=sys.stderr)


def has_nvidia_gpu() -> bool:
    """
    Lightweight check for NVIDIA GPU visibility from the runtime.
    Returns True when nvidia-smi exists and reports at least one GPU.
    """
    try:
        p = subprocess.run(
            ["nvidia-smi", "-L"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3,
            check=False,
        )
        return p.returncode == 0 and bool((p.stdout or "").strip())
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Local speech-to-text using faster-whisper.")
    parser.add_argument("--audio", required=True, help="Path to WAV audio file (16kHz mono recommended).")
    parser.add_argument("--model", default="small", help="Model size/name: tiny/base/small/medium/large-v3")
    parser.add_argument("--language", default="vi", help="Language code (default: vi)")
    parser.add_argument("--device", default=None, help="cpu or cuda (optional).")
    parser.add_argument("--compute_type", default=None, help="int8/float16/etc (optional).")
    parser.add_argument("--beam_size", type=int, default=None, help="Beam size (higher = better, slower).")
    parser.add_argument("--best_of", type=int, default=None, help="Best-of sampling (used when beam_size=1).")
    parser.add_argument("--temperature", type=float, default=None, help="Decoding temperature (0 = deterministic).")
    parser.add_argument("--vad_min_silence_ms", type=int, default=None, help="VAD min silence duration (ms).")
    parser.add_argument("--vad_speech_pad_ms", type=int, default=None, help="VAD speech padding (ms).")
    parser.add_argument("--initial_prompt", default=None, help="Optional initial prompt to bias decoding.")
    args = parser.parse_args()

    audio_path = args.audio
    if not os.path.exists(audio_path):
        eprint(f"Audio file not found: {audio_path}")
        sys.exit(2)

    try:
        from faster_whisper import WhisperModel
    except Exception as ex:
        eprint("Missing dependency faster-whisper. Install: pip install -r ml/requirements.txt")
        eprint(str(ex))
        sys.exit(3)

    t0 = time.time()

    device = args.device or os.environ.get("WHISPER_DEVICE")
    if not device:
        device = "cuda" if has_nvidia_gpu() else "cpu"

    compute_type = args.compute_type or os.environ.get("WHISPER_COMPUTE_TYPE")
    if compute_type is None:
        compute_type = "int8" if device == "cpu" else "int8_float16"

    beam_size = args.beam_size
    if beam_size is None:
        beam_size = int(os.environ.get("WHISPER_BEAM_SIZE", "5"))

    best_of = args.best_of
    if best_of is None:
        best_of_env = os.environ.get("WHISPER_BEST_OF")
        best_of = int(best_of_env) if best_of_env else None

    temperature = args.temperature
    if temperature is None:
        temperature = float(os.environ.get("WHISPER_TEMPERATURE", "0"))

    # Empty by default: a fixed prompt can make Whisper echo those phrases when audio is
    # noisy/short (hallucination). Set WHISPER_INITIAL_PROMPT only if you want style bias.
    initial_prompt = args.initial_prompt
    if initial_prompt is None:
        initial_prompt = os.environ.get("WHISPER_INITIAL_PROMPT")
    if initial_prompt is None:
        initial_prompt = ""
    initial_prompt = (initial_prompt or "").strip()

    vad_params = {}
    vad_min_silence_ms = args.vad_min_silence_ms
    if vad_min_silence_ms is None:
        v = os.environ.get("WHISPER_VAD_MIN_SILENCE_MS")
        vad_min_silence_ms = int(v) if v else None
    if vad_min_silence_ms is not None:
        vad_params["min_silence_duration_ms"] = vad_min_silence_ms

    vad_speech_pad_ms = args.vad_speech_pad_ms
    if vad_speech_pad_ms is None:
        v = os.environ.get("WHISPER_VAD_SPEECH_PAD_MS")
        vad_speech_pad_ms = int(v) if v else None
    if vad_speech_pad_ms is not None:
        vad_params["speech_pad_ms"] = vad_speech_pad_ms

    model = WhisperModel(args.model, device=device, compute_type=compute_type)

    transcribe_kwargs = {
        "language": args.language,
        "vad_filter": True,
        "beam_size": beam_size,
        "temperature": temperature,
    }
    if initial_prompt:
        transcribe_kwargs["initial_prompt"] = initial_prompt
    if best_of is not None:
        transcribe_kwargs["best_of"] = best_of
    if vad_params:
        transcribe_kwargs["vad_parameters"] = vad_params

    segments, info = model.transcribe(audio_path, **transcribe_kwargs)

    out_segments = []
    text_parts = []
    for seg in segments:
        out_segments.append(
            {
                "start": float(seg.start),
                "end": float(seg.end),
                "text": seg.text.strip(),
            }
        )
        if seg.text:
            text_parts.append(seg.text.strip())

    text = " ".join([p for p in text_parts if p]).strip()
    t1 = time.time()

    result = {
        "text": text,
        "segments": out_segments,
        "meta": {
            "language": getattr(info, "language", args.language),
            "language_probability": float(getattr(info, "language_probability", 0.0)),
            "duration": float(getattr(info, "duration", 0.0)),
            "model": args.model,
            "device": device,
            "compute_type": compute_type,
            "elapsed_sec": t1 - t0,
        },
    }

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()






