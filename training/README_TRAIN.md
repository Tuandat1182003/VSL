# Fine-tune Speech-to-Text (Vietnamese, 50-word domain)

This folder contains a practical transfer-learning pipeline for your RTX 3050 laptop.

## 1) Install training dependencies

Use your project venv (recommended):

```powershell
o:\VSL\.venv\Scripts\python.exe -m pip install -r o:\VSL\training\requirements-train.txt
```

If Torch CUDA is missing, install CUDA build (example for CUDA 12.1):

```powershell
o:\VSL\.venv\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## 2) Dataset: `train/waves` + `train/prompts.txt`

Put audio under **`training/train/waves`** as `<utterance_id>.wav` (or `.flac` / `.mp3`).  
Lines in **`training/train/prompts.txt`** must look like VIVOS: `VIVOSSPK01_R001 KHÁCH SẠN` (id, space, transcript).

Build the CSV used for training (default: `dataset_train.csv` next to the scripts):

```powershell
o:\VSL\.venv\Scripts\python.exe o:\VSL\training\build_train_csv.py
```

Manual CSV format (`audio_path,text,split`):

- `audio_path`: path **relative to the CSV file** (or absolute). Example: `train/waves/VIVOSSPK01_R001.wav`
- `text`: transcript (Vietnamese, UTF-8); training normalizes case/spacing
- `split`: `train` or `valid`

See `o:\VSL\training\data_template.csv` for a minimal example.

## 3) Train model

Recommended starter command for RTX 3050:

```powershell
o:\VSL\.venv\Scripts\python.exe o:\VSL\training\train_whisper_vi.py `
  --csv_path o:\VSL\training\dataset_train.csv `
  --model_id openai/whisper-small `
  --output_dir o:\VSL\training\outputs\whisper-vi-50w `
  --num_train_epochs 8 `
  --learning_rate 1e-5
```

Defaults in `train_whisper_vi.py` already use batch size `1`, gradient accumulation `16`, and gradient checkpointing for RTX 3050-class VRAM.

Tips:
- If VRAM OOM -> use `--model_id openai/whisper-tiny` or lower `--max_audio_seconds`.
- If training is too slow -> `--no_gradient_checkpointing` only if you have spare VRAM.

## 4) Test inference

```powershell
o:\VSL\.venv\Scripts\python.exe o:\VSL\training\infer_whisper_vi.py `
  --model_dir o:\VSL\training\outputs\whisper-vi-50w `
  --audio o:\VSL\training\train\waves\VIVOSSPK01_R001.wav `
  --language vi
```

## 5) Connect fine-tuned model to backend

In `backend\.env`, set:

```env
WHISPER_MODEL=o:\VSL\training\outputs\whisper-vi-50w
WHISPER_DEVICE=cuda
WHISPER_COMPUTE_TYPE=int8_float16
```

Then restart backend.

## Notes

- For 50-word domain quality, data quality matters more than model size.
- Keep transcript style consistent (same writing style, punctuation policy).
- Evaluate with real microphone recordings from your use case.
