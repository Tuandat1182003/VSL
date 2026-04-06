const { spawn } = require("child_process");
const fs = require("fs");
const path = require("path");

/** Hugging Face / torch / matplotlib caches → repo training/cache (ổ O:), tránh %USERPROFILE%\\.cache trên C:. */
function trainingHfCacheEnv() {
  const repoRoot = path.join(__dirname, "..", "..");
  const cacheRoot = path.join(repoRoot, "training", "cache");
  const hfHome = path.join(cacheRoot, "huggingface");
  const dirs = [
    path.join(hfHome, "hub"),
    path.join(hfHome, "datasets"),
    path.join(hfHome, "transformers"),
    path.join(hfHome, "modules"),
    path.join(hfHome, "evaluate"),
    path.join(hfHome, "metrics"),
    path.join(cacheRoot, "matplotlib"),
    path.join(cacheRoot, "torch")
  ];
  for (const d of dirs) {
    try {
      fs.mkdirSync(d, { recursive: true });
    } catch {
      /* ignore */
    }
  }
  return {
    HF_HOME: hfHome,
    HF_HUB_CACHE: path.join(hfHome, "hub"),
    HF_DATASETS_CACHE: path.join(hfHome, "datasets"),
    TRANSFORMERS_CACHE: path.join(hfHome, "transformers"),
    HF_MODULES_CACHE: path.join(hfHome, "modules"),
    HF_EVALUATE_CACHE: path.join(hfHome, "evaluate"),
    HF_METRICS_CACHE: path.join(hfHome, "metrics"),
    MPLCONFIGDIR: path.join(cacheRoot, "matplotlib"),
    TORCH_HOME: path.join(cacheRoot, "torch")
  };
}

function runCmd(bin, args, { cwd, env } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(bin, args, {
      cwd,
      env: { ...process.env, ...(env || {}) },
      windowsHide: true,
      stdio: ["ignore", "pipe", "pipe"]
    });

    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => (stdout += d.toString()));
    child.stderr.on("data", (d) => (stderr += d.toString()));
    child.on("error", (err) => reject(err));
    child.on("close", (code) => {
      if (code === 0) resolve({ stdout, stderr });
      else reject(new Error(`Command failed (${code}): ${bin} ${args.join(" ")}\n${stderr}`));
    });
  });
}

function buildFfmpegAudioFilter() {
  const parts = [];
  const base = process.env.FFMPEG_AUDIO_FILTER
    ? String(process.env.FFMPEG_AUDIO_FILTER).trim()
    : "";
  if (base) parts.push(base);

  const v = process.env.FFMPEG_VOLUME_DB;
  if (v !== undefined && v !== null && String(v).trim() !== "") {
    const n = Number(String(v).trim());
    if (!Number.isNaN(n) && n !== 0) {
      parts.push(`volume=${n}dB`);
    }
  }

  return parts.length ? parts.join(",") : "";
}

async function convertToWav16kMono(inputPath, outputPath, { ffmpegBin } = {}) {
  const bin = ffmpegBin || process.env.FFMPEG_BIN || "ffmpeg";
  // -vn: no video, -ar 16000: 16kHz, -ac 1: mono
  const chain = buildFfmpegAudioFilter();

  const args = ["-y", "-i", inputPath, "-vn", "-ar", "16000", "-ac", "1"];
  if (chain) args.push("-af", chain);
  args.push(outputPath);

  await runCmd(bin, args);
}

function useHfWhisperBackend() {
  const b = String(process.env.WHISPER_BACKEND || "").trim().toLowerCase();
  if (b === "hf" || b === "transformers") return true;
  const f = String(process.env.WHISPER_USE_HF || "").trim().toLowerCase();
  return f === "1" || f === "true" || f === "yes";
}

async function transcribeWavWithPython(wavPath, { pythonBin, scriptPath, model, language } = {}) {
  const py = pythonBin || process.env.PYTHON_BIN || "python";
  const hf = useHfWhisperBackend();
  const script =
    scriptPath ||
    path.join(__dirname, "..", "..", "ml", hf ? "transcribe_hf.py" : "transcribe.py");
  const args = [
    script,
    "--audio",
    wavPath,
    "--model",
    model || "small",
    "--language",
    language || "vi"
  ];

  // faster-whisper only: optional quality/behavior tuning via env vars.
  if (!hf) {
    const envArgs = [
      ["WHISPER_BEAM_SIZE", "--beam_size"],
      ["WHISPER_BEST_OF", "--best_of"],
      ["WHISPER_TEMPERATURE", "--temperature"],
      ["WHISPER_VAD_MIN_SILENCE_MS", "--vad_min_silence_ms"],
      ["WHISPER_VAD_SPEECH_PAD_MS", "--vad_speech_pad_ms"],
      ["WHISPER_INITIAL_PROMPT", "--initial_prompt"]
    ];

    for (const [envKey, flag] of envArgs) {
      const v = process.env[envKey];
      if (v === undefined || v === null) continue;
      const s = String(v).trim();
      if (!s) continue;
      args.push(flag, s);
    }
  }

  let stdout;
  try {
    ({ stdout } = await runCmd(py, args, {
      env: {
        ...trainingHfCacheEnv(),
        // Force UTF-8 for Vietnamese output when Python stdout is piped (Windows)
        PYTHONUTF8: "1",
        PYTHONIOENCODING: "utf-8"
      }
    }));
  } catch (err) {
    const msg = err && err.message ? String(err.message) : String(err);
    if (msg.includes("Python was not found") || msg.includes("9009")) {
      throw new Error(
        `${msg}\n\nHint: set PYTHON_BIN to your python.exe path (e.g. C:\\Users\\<you>\\AppData\\Local\\Programs\\Python\\Python313\\python.exe)`
      );
    }
    throw err;
  }

  const trimmed = String(stdout || "").trim();
  if (!trimmed) throw new Error("Transcribe script returned empty output.");
  return JSON.parse(trimmed);
}

module.exports = {
  convertToWav16kMono,
  transcribeWavWithPython
};


