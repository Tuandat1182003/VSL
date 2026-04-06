require("dotenv").config();

const express = require("express");
const cors = require("cors");
const multer = require("multer");
const path = require("path");
const fs = require("fs");

const { convertToWav16kMono, transcribeWavWithPython } = require("./transcribe");
const { textToGloss } = require("./textToGloss");

function defaultPythonBin() {
  // Prefer explicit config
  if (process.env.PYTHON_BIN && String(process.env.PYTHON_BIN).trim()) {
    return String(process.env.PYTHON_BIN).trim();
  }

  // Windows: try common install locations under LocalAppData first
  if (process.platform === "win32") {
    const localAppData =
      (process.env.LOCALAPPDATA && String(process.env.LOCALAPPDATA)) ||
      (process.env.USERPROFILE ? path.join(process.env.USERPROFILE, "AppData", "Local") : "");

    const versions = ["Python313", "Python312", "Python311", "Python310", "Python39"];
    for (const v of versions) {
      const candidate = path.join(localAppData, "Programs", "Python", v, "python.exe");
      if (candidate && fs.existsSync(candidate)) return candidate;
    }

    // Fallback to Windows python launcher if present
    return "py";
  }

  return "python";
}

const app = express();

app.use(
  cors({
    origin: true
  })
);

app.use(express.json({ limit: "2mb" }));

const uploadsDir = path.join(__dirname, "..", "uploads");
fs.mkdirSync(uploadsDir, { recursive: true });

const upload = multer({ dest: uploadsDir });

// Serve the demo frontend
const frontendDir = path.join(__dirname, "..", "..", "frontend");
app.use("/", express.static(frontendDir));

// Serve sign assets (keep in frontend/assets)
app.use("/assets", express.static(path.join(frontendDir, "assets")));

app.get("/api/health", (_req, res) => {
  res.json({ ok: true });
});

app.post("/api/text-to-sign", (req, res) => {
  const { text } = req.body || {};
  const assetsDir = path.join(frontendDir, "assets", "signs");
  const dictPath = path.join(__dirname, "..", "signDictionary.json");
  const result = textToGloss(text || "", { dictPath, assetsDir });
  res.json({
    ...result,
    assetsBaseUrl: "/assets/signs"
  });
});

app.post("/api/transcribe", upload.single("audio"), async (req, res) => {
  try {
    if (!req.file) {
      res.status(400).json({ error: "Missing form-data file field 'audio'." });
      return;
    }

    const inputPath = req.file.path;
    const wavPath = `${inputPath}.wav`;

    await convertToWav16kMono(inputPath, wavPath, {
      ffmpegBin: process.env.FFMPEG_BIN
    });

    const tr = await transcribeWavWithPython(wavPath, {
      pythonBin: defaultPythonBin(),
      model: process.env.WHISPER_MODEL || "small",
      language: "vi"
    });

    const text = (tr && tr.text ? String(tr.text) : "").trim();

    const assetsDir = path.join(frontendDir, "assets", "signs");
    const dictPath = path.join(__dirname, "..", "signDictionary.json");
    const sign = textToGloss(text, { dictPath, assetsDir });

    res.json({
      text,
      segments: tr.segments || [],
      sign: {
        ...sign,
        assetsBaseUrl: "/assets/signs"
      }
    });
  } catch (err) {
    res.status(500).json({
      error: err && err.message ? err.message : String(err)
    });
  }
});

const port = Number(process.env.PORT || 3001);
app.listen(port, () => {
  // eslint-disable-next-line no-console
  console.log(`VSL demo server running on http://localhost:${port}`);
});


