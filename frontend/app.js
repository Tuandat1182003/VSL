const els = {
  healthPill: document.getElementById("healthPill"),
  statusBar: document.getElementById("statusBar"),
  btnStart: document.getElementById("btnStart"),
  btnStop: document.getElementById("btnStop"),
  btnSend: document.getElementById("btnSend"),
  recHint: document.getElementById("recHint"),
  audioPreview: document.getElementById("audioPreview"),
  audioMeta: document.getElementById("audioMeta"),
  textInput: document.getElementById("textInput"),
  btnConvertText: document.getElementById("btnConvertText"),
  demoChips: document.getElementById("demoChips"),
  outText: document.getElementById("outText"),
  outGloss: document.getElementById("outGloss"),
  outMissing: document.getElementById("outMissing"),
  signPlayer: document.getElementById("signPlayer"),
  signVideo: document.getElementById("signVideo"),
  signImage: document.getElementById("signImage"),
  signPlaceholder: document.getElementById("signPlaceholder"),
  btnPrev: document.getElementById("btnPrev"),
  btnPlay: document.getElementById("btnPlay"),
  btnNext: document.getElementById("btnNext"),
  activeToken: document.getElementById("activeToken"),
  activeIndex: document.getElementById("activeIndex"),
  activeTotal: document.getElementById("activeTotal"),
  progressFill: document.getElementById("progressFill"),
  signSequence: document.getElementById("signSequence"),
  debugJson: document.getElementById("debugJson"),
  // File-upload controls
  fileInput: document.getElementById("fileInput"),
  btnUpload: document.getElementById("btnUpload"),
  btnSendFile: document.getElementById("btnSendFile"),
  filePreview: document.getElementById("filePreview"),
  fileMeta: document.getElementById("fileMeta"),
  fileHint: document.getElementById("fileHint")
};

let statusTimer = null;
function showStatus(message, tone = "info") {
  if (!els.statusBar) return;
  els.statusBar.textContent = message || "";
  els.statusBar.classList.remove("ok", "bad", "info");
  els.statusBar.classList.add(tone);

  if (statusTimer) window.clearTimeout(statusTimer);
  if (message) {
    statusTimer = window.setTimeout(() => {
      if (els.statusBar) els.statusBar.textContent = "";
    }, 4500);
  }
}

async function checkHealth() {
  try {
    const r = await fetch("/api/health");
    const j = await r.json();
    if (j && j.ok) {
      els.healthPill.textContent = "Sẵn sàng";
      els.healthPill.classList.add("ok");
      // showStatus("Hệ thống đã sẵn sàng. Bạn có thể bắt đầu nói.", "ok");
    } else {
      throw new Error("Bad health response");
    }
  } catch {
    els.healthPill.textContent = "Đang lỗi";
    els.healthPill.classList.add("bad");
    showStatus("Không kết nối được.", "bad");
  }
}

checkHealth();

if (els.demoChips) {
  els.demoChips.addEventListener("click", (e) => {
    const btn = e.target && e.target.closest ? e.target.closest("button") : null;
    if (!btn) return;
    const text = (btn.textContent || "").trim();
    if (!text) return;
    els.textInput.value = text;
    els.textInput.focus();
    showStatus("Đã điền câu gợi ý. Bấm “Hiển thị ký hiệu” để xem video.", "info");
  });
}

let mediaRecorder = null;
let chunks = [];
let lastBlob = null;
let lastMime = "";

const MIC_GAIN_LINEAR = 1.55;
let micGraphCleanup = null;

function pickMimeType() {
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/ogg"
  ];
  for (const c of candidates) {
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(c)) return c;
  }
  return "";
}

async function startRecording() {
  chunks = [];
  lastBlob = null;
  micGraphCleanup = null;
  els.btnSend.disabled = true;
  els.audioPreview.hidden = true;
  els.audioMeta.textContent = "";

  const rawStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true
    }
  });

  let recordStream = rawStream;
  if (MIC_GAIN_LINEAR > 1.001) {
    try {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioContextClass();
      if (ctx.state === "suspended") await ctx.resume();
      const src = ctx.createMediaStreamSource(rawStream);
      const gainNode = ctx.createGain();
      gainNode.gain.value = MIC_GAIN_LINEAR;
      const dest = ctx.createMediaStreamDestination();
      src.connect(gainNode);
      gainNode.connect(dest);
      recordStream = dest.stream;
      micGraphCleanup = () => {
        try {
          ctx.close();
        } catch {
          /* ignore */
        }
      };
    } catch {
      recordStream = rawStream;
    }
  }

  const mimeType = pickMimeType();
  lastMime = mimeType || "audio/webm";

  const recOpts = mimeType ? { mimeType } : {};
  if (mimeType && /opus|webm/i.test(mimeType)) {
    recOpts.audioBitsPerSecond = 128000;
  }
  try {
    mediaRecorder = new MediaRecorder(recordStream, recOpts);
  } catch {
    mediaRecorder = new MediaRecorder(recordStream, mimeType ? { mimeType } : undefined);
  }
  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) chunks.push(e.data);
  };
  mediaRecorder.onstop = () => {
    const blob = new Blob(chunks, { type: lastMime });
    lastBlob = blob;
    const url = URL.createObjectURL(blob);
    els.audioPreview.src = url;
    els.audioPreview.volume = 1;
    els.audioPreview.hidden = false;
    els.btnSend.disabled = false;
    els.audioMeta.textContent = `Đã ghi: ${Math.round(blob.size / 1024)} KB (${lastMime})`;
    rawStream.getTracks().forEach((t) => t.stop());
    if (micGraphCleanup) {
      micGraphCleanup();
      micGraphCleanup = null;
    }
  };

  mediaRecorder.start();
  els.recHint.textContent = "Đang thu...";
  els.btnStart.disabled = true;
  els.btnStop.disabled = false;
}

function stopRecording() {
  if (!mediaRecorder) return;
  mediaRecorder.stop();
  els.recHint.textContent = "";
  els.btnStart.disabled = false;
  els.btnStop.disabled = true;
}

async function postTranscribe(blob) {
  const fd = new FormData();
  fd.append("audio", blob, "audio.webm");
  const r = await fetch("/api/transcribe", { method: "POST", body: fd });
  const j = await r.json();
  if (!r.ok) throw new Error((j && j.error) || "Transcribe failed");
  return j;
}

async function postTextToSign(text) {
  const r = await fetch("/api/text-to-sign", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });
  const j = await r.json();
  if (!r.ok) throw new Error((j && j.error) || "Convert failed");
  return j;
}

async function setOutput({ text, sign, raw }) {
  if (els.outText) els.outText.textContent = text || "(rỗng)";
  if (els.outGloss) els.outGloss.textContent = sign && sign.gloss ? sign.gloss.join(" ") : "(rỗng)";
  if (els.outMissing)
    els.outMissing.textContent =
      sign && sign.missing && sign.missing.length ? sign.missing.join(" ") : "(không)";

  await renderSigns(sign);

  // Auto-play the sign sequence when results are ready.
  if (Array.isArray(sign && sign.gloss) && sign.gloss.length > 0) startSignPlayback();

  if (els.debugJson) els.debugJson.textContent = JSON.stringify(raw, null, 2);
}

async function resolveFirstExistingAsset(token) {
  // Tokens may contain spaces/diacritics; encode for safe URL matching.
  const base = `/assets/signs/${encodeURIComponent(token)}`;
  const exts = [".mp4", ".webm", ".gif", ".png", ".jpg", ".jpeg"];
  for (const ext of exts) {
    const url = `${base}${ext}`;
    try {
      const r = await fetch(url, { method: "HEAD" });
      if (r.ok) return url;
    } catch {
      // ignore
    }
  }
  return null;
}

let signPlaylist = [];
let signActiveIndex = -1;
let signIsPlaying = false;
let signImageAdvanceTimer = null;

function clearSignImageTimer() {
  if (signImageAdvanceTimer) window.clearTimeout(signImageAdvanceTimer);
  signImageAdvanceTimer = null;
}

function updateSignProgress() {
  const total = signPlaylist.length;
  els.activeTotal.textContent = String(total);
  if (total <= 0) {
    els.activeIndex.textContent = "0";
    els.progressFill.style.width = "0%";
    return;
  }

  const displayIndex = signActiveIndex >= 0 ? signActiveIndex + 1 : 0;
  els.activeIndex.textContent = String(displayIndex);
  const pct = Math.max(0, Math.min(1, displayIndex / total)) * 100;
  els.progressFill.style.width = `${pct}%`;
}

function setSequenceActiveChip() {
  const chips = els.signSequence.querySelectorAll("[data-idx]");
  chips.forEach((c) => {
    const idx = Number(c.dataset.idx);
    if (idx === signActiveIndex) c.classList.add("active");
    else c.classList.remove("active");
  });
}

function setPlayerButtonsEnabled(enabled) {
  els.btnPrev.disabled = !enabled;
  els.btnNext.disabled = !enabled;
  els.btnPlay.disabled = !enabled;
}

function showSignPlaceholder(text) {
  els.signPlaceholder.hidden = false;
  els.signPlaceholder.textContent = text || "Chưa có video cho từ này.";
  els.signVideo.hidden = true;
  els.signImage.hidden = true;
  els.signVideo.pause();
  clearSignImageTimer();
}

function setVideoEndedHandler() {
  // Ensure we always advance only while "play sequence" is active.
  els.signVideo.onended = () => {
    if (!signIsPlaying) return;
    nextSignToken();
  };
}

function setActiveSignToken(index, { autoplay } = { autoplay: false }) {
  if (!signPlaylist.length) return;
  if (index < 0 || index >= signPlaylist.length) return;

  signActiveIndex = index;
  setSequenceActiveChip();
  els.activeToken.textContent = signPlaylist[index].token;
  updateSignProgress();

  const item = signPlaylist[index];

  if (!item.assetUrl) {
    showSignPlaceholder(
      `Từ "${item.token}" chưa có video ký hiệu.`
    );
    return;
  }

  els.signPlaceholder.hidden = true;
  clearSignImageTimer();

  if (item.kind === "video") {
    els.signImage.hidden = true;
    els.signVideo.hidden = false;
    els.signVideo.controls = false;
    els.signVideo.src = item.assetUrl;
    els.signVideo.load();

    if (autoplay) {
      // Note: play may fail if browser blocks autoplay; we catch it silently.
      const p = els.signVideo.play();
      if (p && typeof p.catch === "function") p.catch(() => {});
    }
  } else {
    els.signVideo.hidden = true;
    els.signImage.hidden = false;
    els.signImage.src = item.assetUrl;
    els.signImage.alt = item.token;

    if (autoplay) {
      signImageAdvanceTimer = window.setTimeout(() => {
        if (!signIsPlaying) return;
        nextSignToken();
      }, 1400);
    }
  }
}

function stopSignPlayback() {
  signIsPlaying = false;
  clearSignImageTimer();
  if (els.signVideo) els.signVideo.pause();
  els.btnPlay.textContent = "Phát";
}

function startSignPlayback() {
  if (!signPlaylist.length) return;
  signIsPlaying = true;
  els.btnPlay.textContent = "Tạm dừng";

  const idx = signActiveIndex >= 0 ? signActiveIndex : 0;
  setActiveSignToken(idx, { autoplay: true });
}

function nextSignToken() {
  const next = signActiveIndex + 1;
  if (next >= signPlaylist.length) {
    stopSignPlayback();
    return;
  }
  setActiveSignToken(next, { autoplay: signIsPlaying });
}

function prevSignToken() {
  const prev = signActiveIndex - 1;
  if (prev < 0) return;
  setActiveSignToken(prev, { autoplay: signIsPlaying });
}

els.btnPrev.addEventListener("click", () => {
  if (!signPlaylist.length) return;
  prevSignToken();
});

els.btnNext.addEventListener("click", () => {
  if (!signPlaylist.length) return;
  nextSignToken();
});

els.btnPlay.addEventListener("click", () => {
  if (!signPlaylist.length) return;
  if (signIsPlaying) stopSignPlayback();
  else startSignPlayback();
});

async function renderSigns(sign) {
  stopSignPlayback();

  if (!sign || !Array.isArray(sign.gloss) || sign.gloss.length === 0) {
    signPlaylist = [];
    signActiveIndex = -1;
    els.signSequence.innerHTML = "";
    els.activeToken.textContent = "(chưa có)";
    els.activeIndex.textContent = "0";
    els.activeTotal.textContent = "0";
    els.progressFill.style.width = "0%";
    els.signPlaceholder.hidden = false;
    els.signVideo.hidden = true;
    els.signImage.hidden = true;
    setPlayerButtonsEnabled(false);
    return;
  }

  setPlayerButtonsEnabled(true);
  setVideoEndedHandler();

  const missingTokens = new Set(sign.missing || []);
  const tokens = sign.gloss;

  // Resolve asset URLs in parallel to keep the UI responsive.
  const assetUrls = await Promise.all(tokens.map((t) => resolveFirstExistingAsset(t)));

  const playlist = tokens.map((token, i) => {
    const assetUrl = assetUrls[i];
    if (!assetUrl) return { token, assetUrl: null, kind: null, isMissing: true };
    const ext = assetUrl.split(".").pop().toLowerCase();
    const kind = ext === "mp4" || ext === "webm" ? "video" : "image";
    return { token, assetUrl, kind, isMissing: missingTokens.has(token) };
  });

  signPlaylist = playlist;
  signActiveIndex = 0;

  // Build the sequence chips strip.
  els.signSequence.innerHTML = "";
  for (let i = 0; i < signPlaylist.length; i++) {
    const item = signPlaylist[i];
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `sequenceChip ${item.isMissing || !item.assetUrl ? "missing" : "ok"}`;
    chip.dataset.idx = String(i);
    chip.textContent = item.token;
    if (item.isMissing || !item.assetUrl) chip.title = "Thiếu asset";
    chip.addEventListener("click", () => {
      setActiveSignToken(i, { autoplay: signIsPlaying });
    });
    els.signSequence.appendChild(chip);
  }

  updateSignProgress();
  els.activeToken.textContent = signPlaylist[0].token;
  setSequenceActiveChip();
  setActiveSignToken(0, { autoplay: false });
}

els.btnStart.addEventListener("click", async () => {
  try {
    await startRecording();
  } catch (e) {
    showStatus("Không thể thu âm. Hãy cấp quyền micro.", "bad");
  }
});

els.btnStop.addEventListener("click", () => stopRecording());

els.btnSend.addEventListener("click", async () => {
  if (!lastBlob) return;
  els.btnSend.disabled = true;
  els.btnSend.textContent = "Đang xử lý...";
  try {
    const j = await postTranscribe(lastBlob);
    const text = j.text || "";
    els.textInput.value = text;
    await setOutput({ text, sign: j.sign, raw: j });
    showStatus("Hoàn tất chuyển giọng nói -> ký hiệu.", "ok");
  } catch (e) {
    showStatus(String(e && e.message ? e.message : e), "bad");
  } finally {
    els.btnSend.textContent = "Nhận kết quả";
    els.btnSend.disabled = false;
  }
});

els.btnConvertText.addEventListener("click", async () => {
  const text = (els.textInput.value || "").trim();
  if (!text) {
    showStatus("Bạn hãy nhập text trước.", "bad");
    return;
  }
  els.btnConvertText.disabled = true;
  els.btnConvertText.textContent = "Đang xử lý...";
  try {
    const j = await postTextToSign(text);
    await setOutput({ text, sign: j, raw: { text, sign: j } });
    showStatus("Chuyển text -> ký hiệu xong.", "ok");
  } catch (e) {
    showStatus(String(e && e.message ? e.message : e), "bad");
  } finally {
    els.btnConvertText.textContent = "Hiển thị ký hiệu";
    els.btnConvertText.disabled = false;
  }
});
// ── File Upload ──────────────────────────────────────────────────────────────

let uploadedFile = null;

// Clicking the styled button opens the hidden file input
if (els.btnUpload) {
  els.btnUpload.addEventListener("click", () => {
    if (els.fileInput) els.fileInput.click();
  });
}

// When the user picks a file, update the button label, show a preview
if (els.fileInput) {
  els.fileInput.addEventListener("change", () => {
    const file = els.fileInput.files && els.fileInput.files[0];
    if (!file) return;

    uploadedFile = file;

    // Update button appearance
    els.btnUpload.classList.add("has-file");
    const svgEl = els.btnUpload.querySelector("svg");
    const label = svgEl
      ? svgEl.outerHTML + " " + file.name
      : file.name;
    els.btnUpload.innerHTML = label;
    els.fileHint.textContent = `${(file.size / 1024).toFixed(0)} KB — ${file.type || "audio"}`;

    // Preview the audio
    const url = URL.createObjectURL(file);
    els.filePreview.src = url;
    els.filePreview.hidden = false;
    els.fileMeta.textContent = `File: ${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
    els.btnSendFile.disabled = false;

    showStatus(`Đã chọn: ${file.name}`, "info");
  });
}

// Send the uploaded file to the transcribe endpoint
if (els.btnSendFile) {
  els.btnSendFile.addEventListener("click", async () => {
    if (!uploadedFile) return;

    els.btnSendFile.disabled = true;
    els.btnSendFile.textContent = "Đang xử lý...";
    showStatus("Đang nhận dạng giọng nói từ file…", "info");

    try {
      const fd = new FormData();
      fd.append("audio", uploadedFile, uploadedFile.name);

      const r = await fetch("/api/transcribe", { method: "POST", body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error((j && j.error) || "Transcribe failed");

      const text = j.text || "";
      els.textInput.value = text;
      await setOutput({ text, sign: j.sign, raw: j });
      showStatus("Hoàn tất nhận dạng từ file âm thanh.", "ok");
    } catch (e) {
      showStatus(String(e && e.message ? e.message : e), "bad");
    } finally {
      els.btnSendFile.textContent = "Chuyển sang text";
      els.btnSendFile.disabled = false;
    }
  });
}

