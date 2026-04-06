const fs = require("fs");
const path = require("path");

function stripDiacritics(s) {
  return s
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/đ/g, "d")
    .replace(/Đ/g, "D");
}

function normalizeTextForMatching(text) {
  const lowered = (text || "").toLowerCase().trim();
  const noPunct = lowered.replace(/[^\p{L}\p{N}\s]/gu, " ");
  const collapsed = noPunct.replace(/\s+/g, " ").trim();
  return stripDiacritics(collapsed);
}

function loadDictionary(dictPath) {
  try {
    const raw = fs.readFileSync(dictPath, "utf8");
    const json = JSON.parse(raw);
    return json && typeof json === "object" ? json : {};
  } catch {
    return {};
  }
}

function scanAssetsTokens(assetsDir) {
  try {
    const entries = fs.readdirSync(assetsDir, { withFileTypes: true });
    const tokens = [];
    for (const e of entries) {
      if (!e.isFile()) continue;
      const ext = path.extname(e.name).toLowerCase();
      if (![".mp4", ".webm", ".gif", ".png", ".jpg", ".jpeg"].includes(ext)) continue;
      tokens.push(path.basename(e.name, ext));
    }
    return new Set(tokens);
  } catch {
    return new Set();
  }
}

const STOPWORDS = new Set([
  "la",
  "thi",
  "va",
  "nhung",
  "nhung",
  "cua",
  // NOTE: keep common quantity/number words so they can be learned/signed.
  // "mot", "nhieu" removed from stopwords intentionally.
  "rat",
  "qua",
  "dang",
  // NOTE: "da" (affirmative) is a meaningful token for learning.
  // "da" removed from stopwords intentionally.
  "se",
  "voi",
  "o",
  "tai",
  "tren",
  "duoi",
  "nay",
  "kia",
  "a",
  "ah",
  "um",
  "uh"
]);

// Phrase rules (daily conversation MVP). Keys should be DIACRITICS-STRIPPED.
const PHRASE_RULES = [
  { pattern: "xin chao", tokens: ["xin_chao"] },
  { pattern: "chao ban", tokens: ["xin_chao"] },
  { pattern: "cam on", tokens: ["cam_on"] },
  { pattern: "xin loi", tokens: ["xin_loi"] },
  { pattern: "lam on", tokens: ["lam_on"] },
  { pattern: "tam biet", tokens: ["tam_biet"] },
  { pattern: "hen gap lai", tokens: ["hen_gap_lai"] },
  { pattern: "ban khoe khong", tokens: ["ban", "khoe", "khong"] },
  { pattern: "toi khoe", tokens: ["toi", "khoe"] },
  { pattern: "toi ten la", tokens: ["toi", "ten"] },
  { pattern: "ban bao nhieu tuoi", tokens: ["ban_bao_nhieu_tuoi"] },
  { pattern: "may gio", tokens: ["may_gio"] },
  { pattern: "bay gio", tokens: ["bay_gio"] },
  { pattern: "o dau", tokens: ["o_dau"] },
  { pattern: "khi nao", tokens: ["khi_nao"] },
  { pattern: "tai sao", tokens: ["tai_sao"] },
  { pattern: "nhu the nao", tokens: ["nhu_the_nao"] },
  { pattern: "co khong", tokens: ["co_khong"] },
  { pattern: "dung khong", tokens: ["dung_khong"] },
  { pattern: "la gi", tokens: ["la_gi"] }
];

function tokenizeWords(matchingText) {
  return (matchingText || "")
    .split(" ")
    .map((w) => w.trim())
    .filter(Boolean);
}

function applyPhraseRules(matchingText) {
  let remaining = ` ${matchingText} `;
  const out = [];

  for (const rule of PHRASE_RULES) {
    const needle = ` ${rule.pattern} `;
    if (remaining.includes(needle)) {
      out.push(...rule.tokens);
      remaining = remaining.replace(needle, " ");
    }
  }

  remaining = remaining.replace(/\s+/g, " ").trim();
  return { phraseTokens: out, remainingText: remaining };
}

function wordToFingerSpell(word) {
  const letters = (word || "").replace(/[^a-z0-9]/g, "");
  if (!letters) return [];
  return letters.split("").map((ch) => `fs_${ch}`);
}

/**
 * Convert Vietnamese text to a gloss token list.
 * - Uses a tiny phrase-rule layer for daily sentences
 * - Then word-tokenizes, removes stopwords
 * - Maps to available tokens in assetsDir or dictionary (token -> filename base)
 * - Falls back to fingerspelling tokens (fs_a, fs_b, ...)
 */
function textToGloss(text, { dictPath, assetsDir } = {}) {
  const dict = dictPath ? loadDictionary(dictPath) : {};
  const assetTokens = assetsDir ? scanAssetsTokens(assetsDir) : new Set();

  const matchingText = normalizeTextForMatching(text);
  const { phraseTokens, remainingText } = applyPhraseRules(matchingText);
  const words = tokenizeWords(remainingText).filter((w) => !STOPWORDS.has(w));

  const gloss = [];
  const missing = [];
  const fingerspell = [];

  function pushToken(tok) {
    // dictionary can map token -> filename base
    const mapped = dict[tok] || tok;
    if (assetTokens.has(mapped)) {
      gloss.push(mapped);
      return;
    }

    // If we don't have assets, still emit the mapped token (frontend can show placeholder)
    gloss.push(mapped);
    missing.push(mapped);
  }

  for (const t of phraseTokens) pushToken(t);

  for (const w of words) {
    // simple normalization to token style
    const tok = w.replace(/\s+/g, "_");
    if (!tok) continue;

    const mapped = dict[tok] || tok;
    if (assetTokens.has(mapped)) {
      gloss.push(mapped);
    } else {
      // emit word token anyway, and also produce fingerspell fallback sequence
      gloss.push(mapped);
      missing.push(mapped);
      fingerspell.push({ word: mapped, seq: wordToFingerSpell(mapped) });
    }
  }

  return {
    inputText: text || "",
    matchingText,
    gloss,
    missing: Array.from(new Set(missing)),
    fingerspell
  };
}

module.exports = {
  textToGloss,
  normalizeTextForMatching,
  stripDiacritics
};






