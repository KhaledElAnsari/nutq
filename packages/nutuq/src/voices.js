// The voices Nutuq ships. Weights load from the nutuq-tts Hugging Face repos unless a baseUrl is given.
// Engines are copied from ../../voices/*/web by scripts/build.mjs (run on install from git and before publishing).

export const HF_BASE = "https://huggingface.co/";

/**
 * name: shown to people. repo: Hugging Face model repo (files under onnx/). precision: default per device.
 * download: rough size per precision, for a "this downloads N MB" note. diacritics: what the voice needs
 * ("auto": it diacritizes by itself; "recommended": reads plain text but sounds best diacritized; "required").
 * device: the default device when it differs from defaultDevice().
 */
export const VOICES = {
  kareem: {
    name: "Kareem",
    description: "Piper ar_JO-kareem-medium (VITS), male, Jordanian Arabic accent. Fast; diacritizes by itself.",
    repo: "nutuq-tts/piper-ar_JO-kareem-medium-ONNX",
    upstream: "rhasspy/piper-voices (ar/ar_JO/kareem/medium)",
    license: "MIT (voice); the G2P code is GPL-3.0-or-later",
    sampleRate: 22050,
    precision: { webgpu: "fp16", wasm: "fp16" },
    download: { fp16: "37 MB", fp32: "66 MB" },
    diacritics: "auto",
    engine: () => import("../voices/kareem/web/kareem-engine.js").then((m) => m.KareemEngine),
  },
  nabra: {
    name: "Nabra",
    description: "Nabra-82M (Kokoro-82M fine-tuned for Modern Standard Arabic), voice af_msa.",
    repo: "nutuq-tts/Nabra-82M-ONNX",
    upstream: "oddadmix/Nabra-82M-v0.1",
    license: "Apache-2.0 (model); the G2P code is GPL-3.0-or-later",
    sampleRate: 24000,
    precision: { webgpu: "fp16", wasm: "fp16" },
    download: { fp16: "156 MB", fp32: "310 MB" },
    diacritics: "required",
    engine: () => import("../voices/nabra/web/nabra-engine.js").then((m) => m.NabraEngine),
  },
  nipponjo: {
    name: "nipponjo",
    description: "nipponjo's Mixer-TTS-128 + Vocos 22 kHz, four speakers. Non-commercial use only.",
    repo: "nutuq-tts/tts-arabic-nipponjo-ONNX",
    upstream: "nipponjo/tts_arabic (nipponjo/tts-arabic-onnx)",
    license: "CC-BY-NC-4.0 (model and text front end)",
    sampleRate: 22050,
    precision: { webgpu: "fp16", wasm: "fp16" },
    device: "wasm",  // faster on the CPU than on WebGPU (Chrome, M4 Pro: RTF 0.02 vs 0.07)
    download: { fp16: "39 MB", fp32: "73 MB" },
    diacritics: "recommended",
    speakers: [0, 1, 2, 3],
    engine: () => import("../voices/nipponjo/web/nipponjo-engine.js").then((m) => m.NipponjoEngine),
  },
  bayan: {
    name: "Bayan",
    description: "Bayan Arabic TTS v1.0 (MagpieTTS), voice «مراد». Large and slow: needs WebGPU to run near real time.",
    repo: "nutuq-tts/Bayan-Arabic-TTS-v1.0-ONNX",
    upstream: "anwar-dev/Bayan-Arabic-TTS-v1.0",
    license: "NVIDIA Open Model License",
    sampleRate: 22050,
    precision: { webgpu: "fp16", wasm: "fp32" },
    download: { fp16: "708 MB", fp32: "1.3 GB" },
    diacritics: "recommended",
    engine: () => import("../voices/bayan/web/bayan-engine.js").then((m) => m.BayanEngine),
  },
};

/** Where a voice's files are: the Hugging Face repo's onnx/ folder at `revision` (a branch, tag or commit). */
export function voiceBaseUrl(voice, revision = "main") {
  const v = VOICES[voice];
  if (!v) throw new Error(`unknown voice "${voice}" (have: ${Object.keys(VOICES).join(", ")})`);
  return `${HF_BASE}${v.repo}/resolve/${revision}/onnx/`;
}

/** "webgpu" when the browser has it, else "wasm". */
export function defaultDevice() {
  return typeof navigator !== "undefined" && navigator.gpu ? "webgpu" : "wasm";
}

/** Silence between sentences, in seconds, unless an app passes another `sentenceGap` (0 = back to back). */
export const SENTENCE_GAP = 0.2;

/** Sentences each voice says per model call, as its own test page does. */
export async function splitFor(voice, engine, text, options = {}) {
  if (voice === "bayan") {
    const { splitText } = await import("../voices/bayan/web/bayan-engine.js");
    return splitText(text);
  }
  if (voice === "nabra") return engine.split(text);
  if (voice === "kareem") return (await engine.prepare(text, options)).sentences;
  return engine.split(text);  // nipponjo
}

/** One piece from splitFor -> { audio, words: [{ text, start, end }] } (times in seconds from the piece's start). */
/**
 * Puts `gap` seconds of silence before a piece of audio and moves its word times to match
 * (every sentence after the first gets one, so playing pieces one after another leaves the gap between them).
 */
export function withLeadingGap(part, gap, sampleRate) {
  const silence = Math.max(0, Math.round((gap ?? SENTENCE_GAP) * sampleRate));
  if (silence === 0) return part;
  const audio = new Float32Array(silence + part.audio.length);
  audio.set(part.audio, silence);
  const t = silence / sampleRate;
  return { ...part, audio, words: part.words.map((w) => ({ ...w, start: w.start + t, end: w.end + t })) };
}

export async function synthesizePiece(voice, engine, piece, options = {}) {
  const r = await engine.synthesize(piece, options);
  // Words as the reader typed them: Bayan leaves the text out, Nabra gives its normalized spelling (shadda first).
  const shown = typeof piece === "string" ? piece.split(/\s+/).filter(Boolean) : null;
  const sameCount = shown && shown.length === r.words.length;
  const words = r.words.map((w, k) => ({ text: sameCount ? shown[k] : (w.text ?? ""), start: w.start, end: w.end }));
  return { audio: r.audio, words, text: typeof piece === "string" ? piece : piece.text };
}
