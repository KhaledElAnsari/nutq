// nipponjo (Mixer-TTS-128 + Vocos 22 kHz) in the browser: two ONNX graphs, one run each per text.
//   text -> prepareArabicText -> Buckwalter -> phonemes -> model tokens -> ids          (../frontend/, port of tts_arabic)
//   -> mixer128_dur.onnx (token_ids, pace, speaker, pitch_mul, pitch_add) -> mel_spec + durations
//   -> vocos22.onnx (mel_spec, denoise) -> waveform @ 22,050 Hz -> peak-normalized to 0.9
// Inputs and defaults follow tts_arabic/models/tts_models.py. Word timings come from the durations output
// (frames per token): the phonetiser ends every word with a separator token, so each separator group is one word.
import { prepareArabicText } from "../frontend/prepare-text.js";
import { arabicToTokens, tokensToIds } from "../frontend/tokenize.js";
import { isSpokenToken, symbolId, SEPARATOR_TOKEN } from "../frontend/symbols.js";

export { prepareArabicText, arabicToTokens, tokensToIds };

export const DEFAULTS = {
  speed: 1.0,      // pace: above 1 is faster (tts_arabic: pace=1)
  speaker: 0,      // 0..3
  denoise: 0.005,  // tts_arabic default
  normalize: true, // peak-normalize to 0.9, as the Python package does
};

/** Silence between sentences when they are joined or played one after another (seconds). 0 = back to back. */
export const SENTENCE_GAP = 0.2;

/**
 * Joins sentences' audio with `gap` seconds of silence between them; word times move with their sentence.
 * parts: [{ audio: Float32Array, words?: [{ text, start, end }] }] -> { audio, words }
 */
export function joinSentences(parts, sampleRate, gap = SENTENCE_GAP) {
  const silence = Math.max(0, Math.round(gap * sampleRate));
  const audio = new Float32Array(parts.reduce((n, p) => n + p.audio.length, 0) + silence * Math.max(0, parts.length - 1));
  const words = [];
  let offset = 0;
  parts.forEach((p, i) => {
    if (i > 0) offset += silence;
    audio.set(p.audio, offset);
    const t = offset / sampleRate;
    for (const w of p.words || []) words.push({ ...w, start: w.start + t, end: w.end + t });
    offset += p.audio.length;
  });
  return { audio, words };
}

const PUNCTUATION_ONLY = /^[.,?!]+$/;
// A sentence ends at . ! ? ؟ … (with any closing marks) or a line break.
const SENTENCE_RE = /[^.!?؟…\n]+[.!?؟…]*["'»”)\]]*/gu;

/** Scales samples in place so the loudest reaches `peak`; same 1e-5 epsilon as the Python package. */
export function peakNormalize(samples, peak = 0.9) {
  let loudest = 0;
  for (const s of samples) loudest = Math.max(loudest, Math.abs(s));
  const gain = peak / (loudest + 1e-5);
  for (let i = 0; i < samples.length; i++) samples[i] *= gain;
  return samples;
}

/**
 * Word timings from per-token frame counts. tokens: the tokens that reached the model (unknown ones removed), one per
 * duration. A word runs from its first sounding token to its last, so the pause after a word belongs to no word.
 * A punctuation-only word joins the word before it (as in the phonetiser); a word with nothing readable (Latin,
 * symbols) gets a zero-length timing where it falls. Returns { words } or { problem } when tokens and words differ.
 */
export function wordTimings(text, tokens, durations, secondsPerFrame) {
  if (tokens.length !== durations.length) return { problem: `${tokens.length} tokens but ${durations.length} durations` };
  const display = text.match(/\S+/g) || [];
  const owners = [];
  display.forEach((w, i) => {
    const p = prepareArabicText(w);
    if (p === "" || (PUNCTUATION_ONLY.test(p) && owners.length > 0)) return;
    owners.push(i);
  });
  const groups = [];
  let frame = 0, first = null, lastEnd = 0;
  tokens.forEach((t, i) => {
    const d = durations[i];
    if (t === SEPARATOR_TOKEN) {
      groups.push(first === null ? { start: frame, end: frame } : { start: first, end: lastEnd });
      first = null;
    } else if (isSpokenToken(t)) {
      first ??= frame;
      lastEnd = frame + d;
    }
    frame += d;
  });
  if (groups.length !== owners.length) return { problem: `${groups.length} word groups in the tokens but ${owners.length} readable words` };
  const sec = (f) => f * secondsPerFrame;
  const byWord = new Map(owners.map((w, g) => [w, groups[g]]));
  let prev = 0;
  const words = display.map((w, i) => {
    const g = byWord.get(i);
    if (!g) return { text: w, start: prev, end: prev };
    prev = sec(g.end);
    return { text: w, start: sec(g.start), end: sec(g.end) };
  });
  return { words };
}

export class NipponjoEngine {
  constructor(ort) { this.ort = ort; }

  async load({ baseUrl, device = "wasm", precision = "fp32", fetchModel, onProgress = () => {} }) {
    const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
    const get = fetchModel || ((u) => fetch(u).then((r) => { if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.arrayBuffer(); }));
    this.cfg = await (await fetch(base + "nipponjo_config.json")).json();
    const files = this.cfg.variants[precision];
    if (!files) throw new Error(`precision "${precision}" not available (have: ${Object.keys(this.cfg.variants).join(", ")})`);
    this.device = device;
    this.precision = precision;
    const opts = { executionProviders: [device], graphOptimizationLevel: "all" };
    // One after the other on purpose: two WebGPU session builds at once compete for shader compilation.
    const names = ["acoustic", "vocoder"];
    for (let i = 0; i < names.length; i++) {
      const file = files[names[i]];
      onProgress({ stage: "download", file, index: i, total: names.length });
      const bytes = await get(base + file, (p) => onProgress({ stage: "download", file, index: i, total: names.length, ...p }));
      onProgress({ stage: "session", file, index: i, total: names.length });
      this[names[i]] = await this.ort.InferenceSession.create(new Uint8Array(bytes), opts);
    }
    const out = this.cfg.durations_output;
    if (out && !this.acoustic.outputNames.includes(out)) {
      throw new Error(`${files.acoustic} has no "${out}" output (word timings need mixer128_dur.onnx, export/patch-durations.py)`);
    }
    onProgress({ stage: "ready" });
  }

  /**
   * Text -> sentences, each said in one model call (sentences that are only punctuation or Latin are dropped).
   * The model pauses at a full stop by itself; joined or played one after another, sentences also get
   * SENTENCE_GAP seconds of silence between them (joinSentences).
   */
  split(text) {
    return (text.match(SENTENCE_RE) || []).map((s) => s.trim()).filter((s) => this.prepare(s).spoken);
  }

  /** Text -> { tokens, ids, unknownTokens } (tokens: only those that reach the model). */
  prepare(text) {
    const all = arabicToTokens(prepareArabicText(text));
    const { ids, unknownTokens } = tokensToIds(all);
    return { tokens: all.filter((t) => symbolId(t) !== undefined), ids, unknownTokens, spoken: all.some(isSpokenToken) };
  }

  /** The whole text in one call (as tts_arabic does) -> { audio, words: [{text, start, end}], durations, ... }. */
  async synthesize(text, opts = {}) {
    const o = { ...DEFAULTS, ...opts };
    const ort = this.ort;
    const t0 = performance.now();
    const p = this.prepare(text);
    const source = text;
    if (!p.spoken) throw new Error("the text has no Arabic letters the voice can say");
    if (p.unknownTokens.length) console.warn(`nipponjo: skipped unknown tokens: ${p.unknownTokens.join(" ")}`);
    const t1 = performance.now();
    const candidates = {
      token_ids: new ort.Tensor("int64", BigInt64Array.from(p.ids, BigInt), [1, p.ids.length]),
      pace: new ort.Tensor("float32", Float32Array.of(o.speed), [1]),
      speaker: new ort.Tensor("int32", Int32Array.of(o.speaker), [1]),
      pitch_mul: new ort.Tensor("float32", Float32Array.of(1), [1]),
      pitch_add: new ort.Tensor("float32", Float32Array.of(0), [1]),
    };
    const a = await this.acoustic.run(pick(this.acoustic.inputNames, candidates));
    const mel = a.mel_spec ?? a[this.acoustic.outputNames[0]];
    const v = await this.vocoder.run(pick(this.vocoder.inputNames, {
      mel_spec: mel, denoise: new ort.Tensor("float32", Float32Array.of(o.denoise), [1]),
    }));
    const wave = v[this.vocoder.outputNames[0]];
    const audio = Float32Array.from(wave.data);
    if (!audio.every(Number.isFinite)) throw new Error(`model output is not finite (${this.device} ${this.precision})`);
    if (o.normalize) peakNormalize(audio, this.cfg.inference.peak);
    const t2 = performance.now();
    const dt = a[this.cfg.durations_output];
    const durations = dt ? Array.from(dt.data, Number) : [];
    const total = durations.reduce((s, d) => s + d, 0);
    let words = [];
    if (total > 0) {
      const r = wordTimings(source, p.tokens, durations, audio.length / total / this.cfg.sample_rate);
      if (r.problem) console.warn(`nipponjo: no word timings for this text: ${r.problem}`);
      else words = r.words;
    }
    return { audio, words, durations, ids: p.ids, frames: mel.dims[2], timings: { g2p: t1 - t0, model: t2 - t1 } };
  }

  /** Golden checks from export/make-config.py (nipponjo_config.json "tests"). */
  async selfTest() {
    const c = this.cfg, res = { g2p: [], model: [] };
    for (const t of c.tests) {
      const p = this.prepare(t.text);
      res.g2p.push({ text: t.text, ok: p.ids.join() === t.ids.join() });
      const r = await this.synthesize(t.text, { speaker: t.speaker });
      const same = r.durations.length === t.durations.length ? r.durations.filter((d, k) => d === t.durations[k]).length : 0;
      let sq = 0;
      for (const x of r.audio) sq += x * x;
      res.model.push({
        text: t.text, durSame: same, durTotal: t.durations.length, samples: r.audio.length, samplesRef: t.samples,
        rms: Math.sqrt(sq / r.audio.length), rmsRef: t.rms, words: r.words.length, ms: r.timings.model, audio: r.audio,
        durations: r.durations,
      });
    }
    return res;
  }
}

/** Only the feeds the model declares, so variants without pitch controls still run. */
function pick(names, candidates) {
  return Object.fromEntries(names.filter((n) => n in candidates).map((n) => [n, candidates[n]]));
}
