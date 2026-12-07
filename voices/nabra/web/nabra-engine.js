// Nabra-82M (Kokoro-82M fine-tuned for MSA Arabic) in the browser: one ONNX graph, one run per sentence.
//   text -> NabraG2P (espeak-ng WASM, exact port of the Python pipeline) -> token ids
//   -> nabra.onnx (input_ids, style, speed) -> waveform @ 24 kHz + durations (frames per token)
// Word timings come straight from the model's own durations: token k sounds from frame cum[k] to cum[k+1],
// 1 frame = 600 samples = 25 ms. No estimate and no lead correction (unlike Bayan's attention timings).
import { NabraG2P, normalizeText, isDiacritized, tokenize, shaddaFirst, articleSukun } from "./nabra-g2p.js";

export { normalizeText, isDiacritized };

/**
 * Word timings in seconds from per-token durations.
 * wordOfToken[k] = text word of token k (-1 space/padding, -2 punctuation).
 * A word runs from the start of its first token to the end of its last token.
 */
export function wordTimings(durations, wordOfToken, wordCount, samplesPerFrame, sampleRate) {
  const sec = samplesPerFrame / sampleRate;
  const words = Array.from({ length: wordCount }, () => ({ start: Infinity, end: -Infinity }));
  let f = 0;
  for (let k = 0; k < durations.length; k++) {
    const d = Number(durations[k]);
    const w = wordOfToken[k];
    if (w >= 0) {
      words[w].start = Math.min(words[w].start, f * sec);
      words[w].end = Math.max(words[w].end, (f + d) * sec);
    }
    f += d;
  }
  // a word with no token (all its phonemes were outside the vocab): zero length at the previous word's end
  let last = 0;
  for (const w of words) {
    if (!isFinite(w.start)) { w.start = w.end = last; }
    last = w.end;
  }
  return words;
}

/**
 * Silence the breath the model puts before a sentence (learned from the training recordings: ~100–150 ms of
 * low noise, 160–225 ms when the sentence starts with ه or ح because those are breathy themselves and run into it).
 * Only the lead-in is touched: samples before the first loud frame (0.35 × the sentence's median speech level),
 * never past the end of the leading pad token, kept from that onset with a 12.5 ms fade-in just before it.
 * (v1 kept one extra frame + 25 ms fade: that left a soft hum before a soft first sound like «وَفِي».)
 * Nothing moves in time, so word timings are unchanged. Returns the number of samples silenced.
 */
export function trimLeadingBreath(audio, padFrames, spf = 600) {
  const nFrames = Math.floor(audio.length / spf);
  const rms = new Float32Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    let s = 0;
    for (let i = f * spf; i < (f + 1) * spf; i++) s += audio[i] * audio[i];
    rms[f] = Math.sqrt(s / spf);
  }
  const loud = Array.from(rms).filter((v) => v > 0.02).sort((a, b) => a - b);
  if (!loud.length) return 0;
  const thr = 0.35 * loud[Math.floor(loud.length / 2)];
  let onset = 0;
  while (onset < nFrames && rms[onset] <= thr) onset++;
  const keepFrom = Math.min(onset, padFrames) * spf; // start of the kept audio (sample)
  if (keepFrom <= 0) return 0;
  const fade = Math.min(spf >> 1, keepFrom);
  const silenceEnd = keepFrom - fade;
  audio.fill(0, 0, silenceEnd);
  for (let i = 0; i < fade; i++) audio[silenceEnd + i] *= 0.5 - 0.5 * Math.cos(Math.PI * i / fade);
  return silenceEnd;
}

const SENTENCE_RE =/[^.!?؟…\n]+[.!?؟…]*/gu;
const CLAUSE_RE = /[^،,؛;:]+[،,؛;:]?/gu;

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

export class NabraEngine {
  constructor(ort) { this.ort = ort; }

  async load({ baseUrl, device = "webgpu", precision = "fp32", fetchModel, onProgress = () => {}, g2p = null }) {
    const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
    const get = fetchModel || ((u) => fetch(u).then((r) => { if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.arrayBuffer(); }));
    this.cfg = await (await fetch(base + "nabra_config.json")).json();
    const c = this.cfg;
    this.device = device;
    this.precision = precision;
    const file = c.variants[precision];
    if (!file) throw new Error(`precision "${precision}" not exported (re-run the exporter with --${precision})`);
    onProgress({ stage: "download", file: "espeak-ng", index: 0, total: 3 });
    this.g2p = g2p || (await NabraG2P.create());
    onProgress({ stage: "download", file: c.voice.file, index: 1, total: 3 });
    this.voice = new Float32Array(await get(base + c.voice.file));
    onProgress({ stage: "download", file, index: 2, total: 3 });
    const bytes = await get(base + file, (p) => onProgress({ stage: "download", file, index: 2, total: 3, ...p }));
    onProgress({ stage: "session", file });
    this.session = await this.ort.InferenceSession.create(new Uint8Array(bytes), {
      executionProviders: [device], graphOptimizationLevel: "all",
    });
    // vocab: "trained" = config.json + the ع/ح slots the model was fine-tuned with (default);
    //        "demo"    = the published config.json only (what the HF demo runs: ع and ح are dropped)
    this.vocabs = {
      trained: c.vocab,
      demo: Object.fromEntries(Object.entries(c.vocab).filter(([ch]) => !(ch in c.extra_symbols))),
    };
    onProgress({ stage: "ready" });
  }

  styleFor(phonemes) {
    // KPipeline: pack[len(ps) - 1], len counted on the phoneme string (Python code points)
    const n = Math.min([...phonemes].length, this.cfg.voice.rows) - 1;
    const d = this.cfg.voice.dim;
    return this.voice.subarray(Math.max(0, n) * d, (Math.max(0, n) + 1) * d);
  }

  /** Split text into sentences the model can say in one call (<= max_phonemes), never inside a word. */
  split(text) {
    const max = this.cfg.max_phonemes;
    const fits = (s) => [...this.g2p.phonemize(normalizeText(s))].length <= max;
    const out = [];
    const pushPacked = (parts) => {
      let cur = "";
      for (let p of parts) {
        p = p.trim();
        if (!p) continue;
        const cand = cur ? cur + " " + p : p;
        if (!cur || fits(cand)) cur = cand;
        else { out.push(cur); cur = p; }
      }
      if (cur) out.push(cur);
    };
    for (const s of text.match(SENTENCE_RE) || []) {
      if (!normalizeText(s)) continue;
      if (fits(s)) { out.push(s.trim()); continue; }
      for (const c of s.match(CLAUSE_RE) || [s]) {
        if (fits(c)) pushPacked([c]);
        else pushPacked(c.split(/\s+/u));
      }
    }
    // merge clause pieces back while they fit
    const merged = [];
    for (const s of out) {
      const last = merged[merged.length - 1];
      if (last && !/[.!?؟…]$/u.test(last) && fits(last + " " + s)) merged[merged.length - 1] = last + " " + s;
      else merged.push(s);
    }
    return merged.filter((s) => normalizeText(s));
  }

  /**
   * Prepare one sentence: phonemes, ids, word map.
   * shaddaFix (default on): shadda before its vowel, so espeak keeps the vowel (see nabra-g2p.js shaddaFirst).
   * Off = exactly the Python reference pipeline (used by the self-test and dev/check.html).
   */
  prepare(text, { vocab = "trained", shaddaFix = true, emphatics = "dark" } = {}) {
    let norm = normalizeText(text);
    if (shaddaFix) norm = articleSukun(shaddaFirst(norm));
    const { phonemes, words, wordOf, aligned } = this.g2p.phonemizeWithWords(norm, { geminateFix: shaddaFix, emphatics });
    let { ids, wordOfToken } = tokenize(phonemes, this.vocabs[vocab], wordOf);
    const max = this.cfg.max_phonemes;
    if (ids.length > max + 2) { // KPipeline truncates ps to 510 chars; split() normally prevents this
      ids = [...ids.slice(0, max + 1), 0];
      wordOfToken = [...wordOfToken.slice(0, max + 1), -1];
    }
    return { text: norm, phonemes, words, ids, wordOfToken, aligned };
  }

  /** One sentence -> { audio, durations, words: [{text, start, end}], phonemes, timings } */
  async synthesize(text, { speed = 0.9, vocab = "trained", shaddaFix = true, trimBreath = true, emphatics = "dark" } = {}) {
    const ort = this.ort, c = this.cfg;
    const t0 = performance.now();
    const p = this.prepare(text, { vocab, shaddaFix, emphatics });
    const t1 = performance.now();
    const feeds = {
      input_ids: new ort.Tensor("int64", BigInt64Array.from(p.ids, BigInt), [1, p.ids.length]),
      style: new ort.Tensor("float32", this.styleFor(p.phonemes).slice(), [1, 256]),
      speed: new ort.Tensor("float32", new Float32Array([speed]), [1]),
    };
    // Guard: a non-finite waveform must never play as silence. Each run draws new noise, so one retry.
    // (Before the atan2 fix, WebGPU fp16 gave an all-NaN take ~1 in 10; since then 0 in 100.)
    let out, audio, attempts = 0;
    for (;;) {
      attempts++;
      out = await this.session.run(feeds);
      audio = out.waveform.data instanceof Float32Array ? out.waveform.data : Float32Array.from(out.waveform.data);
      if (audio.every(Number.isFinite)) break;
      console.warn(`nabra: non-finite waveform (take ${attempts}, ${this.device} ${this.precision})`);
      if (attempts >= 2) throw new Error(`model output is not finite (${this.device} ${this.precision})`);
    }
    const t2 = performance.now();
    const durations = Array.from(out.durations.data, Number);
    const breathTrimmed = trimBreath ? trimLeadingBreath(audio, durations[0], c.samples_per_frame) : 0;
    const timing = wordTimings(durations, p.wordOfToken, p.words.length, c.samples_per_frame, c.sample_rate);
    return {
      audio, durations, phonemes: p.phonemes, ids: p.ids, aligned: p.aligned, attempts, breathTrimmed,
      words: p.words.map((w, k) => ({ text: w, ...timing[k] })),
      timings: { g2p: t1 - t0, model: t2 - t1 },
    };
  }

  /** Golden checks from the exporter (nabra_config.json "tests"): the reference pipeline, so shaddaFix, trimBreath and emphatics off. */
  async selfTest() {
    const c = this.cfg, res = { g2p: [], model: [] };
    for (const t of c.tests) {
      const p = this.prepare(t.text, { shaddaFix: false, emphatics: "plain" });
      res.g2p.push({ text: t.text, ok: p.phonemes === t.phonemes && p.ids.join() === t.ids.join() });
    }
    for (const t of c.tests) {
      const r = await this.synthesize(t.text, { speed: 1, shaddaFix: false, trimBreath: false, emphatics: "plain" });
      const same = r.durations.length === t.durations.length ? r.durations.filter((d, i) => d === t.durations[i]).length : 0;
      let sq = 0, finite = true;
      for (const v of r.audio) { if (!Number.isFinite(v)) finite = false; sq += v * v; }
      res.model.push({
        text: t.text, durSame: same, durTotal: t.durations.length, samples: r.audio.length, samplesRef: t.samples,
        lengthOk: r.audio.length === c.samples_per_frame * r.durations.reduce((a, b) => a + b, 0),
        rms: Math.sqrt(sq / r.audio.length), rmsRef: t.rms, finite, ms: r.timings.model,
        audio: r.audio,
      });
    }
    return res;
  }
}
