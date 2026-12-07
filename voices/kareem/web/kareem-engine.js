// Kareem (Piper ar_JO-kareem-medium, VITS) in the browser: one ONNX graph, one run per sentence, like piper-tts.
//   text -> Tashkeel (libtashkeel ONNX, WASM) -> espeak-ng (WASM) -> phoneme ids (^ _ p _ ... $)
//   -> kareem.onnx (input, input_lengths, scales [noise, length, noise_w]) -> waveform @ 22,050 Hz + durations
// Word timings come from the model's own durations (VITS w_ceil): phoneme id k sounds from frame cum[k] to
// cum[k+1], 1 frame = hop_length 256 samples = 11.6 ms. Each id's pad belongs to it, as in piper's alignments.
import { KareemG2P, Tashkeel, phonemesToIds, alignWords } from "./kareem-g2p.js";

export { KareemG2P, Tashkeel };

/** Word timings in seconds from per-id durations; wordOfId[k] = word of id k (-1 none, -2 punctuation). */
export function wordTimings(durations, wordOfId, wordCount, hop, sampleRate) {
  const sec = hop / sampleRate;
  const words = Array.from({ length: wordCount }, () => ({ start: Infinity, end: -Infinity }));
  let f = 0;
  for (let k = 0; k < durations.length; k++) {
    const d = durations[k], w = wordOfId[k];
    if (w >= 0) {
      words[w].start = Math.min(words[w].start, f * sec);
      words[w].end = Math.max(words[w].end, (f + d) * sec);
    }
    f += d;
  }
  // a word with no ids of its own was merged by espeak into the word before it: share that word's timing
  let prev = { start: 0, end: 0 };
  for (const w of words) {
    if (!isFinite(w.start)) { w.start = prev.start; w.end = prev.end; }
    prev = w;
  }
  return words;
}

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

export const DEFAULTS = {
  speed: 1.0,          // 1 / length_scale (piper: length_scale 1)
  noiseScale: 0.667,   // piper / model config
  noiseW: 0.8,         // piper / model config
  tashkeel: true,      // piper's default for Arabic: diacritize first (keeps the marks you typed)
  tashkeelFix: true,   // fix: the diacritizer's marks only on letters (else «...» is read "fatha", «!!» "sukūn")
  ellipsisPause: true, // fix: «...» / «…» -> a pause (espeak ignores it and runs the words together)
  normalize: true,     // piper: peak-normalize each sentence
  sentenceGap: SENTENCE_GAP, // seconds of silence between sentences (piper: none)
};
// exactly piper-tts 1.8.0 (self-test, dev/check.html, parity checks)
export const PIPER = { ...DEFAULTS, tashkeelFix: false, ellipsisPause: false, sentenceGap: 0 };

export class KareemEngine {
  constructor(ort) { this.ort = ort; }

  async load({ baseUrl, device = "webgpu", precision = "fp16", fetchModel, onProgress = () => {}, g2p = null }) {
    const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
    const get = fetchModel || ((u) => fetch(u).then((r) => { if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.arrayBuffer(); }));
    this.cfg = await (await fetch(base + "kareem_config.json")).json();
    const c = this.cfg;
    this.device = device;
    this.precision = precision;
    const file = c.variants[precision];
    if (!file) throw new Error(`precision "${precision}" not exported (re-run the exporter with --${precision})`);
    if (g2p) this.g2p = g2p;
    else {
      onProgress({ stage: "download", file: "tashkeel", index: 0, total: 2 });
      const tashkeel = await Tashkeel.create(this.ort, base + "tashkeel/", get);
      this.g2p = await KareemG2P.create({ tashkeel });
    }
    onProgress({ stage: "download", file, index: 1, total: 2 });
    const bytes = await get(base + file, (p) => onProgress({ stage: "download", file, index: 1, total: 2, ...p }));
    onProgress({ stage: "session", file });
    this.session = await this.ort.InferenceSession.create(new Uint8Array(bytes), {
      executionProviders: [device], graphOptimizationLevel: "all",
    });
    onProgress({ stage: "ready" });
  }

  /**
   * Text -> sentences ready for the model (one per espeak sentence, as piper does).
   * Returns { sentences: [{ text, words: [text], phonemes, ids, wordOfId }], words, diacritized, aligned }.
   */
  async prepare(text, opts = {}) {
    const o = { ...DEFAULTS, ...opts };
    const diacritized = [];
    const sents = await this.g2p.phonemize(text, { tashkeel: o.tashkeel, tashkeelFix: o.tashkeelFix, ellipsisPause: o.ellipsisPause, diacritized });
    const dtext = diacritized.join(" ");
    const al = alignWords(this.g2p, sents, dtext, text);
    const sentences = sents.map((ps, s) => {
      const { wordOf, words: idx } = al.sentences[s];
      const local = new Map(idx.map((w, k) => [w, k]));
      const { ids, wordOfId } = phonemesToIds(ps, this.cfg.phoneme_id_map, wordOf.map((w) => (w >= 0 ? local.get(w) : w)));
      const words = idx.map((w) => al.words[w]);
      return { text: words.join(" ") || ps.join(""), words, phonemes: ps.join(""), ids, wordOfId };
    });
    return { sentences, words: al.words, diacritized: dtext, aligned: al.aligned };
  }

  /** One prepared sentence -> { audio, durations, words: [{text, start, end}], ... } */
  async synthesizeSentence(p, opts = {}) {
    const o = { ...DEFAULTS, ...opts };
    const ort = this.ort, c = this.cfg;
    const n = p.ids.length;
    const feeds = {
      input: new ort.Tensor("int64", BigInt64Array.from(p.ids, BigInt), [1, n]),
      input_lengths: new ort.Tensor("int64", BigInt64Array.from([BigInt(n)]), [1]),
      scales: new ort.Tensor("float32", Float32Array.from([o.noiseScale, 1 / o.speed, o.noiseW]), [3]),
    };
    // Guard: a non-finite waveform must never play as silence. Each run draws new noise, so one retry.
    let out, audio, attempts = 0;
    const t0 = performance.now();
    for (;;) {
      attempts++;
      out = await this.session.run(feeds);
      audio = out.output.data instanceof Float32Array ? out.output.data : Float32Array.from(out.output.data);
      if (audio.every(Number.isFinite)) break;
      console.warn(`kareem: non-finite waveform (take ${attempts}, ${this.device} ${this.precision})`);
      if (attempts >= 2) throw new Error(`model output is not finite (${this.device} ${this.precision})`);
    }
    const ms = performance.now() - t0;
    const durations = Array.from(out.durations.data, (x) => Math.round(Number(x)));
    if (o.normalize) { // piper: audio / max|audio| (all zeros if max < 1e-8)
      let peak = 0;
      for (const v of audio) peak = Math.max(peak, Math.abs(v));
      if (peak < 1e-8) audio.fill(0);
      else for (let i = 0; i < audio.length; i++) audio[i] /= peak;
    }
    const timing = wordTimings(durations, p.wordOfId, p.words.length, c.hop_length, c.sample_rate);
    return {
      audio, durations, phonemes: p.phonemes, ids: p.ids, text: p.text, attempts,
      words: p.words.map((w, k) => ({ text: w, ...timing[k] })),
      timings: { model: ms },
    };
  }

  /**
   * Text (or one prepared sentence) -> { audio, words: [{text, start, end}], sentences, durations, ... }.
   * Whole text: sentences are generated one after the other and joined with `sentenceGap` seconds of silence
   * (default 0.2); word times are from the start of the audio.
   */
  async synthesize(text, opts = {}) {
    if (typeof text !== "string") return this.synthesizeSentence(text, opts);
    const t0 = performance.now();
    const prep = await this.prepare(text, opts);
    const g2pMs = performance.now() - t0;
    const parts = [];
    for (const s of prep.sentences) parts.push(await this.synthesizeSentence(s, opts));
    const { audio, words } = joinSentences(parts, this.cfg.sample_rate, opts.sentenceGap ?? DEFAULTS.sentenceGap);
    return {
      audio, words, sentences: parts, aligned: prep.aligned, diacritized: prep.diacritized,
      phonemes: parts.map((r) => r.phonemes).join(" "), durations: parts.flatMap((r) => r.durations),
      timings: { g2p: g2pMs, model: parts.reduce((a, r) => a + r.timings.model, 0) },
    };
  }

  /** Golden checks from the exporter (kareem_config.json "tests"): piper's exact pipeline, noise off. */
  async selfTest() {
    const c = this.cfg, res = { g2p: [], model: [] };
    const prepared = [];
    for (const t of c.tests) {
      const p = await this.prepare(t.text, PIPER);
      const s = p.sentences[t.sentence];
      prepared.push(s);
      res.g2p.push({ text: t.text, ok: !!s && p.diacritized === t.tashkeel && s.phonemes === t.phonemes && s.ids.join() === t.ids.join() });
    }
    for (let i = 0; i < c.tests.length; i++) {
      const t = c.tests[i];
      const r = await this.synthesizeSentence(prepared[i] || { ids: t.ids, words: [], wordOfId: t.ids.map(() => -1) },
        { ...PIPER, noiseScale: 0, noiseW: 0 });
      const same = r.durations.length === t.durations.length ? r.durations.filter((d, k) => d === t.durations[k]).length : 0;
      let sq = 0, finite = true;
      for (const v of r.audio) { if (!Number.isFinite(v)) finite = false; sq += v * v; }
      res.model.push({
        text: t.text, durSame: same, durTotal: t.durations.length, samples: r.audio.length, samplesRef: t.samples,
        lengthOk: r.audio.length === c.hop_length * r.durations.reduce((a, b) => a + b, 0),
        rms: Math.sqrt(sq / r.audio.length), rmsRef: t.rms, finite, ms: r.timings.model, audio: r.audio, durations: r.durations,
      });
    }
    return res;
  }
}
