// Bayan Arabic TTS — in-browser engine (onnxruntime-web).
// JS twin of run_engine() in export/export_bayan_onnx.py. Keep the two in sync: the self-test
// compares this engine's codes with the golden codes the exporter wrote into bayan_config.json.

export class ArabicTokenizer {
  constructor(t) {
    this.tokens = t.tokens;
    this.offset = t.offset;
    this.punct = new Set(t.punct);
    this.padWithSpace = t.pad_with_space;
    this.eosId = t.eos_id;
    this.space = t.tokens[0];
    this.tok2id = new Map(t.tokens.map((c, i) => [c, i]));
  }
  encode(text) { return this.encodeWithWords(text).ids; }

  // Same ids, plus the word (index among the text's whitespace-separated words) each token belongs to;
  // -2 for punctuation, -1 for spaces, padding and the end id (word timings).
  encodeWithWords(text) {
    text = text.normalize("NFC").replaceAll("’", "'");
    const cs = [], words = [];
    let word = -1, inSpace = true;
    for (const c of text) {
      if (/\s/.test(c)) inSpace = true;
      else if (inSpace) { word++; inSpace = false; }
      if (c === this.space && cs.length && cs[cs.length - 1] !== this.space) { cs.push(c); words.push(-1); }
      else if (this.tok2id.has(c) && c !== this.space) { cs.push(c); words.push(this.punct.has(c) ? -2 : word); }
      else if (this.punct.has(c)) { cs.push(c); words.push(-2); }
    }
    while (cs.length && cs[cs.length - 1] === this.space) { cs.pop(); words.pop(); }
    if (this.padWithSpace) { cs.unshift(this.space); cs.push(this.space); words.unshift(-1); words.push(-1); }
    return { ids: [...cs.map((c) => this.offset + this.tok2id.get(c)), this.eosId], tokenWords: [...words, -1], wordCount: word + 1 };
  }
}

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// NeMo get_most_attended_text_timestep + construct_inference_prior (single sentence, conditional row).
export function nextPrior(align, state, Tt, inf) {
  let last = state.lastAtt;
  if ((state.counter.get(last) || 0) >= inf.sink_move_threshold) last += 1;
  const end = Math.min(last + inf.lookahead_window, Tt - 3);
  let att;
  if (end <= last) att = Tt - 1;
  else {
    att = last;
    for (let i = last + 1; i < end; i++) if (align[i] > align[att]) att = i;
  }
  state.counter.set(att, (state.counter.get(att) || 0) + 1);
  state.lastAtt = att;
  const eps = inf.prior_epsilon;
  const prior = new Float32Array(Tt).fill(eps);
  if (Tt <= inf.short_text_len) prior.fill(1);
  else {
    prior[Math.max(1, att - 1)] = 1;
    prior[att] = 1;
    for (let j = 1; j <= inf.lookahead_window; j++) prior[Math.min(att + j, Tt - 1)] = 1;
  }
  for (const [ts, cnt] of state.counter) if (cnt >= inf.sink_penalty_threshold) prior.fill(eps, 0, ts + 1);
  return prior;
}

// Word timings from the attention track. The decoder attends ahead of the sound it makes: comma pauses start a median
// 7 frames (325 ms) after the attention reaches the comma (46 takes). So the sound at frame f
// belongs to where the attention was 7 frames earlier; before that, to the first letter. A word runs from the frame the
// (never backwards) attention reaches its first letter to the frame it passes its last. Arabic runs words together, so
// a plain space hands over straight to the next word; only punctuation (a comma, a full stop) leaves a pause. Speech end = last frame above 10% of the median frame loudness (the codec fades out).
// Edges are good to about ±0.1–0.2 s. Returns [{ start, end }] in seconds, one per whitespace-separated word.
export const ATTENTION_LEAD_FRAMES = 7;
export function wordTimings({ attSteps, tokenWords, wordCount, frames, audio, frameStacking, samplesPerFrame, sampleRate, leadFrames = ATTENTION_LEAD_FRAMES }) {
  const reached = new Int32Array(frames);
  let max = 1;
  for (let f = 0; f < frames; f++) {
    const step = Math.floor((f - leadFrames) / frameStacking);
    if (f >= leadFrames && step < attSteps.length) max = Math.max(max, attSteps[step]);
    reached[f] = max;
  }
  const level = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    let sum = 0;
    for (let i = f * samplesPerFrame; i < (f + 1) * samplesPerFrame && i < audio.length; i++) sum += audio[i] * audio[i];
    level[f] = Math.sqrt(sum / samplesPerFrame);
  }
  const median = Float32Array.from(level).sort()[frames >> 1] || 0;
  let speechEnd = frames;
  while (speechEnd > 0 && level[speechEnd - 1] < 0.1 * median) speechEnd--;
  const onset = (position) => {
    for (let f = 0; f < frames; f++) if (reached[f] >= position) return Math.min(f, speechEnd);
    return speechEnd;
  };
  const seconds = (frame) => Math.round(frame * samplesPerFrame / sampleRate * 1000) / 1000;
  const out = [];
  for (let w = 0; w < wordCount; w++) {
    const first = tokenWords.indexOf(w), last = tokenWords.lastIndexOf(w);
    if (first < 0) { const at = out.length ? out[out.length - 1].end : 0; out.push({ start: at, end: at }); continue; }  // nothing the voice says
    const next = tokenWords.findIndex((v, k) => k > last && v >= 0);
    const pauseAfter = next < 0 || tokenWords.slice(last + 1, next).includes(-2);
    out.push({ start: seconds(onset(first)), end: seconds(onset(pauseAfter ? last + 1 : next)) });
  }
  return out;
}

// Every take of a sentence ended early (or never ended). The page shows a plain "try again" message.
// Split text into takes: one sentence each; a sentence over `max` letters at clauses, then words (never inside a word).
const HARAKAT = /[ؐ-ًؚ-ٰٟۖ-ۭ]/g;
const letters = (s) => s.replace(/\s+/g, "").replace(HARAKAT, "").length;
function pack(parts, max) {
  const out = [];
  let cur = "";
  for (let p of parts) {
    p = p.trim();
    if (!p) continue;
    const cand = cur ? cur + " " + p : p;
    if (letters(cand) <= max) cur = cand;
    else { if (cur) out.push(cur); cur = p; }
  }
  if (cur) out.push(cur);
  return out;
}
export function splitText(text, max = 180) {
  const chunks = [];
  for (const para of text.replace(/ـ/g, "").split(/\n+/)) {
    const sents = para.match(/[^.!?؟۔…]+[.!?؟۔…]*/g) || [];
    // One sentence per take, never packed together: two-sentence takes end early more often (and a retry then
    // redoes both), and the first sentence plays sooner.
    for (const s of sents.map((x) => x.trim()).filter(Boolean)) {
      if (letters(s) <= max) { chunks.push(s); continue; }
      for (const c of pack(s.match(/[^،,؛;:]+[،,؛;:]?/g) || [s], max))
        chunks.push(...(letters(c) <= max ? [c] : pack(c.split(" "), max)));
    }
  }
  return chunks.filter((c) => letters(c) > 0);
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

export class SynthesisFailed extends Error {
  constructor(detail) { super(detail); this.name = "SynthesisFailed"; }
}

// ---------------------------------------------------------------------------------------------
export class BayanEngine {
  constructor(ort) { this.ort = ort; this.sessions = {}; }

  async load({ baseUrl, device = "webgpu", precision = "fp32", graphMap = null, fetchModel, onProgress = () => {} }) {
    const ort = this.ort;
    const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
    const get = fetchModel || ((u) => fetch(u).then((r) => { if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`); return r.arrayBuffer(); }));
    this.cfg = await (await fetch(base + "bayan_config.json")).json();
    const c = this.cfg;
    this.tokenizer = new ArabicTokenizer(c.tokenizer);
    this.ctx = new Float32Array(await get(base + "voice_ctx.bin"));
    this.bos = new Float32Array(await get(base + "bos_emb.bin"));
    this.device = device;
    this.precision = precision;
    const names = ["text_encoder", "decoder_step", "lt_sample", "codec_decoder"];
    this.baseUrl = base;
    this.get = get;
    let i = 0;
    for (const n of names) {
      // precision "auto": per-graph choice measured on this GPU by dev/fp16-check.html
      const variant = precision === "auto"
        ? Object.fromEntries(names.map((g) => {
            const v = graphMap && graphMap[g];  // a map saved for files that no longer exist falls back to fp16
            return [g, (c.variants[v] || c.variants.fp16 || c.variants.fp32)[g]];
          }))
        : (c.variants && c.variants[precision]) || c.files;
      if (!variant[n]) throw new Error(`precision "${precision}" not exported (re-run the exporter with --${precision})`);
      const file = variant[n];
      onProgress({ stage: "download", file, index: i, total: names.length });
      this.sessions[n] = await this.createSession(n, file,
        (p) => onProgress({ stage: "download", file, index: i, total: names.length, ...p }),
        () => onProgress({ stage: "session", file, index: i, total: names.length }));
      i++;
    }
    const V = c.num_tokens;
    this.forbid = new Float32Array(V);
    for (let t = c.codebook_size; t < V; t++) if (t !== c.audio_eos_id) this.forbid[t] = -Infinity;
    this.forbidEos = this.forbid.slice();
    this.forbidEos[c.audio_eos_id] = -Infinity;
    onProgress({ stage: "ready" });
  }

  async createSession(n, file, onBytes, onSession) {
    const c = this.cfg, onGpu = this.device === "webgpu";
    const bytes = await this.get(this.baseUrl + file, onBytes);
    onSession?.();
    // The codec always runs on WASM: on WebGPU (onnxruntime-web 1.31.1, Chrome/Metal) it outputs a ~173 Hz buzz
    // even in fp32 (waveform error ~100% vs CPU); on WASM it matches Python/NeMo exactly. It runs once per sentence.
    const ep = onGpu && n !== "codec_decoder" ? "webgpu" : "wasm";
    const opts = { executionProviders: [ep], graphOptimizationLevel: "all" };
    if (onGpu && n === "text_encoder") opts.preferredOutputLocation = "gpu-buffer";
    if (onGpu && n === "decoder_step") {
      const loc = { dec_last: "gpu-buffer", eos_codes: "cpu", align: "cpu" };
      for (let l = 0; l < c.n_layers; l++) { loc[`present_k_${l}`] = "gpu-buffer"; loc[`present_v_${l}`] = "gpu-buffer"; }
      opts.preferredOutputLocation = loc;
    }
    return this.ort.InferenceSession.create(new Uint8Array(bytes), opts);
  }

  // text -> { audio: Float32Array, frames, eosFrame, codes, timings, attempts, seed }
  // Sampling sometimes ends a take mid-sentence (NeMo's own do_tts does this for ~1 in 5 takes of the test
  // sentence). A take counts as finished only if it ended with the attention on the last letters of the text;
  // otherwise it is generated again with a new seed, up to maxAttempts takes. The first finished take is used.
  async synthesize(text, { seed = (Math.random() * 2 ** 31) | 0, maxAttempts = 3, temperature, topk, cfgScale, maxSteps, onStep } = {}) {
    const { ids, tokenWords, wordCount } = this.tokenizer.encodeWithWords(text);
    const timings = { encoder: 0, decoder: 0, lt: 0, codec: 0 };
    let r = null, attempts = 0, takeSeed = seed, steps = 0;
    while (attempts < maxAttempts) {
      takeSeed = (seed + attempts * 0x9e3779b9) >>> 0;
      attempts++;
      r = await this.generateCodes(ids, { rng: mulberry32(takeSeed), temperature, topk, cfgScale, maxSteps, onStep });
      for (const k of ["encoder", "decoder", "lt"]) timings[k] += r.timings[k];
      steps += r.steps;
      if (r.complete) break;
    }
    if (!r.complete) {
      throw new SynthesisFailed(`no finished take in ${attempts} attempts (last: eos frame ${r.eosFrame}, `
        + `attention ${r.lastAtt}/${r.textLen})`);
    }
    const t0 = performance.now();
    const audio = await this.decodeCodes(r.codes, r.nFrames);
    timings.codec = performance.now() - t0;
    const c = this.cfg;
    const words = wordTimings({ attSteps: r.attSteps, tokenWords, wordCount, frames: r.nFrames, audio,
      frameStacking: c.frame_stacking, samplesPerFrame: c.samples_per_frame, sampleRate: c.sample_rate });
    return { ...r, audio, words, timings, steps, attempts, seed: takeSeed };  // timings and steps cover every take
  }

  async generateCodes(ids, { rng, temperature, topk, cfgScale, maxSteps, onStep } = {}) {
    const ort = this.ort, c = this.cfg, inf = c.inference;
    const C = c.num_codebooks, S = c.frame_stacking, K = C * S, D = c.d_model, n = c.n_layers;
    const H = c.n_heads, Dh = c.d_head, Tc = c.ctx_len, Tt = ids.length, eos = c.audio_eos_id;
    temperature ??= inf.temperature; topk ??= inf.topk; cfgScale ??= inf.cfg_scale;
    const steps = Math.floor((maxSteps ?? inf.max_decoder_steps) / S);
    const T = (type, data, dims) => new ort.Tensor(type, data, dims);
    const timings = { encoder: 0, decoder: 0, lt: 0 };

    let t0 = performance.now();
    const enc = await this.sessions.text_encoder.run({ text_ids: T("int64", BigInt64Array.from(ids, BigInt), [1, Tt]) });
    timings.encoder = performance.now() - t0;

    // prefill input: [voice context ; BOS frame] for the conditional row, [zeros ; BOS] for the CFG row
    let x = new Float32Array(2 * (Tc + 1) * D);
    x.set(this.ctx, 0);
    x.set(this.bos, Tc * D);
    x.set(this.bos, (Tc + 1) * D + Tc * D);
    let xDims = [2, Tc + 1, D];
    let pos = BigInt64Array.from({ length: Tc + 1 }, (_, i) => BigInt(i));
    let maskLen = Tc + 2;
    const maskRow = (len) => {
      const m = new Float32Array(2 * len).fill(1);
      m[0] = 0; m[len] = 0;                                     // dummy cache slot
      for (let i = 1 + c.ctx_valid_len; i < 1 + Tc; i++) m[i] = 0;   // padded voice context (row 0)
      return m;
    };
    let past = {};
    for (let l = 0; l < n; l++) {
      past[`past_k_${l}`] = T("float32", new Float32Array(2 * H * Dh), [2, H, 1, Dh]);
      past[`past_v_${l}`] = T("float32", new Float32Array(2 * H * Dh), [2, H, 1, Dh]);
    }
    const cross = {};
    for (let l = 0; l < n; l++) { cross[`cross_k_${l}`] = enc[`cross_k_${l}`]; cross[`cross_v_${l}`] = enc[`cross_v_${l}`]; }
    let prior = new Float32Array(Tt).fill(1);
    const st = { lastAtt: 1, counter: new Map() };
    const cfgT = T("float32", Float32Array.of(cfgScale), [1]);
    const tempT = T("float32", Float32Array.of(temperature), [1]);
    const topkT = T("int64", BigInt64Array.of(BigInt(topk)), [1]);
    const allCodes = [];
    const attSteps = [];
    let eosFrame = null;

    try {
      for (let idx = 0; idx < steps; idx++) {
        const forbid = idx * S < inf.min_generated_frames ? this.forbidEos : this.forbid;
        const forbidT = T("float32", forbid, [forbid.length]);
        t0 = performance.now();
        const out = await this.sessions.decoder_step.run({
          x: T("float32", x, xDims), position_ids: T("int64", pos, [pos.length]),
          attn_mask: T("float32", maskRow(maskLen), [2, maskLen]), prior: T("float32", prior, [Tt]),
          cfg_scale: cfgT, forbid_mask: forbidT, ...past, ...cross,
        });
        timings.decoder += performance.now() - t0;
        for (const k in past) if (idx > 0) past[k].dispose?.();
        past = {};
        for (let l = 0; l < n; l++) { past[`past_k_${l}`] = out[`present_k_${l}`]; past[`past_v_${l}`] = out[`present_v_${l}`]; }
        const align = out.align.data;
        const eosCodes = out.eos_codes.data;
        if (inf.apply_attention_prior) prior = nextPrior(align, st, Tt, inf);
        attSteps.push(st.lastAtt);  // letter attended while this step's frames are made (word timings)

        const uni = new Float32Array(K);
        for (let k = 0; k < K; k++) uni[k] = rng();
        t0 = performance.now();
        const lt = await this.sessions.lt_sample.run({
          dec_last: out.dec_last, uniforms: T("float32", uni, [K]), temperature: tempT, topk: topkT,
          cfg_scale: cfgT, forbid_mask: forbidT,
        });
        timings.lt += performance.now() - t0;
        out.dec_last.dispose?.();
        const codes = Array.from(lt.codes.data, Number);
        allCodes.push(codes);
        onStep?.(idx, steps);

        let end = null;
        for (let s = 0; s < S && end === null; s++)
          for (let cb = 0; cb < C; cb++)
            if (codes[s * C + cb] === eos || Number(eosCodes[s * C + cb]) === eos) { end = s; break; }
        if (end !== null) { eosFrame = idx * S + end; break; }

        const fe = lt.frame_emb.data;
        x = new Float32Array(2 * D); x.set(fe, 0); x.set(fe, D);
        xDims = [2, 1, D];
        pos = BigInt64Array.of(BigInt(Tc + 1 + idx));
        maskLen += 1;
      }
    } finally {
      for (const k in past) past[k].dispose?.();
      for (const k in enc) enc[k].dispose?.();
    }
    const nFrames = eosFrame ?? allCodes.length * S;
    const codes = Array.from({ length: C }, (_, cb) => {
      const row = [];
      for (const step of allCodes) for (let s = 0; s < S; s++) row.push(step[s * C + cb]);
      return row;
    });
    // The attended position can't pass Tt - 4 before the end window closes, and every full take of the test
    // sentences ended there or later; cut takes ended 17+ letters short (export/run_engine, 90 takes).
    const complete = eosFrame !== null && (!inf.apply_attention_prior || st.lastAtt >= Tt - 4);
    return { codes, nFrames, eosFrame, steps: allCodes.length, timings, complete, lastAtt: st.lastAtt, textLen: Tt, attSteps };
  }

  async decodeCodes(codes, nFrames) {
    const C = this.cfg.num_codebooks;
    const flat = new BigInt64Array(C * nFrames);
    for (let cb = 0; cb < C; cb++) for (let f = 0; f < nFrames; f++) flat[cb * nFrames + f] = BigInt(codes[cb][f]);
    const out = await this.sessions.codec_decoder.run({ codes: new this.ort.Tensor("int64", flat, [1, C, nFrames]) });
    return out.audio.data.slice(0, nFrames * this.cfg.samples_per_frame);
  }

  // Compares tokenizer and generated codes with the exporter's golden data.
  async selfTest() {
    const c = this.cfg, res = { tokenizer: [], run: null };
    for (const g of c.golden_tokenizer) {
      const mine = this.tokenizer.encode(g.text);
      res.tokenizer.push({ text: g.text, ok: mine.length === g.ids.length && mine.every((v, i) => v === g.ids[i]) });
    }
    const gr = c.golden_run;
    const r = await this.generateCodes(this.tokenizer.encode(gr.text), { rng: mulberry32(gr.seed), maxSteps: gr.steps * c.frame_stacking });
    let same = 0, total = 0, firstDiff = null;
    for (let cb = 0; cb < c.num_codebooks; cb++)
      for (let f = 0; f < gr.codes[cb].length; f++) {
        total++;
        if (r.codes[cb][f] === gr.codes[cb][f]) same++;
        else if (firstDiff === null || f < firstDiff) firstDiff = f;
      }
    res.run = { same, total, firstDiffFrame: firstDiff, eosMatch: r.eosFrame === gr.eos_frame };
    // Reduced precision drifts from the fp32 reference by design, so also synthesize the whole
    // sentence: the page plays it, and a missing end-of-speech is the clearest sign of a broken run.
    const full = await this.synthesize(gr.text, { seed: gr.seed });
    const sec = full.audio.length / c.sample_rate;
    const rms = Math.sqrt(full.audio.reduce((a, v) => a + v * v, 0) / Math.max(1, full.audio.length));
    res.listen = { text: gr.text, audio: full.audio, seconds: sec, eosFound: full.eosFrame !== null,
                   finite: full.audio.every(Number.isFinite), rms, precision: this.precision, attempts: full.attempts };
    return res;
  }
}
