// Nutuq: Arabic text-to-speech in the browser, on the user's device, with word timings.
//
//   import { createVoice } from "nutuq";
//   const voice = await createVoice("kareem");                  // downloads the model once, then it is cached
//   const { audio, sampleRate, words } = await voice.synthesize("السَّلَامُ عَلَيْكُمْ");
//   for await (const part of voice.stream(longText)) play(part.audio, part.sampleRate);
//
// Each voice runs in a Web Worker. onnxruntime-web is loaded from `ortUrl` (default: jsDelivr, pinned version).
import { VOICES, SENTENCE_GAP, voiceBaseUrl, defaultDevice, splitFor, synthesizePiece, withLeadingGap } from "./voices.js";

export { VOICES, SENTENCE_GAP, voiceBaseUrl, defaultDevice };

export const ORT_VERSION = "1.31.1";
export const ORT_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.webgpu.min.mjs`;

function createWorker() {
  const url = new URL("./worker.js", import.meta.url);
  if (typeof location === "undefined" || url.origin === location.origin) {
    return new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  }
  // Loaded from another origin (a CDN): a worker must come from the page's origin, so start one that imports it.
  const shim = new Blob([`import ${JSON.stringify(url.href)};`], { type: "text/javascript" });
  return new Worker(URL.createObjectURL(shim), { type: "module" });
}

export class NutuqVoice {
  constructor(worker, voice, info) {
    this.worker = worker;
    this.voice = voice;
    this.sampleRate = info.sampleRate;
    this.threads = info.threads;
    this.busy = Promise.resolve();
  }

  static call(worker, msg, transfer = [], onProgress) {
    const id = Math.random().toString(36).slice(2);
    return new Promise((resolve, reject) => {
      const onMessage = ({ data }) => {
        if (data.type === "progress") { onProgress?.(data); return; }
        if (data.id !== id) return;
        worker.removeEventListener("message", onMessage);
        if (data.type === "error") reject(new Error(data.error));
        else resolve(data);
      };
      worker.addEventListener("message", onMessage);
      worker.postMessage({ ...msg, id }, transfer);
    });
  }

  // One request at a time: split and synth share the worker's piece list.
  run(fn) {
    const next = this.busy.then(fn, fn);
    this.busy = next.catch(() => {});
    return next;
  }

  /**
   * Yields { index, count, text, audio, sampleRate, words } sentence by sentence, each as soon as it is ready.
   * Every sentence after the first starts with `options.sentenceGap` seconds of silence (default 0.2; 0 = none), and
   * its word times include it, so pieces played one after another keep the gap.
   */
  async *stream(text, options = {}) {
    const { pieces } = await this.run(() => NutuqVoice.call(this.worker, { type: "split", text, options }));
    for (let index = 0; index < pieces.length; index++) {
      const r = await this.run(() => NutuqVoice.call(this.worker, { type: "synth", index, options }));
      const part = { index, count: pieces.length, text: r.text, audio: r.audio, sampleRate: this.sampleRate, words: r.words };
      yield index === 0 ? part : withLeadingGap(part, options.sentenceGap, this.sampleRate);
    }
  }

  /** The whole text -> { audio, sampleRate, words: [{ text, start, end }] } with times from the start of the audio. */
  async synthesize(text, options = {}) {
    const parts = [];
    for await (const p of this.stream(text, options)) parts.push(p);
    return joinParts(parts, this.sampleRate);
  }

  /** The voice's golden checks against the original Python pipeline. */
  async selfTest() {
    return (await this.run(() => NutuqVoice.call(this.worker, { type: "selftest" }))).result;
  }

  dispose() { this.worker.terminate(); }
}

/**
 * Loads a voice in a Web Worker.
 * options: device ("webgpu" | "wasm", default: webgpu when available, wasm for nipponjo), precision (default per voice and device),
 * baseUrl (folder with the model files; default: the voice's Hugging Face repo), revision (Hugging Face branch, tag
 * or commit; default "main"), ortUrl (onnxruntime-web's ort.webgpu.min.mjs), threads, onProgress.
 */
export async function createVoice(voice, options = {}) {
  const v = VOICES[voice];
  if (!v) throw new Error(`unknown voice "${voice}" (have: ${Object.keys(VOICES).join(", ")})`);
  const device = options.device ?? v.device ?? defaultDevice();
  const precision = options.precision ?? v.precision[device];
  const baseUrl = new URL(options.baseUrl ?? voiceBaseUrl(voice, options.revision), globalThis.location?.href).href;
  const ortUrl = new URL(options.ortUrl ?? ORT_URL, globalThis.location?.href).href;
  const worker = createWorker();
  try {
    const info = await NutuqVoice.call(worker, {
      type: "load", voice, device, precision, baseUrl, ortUrl, threads: options.threads,
      cacheName: `nutuq-${voice}-${options.revision ?? "main"}`,
    }, [], options.onProgress);
    return new NutuqVoice(worker, voice, info);
  } catch (e) {
    worker.terminate();
    throw e;
  }
}

/**
 * Loads a voice's engine on the current thread (no worker), with an onnxruntime-web module you pass in.
 * Returns { engine, stream(text, options), synthesize(text, options) } with the same results as NutuqVoice.
 */
export async function loadEngine(voice, { ort, device = "wasm", precision, baseUrl, revision, fetchModel, onProgress } = {}) {
  const v = VOICES[voice];
  if (!v) throw new Error(`unknown voice "${voice}" (have: ${Object.keys(VOICES).join(", ")})`);
  const Engine = await v.engine();
  const engine = new Engine(ort);
  await engine.load({ baseUrl: baseUrl ?? voiceBaseUrl(voice, revision), device, precision: precision ?? v.precision[device], fetchModel, onProgress });
  const sampleRate = engine.cfg.sample_rate;
  async function* stream(text, options = {}) {
    const pieces = await splitFor(voice, engine, text, options);
    for (let index = 0; index < pieces.length; index++) {
      const r = await synthesizePiece(voice, engine, pieces[index], options);
      const part = { index, count: pieces.length, ...r, sampleRate };
      yield index === 0 ? part : withLeadingGap(part, options.sentenceGap, sampleRate);
    }
  }
  async function synthesize(text, options = {}) {
    const parts = [];
    for await (const p of stream(text, options)) parts.push(p);
    return joinParts(parts, sampleRate);
  }
  return { engine, sampleRate, stream, synthesize };
}

function joinParts(parts, sampleRate) {
  const audio = new Float32Array(parts.reduce((n, p) => n + p.audio.length, 0));
  const words = [];
  let offset = 0;
  for (const p of parts) {
    audio.set(p.audio, offset);
    const t = offset / sampleRate;
    for (const w of p.words) words.push({ text: w.text, start: w.start + t, end: w.end + t });
    offset += p.audio.length;
  }
  return { audio, sampleRate, words };
}
