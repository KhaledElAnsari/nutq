// Runs one Nutuq voice off the main thread: G2P, model and vocoder, with model files cached in Cache Storage.
// Messages in:  load {voice, baseUrl, device, precision, ortUrl, threads, cacheName}
//               split {text, options}  -> the pieces the voice says one model call at a time (kept here)
//               synth {index, options} -> audio of piece `index` from the last split
//               selftest
// Messages out: progress {...}, result {id, ...}, error {id, error}
import { VOICES, splitFor, synthesizePiece } from "./voices.js";

let engine = null, voice = null, cacheName = null, pieces = [];

function cachedFetchFactory(name) {
  return async function cachedFetch(url, onProgress) {
    let cache = null;
    try { cache = await caches.open(name); } catch { /* no Cache Storage (private mode, file://) */ }
    const hit = cache && (await cache.match(url));
    if (hit) return hit.arrayBuffer();
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const total = +res.headers.get("content-length") || 0;
    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.length;
      onProgress?.({ loaded, totalBytes: total });
    }
    const buf = new Uint8Array(loaded);
    let o = 0;
    for (const c of chunks) { buf.set(c, o); o += c.length; }
    if (cache) { try { await cache.put(url, new Response(buf)); } catch { /* quota */ } }
    return buf.buffer;
  };
}

async function load(msg) {
  const ortBase = new URL(".", msg.ortUrl).href;
  const ort = await import(msg.ortUrl);
  ort.env.wasm.wasmPaths = ortBase;
  // Threads need cross-origin isolation, and onnxruntime-web starts its thread workers from wasmPaths,
  // which only works from the page's own origin.
  const sameOrigin = new URL(ortBase).origin === self.location.origin;
  ort.env.wasm.numThreads = msg.threads ?? (self.crossOriginIsolated && sameOrigin ? Math.min(4, navigator.hardwareConcurrency || 1) : 1);
  voice = msg.voice;
  cacheName = msg.cacheName;
  const Engine = await VOICES[voice].engine();
  engine = new Engine(ort);
  await engine.load({
    baseUrl: msg.baseUrl, device: msg.device, precision: msg.precision,
    fetchModel: cachedFetchFactory(cacheName), onProgress: (p) => self.postMessage({ type: "progress", ...p }),
  });
  return { sampleRate: engine.cfg.sample_rate, threads: ort.env.wasm.numThreads };
}

self.onmessage = async ({ data: msg }) => {
  try {
    if (msg.type === "load") {
      self.postMessage({ type: "result", id: msg.id, ...(await load(msg)) });
    } else if (msg.type === "split") {
      pieces = await splitFor(voice, engine, msg.text, msg.options);
      self.postMessage({ type: "result", id: msg.id, pieces: pieces.map((p) => (typeof p === "string" ? p : p.text)) });
    } else if (msg.type === "synth") {
      const r = await synthesizePiece(voice, engine, pieces[msg.index], msg.options);
      self.postMessage({ type: "result", id: msg.id, ...r }, [r.audio.buffer]);
    } else if (msg.type === "selftest") {
      const result = await engine.selfTest();
      self.postMessage({ type: "result", id: msg.id, result });
    }
  } catch (e) {
    self.postMessage({ type: "error", id: msg.id, error: String(e?.message || e) });
  }
};
