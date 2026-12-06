// Runs the diacritizer (tashkeel, WASM), G2P (espeak-ng WASM) and the model off the main thread.
import * as ort from "./vendor/ort/ort.webgpu.min.mjs";
import { KareemEngine } from "./kareem-engine.js";

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const engine = new KareemEngine(ort);
const CACHE = "kareem-models-v1";  // bump whenever a model file changes (the Cache API keys on the URL)
caches?.keys?.().then((ks) => ks.filter((k) => k.startsWith("kareem-models-") && k !== CACHE).forEach((k) => caches.delete(k))).catch(() => {});

async function cachedFetch(url, onProgress) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch { /* no Cache Storage (file:// or private mode) */ }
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
}

let prepared = []; // sentences of the last "prepare", synthesized by index
self.onmessage = async ({ data: msg }) => {
  try {
    if (msg.type === "load") {
      await engine.load({
        baseUrl: new URL(msg.baseUrl, msg.pageUrl).href, device: msg.device, precision: msg.precision,
        fetchModel: cachedFetch, onProgress: (p) => self.postMessage({ type: "progress", ...p }),
      });
      self.postMessage({ type: "loaded", id: msg.id, cfg: { sample_rate: engine.cfg.sample_rate }, threads: ort.env.wasm.numThreads });
    } else if (msg.type === "prepare") {
      const t0 = performance.now();
      const p = await engine.prepare(msg.text, msg.params || {});
      prepared = p.sentences;
      self.postMessage({ type: "prepared", id: msg.id, ms: performance.now() - t0, aligned: p.aligned, diacritized: p.diacritized,
                         sentences: p.sentences.map((s) => ({ text: s.text, words: s.words, phonemes: s.phonemes })) });
    } else if (msg.type === "synth") {
      const r = msg.index !== undefined
        ? await engine.synthesize(prepared[msg.index], msg.params || {})
        : await engine.synthesize(msg.text, msg.params || {});
      const { sentences, ...rest } = r; // whole-text results: per-sentence audio stays in the worker
      self.postMessage({ type: "audio", id: msg.id, ...rest }, [r.audio.buffer]);
    } else if (msg.type === "selftest") {
      const result = await engine.selfTest();
      self.postMessage({ type: "selftest", id: msg.id, result }, result.model.map((m) => m.audio.buffer));
    }
  } catch (e) {
    self.postMessage({ type: "error", id: msg.id, error: String(e?.message || e) });
  }
};
