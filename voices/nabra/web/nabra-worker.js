// Runs G2P (espeak-ng WASM) and the model off the main thread.
import * as ort from "./vendor/ort/ort.webgpu.min.mjs";
import { NabraEngine } from "./nabra-engine.js";

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const engine = new NabraEngine(ort);
const CACHE = "nabra-models-v2";  // bump whenever a model file changes (v2: atan2 NaN fix, 2026-11-18)
// drop older caches (each holds a full model download)
caches?.keys?.().then((ks) => ks.filter((k) => k.startsWith("nabra-models-") && k !== CACHE).forEach((k) => caches.delete(k))).catch(() => {});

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

self.onmessage = async ({ data: msg }) => {
  try {
    if (msg.type === "load") {
      await engine.load({
        baseUrl: new URL(msg.baseUrl, msg.pageUrl).href, device: msg.device, precision: msg.precision,
        fetchModel: cachedFetch, onProgress: (p) => self.postMessage({ type: "progress", ...p }),
      });
      self.postMessage({ type: "loaded", id: msg.id, cfg: { sample_rate: engine.cfg.sample_rate }, threads: ort.env.wasm.numThreads });
    } else if (msg.type === "split") {
      self.postMessage({ type: "chunks", id: msg.id, chunks: engine.split(msg.text) });
    } else if (msg.type === "synth") {
      const r = await engine.synthesize(msg.text, msg.params || {});
      self.postMessage({ type: "audio", id: msg.id, ...r }, [r.audio.buffer]);
    } else if (msg.type === "selftest") {
      const result = await engine.selfTest();
      self.postMessage({ type: "selftest", id: msg.id, result }, result.model.map((m) => m.audio.buffer));
    }
  } catch (e) {
    self.postMessage({ type: "error", id: msg.id, error: String(e?.message || e) });
  }
};
