// Runs the whole model off the main thread.
import * as ort from "./vendor/ort/ort.webgpu.min.mjs";
import { BayanEngine } from "./bayan-engine.js";

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const engine = new BayanEngine(ort);
let cancelled = false;
const CACHE = "bayan-models-v1";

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

// Split long text into chunks the model can say in one go (never inside a word).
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
    for (const s of pack(sents, max)) {
      if (letters(s) <= max) { chunks.push(s); continue; }
      for (const c of pack(s.match(/[^،,؛;:]+[،,؛;:]?/g) || [s], max))
        chunks.push(...(letters(c) <= max ? [c] : pack(c.split(" "), max)));
    }
  }
  return chunks.filter((c) => letters(c) > 0);
}

self.onmessage = async ({ data: msg }) => {
  try {
    if (msg.type === "load") {
      await engine.load({
        baseUrl: new URL(msg.baseUrl, msg.pageUrl).href, device: msg.device, precision: msg.precision, graphMap: msg.graphMap,
        fetchModel: cachedFetch, onProgress: (p) => self.postMessage({ type: "progress", ...p }),
      });
      self.postMessage({ type: "loaded", cfg: { sample_rate: engine.cfg.sample_rate, inference: engine.cfg.inference },
                         threads: ort.env.wasm.numThreads });
    } else if (msg.type === "split") {
      self.postMessage({ type: "chunks", id: msg.id, chunks: splitText(msg.text, msg.max) });
    } else if (msg.type === "synth") {
      cancelled = false;
      const r = await engine.synthesize(msg.text, {
        ...msg.params,
        onStep: (i, n) => { if (cancelled) throw new Error("cancelled"); if (i % 5 === 0) self.postMessage({ type: "step", id: msg.id, i, n }); },
      });
      self.postMessage({ type: "audio", id: msg.id, audio: r.audio, nFrames: r.nFrames, eosFrame: r.eosFrame,
                         steps: r.steps, timings: r.timings, attempts: r.attempts, words: r.words }, [r.audio.buffer]);
    } else if (msg.type === "cancel") {
      cancelled = true;
    } else if (msg.type === "selftest") {
      const result = await engine.selfTest();
      self.postMessage({ type: "selftest", result }, result.listen ? [result.listen.audio.buffer] : []);
    }
  } catch (e) {
    self.postMessage({ type: "error", id: msg.id, error: String(e?.message || e) });
  }
};
