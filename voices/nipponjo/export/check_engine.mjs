// Runs the browser engine (web/nipponjo-engine.js) in Node on onnxruntime-web's WASM backend and checks it against
// the golden values from export/make-config.py: ids exact, durations exact, same length, rms within 1% of Python.
// Also checks word timings on a sentence with punctuation, Latin letters and a digit.     node export/check_engine.mjs
import { readFile } from "node:fs/promises";
import * as ort from "../web/vendor/ort/ort.webgpu.min.mjs";
import { NipponjoEngine } from "../web/nipponjo-engine.js";

const web = new URL("../web/", import.meta.url);
globalThis.fetch = async (u) => new Response(await readFile(new URL(u)));
ort.env.wasm.wasmPaths = new URL("vendor/ort/", web).href;
ort.env.wasm.numThreads = 1;
const e = new NipponjoEngine(ort);
const t0 = performance.now();
await e.load({ baseUrl: new URL("model/", web).href, device: "wasm", precision: "fp32" });
const SR = e.cfg.sample_rate;
console.log(`loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
const r = await e.selfTest();
let fail = 0;
r.model.forEach((m, i) => {
  const ok = r.g2p[i].ok && m.durSame === m.durTotal && m.samples === m.samplesRef && Math.abs(m.rms - m.rmsRef) / m.rmsRef < 0.01;
  if (!ok) fail++;
  console.log(`${ok ? "OK  " : "FAIL"} ids ${r.g2p[i].ok ? "same" : "DIFFER"}, durations ${m.durSame}/${m.durTotal}, `
    + `${(m.samples / SR).toFixed(2)} s (ref ${(m.samplesRef / SR).toFixed(2)}), rms ${m.rms.toFixed(4)} (Python ${m.rmsRef.toFixed(4)}), `
    + `${m.words} words, ${m.ms.toFixed(0)} ms -> RTF ${(m.ms / 1000 / (m.samples / SR)).toFixed(3)}`);
});
const text = "قَالَ: العِلْمُ نُورٌ، MIT وَ ٣ هَلْ فَهِمْتَ؟";
const s = await e.synthesize(text);
const shown = text.split(/\s+/).length;
const okWords = s.words.length === shown && s.words.every((w, k) => w.end >= w.start && (k === 0 || w.start >= s.words[k - 1].start))
  && s.words[3].end === s.words[3].start;  // "MIT" is silent
if (!okWords) fail++;
console.log(`words ${okWords ? "OK  " : "FAIL"}`, s.words.map((w) => `${w.text} ${w.start.toFixed(2)}-${w.end.toFixed(2)}`).join(" | "));
console.log(fail ? `${fail} CHECKS FAILED` : "ALL ENGINE CHECKS PASSED");
process.exit(fail ? 1 : 0);
