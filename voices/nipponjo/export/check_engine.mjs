// Runs the browser engine (web/nipponjo-engine.js) in Node on onnxruntime-web's WASM backend and checks it against
// the golden values from export/make-config.py (Python, fp32): ids exact; fp32: durations exact, same length, rms
// within 1%; fp16: >= 98% of all durations exact and none more than 1 frame off, rms within 5%.
// Also checks word timings on a sentence with punctuation, Latin letters and a digit.
//   node export/check_engine.mjs [fp32|fp16]
import { readFile } from "node:fs/promises";
import * as ort from "../web/vendor/ort/ort.webgpu.min.mjs";
import { NipponjoEngine } from "../web/nipponjo-engine.js";

const web = new URL("../web/", import.meta.url);
globalThis.fetch = async (u) => new Response(await readFile(new URL(u)));
ort.env.wasm.wasmPaths = new URL("vendor/ort/", web).href;
ort.env.wasm.numThreads = 1;
const precision = process.argv[2] || "fp32";
const e = new NipponjoEngine(ort);
const t0 = performance.now();
await e.load({ baseUrl: new URL("model/", web).href, device: "wasm", precision });
const SR = e.cfg.sample_rate;
console.log(`${precision}: loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
const r = await e.selfTest();
const near = (m, i) => {
  const ref = e.cfg.tests[i].durations;
  const got = r.model[i].durations;
  return got.length === ref.length && Math.max(...got.map((d, k) => Math.abs(d - ref[k]))) <= 1;
};
let fail = 0;
r.model.forEach((m, i) => {
  const ok = precision === "fp32"
    ? r.g2p[i].ok && m.durSame === m.durTotal && m.samples === m.samplesRef && Math.abs(m.rms - m.rmsRef) / m.rmsRef < 0.01
    : r.g2p[i].ok && near(m, i) && Math.abs(m.rms - m.rmsRef) / m.rmsRef < 0.05;
  if (!ok) fail++;
  console.log(`${ok ? "OK  " : "FAIL"} ids ${r.g2p[i].ok ? "same" : "DIFFER"}, durations ${m.durSame}/${m.durTotal}, `
    + `${(m.samples / SR).toFixed(2)} s (ref ${(m.samplesRef / SR).toFixed(2)}), rms ${m.rms.toFixed(4)} (Python ${m.rmsRef.toFixed(4)}), `
    + `${m.words} words, ${m.ms.toFixed(0)} ms -> RTF ${(m.ms / 1000 / (m.samples / SR)).toFixed(3)}`);
});
if (precision === "fp16") {
  const same = r.model.reduce((n, m) => n + m.durSame, 0), total = r.model.reduce((n, m) => n + m.durTotal, 0);
  if (same / total < 0.98) fail++;
  console.log(`${same / total >= 0.98 ? "OK  " : "FAIL"} durations identical to fp32 Python: ${same}/${total}`);
}
const text = "قَالَ: العِلْمُ نُورٌ، MIT وَ ٣ هَلْ فَهِمْتَ؟";
const s = await e.synthesize(text);
const shown = text.split(/\s+/).length;
const okWords = s.words.length === shown && s.words.every((w, k) => w.end >= w.start && (k === 0 || w.start >= s.words[k - 1].start))
  && s.words[3].end === s.words[3].start;  // "MIT" is silent
if (!okWords) fail++;
console.log(`words ${okWords ? "OK  " : "FAIL"}`, s.words.map((w) => `${w.text} ${w.start.toFixed(2)}-${w.end.toFixed(2)}`).join(" | "));
console.log(fail ? `${fail} CHECKS FAILED` : "ALL ENGINE CHECKS PASSED");
process.exit(fail ? 1 : 0);
