// Runs the browser engine (web/nabra-engine.js) in Node on onnxruntime-web's WASM backend and checks it
// against the exporter's golden values: G2P exact, durations exact (fp32), length = 600 x sum(durations),
// level close to Python's. Also times G2P and the model.   node check_engine.mjs [fp32|fp16]
import { readFile } from "node:fs/promises";
import * as ort from "../web/vendor/ort/ort.webgpu.min.mjs";
import { NabraEngine } from "../web/nabra-engine.js";

const web = new URL("../web/", import.meta.url);
globalThis.fetch = async (u) => { const b = await readFile(new URL(u)); return new Response(b); };
ort.env.wasm.wasmPaths = new URL("vendor/ort/", web).href;
ort.env.wasm.numThreads = 1;
const precision = process.argv[2] || "fp32";
const e = new NabraEngine(ort);
const t0 = performance.now();
await e.load({ baseUrl: new URL("model/", web).href, device: "wasm", precision });
console.log(`loaded ${precision} in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
const r = await e.selfTest();
let fail = 0;
for (const g of r.g2p) { if (!g.ok) fail++; console.log(`g2p ${g.ok ? "OK  " : "FAIL"} ${g.text}`); }
for (const m of r.model) {
  const exact = m.durSame === m.durTotal;
  const ok = (precision === "fp32" ? exact : m.durSame / m.durTotal >= 0.9) && m.lengthOk && m.finite
    && Math.abs(m.rms - m.rmsRef) / m.rmsRef < 0.2;
  if (!ok) fail++;
  console.log(`model ${ok ? "OK  " : "FAIL"} durations ${m.durSame}/${m.durTotal}, ${(m.samples / 24000).toFixed(2)} s `
    + `(ref ${(m.samplesRef / 24000).toFixed(2)}), rms ${m.rms.toFixed(3)} (Python ${m.rmsRef}), `
    + `${m.ms.toFixed(0)} ms -> RTF ${(m.ms / 1000 / (m.samples / 24000)).toFixed(3)}`);
}
const s = await e.synthesize("قَالَ: «العِلْمُ نُورٌ»، وَ١٢ قَلَمًا.");
console.log("words:", s.words.map((w) => `${w.text} ${w.start.toFixed(2)}-${w.end.toFixed(2)}`).join(" | "), "| audio", (s.audio.length / 24000).toFixed(2));
// long text: every chunk within the 510-phoneme limit, no word lost or reordered
const para = "إِنَّ الْعِلْمَ نُورٌ يُضِيءُ طَرِيقَ الْإِنْسَانِيَّةِ، وَيَفْتَحُ أَمَامَهَا آفَاقًا وَاسِعَةً مِنَ الْمَعْرِفَةِ وَالْفَهْمِ، "
  .repeat(12) + "وَالْكِتَابُ خَيْرُ جَلِيسٍ.\nسَطْرٌ جَدِيدٌ قَصِيرٌ. وَآخَرُ؟ نَعَمْ!";
const parts = e.split(para);
const lens = parts.map((p) => [...e.g2p.phonemize(p)].length);
const words = (t) => t.split(/\s+/u).filter((w) => /\p{L}/u.test(w));
const sameWords = words(parts.join(" ")).join(" ") === words(para).join(" ");
const okSplit = lens.every((n) => n <= 510) && sameWords;
if (!okSplit) fail++;
console.log(`split ${okSplit ? "OK  " : "FAIL"} ${para.length} chars -> ${parts.length} chunks, phonemes per chunk ${lens.join(", ")} (max 510), words kept in order: ${sameWords}`);
console.log(fail ? `${fail} FAILED` : "ALL ENGINE CHECKS PASSED");
process.exit(fail ? 1 : 0);
