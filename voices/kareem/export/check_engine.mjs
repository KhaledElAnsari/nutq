// Runs the browser engine (web/kareem-engine.js) in Node on onnxruntime-web's WASM backend and checks it against
// the exporter's golden values: G2P exact (tashkeel, phonemes, ids), durations exact with noise off (fp32; fp16
// >= 98% and never more than 1 frame off), length = 256 x sum(durations). Also times G2P and the model, and
// checks word timings on a mixed sentence and a long paragraph.        node check_engine.mjs [fp32|fp16]
import { readFile } from "node:fs/promises";
import * as ort from "../web/vendor/ort/ort.webgpu.min.mjs";
import { KareemEngine } from "../web/kareem-engine.js";

const web = new URL("../web/", import.meta.url);
globalThis.fetch = async (u) => { const b = await readFile(new URL(u)); return new Response(b); };
ort.env.wasm.wasmPaths = new URL("vendor/ort/", web).href;
ort.env.wasm.numThreads = 1;
const precision = process.argv[2] || "fp32";
const e = new KareemEngine(ort);
const t0 = performance.now();
await e.load({ baseUrl: new URL("model/", web).href, device: "wasm", precision });
const SR = e.cfg.sample_rate;
console.log(`loaded ${precision} in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
const r = await e.selfTest();
let fail = 0;
for (const g of r.g2p) { if (!g.ok) fail++; console.log(`g2p ${g.ok ? "OK  " : "FAIL"} ${g.text}`); }
r.model.forEach((m, i) => {
  const ref = e.cfg.tests[i].durations;
  const maxDiff = Math.max(...m.durations.map((d, k) => Math.abs(d - ref[k])));
  const durOk = precision === "fp32" ? m.durSame === m.durTotal : m.durSame / m.durTotal >= 0.98 && maxDiff <= 1;
  const ok = durOk && m.lengthOk && m.finite && Math.abs(m.rms - m.rmsRef) / m.rmsRef < 0.1;
  if (!ok) fail++;
  console.log(`model ${ok ? "OK  " : "FAIL"} durations ${m.durSame}/${m.durTotal}, ${(m.samples / SR).toFixed(2)} s `
    + `(ref ${(m.samplesRef / SR).toFixed(2)}), rms ${m.rms.toFixed(4)} (Python ${m.rmsRef}), `
    + `${m.ms.toFixed(0)} ms -> RTF ${(m.ms / 1000 / (m.samples / SR)).toFixed(3)}`);
});
const s = await e.synthesize("قَالَ: «العِلْمُ نُورٌ»، وَ١٢ قَلَمًا... هَلْ فَهِمْتَ؟ نَعَمْ!");
const okWords = s.words.length === 8 && s.words.every((w, k) => w.end >= w.start && (k === 0 || w.start >= s.words[k - 1].start));
if (!okWords) fail++;
console.log(`words ${okWords ? "OK  " : "FAIL"}`, s.words.map((w) => `${w.text} ${w.start.toFixed(2)}-${w.end.toFixed(2)}`).join(" | "),
  `| audio ${(s.audio.length / SR).toFixed(2)} s, ${s.sentences.length} sentences, aligned ${s.aligned}`);
const para = "إِنَّ الْعِلْمَ نُورٌ يُضِيءُ طَرِيقَ الْإِنْسَانِيَّةِ، وَيَفْتَحُ أَمَامَهَا آفَاقًا وَاسِعَةً مِنَ الْمَعْرِفَةِ وَالْفَهْمِ. ".repeat(6)
  + "وَالْكِتَابُ خَيْرُ جَلِيسٍ.\nسَطْرٌ جَدِيدٌ قَصِيرٌ. وَآخَرُ؟ نَعَمْ!";
const t1 = performance.now();
const p = await e.prepare(para);
const g2pMs = performance.now() - t1;
const words = (t) => t.split(/\s+/u).filter((w) => /\p{L}/u.test(w));
const sameWords = p.sentences.flatMap((x) => x.words).join(" ") === words(para).join(" ");
if (!sameWords) fail++;
console.log(`prepare ${sameWords ? "OK  " : "FAIL"} ${para.length} chars -> ${p.sentences.length} sentences, words kept in order: ${sameWords}, `
  + `aligned ${p.aligned}, G2P incl. tashkeel ${g2pMs.toFixed(0)} ms`);
console.log(fail ? `${fail} FAILED` : "ALL ENGINE CHECKS PASSED");
process.exit(fail ? 1 : 0);
