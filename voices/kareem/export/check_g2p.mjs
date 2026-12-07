// Browser G2P vs piper-tts 1.8.0: node check_g2p.mjs [g2p_corpus.json]
// Every row must give exactly Python's output: tashkeel text, phonemes and ids per sentence (with tashkeel, Piper's
// default, and without), and every single word. Training rows: espeak only. Exit code 1 on any mismatch.
import { readFileSync } from "node:fs";
import * as ort from "../web/vendor/ort/ort.webgpu.min.mjs";
import { KareemG2P, Tashkeel, phonemesToIds, alignWords } from "../web/kareem-g2p.js";

const here = new URL(".", import.meta.url);
const web = new URL("../web/", import.meta.url);
ort.env.wasm.wasmPaths = new URL("vendor/ort/", web).href;
ort.env.wasm.numThreads = 1;
const corpus = JSON.parse(readFileSync(process.argv[2] || new URL("g2p_corpus.json", here), "utf8"));
const cfg = JSON.parse(readFileSync(new URL("model/kareem_config.json", web), "utf8"));
const get = async (u) => { const b = readFileSync(new URL(u)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const tashkeel = await Tashkeel.create(ort, new URL("model/tashkeel/", web).href, get);
const g2p = await KareemG2P.create({ espeakUrl: new URL("vendor/espeak/espeak-ng.mjs", web).href, tashkeel });

const n = { espeak: [0, 0], tashkeel: [0, 0], piper: [0, 0], words: [0, 0], train: [0, 0] };
const align = {};
const same = (sents, ref) =>
  JSON.stringify(sents.map((s) => s.join(""))) === JSON.stringify(ref.phonemes) &&
  JSON.stringify(sents.map((s) => phonemesToIds(s, cfg.phoneme_id_map).ids)) === JSON.stringify(ref.ids);
const show = (what, text, py, js) => console.log(`MISMATCH ${what}`, JSON.stringify(text), "\n  py:", JSON.stringify(py), "\n  js:", JSON.stringify(js));

for (const r of corpus.rows) {
  const e = await g2p.phonemize(r.text, { tashkeel: false });
  const k = r.kind === "train" ? "train" : "espeak";
  if (same(e, r.espeak)) n[k][0]++; else { n[k][1]++; show(k, r.text, r.espeak.phonemes, e.map((s) => s.join(""))); }
  if (r.kind === "train") continue;
  const d = r.text.trim() ? await tashkeel.diacritize(r.text) : "";
  if (d === r.tashkeel) n.tashkeel[0]++; else { n.tashkeel[1]++; show("tashkeel", r.text, r.tashkeel, d); }
  const diacritized = [];
  const p = await g2p.phonemize(r.text, { tashkeel: true, diacritized });
  if (same(p, r.piper)) n.piper[0]++; else { n.piper[1]++; show("piper", r.text, r.piper.phonemes, p.map((s) => s.join(""))); }
  for (const [w, ref] of Object.entries(r.words)) {
    const js = g2p.espeakSentences(w).map((s) => s.join("")).join("|");
    if (js === ref) n.words[0]++; else { n.words[1]++; show("word", w, ref, js); }
  }
  const a = alignWords(g2p, p, diacritized.join(" "), r.text);
  align[a.aligned] = (align[a.aligned] || 0) + 1;
}
for (const [k, [ok, bad]] of Object.entries(n)) console.log(`${k.padEnd(9)} ${ok}/${ok + bad} identical`);
console.log("word alignment:", JSON.stringify(align));
const bad = Object.values(n).reduce((a, [, b]) => a + b, 0);
console.log(bad ? `${bad} MISMATCHES` : "ALL G2P CHECKS PASSED");
process.exit(bad ? 1 : 0);
