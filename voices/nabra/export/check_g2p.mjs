// Browser G2P vs the Python reference: node check_g2p.mjs [g2p_corpus.json]
// Every row must give exactly the Python phoneme string (normalized text and full sentence, and every
// single word, which the word-timing fallback uses). Exit code 1 on any mismatch.
import { readFileSync } from "node:fs";
import { NabraG2P, normalizeText } from "../web/nabra-g2p.js";

const here = new URL(".", import.meta.url);
const corpus = JSON.parse(readFileSync(process.argv[2] || new URL("g2p_corpus.json", here), "utf8"));
const g2p = await NabraG2P.create(new URL("../web/vendor/espeak/espeak-ng.mjs", here).href);

let ok = 0, bad = 0, words = 0, wordBad = 0;
const align = {};
for (const r of corpus.rows) {
  const norm = normalizeText(r.text);
  const ps = g2p.phonemize(norm);
  const good = norm === r.normalized && ps === r.phonemes;
  if (good) ok++;
  else {
    bad++;
    console.log("MISMATCH", JSON.stringify(r.text));
    if (norm !== r.normalized) console.log("  norm py:", JSON.stringify(r.normalized), "\n  norm js:", JSON.stringify(norm));
    console.log("  py:", JSON.stringify(r.phonemes), "\n  js:", JSON.stringify(ps));
  }
  for (const [w, p] of Object.entries(r.words)) {
    words++;
    if (g2p.phonemize(w) !== p) { wordBad++; console.log("WORD MISMATCH", w, JSON.stringify(p), JSON.stringify(g2p.phonemize(w))); }
  }
  const { aligned } = g2p.phonemizeWithWords(norm);
  align[aligned] = (align[aligned] || 0) + 1;
}
console.log(`sentences: ${ok}/${ok + bad} identical; single words: ${words - wordBad}/${words} identical`);
console.log("word alignment:", JSON.stringify(align));
process.exit(bad || wordBad ? 1 : 0);
