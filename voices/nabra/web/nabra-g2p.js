// SPDX-License-Identifier: GPL-3.0-or-later  (a port of GPL-3.0 code; see NOTICE.md at the repository root)
// Nabra G2P for the browser: Arabic text -> Kokoro phonemes (+ which word each phoneme belongs to).
//
// A line-by-line port of the reference pipeline used to train and demo Nabra:
//   arabic_g2p.normalize_text -> misaki EspeakG2P(language="ar") -> phonemizer EspeakBackend
//   (preserve_punctuation, with_stress, tie='^', language_switch='remove-flags') -> espeak-ng 1.52.0
//   -> arabic_g2p.clean_phonemes
// espeak-ng runs as WebAssembly (vendor/espeak, built by ../espeak/build.sh with the same data files as Python).
// Not ported: the camel-tools diacritizer. Give fully diacritized text (the demo also skips it for such text).
// Parity with Python is checked by export/check_g2p.mjs over export/g2p_corpus.json.

// ── arabic_g2p.py ────────────────────────────────────────────────────────────
const ARABIC_PHONEME_FIXUPS = [["̪", ""], ["ˤ", ""], ["[", ""], ["]", ""], ["{", ""], ["}", ""]];
const SYLLABLE_DOT = /(?<=\S)\.(?=\S)/gu;
const LATIN_RUN = /[A-Za-z]+/g;
const CITATION = /\[[^\]]*\]/g;
const WS = /\s+/gu;
const TASHKEEL = /[ً-ْٰ]/g;
const ARABIC_LETTER = /[ء-ي]/g;

export function isDiacritized(text, minRatio = 0.2) {
  const letters = (text.match(ARABIC_LETTER) || []).length;
  return letters > 0 && (text.match(TASHKEEL) || []).length / letters >= minRatio;
}

export function normalizeText(text) {
  text = text.replace(CITATION, " ");
  text = text.replace(LATIN_RUN, " ");
  return pyStrip(text.replace(WS, " "));
}

// Shadda fix (not in the reference pipeline): Unicode stores a short vowel before the shadda (U+064E..0650,
// U+064B..064D before U+0651), but espeak-ng's Arabic rules expect the shadda first and otherwise DROP that
// vowel: «مُحَمَّدٌ» -> muħammdun, «إِنَّ» -> ʔinn, «رَبِّ» -> rabː. Putting the shadda first gives
// muħammadun, ʔinna, rabːi. The model was trained on the unfixed phonemes, so this is a choice to judge by ear.
const VOWEL_THEN_SHADDA = /([ً-ِ])ّ/gu;
export function shaddaFirst(text) {
  return text.replace(VOWEL_THEN_SHADDA, "ّ$1");
}

// Also part of the fixes: «ال» after a prefix (وَ فَ بِ كَ لِ). espeak reads the article right only at the start of
// a word: after a prefix it drops the lām or reads the silent alif as a long vowel:
//   «فَالوَقْتُ» fawaqtu · «فَالكِتَابُ» fakitaːbu · «بِالوَقْتِ» biaːluːaqti · «كَالوَقْتِ» kaːluːaqti ·
//   «لِلوَقْتِ» liluːaqti · «بِالسُّوقِ» biaːssuːqi
// Rewritten for espeak only (the text on screen is unchanged), and only when the prefix carries its vowel mark
// (diacritized text; bare text is left exactly as it is):
//   moon letter: alif → alif wasla «ٱ» + sukun on the lām: falwaqtu · bilwaqti · kalwaqti · fabilʕilmi
//   «لِل» + moon letter: sukun on the second lām: lilwaqti
//   sun letter after بِ / كَ: drop «ال» (the shadda carries the doubling): «بِسُّوقِ» bissuːqi
//   sun letter after وَ / فَ only: already right (faʃʃamsu), untouched
const MOON = "ءآأإابجحخعغفقكمهوي";
const SUN = "تثدذرزسشصضطظلن";
const WB = "(^|[^\\p{L}\\p{M}])";
const ART_MOON = new RegExp(`${WB}((?:[وف]َ)?(?:[بك][َِ])?)ال(ْ?)(?=[${MOON}])`, "gu");
const LIL_MOON = new RegExp(`${WB}((?:[وف]َ)?لِل)(?=[${MOON}])`, "gu");
const BK_SUN = new RegExp(`${WB}((?:[وف]َ)?[بك][َِ])ال(?=[${SUN}])`, "gu");
export function articleSukun(text) {
  return text
    .replace(ART_MOON, (m, wb, pre) => (pre ? `${wb}${pre}ٱلْ` : m))
    .replace(LIL_MOON, "$1$2ْ")
    .replace(BK_SUN, "$1$2");
}

// Part of the shadda fix: «ال» + sun letter + shadda gives the letter THREE times (the assimilated lām plus the
// shadda's doubling): «السُّوقِ» ʔasssuːqi, «الزَّمَانِ» ʔazzzamaːni, «اللَّهُ» ʔalllahu, or twice + a length mark:
// «الصَّبْرُ» ʔassːabru, «التَّارِيخُ» ʔattːaːriːχu. Arabic has at most a double consonant: collapse to two.
const TRIPLE = /([^aeiouAIOQWYaːˈˌ\s.,;:!?…"()“”—])\1+(?:\1|ː)/gu;
export function collapseGeminates(ps) {
  return ps.replace(TRIPLE, "$1$1");
}

// Emphatics (experimental, off by default). espeak marks ض = dˤ, ط = t̪, ص = s̪ (U+032A); ظ is a plain ð.
// clean_phonemes strips the marks, so the model was trained with ض ط ص as د ت س.
//   "dark" (DEFAULT): the vowel next to an emphatic becomes ɑ (Arabic emphatics darken/back the vowel).
//   By ear (2026-11-18): fixes many cases; the words it doesn't fix were already wrong without it.
//   A "retroflex" variant (ض ط ص as ɖ ʈ ʂ from base Kokoro) sounded wrong and was removed.
const EMPH = /([dts])(?:̪|ˤ)/gu;
export function markEmphatics(raw, mode = "plain") {
  if (mode !== "dark") return raw;
  const ch = [...raw.replace(EMPH, "$1\u0001")];
  for (let i = 0; i < ch.length; i++) if (ch[i] === "\u0001") {
    let j = i + 1;
    while (j < ch.length && ("ˈˌː.\u0001".includes(ch[j]) || ch[j] === ch[i - 1])) j++;
    if (ch[j] === "a") ch[j] = "ɑ";
    let k = i - 2;
    while (k >= 0 && "ˈˌː.".includes(ch[k])) k--;
    if (ch[k] === "a") ch[k] = "ɑ";
  }
  return ch.join("").replace(/\u0001/g, "");
}

export function cleanPhonemes(ph) {
  ph = ph.replace(SYLLABLE_DOT, "");
  for (const [a, b] of ARABIC_PHONEME_FIXUPS) ph = ph.split(a).join(b);
  return ph;
}

// ── helpers: Python str semantics ────────────────────────────────────────────
const PY_WS = " \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f\x85\xa0                　";
function pyStrip(s, chars = PY_WS) {
  let a = 0, b = s.length;
  while (a < b && chars.includes(s[a])) a++;
  while (b > a && chars.includes(s[b - 1])) b--;
  return s.slice(a, b);
}
const replaceAll = (s, a, b) => s.split(a).join(b);
const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\\-]/g, "\\$&");

// ── phonemizer: Punctuation(preserve/restore) ────────────────────────────────
const DEFAULT_MARKS = ';:,.!?¡¿—…"«»“”(){}[]';
// Python \s (str patterns) also matches \x1c-\x1f and \x85; JS \s does not.
const PS = "[\\s\\x1c-\\x1f\\x85]";
const MARKS_RE = new RegExp(`(${PS}*[${escapeRe(DEFAULT_MARKS)}]+${PS}*)+`, "gu");

function preserveLine(line) {
  const matches = [...line.matchAll(MARKS_RE)].map((m) => m[0]);
  if (!matches.length) return [[line], []];
  if (matches.length === 1 && matches[0] === line) return [[], [{ mark: line, position: "A" }]];
  const marks = matches.map((m, i) => {
    let position = "I";
    if (i === 0 && line.startsWith(m)) position = "B";
    else if (i === matches.length - 1 && line.endsWith(m)) position = "E";
    return { mark: m, position };
  });
  const out = [];
  for (const mk of marks) {
    const split = line.split(mk.mark);
    out.push(split[0]);
    line = split.slice(1).join(mk.mark);
  }
  out.push(line);
  return [out, marks];
}

function restore(text, marks) {
  // sep.word = " ", strip = false; every mark has index 0 (one input line)
  text = [...text];
  marks = [...marks];
  const out = [];
  let pos = 0;
  while (text.length || marks.length) {
    if (!marks.length) {
      for (let line of text) {
        if (!line.endsWith(" ")) line += " ";
        out.push(line);
      }
      text = [];
    } else if (!text.length) {
      out.push(marks.map((m) => m.mark).join(""));
      marks = [];
    } else {
      const cur = marks[0];
      if (pos === 0) {
        marks = marks.slice(1);
        const mark = cur.mark;
        if (text[0].endsWith(" ")) text[0] = text[0].slice(0, -1);
        if (cur.position === "B") text[0] = mark + text[0];
        else if (cur.position === "E") {
          out.push(text[0] + mark + (mark.endsWith(" ") ? "" : " "));
          text = text.slice(1);
          pos += 1;
        } else if (cur.position === "A") {
          out.push(mark + (mark.endsWith(" ") ? "" : " "));
          pos += 1;
        } else if (text.length === 1) text[0] = text[0] + mark;
        else {
          const first = text[0];
          text = text.slice(1);
          text[0] = first + mark + text[0];
        }
      } else {
        out.push(text[0]);
        text = text.slice(1);
        pos += 1;
      }
    }
  }
  return out;
}

// ── phonemizer: EspeakBackend line post-processing (with_stress, tie='^', strip=False) ──
const FLAGS_RE = /\(.+?\)/gu;
function postprocessLine(line) {
  line = replaceAll(replaceAll(pyStrip(line), "\n", " "), "  ", " ");
  line = line.replace(/_+/g, "_").replace(/_ /g, " ");
  if (/\(.+?\)/u.test(line)) line = line.replace(FLAGS_RE, "");
  if (!line) return "";
  let out = "";
  for (const word of line.split(" ")) out += replaceAll(pyStrip(word), "͡", "^") + " ";
  return out;
}

// ── misaki EspeakG2P (version None) ──────────────────────────────────────────
const E2M = Object.entries({
  "a^ɪ": "I", "a^ʊ": "W", "d^z": "ʣ", "d^ʒ": "ʤ", "e^ɪ": "A",
  "o^ʊ": "O", "ə^ʊ": "Q", "s^s": "S", "t^s": "ʦ", "t^ʃ": "ʧ", "ɔ^ɪ": "Y",
}).sort((x, y) => (x[0] < y[0] ? -1 : x[0] > y[0] ? 1 : 0)); // Python sorts by code point

export class NabraG2P {
  /** espeak: the module from vendor/espeak/espeak-ng.mjs (createEspeak()) */
  constructor(espeak) {
    this.m = espeak;
    const rc = espeak.ccall("nabra_espeak_init", "number", ["string", "string"], ["/espeak-ng-data", "ar"]);
    if (rc !== 0) throw new Error(`espeak-ng init failed (${rc})`);
  }

  static async create(espeakUrl = new URL("./vendor/espeak/espeak-ng.mjs", import.meta.url).href) {
    const { default: createEspeak } = await import(espeakUrl);
    return new NabraG2P(await createEspeak());
  }

  espeakRaw(text) {
    return this.m.ccall("nabra_espeak_phonemize", "string", ["string"], [text]);
  }

  // phonemizer EspeakBackend.phonemize([text]) -> first line
  phonemizerLine(text) {
    const [chunks0, marks] = preserveLine(text);
    const chunks = chunks0.filter((c) => c);
    const phon = chunks.map((c) => postprocessLine(this.espeakRaw(c)));
    const restored = restore(phon, marks);
    return restored.length ? restored[0] : null;
  }

  // misaki EspeakG2P.__call__
  misaki(text) {
    text = replaceAll(replaceAll(text, "«", "“"), "»", "”");
    text = replaceAll(replaceAll(text, "(", "«"), ")", "»");
    let ps = this.phonemizerLine(text);
    if (ps === null) return "";
    ps = pyStrip(ps);
    for (const [a, b] of E2M) ps = replaceAll(ps, a, b);
    ps = replaceAll(ps, "^", "");
    ps = replaceAll(ps, "-", "");
    return replaceAll(replaceAll(ps, "«", "("), "»", ")");
  }

  /** The reference pipeline for (already normalized) text: same string Python feeds the model.
   *  geminateFix: also collapse tripled consonants (see collapseGeminates; off = exact Python output). */
  phonemize(text, { geminateFix = false, emphatics = "plain" } = {}) {
    const ps = cleanPhonemes(markEmphatics(this.misaki(text), emphatics));
    return geminateFix ? collapseGeminates(ps) : ps;
  }

  /**
   * Phonemes plus, for every phoneme character, the index of the text word it came from
   * (-1 = space, -2 = punctuation). Words = whitespace-separated chunks of `text` that contain a letter.
   * espeak usually gives one phoneme word per text word; when it does not (numbers, merged words), each
   * text word is phonemized alone to count its phoneme words. `aligned` says how the mapping was made.
   */
  phonemizeWithWords(text, opts = {}) {
    const ps = this.phonemize(text, opts);
    const words = text.split(/\s+/u).filter((w) => /\p{L}|\p{N}/u.test(w));
    const pwords = []; // [start, end) of each phoneme word (chars that are not punctuation/space)
    const isPunct = (ch) => DEFAULT_MARKS.includes(ch) || ch === " ";
    for (let i = 0; i < ps.length; ) {
      if (isPunct(ps[i])) { i++; continue; }
      let j = i;
      while (j < ps.length && !isPunct(ps[j])) j++;
      pwords.push([i, j]);
      i = j;
    }
    // number of phoneme words per text word, from phonemizing each word alone (one cheap espeak call each;
    // also catches a merge and a split that would cancel out in a plain count comparison)
    let groups = words.map((w) => {
      const p = this.phonemize(w, opts);
      return Math.max(1, p.split(" ").filter((x) => [...x].some((c) => !isPunct(c))).length);
    });
    let aligned = groups.every((g) => g === 1) ? "one-to-one" : "per-word";
    {
      const total = groups.reduce((a, b) => a + b, 0);
      if (total !== pwords.length) {
        // proportional fallback: spread phoneme words over text words by letter count
        aligned = "proportional";
        const lens = words.map((w) => (w.match(/\p{L}|\p{N}/gu) || []).length || 1);
        const sum = lens.reduce((a, b) => a + b, 0);
        let acc = 0, prev = 0;
        groups = lens.map((l, k) => {
          acc += l;
          const upto = k === lens.length - 1 ? pwords.length : Math.round((acc / sum) * pwords.length);
          const g = Math.max(0, upto - prev);
          prev = upto;
          return g;
        });
      }
    }
    const wordOf = new Int32Array(ps.length).fill(-1);
    for (let i = 0; i < ps.length; i++) if (ps[i] !== " ") wordOf[i] = -2;
    let pw = 0;
    groups.forEach((g, w) => {
      for (let k = 0; k < g && pw < pwords.length; k++, pw++) {
        const [a, b] = pwords[pw];
        for (let i = a; i < b; i++) wordOf[i] = w;
      }
    });
    return { phonemes: ps, words, wordOf, aligned };
  }
}

/**
 * Kokoro token ids for a phoneme string: [0, ...ids, 0]. Characters not in the vocab are dropped (as in
 * KModel.forward); `wordOfToken` follows the ids. The voice row is chosen by the phoneme STRING length
 * (KPipeline: pack[len(ps) - 1]), dropped characters included.
 */
export function tokenize(phonemes, vocab, wordOf = null) {
  const ids = [0];
  const wordOfToken = [-1];
  // index by UTF-16 unit, like wordOf (all IPA symbols here are in the BMP, so units = code points)
  for (let i = 0; i < phonemes.length; i++) {
    const id = vocab[phonemes[i]];
    if (id === undefined) continue;
    ids.push(id);
    wordOfToken.push(wordOf ? wordOf[i] : -1);
  }
  ids.push(0);
  wordOfToken.push(-1);
  return { ids, wordOfToken };
}
