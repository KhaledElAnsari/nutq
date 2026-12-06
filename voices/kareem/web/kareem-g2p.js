// SPDX-License-Identifier: GPL-3.0-or-later  (a port of GPL-3.0 code; see NOTICE.md at the repository root)
// Kareem G2P for the browser: Arabic text -> Piper phonemes -> phoneme ids (+ which word each id belongs to).
//
// A line-by-line port of what piper-tts 1.8.0 does for this voice (PiperVoice.phonemize + phonemes_to_ids):
//   [[ raw phoneme ]] blocks kept as-is; every other part: libtashkeel diacritizer (piper/tashkeel, ONNX)
//   -> espeak-ng, voice "ar" (EspeakPhonemizer: one call per clause, (lang) flags removed, the clause terminator
//   . ? ! , : ; kept as a phoneme, a space after , : ;) -> Unicode NFD code points, one sentence per espeak
//   sentence -> ids: ^ _ (phoneme _)* $
// espeak-ng runs as WebAssembly (vendor/espeak, built by ../espeak/build.sh from the same espeak-ng commit and data
// files as piper-tts). Kareem was trained with piper-phonemize 1.1.0, which gives identical phonemes on all 2,284
// training transcripts. Parity with Python is checked by export/check_g2p.mjs over export/g2p_corpus.json.

// ── piper/tashkeel/__init__.py (libtashkeel) ─────────────────────────────────
const CHAR_LIMIT = 12000;
const NUMERALS = new Set("0123456789٠١٢٣٤٥٦٧٨٩");
const NUMERAL_SYMBOL = "#";
const ARABIC_DIACRITICS = new Set(["\u064b", "\u064c", "\u064d", "\u064e", "\u064f", "\u0650", "\u0651", "\u0652"]);
// vowel + shadda -> shadda + vowel (the model's hint vocabulary is shadda first)
const ARABIC_LETTER = /^[\u0621-\u064a]$/u;
const NORMALIZED_DIAC_MAP = {
  "\u064e\u0651": "\u0651\u064e", "\u064b\u0651": "\u0651\u064b", "\u064f\u0651": "\u0651\u064f",
  "\u064c\u0651": "\u0651\u064c", "\u0650\u0651": "\u0651\u0650", "\u064d\u0651": "\u0651\u064d",
};

export class Tashkeel {
  /** session: an ort.InferenceSession of tashkeel/model.onnx (GRU: run it on "wasm"); maps: the three JSON maps */
  constructor(ort, session, { input, target, hint }) {
    this.ort = ort;
    this.session = session;
    this.inputIdMap = input;
    this.hintIdMap = hint;
    this.idTargetMap = Object.fromEntries(Object.entries(target).map(([c, i]) => [i, c]));
    this.metaIds = new Set([target["_"]]);
  }

  static async create(ort, baseUrl, get = (u) => fetch(u).then((r) => r.arrayBuffer())) {
    const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
    const json = async (f) => JSON.parse(new TextDecoder().decode(await get(base + f)));
    const [input, target, hint, model] = await Promise.all([
      json("input_id_map.json"), json("target_id_map.json"), json("hint_id_map.json"), get(base + "model.onnx"),
    ]);
    const session = await ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ["wasm"] });
    return new Tashkeel(ort, session, { input, target, hint });
  }

  /**
   * TashkeelDiacritizer.diacritize (piper's __call__ ignores taskeen_threshold, so this does too).
   * lettersOnly (fix, not in piper): keep the model's marks only on Arabic letters. The model also predicts marks
   * for punctuation and spaces, and espeak then reads them: «...» -> ".َ.." is spoken as the word "fatha", and
   * «— بَدَأَ» -> "— َبَدَأَ" (fatha on the space) as "abadaʔa". false = exactly piper.
   */
  async diacritize(text, { lettersOnly = false } = {}) {
    text = pyStrip(text);
    if ([...text].length > CHAR_LIMIT) throw new Error(`Text length cannot exceed ${CHAR_LIMIT}`);
    const [valid, removed] = this.toValidChars(text);
    const [inputText, hints] = this.extract(valid);
    const chars = [...inputText];
    const n = chars.length;
    if (n === 0) return text;
    const T = this.ort.Tensor;
    const out = await this.session.run({
      char_inputs: new T("int64", BigInt64Array.from(chars, (c) => BigInt(this.inputIdMap[c])), [1, n]),
      diac_inputs: new T("int64", BigInt64Array.from(hints, (d) => BigInt(this.hintIdMap[d])), [1, n]),
      input_lengths: new T("int64", BigInt64Array.from([BigInt(n)]), [1]),
    });
    const diacs = [];
    for (const id of out.predictions.data) if (!this.metaIds.has(Number(id))) diacs.push(this.idTargetMap[Number(id)]);
    // _annotate_text_with_diacritics
    const res = [];
    let k = 0;
    for (const c of text) {
      if (ARABIC_DIACRITICS.has(c)) continue;
      res.push(c);
      if (removed.has(c)) continue;
      const d = k < diacs.length ? diacs[k++] : "";
      res.push(lettersOnly && !ARABIC_LETTER.test(c) ? "" : d);
    }
    return res.join("");
  }

  toValidChars(text) {
    const valid = [], invalid = new Set();
    for (const c of text) {
      if (c in this.inputIdMap || ARABIC_DIACRITICS.has(c)) valid.push(c);
      else if (NUMERALS.has(c)) valid.push(NUMERAL_SYMBOL);
      else invalid.add(c);
    }
    return [valid.join(""), invalid];
  }

  extract(text) {
    let cs = [...text];
    let a = 0;
    while (a < cs.length && ARABIC_DIACRITICS.has(cs[a])) a++; // lstrip diacritics
    cs = cs.slice(a);
    const clean = [], diacritics = [];
    let pending = "";
    for (const c of [...cs, " "]) {
      if (ARABIC_DIACRITICS.has(c)) pending += c;
      else { clean.push(c); diacritics.push(pending); pending = ""; }
    }
    if (clean.length) clean.pop();
    if (diacritics.length) diacritics.shift();
    for (let i = 0; i < diacritics.length; i++) {
      if (!(diacritics[i] in this.hintIdMap)) diacritics[i] = NORMALIZED_DIAC_MAP[diacritics[i]] ?? "";
    }
    return [clean.join(""), diacritics];
  }
}

// ── ellipsis (fix, not in piper) ─────────────────────────────────────────────
// espeak ignores «...» and «…» completely, so the words on both sides run together with no pause:
// «حَسَنًا… سَأَذْهَب» -> ħˈasanˌansaʔˈaðhab. Between words it becomes «،» (a comma: a pause the model learned from
// 1,365 commas in its training text), at the end «.», at the start or after other punctuation it is dropped.
const ELLIPSIS = /\s*(?:\.{2,}|…)+/gu;
const HAS_LETTER = /[\p{L}\p{N}]/u;
const ENDS_WITH_PUNCT = /[.,،:;؛!?؟\-—–(«"]\s*$/u;
export function ellipsisToPause(text) {
  return text.replace(ELLIPSIS, (m, at, all) => {
    const before = all.slice(0, at), after = all.slice(at + m.length);
    if (!HAS_LETTER.test(before) || ENDS_WITH_PUNCT.test(before)) return "";
    return HAS_LETTER.test(after) ? "،" : ".";
  });
}

// ── piper/phonemize_espeak.py + espeakbridge.c ───────────────────────────────
const LANG_FLAGS = /\([^)]+\)/g;

export class KareemG2P {
  /** espeak: the module from vendor/espeak/espeak-ng.mjs (createEspeak()); tashkeel: a Tashkeel or null */
  constructor(espeak, tashkeel = null) {
    this.m = espeak;
    this.tashkeel = tashkeel;
    const rc = espeak.ccall("kareem_espeak_init", "number", ["string", "string"], ["/espeak-ng-data", "ar"]);
    if (rc !== 0) throw new Error(`espeak-ng init failed (${rc})`);
  }

  static async create({ espeakUrl = new URL("./vendor/espeak/espeak-ng.mjs", import.meta.url).href, tashkeel = null, wasmBinary } = {}) {
    const { default: createEspeak } = await import(espeakUrl);
    return new KareemG2P(await createEspeak(wasmBinary ? { wasmBinary } : {}), tashkeel);
  }

  /** espeakbridge.get_phonemes: [{ phonemes, terminator, eos }] per clause */
  clauses(text) {
    const s = this.m.ccall("kareem_espeak_clauses", "string", ["string"], [text]);
    return s.split("\x1E").map((c) => {
      const [phonemes, terminator, eos] = c.split("\x1F");
      return { phonemes, terminator, eos: eos === "1" };
    });
  }

  /** EspeakPhonemizer.phonemize(voice="ar", text): list of sentences, each a list of code points */
  espeakSentences(text) {
    const all = [];
    let sent = [];
    for (const { phonemes, terminator, eos } of this.clauses(text)) {
      let p = phonemes.replace(LANG_FLAGS, "") + terminator;
      if (terminator === "," || terminator === ":" || terminator === ";") p += " ";
      sent.push(...p.normalize("NFD"));
      if (eos) { all.push(sent); sent = []; }
    }
    if (sent.length) all.push(sent);
    return all;
  }

  /**
   * PiperVoice.phonemize: list of sentences (lists of code points).
   * tashkeel: run the diacritizer first (piper's default for Arabic); tashkeelFix: its marks on letters only;
   * ellipsisPause: «...» -> a pause (see ellipsisToPause). `diacritized` (optional array) receives the text espeak
   * saw, for word alignment. Both fixes off = exactly piper.
   */
  async phonemize(text, { tashkeel = true, tashkeelFix = false, ellipsisPause = false, diacritized = null } = {}) {
    const phonemes = [];
    const parts = pySplitKeep(text, /(\[\[.*?\]\])/u);
    let prevRaw = false;
    for (let i = 0; i < parts.length; i++) {
      let part = parts[i];
      if (part.startsWith("[[")) {
        prevRaw = true;
        if (!phonemes.length) phonemes.push([]);
        if (i > 0 && parts[i - 1].endsWith(" ")) phonemes[phonemes.length - 1].push(" ");
        phonemes[phonemes.length - 1].push(...pyStrip(part.slice(2, -2)));
        if (i < parts.length - 1 && parts[i + 1].startsWith(" ")) phonemes[phonemes.length - 1].push(" ");
        diacritized?.push(part);
        continue;
      }
      if (ellipsisPause) part = ellipsisToPause(part);
      if (tashkeel) {
        if (!this.tashkeel) throw new Error("tashkeel requested but no diacritizer loaded");
        part = await this.tashkeel.diacritize(part, { lettersOnly: tashkeelFix });
      }
      diacritized?.push(part);
      let sents = this.espeakSentences(part);
      if (prevRaw && sents.length) {
        phonemes[phonemes.length - 1].push(...sents[0]);
        sents = sents.slice(1);
      }
      phonemes.push(...sents);
      prevRaw = false;
    }
    if (phonemes.length && !phonemes[phonemes.length - 1].length) phonemes.pop();
    return phonemes;
  }
}

// ── piper/phoneme_ids.py ─────────────────────────────────────────────────────
const PAD = "_", BOS = "^", EOS = "$";

/**
 * phonemes_to_ids: ^ _ (phoneme _)* $. Phonemes missing from the map are dropped (piper logs a warning).
 * wordOf (optional, per phoneme): the word each phoneme belongs to; returns wordOfId too, where every id takes the
 * word of its phoneme and each PAD the word of the phoneme before it (piper's own alignment groups a phoneme with
 * its following PAD). ^, $ and their pads are -1.
 */
export function phonemesToIds(phonemes, idMap, wordOf = null) {
  const ids = [...idMap[BOS], ...idMap[PAD]];
  const wordOfId = ids.map(() => -1);
  phonemes.forEach((p, i) => {
    const pid = idMap[p];
    if (!pid) return;
    const w = wordOf ? wordOf[i] : -1;
    for (const x of [...pid, ...idMap[PAD]]) { ids.push(x); wordOfId.push(w); }
  });
  for (const x of idMap[EOS]) { ids.push(x); wordOfId.push(-1); }
  return { ids, wordOfId };
}

// ── word alignment (not in piper) ────────────────────────────────────────────
const TERMINATORS = new Set([".", ",", "?", "!", ":", ";"]);
const HAS_WORD = /\p{L}|\p{N}/u;

/**
 * Which text word each phoneme of each sentence belongs to (-1 space, -2 clause punctuation).
 * Text words = whitespace-separated chunks of the diacritized text that contain a letter or digit; the diacritizer
 * only adds marks, so they correspond one to one with the words of the original text. espeak usually gives one
 * phoneme word per text word; numbers give several («١٩٨٥» -> 4). Each text word is phonemized alone to count its
 * phoneme words; if the counts don't add up, phoneme words are spread by letter count (`aligned: "proportional"`).
 * Returns per sentence { wordOf, words: [text word indexes] } and `aligned`.
 */
export function alignWords(g2p, sentences, diacritizedText, originalText = diacritizedText) {
  const dwords = diacritizedText.split(/\s+/u).filter((w) => HAS_WORD.test(w));
  const owords = originalText.split(/\s+/u).filter((w) => HAS_WORD.test(w));
  const words = owords.length === dwords.length ? owords : dwords;
  // phoneme words: maximal runs without a space; trailing clause punctuation is not part of the word
  const pwords = []; // [sentence, start, end)
  sentences.forEach((ps, s) => {
    for (let i = 0; i < ps.length; ) {
      if (ps[i] === " ") { i++; continue; }
      let j = i;
      while (j < ps.length && ps[j] !== " ") j++;
      let e = j;
      while (e > i && TERMINATORS.has(ps[e - 1])) e--;
      if (e > i) pwords.push([s, i, e]);
      i = j;
    }
  });
  const isWordPhoneme = (p) => p !== " " && !TERMINATORS.has(p);
  const count = (t) => t ? g2p.espeakSentences(t).map((x) => x.join("")).join(" ").split(" ").filter((x) => [...x].some(isWordPhoneme)).length : 0;
  const total = (gs) => gs.reduce((a, b) => a + b, 0);
  // each word alone (espeak reads a few words differently alone: «الى» is spelled out as letter names)
  let groups = dwords.map((w) => Math.max(1, count(w)));
  let aligned = groups.every((g) => g === 1) ? "one-to-one" : "per-word";
  if (total(groups) !== pwords.length) {
    // each word after the two words before it: count(ctx + word) - count(ctx)
    groups = dwords.map((w, k) => {
      const ctx = dwords.slice(Math.max(0, k - 2), k).join(" ");
      return Math.max(0, count(ctx ? ctx + " " + w : w) - count(ctx));
    });
    aligned = "in-context";
  }
  if (total(groups) !== pwords.length) {
    aligned = "proportional";
    const lens = dwords.map((w) => (w.match(/\p{L}|\p{N}/gu) || []).length || 1);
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
  const out = sentences.map((ps) => ({ wordOf: ps.map((p) => (p === " " ? -1 : -2)), words: [] }));
  let pw = 0, lastS = 0;
  groups.forEach((g, w) => {
    for (let k = 0; k < g && pw < pwords.length; k++, pw++) {
      const [s, a, b] = pwords[pw];
      for (let i = a; i < b; i++) out[s].wordOf[i] = w;
      if (!out[s].words.includes(w)) out[s].words.push(w);
      lastS = s;
    }
    // no phoneme word of its own (espeak merged it into the previous one, e.g. «قَلَمًا... هَلْ» -> qˈalamˌanhˈal):
    // keep it in the same sentence; the engine gives it the timing of the word it was merged into
    if (!out.some((o) => o.words.includes(w))) out[Math.min(lastS, out.length - 1)]?.words.push(w);
  });
  return { sentences: out, words, aligned };
}

// ── Python helpers ───────────────────────────────────────────────────────────
const PY_WS = " \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f\x85\xa0                　";
export function pyStrip(s, chars = PY_WS) {
  let a = 0, b = s.length;
  while (a < b && chars.includes(s[a])) a++;
  while (b > a && chars.includes(s[b - 1])) b--;
  return s.slice(a, b);
}

/** re.split with one capturing group (keeps the separators, like Python) */
function pySplitKeep(s, re) {
  const g = new RegExp(re.source, re.flags.includes("g") ? re.flags : re.flags + "g");
  const out = [];
  let last = 0, m;
  while ((m = g.exec(s))) {
    out.push(s.slice(last, m.index), m[1]);
    last = m.index + m[0].length;
    if (m[0].length === 0) g.lastIndex++;
  }
  out.push(s.slice(last));
  return out;
}
