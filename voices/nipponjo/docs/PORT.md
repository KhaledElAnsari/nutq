# nipponjo (Mixer-TTS + Vocos) in the browser — what we changed, fixed and added

This is a browser port of nipponjo's Arabic TTS from [`tts_arabic`](https://github.com/nipponjo/tts_arabic)
(ONNX files also on Hugging Face as `nipponjo/tts-arabic-onnx`): the Mixer-TTS-128 acoustic model and the Vocos
22 kHz vocoder, several speakers, 22,050 Hz. Everything runs on the user's device with onnxruntime-web on WASM or
WebGPU. There is no server.

The weights are unchanged; the acoustic model gets one extra output. The rest is the text front end ported to JavaScript, one
added text-cleanup step, and word timings.

---

## At a glance

| | Original (`tts_arabic`, Python) | This port |
|---|---|---|
| Runs | Python (onnxruntime or PyTorch) | Any modern browser, on device |
| Files | `mixer128.onnx` (14 MB) + `vocos22.onnx` (59 MB) | same files; `mixer128_dur.onnx` replaces `mixer128.onnx` (+95 bytes); fp16 versions 39 MB in total |
| Audio | — | **identical**: mel output equal to the stock model (max difference 0) |
| Word timings | none | **per word, from the model's own frame counts** |
| Text to token ids | Python `text/` package | **JavaScript port, identical ids** on 40 test sentences |
| Latin letters and ASCII symbols | read as Buckwalter («MIT» → ط) | **dropped, silent** |
| Arabic punctuation «، ؛ ؟ :» | not known to the tokenizer | **mapped to pauses** |
| Unknown token | `KeyError` | dropped, with a warning |

---

## 1. Added

### Durations output (`model/mixer128_dur.onnx`)
The model already computes how many mel frames each input token lasts: it uses them to stretch the tokens before
decoding. The stock export doesn't return them. `export/patch-durations.py` adds one `Identity` node that exposes
that tensor (`/Cast_4_output_0`, int64 `[batch, token]`) as a second output named `durations`. Nothing else in the
graph changes.

- `mel_spec` is identical to the stock model's: max difference 0 on 10 test sentences × speakers 0–3.
- The frame counts always add up to the mel length.
- The script rebuilds the file in this folder byte for byte from `original/mixer128.onnx`.

### fp16 versions (`export/make_fp16.py`)
`mixer128_dur_fp16.onnx` (9 MB) and `vocos22_fp16.onnx` (30 MB): half the download. fp16 weights and math, fp32
inputs and outputs, made safe for WebGPU the same way as Kareem's and Nabra's. Kept in fp32: the duration predictor
and the step that turns its output into frames (the word timings), the vocoder's inverse STFT (Exp, Cos, Sin,
ConvTranspose), and every operation whose values leave the fp16 range on real sentences.

- Durations: 1,137 of 1,141 tokens identical to fp32 on the 40 golden sentences, the others 1 frame (11.6 ms) off.
- Sound: 0.13 dB mean spectral distance from fp32 (60 dB floor); the vocoder alone adds 0.02 dB. The largest
  differences (up to 1.1 dB) are the sentences where one sound moved by a frame.
- In the browser engine (Node, WASM): 194 of 195 durations identical to Python's fp32, rms within 1%.

### Word timings
One frame = 256 samples = 11.6 ms. The runtime does not hard-code that: it uses
audio samples ÷ total frames ÷ 22,050, which comes out at 256.

- The phonetiser ends every word with a separator token (`_+_`), so each separator group is one word.
- A word runs from its first sounding token to its last, so the pause after a word or comma belongs to no word.
- A punctuation-only word joins the word before it, as the phonetiser does. A word with nothing readable (Latin,
  symbols) gets a zero-length timing where it falls.
- If the number of groups and the number of readable words differ, the audio plays without timings and a warning
  says why.
- The speed (`pace`) is already part of the durations, so timings stay correct at every speed.

Code: `wordTimings()` in `web/nipponjo-engine.js`.

### Text front end in JavaScript (`frontend/`)
A port of `tts_arabic/text/` (`phonetise_buckwalter.py`, `__init__.py`, `symbols.py`): Arabic → Buckwalter →
phonemes → model tokens → ids. Checked against the Python original on 40 sentences (diacritized and not, Quranic
text, shadda, hamza forms, tanween, loanwords with /v/, double spaces, tatweel): transliteration, phonemes, tokens
and ids are all equal. The golden file is `frontend/fixtures/phonetiser-golden.json`, made by
`export/gen-phonetiser-golden.py`, and `tokenize.test.js` runs the comparison. (The port was first written in
TypeScript; the JavaScript files are that code with the types removed.)

The port keeps the original's quirks on purpose, because the model was trained on their output:

- `r` resets emphasis. The original meant to exempt `['r', 'l']`, but an accidental string concatenation turned
  the list into a single odd string.
- A shadda on a phone with several choices duplicates the choice list.
- Empty words from double spaces add an extra word separator.
- Only the first pronunciation is used.

The symbol table is nipponjo's, unchanged (`v`, for loanwords such as «فيديو», is nipponjo's own). Unlike Nabra
and Kareem, there are no pronunciation fixes: nothing was changed after listening.

### Runtime (`web/nipponjo-engine.js`)
The inputs and defaults follow `tts_arabic/models/tts_models.py`:

- Acoustic model: `token_ids` (int64 `[1, T]`), `pace` (float32; above 1 is faster), `speaker` (int32), `pitch_mul`
  (1), `pitch_add` (0) → `mel_spec` `[1, 80, frames]` + `durations`.
- Vocoder: `mel_spec` + `denoise` (0.005, the Python default) → `[1, samples]` at 22,050 Hz.
- Output is peak-normalized to 0.9 with the same 1e-5 epsilon as the Python package.
- These values come from `tts_models.py` and were not tuned.
- One model call per sentence (split at . ! ? ؟ … and line breaks), like the other voices, so the first sentence
  plays sooner on long texts and sentences get the same 0.2 s of silence between them (`sentenceGap`). The model
  still makes its own pause at a full stop.
- Feeds the model doesn't declare are left out, so variants without pitch controls still run.
- The two sessions are created one after the other, not in parallel: two WebGPU session builds at once compete
  for shader compilation.

---

## 2. Fixed: text the original front end mishandles (`frontend/prepare-text.js`)

Runs before the phonetiser. Not part of nipponjo's code.

### Latin letters and ASCII symbols were read as Arabic
The phonetiser reads ASCII as Buckwalter transliteration. A pasted «MIT» came out as `T` (ط), and `$`, `*`, `<`
would be read as ش, ذ, إ. The step drops every character outside the Arabic block (U+0600–U+06FF) except whitespace
and `. , ? !`. Arabic-Indic digits pass through but make no sound unless numbers are first turned into words.
Arabic presentation forms (U+FB50–FEFF, found in text copied from some PDFs) are dropped too.

### Arabic punctuation made no pause
The tokenizer knows only `. , ? !`. The step maps «،» and «؛» and «:» to `,`, and «؟» to `?`, so they become
pauses. It also removes tatweel (ـ) and collapses spaces.

### Not changed, on purpose
No Unicode NFKC normalization: it moves shadda after fatha, and the phonetiser depends on the original order.

---

## 3. How the port was checked

- **Text front end vs Python:** 40 sentences, with transliteration, phonemes, tokens and ids all equal.
- **Patched model vs the stock one:** the mel output is identical, and the file rebuilds byte for byte (see
  section 1).
- **Engine vs Python:** `export/check_engine.mjs` runs the browser engine in Node (onnxruntime-web, WASM) on 6
  sentences, speakers 0–3: ids, durations and length identical to onnxruntime in Python, rms equal to 4 digits.
- **Word timings:** in Chromium, all 10 words of a demo sentence lit up in order. No by-ear check of timing
  accuracy is written down.

---

## 4. Not done yet

- No test page of its own or by-ear `listen/` files, as the other ports have. The fp16 versions have not been
  compared by ear yet.
- No speed or quality measurements in the browser (in Node, WASM, one thread: RTF ≈ 0.06 on an M4 Pro). An earlier measurement found Mixer-TTS + Vocos faster on the CPU
  (WASM) than on WebGPU on an Apple M3 Pro.
- No diacritizer: undiacritized text is read, but the phonetiser has to guess the vowels.
