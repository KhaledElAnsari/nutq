# Kareem Arabic TTS — in the browser (ONNX + onnxruntime-web)

Runs Piper's Arabic voice `ar_JO-kareem-medium` ([rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/tree/main/ar/ar_JO/kareem/medium),
VITS, one male voice, 22,050 Hz) entirely on the user's device. No server. Word timings come from the model's own
per-phoneme durations.

Part of Nutuq: it adds a durations output to the published ONNX, ports Piper's Arabic front end (libtashkeel
diacritizer + espeak-ng) to the browser, checks both against piper-tts in Python, and ships a small engine and test
page. What changed against the original is in [docs/PORT.md](docs/PORT.md).

```
original/   (not in git) the downloaded voice: ar_JO-kareem-medium.onnx (+ .onnx.json), MODEL_CARD
export/     make_kareem_onnx.py       original -> kareem.onnx (+ durations output) + fp16 + all checks
            make_fp16.py              fp32 -> WebGPU-safe fp16
            check_timings.py          do the durations match where the sound is? is there a breath before a sentence?
            make_g2p_corpus.py        reference output of piper-tts 1.8.0 (tashkeel, phonemes, ids) + training lines
            check_g2p.mjs             browser G2P vs piper-tts, character for character
            check_engine.mjs          the browser engine in Node (WASM) vs the exporter's golden values
            run_in_chrome.mjs         drive a page in headless Chrome (WebGPU) and collect its results
espeak/     build.sh, glue.c          espeak-ng (commit 724808c, piper-tts 1.8.0's pin) -> WebAssembly, Arabic data
web/        index.html                the page (Arabic UI): read text, word highlight, self-test, benchmark
            kareem-engine.js          prepare (sentences), model run, peak normalize, word timings
            kareem-g2p.js             tashkeel + espeak -> phonemes -> ids (+ word of each id): port of piper-tts
            kareem-worker.js          runs everything in a Web Worker, caches the model files
            dev/check.html            every backend/precision vs the CPU reference (noise off: exact)
            dev/repeat.html           same text N times per backend: counts broken (NaN/silent/retried) takes
            serve.py                  local server with the headers multi-threaded WASM needs
            model/                    (not in git, on Hugging Face) kareem.onnx (60 MB), kareem_fp16.onnx (31 MB), tashkeel/ (4.6 MB), config + golden tests
            vendor/ort/               onnxruntime-web 1.31.1 (fetched)      vendor/espeak/  espeak-ng.mjs + .wasm (1.5 MB)
listen/     wav files for checking by ear (precision, tashkeel fix, ellipsis pause, undiacritized text)
```

## Run the page

```bash
cd voices/kareem/web
python3 serve.py 8002     # http://localhost:8002/  (8000 is Bayan's, 8001 Nabra's)
```

Open it in **Chrome** (or Safari 26+):

1. Device **WebGPU**, precision **fp16** → «تحميل النموذج» (downloads 37 MB once, then cached in the browser).
2. «اختبار ذاتي» → 6× `g2p OK` and 6× `model OK` (noise off: durations equal Python's; fp32 must match 100%) →
   PASS, then it plays the longest test sentence.
3. Type text, diacritized or not (it is diacritized automatically, keeping the marks you typed) → «استمع». Each
   sentence plays as soon as it is ready; the current word is highlighted. «قياس السرعة» prints the speed.
4. On a new GPU or browser, open `dev/check.html` once: it compares every backend with the CPU.

## Use it from an app

```js
import * as ort from "./vendor/ort/ort.webgpu.min.mjs";
import { KareemEngine } from "./kareem-engine.js";
const e = new KareemEngine(ort);
await e.load({ baseUrl: "./model/", device: "webgpu", precision: "fp16" });
const { audio, words } = await e.synthesize("السَّلَامُ عَلَيْكُمْ. كَيْفَ حَالُكَ؟");  // 22,050 Hz, words: [{text, start, end}]
// streaming: const { sentences } = await e.prepare(text); for (const s of sentences) await e.synthesize(s);
// sentences are joined with 0.2 s of silence: e.synthesize(text, { sentenceGap: 0 }) for none (as Piper), or any seconds
```

## Re-export (only needed if the voice changes)

```bash
conda create -y -n kareem -c conda-forge python=3.11 && conda activate kareem
pip install piper-tts==1.8.0 onnx onnxruntime onnxconverter-common soundfile librosa
cd voices/kareem/export
python make_kareem_onnx.py --fp16           # must end with ALL CHECKS PASSED
python check_timings.py                     # must end with ALL TIMING CHECKS PASSED
python make_g2p_corpus.py --train 3000 && node check_g2p.mjs && node check_engine.mjs fp32 && node check_engine.mjs fp16
```

espeak-ng WASM (only if rebuilding): `brew install emscripten cmake && espeak/build.sh`.

## Speed (M4 Pro, Chrome 157, measured through the page)

| backend | precision | RTF | 1.4 s / 4.9 s / 6.1 s / 7.4 s of audio | download |
|---|---|---|---|---|
| WebGPU | fp16 | **0.0097** | 36 / 47 / 52 / 57 ms | 31 MB |
| WebGPU | fp32 | 0.011 | 35 / 53 / 61 / 67 ms | 60 MB |
| WASM, 4 threads | fp16 / fp32 | 0.034 | 50 / 161 / 206 / 244 ms | 31 / 60 MB |

Plus 4.6 MB for the diacritizer and 1.5 MB for espeak-ng. Tashkeel + G2P: 1.5–4 ms per sentence.
For comparison on the same machine: Nabra WebGPU fp16 RTF 0.066, Bayan ≈ 0.95.

## What's exact and what isn't

- **G2P:** identical to piper-tts 1.8.0, including its diacritizer: tashkeel output, phonemes and ids match on
  46/46 test sentences, 244/244 single words and **all 2,284 training transcripts**. The training-time phonemizer
  (piper-phonemize 1.1.0, run in Docker) gives the same phonemes on all 2,284 transcripts, so the browser feeds
  the model exactly what it was trained on.
- **Model:** the published graph plus one extra output (durations). With noise off, waveform bit-identical to the
  original on CPU; in the browser, WebGPU fp32 and WASM fp32 give durations identical to Python and spectral
  distance 0.0000 from each other.
- **fp16:** durations identical except, now and then, one phoneme by one frame (11.6 ms); voicing and pitch the
  same as the CPU (median 0 cents). On WebGPU the fine spectral detail moves more than on WASM, but **fp16 and
  fp32 sound the same** (Khaled, by ear, `listen/s6_*.wav`), so fp16 is the default.
- **Fixes on top of Piper** (on by default, off = exact Piper): diacritizer marks on letters only (Piper reads
  «...» as "fatha", «!!» as "sukūn", «— بَدَأَ» as "abadaʔa"); a pause at «...» (espeak ignores it and runs the
  words together). See docs/PORT.md.

Licences: voice MIT (piper-voices); training data licence unstated; libtashkeel MIT; piper-tts (whose code
kareem-g2p.js ports) and espeak-ng are GPL-3.0 (see ../../NOTICE.md).
