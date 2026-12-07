# Nabra Arabic TTS — in the browser (ONNX + onnxruntime-web)

Runs `oddadmix/Nabra-82M-v0.1` (Kokoro-82M fine-tuned for MSA Arabic, voice `af_msa`) entirely on the user's
device. No server. Word timings come from the model's own per-phoneme durations.

Part of Nutuq: it ports the model to ONNX, ports the Arabic text-to-phoneme front end to the browser
(espeak-ng as WebAssembly), checks both against the original Python pipeline, and ships a small engine and test
page. What changed against the original is in [docs/PORT.md](docs/PORT.md).

```
original/   (not in git) the downloaded model: kokoro_arabic.pth, af_msa.pt, config.json, model card (README.md)
export/     export_nabra_onnx.py      .pth -> ONNX (fp32 + fp16) + all checks vs PyTorch
            make_fp16.py              fp32 -> WebGPU-safe fp16
            check_timings.py          do the durations match where the sound is?
            make_g2p_corpus.py        reference phonemes from the Python pipeline
            check_g2p.mjs             browser G2P vs Python, character for character
            check_engine.mjs          the browser engine in Node (WASM) vs the exporter's golden values
            run_in_chrome.mjs         drive a page in headless Chrome (WebGPU) and collect its results
            arabic_g2p.py             the reference G2P, copied from the HF demo Space (unchanged)
tools/      diagnose_decoder.py       where ONNX and PyTorch differ, and how sensitive PyTorch itself is
            debug_nan_graph.py        marks every node output of the fp16 graph, for web/dev/nan-debug.html
espeak/     build.sh, glue.c          espeak-ng 1.52.0 -> WebAssembly, Arabic data only (+ en_dict)
web/        index.html                the page (Arabic UI): read text, word highlight, self-test, benchmark
            nabra-engine.js           sentence split, tokenizer, model run, word timings
            nabra-g2p.js              text -> phonemes (+ word of each phoneme), exact port of the Python chain
            nabra-worker.js           runs everything in a Web Worker, caches the model files
            dev/check.html            every backend/precision vs the CPU reference
            dev/repeat.html           same sentence N times per backend: counts broken (NaN/silent) takes
            serve.py                  local server with the headers multi-threaded WASM needs
            model/                    (not in git, on Hugging Face) nabra.onnx (310 MB), nabra_fp16.onnx (156 MB), voice, config + golden tests
            vendor/ort/               onnxruntime-web 1.31.1 (fetched)      vendor/espeak/  espeak-ng.mjs + .wasm (1.5 MB)
listen/     wav files for checking by ear (fp16 vs fp32, ع/ح vocab)
```

## Run the page

```bash
cd voices/nabra/web
python3 serve.py 8001     # http://localhost:8001/  (8000 is Bayan's)
```

Open it in **Chrome** (or Safari 26+):

1. Device **WebGPU**, precision **fp16** → «تحميل النموذج» (downloads 156 MB once, then cached in the browser).
2. «اختبار ذاتي» → 6× `g2p OK` and 6× `model OK` (durations equal Python's; fp32 must match 100%) → PASS,
   then it plays the longest test sentence.
3. Type **diacritized** text → «استمع». Each sentence plays as soon as it is ready; the current word is
   highlighted. «قياس السرعة» prints the speed (RTF = generation time ÷ audio length; below 1 = faster than
   real time).
4. On a new GPU or browser, open `dev/check.html` once: it compares every backend with the CPU.

## Re-export (only needed if the model changes)

```bash
conda create -y -n nabra -c conda-forge python=3.12 && conda activate nabra
pip install torch "git+https://github.com/Oddadmix/kokoro/" "misaki[en]>=0.9.4" "phonemizer-fork>=3.3.2" \
            soundfile numpy onnx onnxruntime onnxscript onnxconverter-common librosa
cd voices/nabra/export
python export_nabra_onnx.py --fp16          # must end with ALL CHECKS PASSED
python check_timings.py                     # must end with ALL TIMING CHECKS PASSED
python make_g2p_corpus.py && node check_g2p.mjs && node check_engine.mjs fp32
```

espeak-ng WASM (only if rebuilding): `brew install emscripten cmake && espeak/build.sh`.

## Speed (M4 Pro, Chrome 157, measured through the page)

| backend | precision | RTF | 5.4 s of audio | download |
|---|---|---|---|---|
| WebGPU | fp16 | **0.066** | 335 ms | 156 MB |
| WebGPU | fp32 | 0.108 | 565 ms | 310 MB |
| WASM, 4 threads | fp16 / fp32 | 0.40 | 2.2 s | 156 / 310 MB |

Text → phonemes takes under 1 ms per sentence. For comparison, Bayan on the same machine: RTF ≈ 0.95.

## Silence between sentences

The engine reads one sentence at a time. Played or joined one after another, sentences get 0.2 s of silence between
them: `SENTENCE_GAP` and `joinSentences(parts, sampleRate, gap)` in `web/nabra-engine.js`. The page has a field for it
(«الصمت بين الجمل», 0 = back to back), used for playback and the WAV download.

## What's exact and what isn't

- **G2P:** identical to the Python pipeline (51/51 sentences, 240/240 words), same espeak-ng version and data
  files. Not ported: the camel-tools diacritizer. Give diacritized text (for text that already has tashkeel the
  demo skips it too).
- **Durations (= word timings):** identical to PyTorch in fp32 on every backend. fp16 can flip one rounding now
  and then (1 of 114 tokens on WASM, none on WebGPU in the tests).
- **Waveform:** not sample-identical, and never can be: the model adds random noise in its sine source, and its
  phase sums to thousands of radians, so float rounding alone moves samples (PyTorch moves as much when F0 is
  scaled by 1+1e-6). Spectra match PyTorch as closely as two PyTorch runs match each other (fp32).
- **ع / ح:** the published `config.json` has no slots for them; the model card's own code adds `ʕ→7, ħ→8`, and
  the weights show both slots were trained. The port uses them (default). The HF demo Space misses that line and
  drops ع and ح; the page can reproduce that for comparison.
- **Long text** is split into sentences (and, over 510 phonemes, into clauses), each spoken independently.

Model licence: Apache-2.0 (Nabra, Kokoro). espeak-ng is GPL-3.0-or-later (see ../../NOTICE.md).
