# Bayan Arabic TTS — in the browser (ONNX + onnxruntime-web)

Runs `anwar-dev/Bayan-Arabic-TTS-v1.0` (voice «مراد») entirely on the user's device. No server.

Part of Nutuq: it ports the model to ONNX for the browser, checks the port against the original, and ships a
small engine and test page. What changed against the original is in [docs/PORT.md](docs/PORT.md).

```
export/   export_bayan_onnx.py         .nemo  ->  ONNX files (run once, on your Mac)
          compare_nemo_onnx.py         ONNX vs NeMo, graph by graph
tools/    selftest_random_weights.py   checks the exporter without the real weights
          diagnose_weights.py          debugging aid for the weight loading
web/      index.html                   the page (Arabic UI)
          bayan-engine.js              generation loop, tokenizer, attention prior (JS twin of NeMo's do_tts)
          bayan-worker.js              runs the model in a Web Worker, caches the model files
          serve.py                     local server with the headers multi-threaded WASM needs
          vendor/ort/                  onnxruntime-web 1.31.1 (fetched, not in git)
          dev/gpu-check.html           compares WebGPU and CPU outputs
```

## 1. Set up Python on your Mac (once, ~15 min)

NeMo needs `pynini`, which pip can't install on macOS. conda-forge can.

```bash
brew install miniforge            # skip if you already have conda
conda init zsh && exec zsh        # once, so `conda activate` works

conda create -y -n bayan -c conda-forge python=3.12 pynini=2.1.6
conda activate bayan
pip install "nemo_toolkit[tts]==3.0.0" onnx onnxruntime onnxscript onnxconverter-common
```

## 2. Export (once, ~10 min)

```bash
cd voices/bayan/export
python export_bayan_onnx.py --nemo ~/Downloads/Bayan-Arabic-TTS-v1.0.nemo --out ../web/model --fp16
```

- The first run downloads the audio codec (`nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps`) from Hugging Face by itself.
- It prints `[OK]` / `[FAIL]` for ~30 checks (every graph against the original NeMo model) and must end with
  **`ALL CHECKS PASSED`**. If it doesn't, send me the last 40 lines.
- Add `--q4` for an extra 4-bit variant (smaller, experimental: it can change the voice).

## 3. Run the page

```bash
cd ../web
python3 serve.py          # http://localhost:8000/
```

Open it in **Chrome** (or Safari 26+), then:

1. Device **WebGPU**, precision **fp16** → «تحميل النموذج». The first load downloads ~708 MB from your own
   machine and caches it in the browser; later loads are fast. (On a new GPU, run `dev/fp16-check.html` once:
   it checks every part in fp16 on that GPU and saves the result for precision **auto**.)
2. «اختبار ذاتي» → should show 5× `tokenizer OK` and, for fp32, `golden codes: 192/192 identical`. With fp16 the
   codes differ (often from frame 0: sampling turns tiny logit differences into different codes) — judge fp16 by
   «end of speech found», a length of about 3.6 s, and by listening.
3. Type text → «استمع». Each sentence plays as soon as it's ready. The line under the text shows RTF
   (generation time ÷ audio length; below 1 = faster than real time) and the time per step.

Diacritized (مشكول) text sounds much better — that's how the voice was trained.

## Silence between sentences

The engine reads one sentence at a time. Played or joined one after another, sentences get 0.2 s of silence between
them: `SENTENCE_GAP` and `joinSentences(parts, sampleRate, gap)` in `web/bayan-engine.js`. The page has a field for it
(«الصمت بين الجمل», 0 = back to back), used for playback and the WAV download.

## What's exact and what isn't

- Same math as NeMo: tokenizer, text encoder, decoder, local transformer, sampling rules, attention prior,
  EOS rules, codec. Verified to ~1e-6 against NeMo in the exporter.
- One deliberate difference: the browser keeps a KV cache (NeMo's `do_tts` recomputes the whole sequence
  every step, far too slow for a browser). The attention prior therefore only affects the newest step, exactly
  like NeMo's own cached path (`infer_batch` with `use_kv_cache_for_inference`).
- Long text is read one sentence per take (a sentence over 180 letters is split at clauses, then words), each
  generated independently; NeMo's do_tts carries a
  little text history across chunks instead.
- Random sampling uses a seeded PRNG + inverse-CDF instead of `torch.multinomial`: same distribution, different
  random numbers.

## Speed (measured so far)

- CPU/WASM on a 2-core cloud VM: ~0.8 s per step (a step = 2 frames ≈ 93 ms of audio) → ~9× slower than real
  time. Your Mac's CPU will be faster but probably still not real time.
- WebGPU on an M4 Pro (Chrome): RTF ≈ 0.95 (just faster than real time) for fp32 and fp16 alike — per step
  ~17 ms decoder + ~40 ms local transformer on WebGPU; the codec runs on WASM (~3 s per 9 s of audio) because
  on WebGPU it outputs a buzz. fp16 halves the download, not the time.
- 4-bit (q4) is *slower* than fp32 on WASM in onnxruntime-web 1.31 and drifts ~13% — use fp16.

Model licence type: NVIDIA Open Model License (from the base MagpieTTS model).
