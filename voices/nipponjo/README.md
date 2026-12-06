# nipponjo Arabic TTS — in the browser (ONNX + onnxruntime-web)

Runs nipponjo's Arabic voices from [`tts_arabic`](https://github.com/nipponjo/tts_arabic) (Mixer-TTS-128 acoustic
model + Vocos 22 kHz vocoder, several speakers, 22,050 Hz) on the user's device. No server. Word timings come from
the model's own per-token durations.

What changed against nipponjo's original is in [docs/PORT.md](docs/PORT.md).

```
original/   (not in git) nipponjo's published files, unchanged: mixer128.onnx (14 MB), vocos22.onnx (59 MB)
model/      (not in git, on Hugging Face) mixer128_dur.onnx   mixer128 + a `durations` output (same weights, same mel output)
export/     patch-durations.py        original/mixer128.onnx -> model/mixer128_dur.onnx, then checks it
            gen-phonetiser-golden.py  reference output of nipponjo's Python text front end (40 sentences)
frontend/   TypeScript port of nipponjo's text front end (Arabic -> Buckwalter -> phonemes -> token ids)
            buckwalter.ts  phonetise.ts  symbols.ts  tokenize.ts   the port
            prepare-text.ts           added step: punctuation mapping, drop text outside the Arabic block
            tokenize.spec.ts          the port vs fixtures/phonetiser-golden.json (vitest)
```

The vocoder is used as published, so it lives only in `original/`. A runtime needs
`model/mixer128_dur.onnx` + `original/vocos22.onnx`.

## Rebuild the patched model

```bash
pip install onnx onnxruntime numpy
python3 -I export/patch-durations.py original/mixer128.onnx model/mixer128_dur.onnx
# ok: 6 tokens, 30 frames = mel length
```

The output is byte-identical to the `model/mixer128_dur.onnx` in this folder (checked 2026-12-06).

## Regenerate the phonetiser golden file

```bash
python3 -I export/gen-phonetiser-golden.py <path to tts_arabic/tts_arabic> > frontend/fixtures/phonetiser-golden.json
```

Needs only the Python standard library: it imports `tts_arabic`'s `text` package, not the models.

## Not here yet

Unlike the Bayan, Nabra and Kareem folders, there is no plain-JS engine, test page, fp16 variant or `listen/` folder.

## Licence

nipponjo's models and text front end (adapted from Nawar Halabi's Arabic-Phonetiser) are non-commercial
(CC BY-NC 4.0).
