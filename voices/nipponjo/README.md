# nipponjo Arabic TTS — in the browser (ONNX + onnxruntime-web)

Runs nipponjo's Arabic voices from [`tts_arabic`](https://github.com/nipponjo/tts_arabic) (Mixer-TTS-128 acoustic
model + Vocos 22 kHz vocoder, several speakers, 22,050 Hz) on the user's device. No server. Word timings come from
the model's own per-token durations.

What changed against nipponjo's original is in [docs/PORT.md](docs/PORT.md).

```
original/   (not in git) nipponjo's published files, unchanged: mixer128.onnx (14 MB), vocos22.onnx (59 MB)
model/      (not in git, on Hugging Face) mixer128_dur.onnx   mixer128 + a `durations` output (same weights, same mel output)
            mixer128_dur_fp16.onnx, vocos22_fp16.onnx   fp16 versions (9 + 30 MB), WebGPU-safe
export/     patch-durations.py        original/mixer128.onnx -> model/mixer128_dur.onnx, then checks it
            make_fp16.py              both graphs -> fp16 (WebGPU-safe), then fp16 vs fp32 on 40 sentences
            make-config.py            model/nipponjo_config.json: settings + golden values from a Python run
            gen-phonetiser-golden.py  reference output of nipponjo's Python text front end (40 sentences)
            check_engine.mjs          the browser engine in Node (WASM) vs the golden values
frontend/   JavaScript port of nipponjo's text front end (Arabic -> Buckwalter -> phonemes -> token ids)
            buckwalter.js  phonetise.js  symbols.js  tokenize.js   the port
            prepare-text.js           added step: punctuation mapping, drop text outside the Arabic block
            tokenize.test.js          the port vs fixtures/phonetiser-golden.json (node --test)
web/        nipponjo-engine.js        text -> tokens, model + vocoder run, peak normalize, word timings
```

The vocoder is used as published. The engine loads `mixer128_dur.onnx`, `vocos22.onnx` and `nipponjo_config.json`
from one folder (on Hugging Face: `nutuq-tts/tts-arabic-nipponjo-ONNX`, `onnx/`).

## Use it from an app

```js
import * as ort from "onnxruntime-web/webgpu";
import { NipponjoEngine } from "./web/nipponjo-engine.js";
const e = new NipponjoEngine(ort);
await e.load({ baseUrl: "https://huggingface.co/nutuq-tts/tts-arabic-nipponjo-ONNX/resolve/main/onnx/", device: "wasm" });
const { audio, words } = await e.synthesize("اَلسَّلامُ عَلَيكُم.", { speaker: 0 });  // 22,050 Hz, words: [{text, start, end}]
```

Or through the `nutuq` package, which runs it in a worker: see [../../packages/nutuq](../../packages/nutuq).

## Check the port

```bash
node --test frontend/tokenize.test.js            # front end vs Python: 40 sentences
python3 -I export/make_fp16.py                   # fp16 versions; ends with ALL FP16 CHECKS PASSED
python3 -I export/make-config.py                 # needs model/mixer128_dur.onnx and vocos22.onnx (model/ or original/)
node export/check_engine.mjs fp32                # engine vs Python: ids, durations, length, rms; word timings
node export/check_engine.mjs fp16                # the same with the fp16 files (durations within 1 frame)
```

`check_engine.mjs` needs onnxruntime-web 1.31.1 in `web/vendor/ort/` (`../../tools/fetch-ort.sh voices/nipponjo/web`).
On an M4 Pro in Node (WASM, one thread) the engine runs at RTF ≈ 0.06.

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

Unlike the Bayan, Nabra and Kareem folders, there is no test page of its own (the demo in `../../demo` plays it),
or `listen/` folder.

## Licence

nipponjo's models and text front end (adapted from Nawar Halabi's Arabic-Phonetiser) are non-commercial
(CC BY-NC 4.0). The JavaScript port in `frontend/` follows that licence; `web/nipponjo-engine.js` and the export
scripts are Nutuq's own code (Apache-2.0).
