---
license: cc-by-nc-4.0
language:
  - ar
pipeline_tag: text-to-speech
library_name: onnx
base_model: nipponjo/tts-arabic-onnx
tags:
  - text-to-speech
  - arabic
  - mixer-tts
  - vocos
  - onnx
  - onnxruntime-web
  - webgpu
  - browser
  - nutuq
---

# nipponjo Arabic TTS (Mixer-TTS + Vocos), for the browser (ONNX)

**▶ Try it live at [nutuq.khaledelansari.com](https://nutuq.khaledelansari.com/?utm_source=hf_model)**

nipponjo's Arabic TTS from [tts_arabic](https://github.com/nipponjo/tts_arabic) (Mixer-TTS-128 acoustic model + Vocos
22 kHz vocoder, four speakers, 22,050 Hz), ready to run in the browser on the user's device with onnxruntime-web.
Part of [Nutuq](https://nutuq.khaledelansari.com), Arabic text-to-speech in the browser with word timings.

**Non-commercial use only** (CC BY-NC 4.0, as the original).

The weights are nipponjo's, unchanged. The acoustic model gets one extra output, `durations` (frames per token), which
gives word timings; its mel output is identical to the stock model's. The text front end is ported to JavaScript and
gives the same token ids as the Python original.

## At a glance

| | Original (`tts_arabic`, Python) | This port |
|---|---|---|
| Runs | Python (onnxruntime or PyTorch) | Any modern browser, on device |
| Speed (Apple M4 Pro, Chrome) | — | WASM: **about 45× faster than real time** (RTF 0.02); WebGPU: RTF 0.07 |
| Files | `mixer128.onnx` (14 MB) + `vocos22.onnx` (59 MB) | same files; `mixer128_dur.onnx` replaces `mixer128.onnx` (+95 bytes); fp16 versions 39 MB in total |
| Audio | — | **identical**: mel output equal to the stock model (max difference 0) |
| Word timings | none | **per word, from the model's own frame counts** |
| Text to token ids | Python `text/` package | **JavaScript port, identical ids** on 40 test sentences |
| Latin letters and ASCII symbols | read as Buckwalter («MIT» → ط) | **dropped, silent** |
| Arabic punctuation «، ؛ ؟ :» | not known to the tokenizer | **mapped to pauses** |

## Files

| File | What |
|---|---|
| `onnx/mixer128_dur.onnx` | Mixer-TTS-128 + a `durations` output (same weights) |
| `onnx/vocos22.onnx` | Vocos 22 kHz vocoder, as published |
| `onnx/mixer128_dur_fp16.onnx`, `onnx/vocos22_fp16.onnx` | fp16, WebGPU-safe (durations and the inverse STFT kept in fp32); 39 MB in total, the default |
| `onnx/nipponjo_config.json` | sample rate, speakers, inference defaults, golden test values |
| `export/` | the durations patch, the fp16 converter, the config generator and the checks against Python |

## Use it

With the [`nutuq`](https://www.npmjs.com/package/nutuq) npm package (runs in a Web Worker, loads the files from this repo):

```js
import { createVoice } from "nutuq";
const voice = await createVoice("nipponjo");
const { audio, sampleRate, words } = await voice.synthesize("اَلسَّلامُ عَلَيكُم يَا صَدِيقِي.", { speaker: 0 });
// audio: Float32Array at 22,050 Hz; words: [{ text, start, end }] in seconds; speaker: 0-3
```

The engine on its own (`NipponjoEngine`, with the text front end) is in
[`voices/nipponjo`](https://github.com/KhaledElAnsari/nutuq/tree/main/voices/nipponjo) on GitHub.

## Re-run the export

```bash
pip install onnx onnxruntime numpy
cd voices/nipponjo         # in a clone of github.com/KhaledElAnsari/nutuq; nipponjo's files in original/
python3 -I export/patch-durations.py original/mixer128.onnx model/mixer128_dur.onnx   # byte-identical to the file here
python3 -I export/make_fp16.py                                                        # fp16 versions + checks
python3 -I export/make-config.py                                                      # config + golden values
```

Details, and every check against the original, are in the
[port notes](https://github.com/KhaledElAnsari/nutuq/blob/main/voices/nipponjo/docs/PORT.md).

## Licence and credits

- Models and text front end: [nipponjo/tts_arabic](https://github.com/nipponjo/tts_arabic)
  ([nipponjo/tts-arabic-onnx](https://huggingface.co/nipponjo/tts-arabic-onnx)), CC BY-NC 4.0. The front end is
  adapted from Nawar Halabi's Arabic-Phonetiser. The JavaScript port of the front end keeps that licence.
- Nutuq's own code (engine, export scripts) is Apache-2.0
  ([NOTICE](https://github.com/KhaledElAnsari/nutuq/blob/main/NOTICE.md)).
