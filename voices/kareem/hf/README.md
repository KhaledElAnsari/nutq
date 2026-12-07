---
license: mit
language:
  - ar
pipeline_tag: text-to-speech
library_name: onnx
base_model: rhasspy/piper-voices
tags:
  - text-to-speech
  - arabic
  - piper
  - vits
  - onnx
  - onnxruntime-web
  - webgpu
  - browser
  - nutuq
---

# Piper ar_JO-kareem-medium, for the browser (ONNX)

**▶ Try it live at [nutuq.khaledelansari.com](https://nutuq.khaledelansari.com/?utm_source=hf_model)**

Piper's Arabic voice `ar_JO-kareem-medium` from
[rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/tree/main/ar/ar_JO/kareem/medium) (VITS, one male
voice, 22,050 Hz), ready to run in the browser on the user's device with onnxruntime-web. Part of
[Nutuq](https://nutuq.khaledelansari.com), Arabic text-to-speech in the browser with word timings.

The weights are Piper's, unchanged. The graph gets one extra output, `durations` (frames per phoneme), which gives
word timings. Piper's Arabic front end (libtashkeel diacritizer + espeak-ng) runs in the browser too, and gives the
same phonemes as piper-tts 1.8.0.

## At a glance

| | Original (piper-tts, Python) | This port |
|---|---|---|
| Runs | Python | Any modern browser, on device |
| Speed (Apple M4 Pro, Chrome) | — | WebGPU: **about 100× faster than real time** (RTF 0.010); WASM: 30× |
| Download | 63 MB | 60 MB (fp32) or 31 MB (fp16), plus 6 MB for the diacritizer and espeak-ng; cached after the first load |
| Word timings | phoneme alignments, opt-in | **per word, from the model's own durations; pause edges median 0 ms off** |
| Text to phonemes | — | **identical to piper-tts**, and to the phonemizer the voice was trained with |
| Undiacritized text | diacritized automatically | **same diacritizer, in the browser** |
| «...» read as "fatha", «!!» as "sukūn" | yes | **fixed** |
| No pause at «...», words run together | yes | **fixed** |

## Files

| File | What |
|---|---|
| `onnx/kareem.onnx` | fp32: Piper's graph + a `durations` output |
| `onnx/kareem_fp16.onnx` | fp16, WebGPU-safe (some nodes kept in fp32); sounds the same as fp32 |
| `onnx/kareem_config.json` | phoneme ids, sample rate, inference defaults, golden test values |
| `onnx/tashkeel/` | libtashkeel diacritizer (ONNX) and its id maps |
| `export/` | the scripts that make these files from the original voice, and the checks against piper-tts |

## Use it

With the [`nutuq`](https://www.npmjs.com/package/nutuq) npm package (runs in a Web Worker, loads the files from this repo):

```js
import { createVoice } from "nutuq";
const voice = await createVoice("kareem");
const { audio, sampleRate, words } = await voice.synthesize("السَّلَامُ عَلَيْكُمْ. كَيْفَ حَالُكَ؟");
// audio: Float32Array at 22,050 Hz; words: [{ text, start, end }] in seconds
```

The engine on its own (`KareemEngine`, with the G2P and the espeak-ng WebAssembly module) is in
[`voices/kareem/web`](https://github.com/KhaledElAnsari/nutuq/tree/main/voices/kareem/web) on GitHub.

## Re-run the export

```bash
conda create -y -n kareem -c conda-forge python=3.11 && conda activate kareem
pip install piper-tts==1.8.0 onnx onnxruntime onnxconverter-common soundfile librosa
cd voices/kareem/export          # in a clone of github.com/KhaledElAnsari/nutuq
python make_kareem_onnx.py --fp16           # must end with ALL CHECKS PASSED
python check_timings.py                     # must end with ALL TIMING CHECKS PASSED
```

Details, and every check against the original, are in the
[port notes](https://github.com/KhaledElAnsari/nutuq/blob/main/voices/kareem/docs/PORT.md).

## Licence and credits

- Voice: `ar_JO-kareem-medium` from [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices), MIT.
  Trained on the [arabicttstrain](https://github.com/AliMokhammad/arabicttstrain/) dataset, fine-tuned from Piper's
  US English lessac voice. The dataset's licence is not stated; see its page.
- Diacritizer: [libtashkeel](https://github.com/mush42/libtashkeel), MIT.
- The browser G2P is a port of [piper-tts](https://github.com/OHF-Voice/piper1-gpl) and uses
  [espeak-ng](https://github.com/espeak-ng/espeak-ng); both are GPL-3.0, and so is that code. The rest of Nutuq is
  Apache-2.0 ([NOTICE](https://github.com/KhaledElAnsari/nutuq/blob/main/NOTICE.md)).
