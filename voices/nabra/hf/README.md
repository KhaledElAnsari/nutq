---
license: apache-2.0
language:
  - ar
pipeline_tag: text-to-speech
library_name: onnx
base_model: oddadmix/Nabra-82M-v0.1
tags:
  - text-to-speech
  - arabic
  - kokoro
  - styletts2
  - onnx
  - onnxruntime-web
  - webgpu
  - browser
  - nutuq
---

# Nabra-82M, for the browser (ONNX)

**▶ Try it live at [nutuq.khaledelansari.com](https://nutuq.khaledelansari.com/?utm_source=hf_model)**

[oddadmix/Nabra-82M-v0.1](https://huggingface.co/oddadmix/Nabra-82M-v0.1) (Kokoro-82M fine-tuned for Modern
Standard Arabic, voice `af_msa`, 24 kHz) exported to ONNX to run in the browser on the user's device with
onnxruntime-web. Part of [Nutuq](https://nutuq.khaledelansari.com), Arabic text-to-speech in the browser with word
timings.

The graph returns the model's own per-phoneme durations, which give word timings. The Arabic text-to-phoneme front
end (espeak-ng as WebAssembly) runs in the browser and gives the same phonemes as the Python pipeline Nabra was
trained with.

## At a glance

| | Original (PyTorch + Python G2P) | This port |
|---|---|---|
| Runs | Python, GPU server | Any modern browser, on device |
| Speed (Apple M4 Pro, Chrome) | — | WebGPU fp16: **15× faster than real time**; WASM: 2.5× |
| Download | — | 156 MB (fp16) or 310 MB (fp32), cached after the first load |
| Word timings | not provided | **per word, from the model's own durations, ±75 ms** |
| ع / ح | lost in the public demo | **kept** (the model's trained symbols) |
| Shadda | vowel after a shadda dropped; «ال» + sun letter tripled | **fixed** |
| «ال» after وَ فَ بِ كَ لِ | lām dropped or alif read aloud («فَالوَقْتُ» → fawaqtu) | **fixed** |
| ض ط ص | pronounced د ت س | **approximated** (darker vowel) |
| Breath before a sentence | audible, long before ه / ح | **removed** |
| Silent takes on WebGPU fp16 | ~1 in 10 (export bug) | **0 in 100** |

Nabra expects **diacritized** text; the camel-tools diacritizer of the original demo is not ported.

## Files

| File | What |
|---|---|
| `onnx/nabra.onnx` | fp32 |
| `onnx/nabra_fp16.onnx` | fp16, WebGPU-safe (some nodes kept in fp32); sounds the same as fp32 |
| `onnx/voice_af_msa.bin` | the `af_msa` voice pack, float32 [510, 256] |
| `onnx/nabra_config.json` | vocabulary (with the trained ع / ح slots), sample rate, golden test values |
| `export/` | the scripts that make these files from the original weights, and the checks against PyTorch |

## Use it

With the [`nutuq`](https://www.npmjs.com/package/nutuq) npm package (runs in a Web Worker, loads the files from this repo):

```js
import { createVoice } from "nutuq";
const voice = await createVoice("nabra");
const { audio, sampleRate, words } = await voice.synthesize("السَّلَامُ عَلَيْكُمْ. كَيْفَ حَالُكَ؟");
// audio: Float32Array at 24,000 Hz; words: [{ text, start, end }] in seconds
```

The engine on its own (`NabraEngine`, with the G2P and the espeak-ng WebAssembly module) is in
[`voices/nabra/web`](https://github.com/KhaledElAnsari/nutuq/tree/main/voices/nabra/web) on GitHub.

## Re-run the export

```bash
conda create -y -n nabra -c conda-forge python=3.12 && conda activate nabra
pip install torch "git+https://github.com/Oddadmix/kokoro/" "misaki[en]>=0.9.4" "phonemizer-fork>=3.3.2" \
            soundfile numpy onnx onnxruntime onnxscript onnxconverter-common librosa
cd voices/nabra/export          # in a clone of github.com/KhaledElAnsari/nutuq
python export_nabra_onnx.py --fp16          # must end with ALL CHECKS PASSED
python check_timings.py                     # must end with ALL TIMING CHECKS PASSED
```

Details, and every check against the original, are in the
[port notes](https://github.com/KhaledElAnsari/nutuq/blob/main/voices/nabra/docs/PORT.md).

## Licence and credits

- Model: [oddadmix/Nabra-82M-v0.1](https://huggingface.co/oddadmix/Nabra-82M-v0.1), Apache-2.0, a fine-tune of
  [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0).
- The browser G2P is a port of the Python pipeline (misaki, phonemizer) and uses
  [espeak-ng](https://github.com/espeak-ng/espeak-ng); phonemizer and espeak-ng are GPL-3.0, and so is that code. The
  rest of Nutuq is Apache-2.0 ([NOTICE](https://github.com/KhaledElAnsari/nutuq/blob/main/NOTICE.md)).
