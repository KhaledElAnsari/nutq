---
license: other
license_name: nvidia-open-model-license
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
language:
  - ar
pipeline_tag: text-to-speech
library_name: onnx
base_model: anwar-dev/Bayan-Arabic-TTS-v1.0
tags:
  - text-to-speech
  - arabic
  - magpie-tts
  - nemo
  - onnx
  - onnxruntime-web
  - webgpu
  - browser
  - nutuq
---

# Bayan Arabic TTS v1.0, for the browser (ONNX)

**▶ Try it live at [nutuq.khaledelansari.com](https://nutuq.khaledelansari.com/?utm_source=hf_model)**

[anwar-dev/Bayan-Arabic-TTS-v1.0](https://huggingface.co/anwar-dev/Bayan-Arabic-TTS-v1.0) (MagpieTTS, voice «مراد»,
22,050 Hz) exported from NeMo to ONNX to run in the browser on the user's device with onnxruntime-web. Part of
[Nutuq](https://nutuq.khaledelansari.com), Arabic text-to-speech in the browser with word timings.

Every graph is checked against the original NeMo model (to ~1e-6) by the exporter. The browser keeps a KV cache, as
NeMo's own cached inference path does.

## At a glance

| | Original (NeMo, Python) | This port |
|---|---|---|
| Runs | Python + NeMo, GPU server | Any modern browser, on device |
| Speed (Apple M4 Pro, Chrome) | — | WebGPU: just faster than real time (RTF ≈ 0.95) |
| Download | 1.4 GB .nemo | 708 MB (fp16) or 1,275 MB (fp32), cached after the first load |
| Word timings | not provided | **per word, from the model's attention, ±0.1–0.2 s** |
| Sentences cut short (~1 take in 5) | happens in NeMo too | **detected and generated again automatically** |
| WebGPU buzz in the audio codec | — | **avoided** (codec runs on WASM) |

Bayan is large and samples its output step by step: it needs WebGPU to run near real time. On the CPU it is about
9× slower than real time.

## Files

| File | What |
|---|---|
| `onnx/text_encoder*.onnx` | text encoder |
| `onnx/decoder_step*.onnx` | one decoder step, with KV cache |
| `onnx/lt_sample*.onnx` | local transformer + sampling of the 8 codebooks |
| `onnx/codec_decoder*.onnx` | audio codec decoder (`nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps`) |
| `onnx/voice_ctx.bin`, `onnx/bos_emb.bin` | the voice context and start embedding |
| `onnx/bayan_config.json` | tokenizer, inference settings, file names per precision, golden test values |
| `export/` | the scripts that make these files from the `.nemo`, and the checks against NeMo |

No suffix = fp32. `_fp16gpu` = fp16 for WebGPU (the default). `_fp16` = fp16 for the CPU only. Every variant
uses the fp32 codec: it runs on the CPU, where fp32 is exact and a bit faster than fp16.

## Use it

With the [`nutuq`](https://www.npmjs.com/package/nutuq) npm package (runs in a Web Worker, loads the files from this repo):

```js
import { createVoice } from "nutuq";
const voice = await createVoice("bayan", { device: "webgpu" });
const { audio, sampleRate, words } = await voice.synthesize("مَرْحَبًا بِكُمْ.");
// audio: Float32Array at 22,050 Hz; words: [{ text, start, end }] in seconds
```

The engine on its own (`BayanEngine`) is in
[`voices/bayan/web`](https://github.com/KhaledElAnsari/nutuq/tree/main/voices/bayan/web) on GitHub.

## Re-run the export

NeMo needs `pynini`, which pip can't install on macOS; conda-forge can.

```bash
conda create -y -n bayan -c conda-forge python=3.12 pynini=2.1.6 && conda activate bayan
pip install "nemo_toolkit[tts]==3.0.0" onnx onnxruntime onnxscript onnxconverter-common
cd voices/bayan/export          # in a clone of github.com/KhaledElAnsari/nutuq
python export_bayan_onnx.py --nemo Bayan-Arabic-TTS-v1.0.nemo --out ../web/model --fp16   # must end with ALL CHECKS PASSED
```

Details, and every check against the original, are in the
[port notes](https://github.com/KhaledElAnsari/nutuq/blob/main/voices/bayan/docs/PORT.md).

## Licence and credits

- Model: [anwar-dev/Bayan-Arabic-TTS-v1.0](https://huggingface.co/anwar-dev/Bayan-Arabic-TTS-v1.0), based on NVIDIA's
  MagpieTTS. Licensed by NVIDIA Corporation under the
  [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
- Audio codec: [nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps](https://huggingface.co/nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps).
- Nutuq's code is Apache-2.0 ([NOTICE](https://github.com/KhaledElAnsari/nutuq/blob/main/NOTICE.md)).
