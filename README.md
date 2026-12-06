<p align="center">
  <picture>
    <source srcset="assets/nutq-brand/logo/svg/nutqtts-horizontal.svg" media="(prefers-color-scheme: dark)">
    <img src="assets/nutq-brand/logo/svg/nutqtts-horizontal-light.svg" width="420" alt="نطق — Arabic Text to Speech">
  </picture>
</p>

# Nutq (NutqTTS)

**▶ Try it live at [nutq.khaledelansari.com](https://nutq.khaledelansari.com/?utm_source=github)**

Nutq runs Arabic text-to-speech in the browser, on the user's device, with word timings. There is no server: the
model downloads once from Hugging Face, the browser caches it, and onnxruntime-web runs it on WebGPU or WebAssembly.

Each voice is a port of an open Arabic TTS model. Every port is checked against the original Python pipeline: same
phonemes, same durations, and where the model allows it, the same audio.

## Voices

| Voice | Original model | Hugging Face | Download | Licence |
|---|---|---|---|---|
| Kareem | Piper `ar_JO-kareem-medium` (VITS) | [nutq-tts/piper-ar_JO-kareem-medium-ONNX](https://huggingface.co/nutq-tts/piper-ar_JO-kareem-medium-ONNX) | 37 MB | MIT |
| Nabra | [Nabra-82M](https://huggingface.co/oddadmix/Nabra-82M-v0.1) (Kokoro, MSA) | [nutq-tts/Nabra-82M-ONNX](https://huggingface.co/nutq-tts/Nabra-82M-ONNX) | 156 MB | Apache-2.0 |
| nipponjo | [tts_arabic](https://github.com/nipponjo/tts_arabic) (Mixer-TTS + Vocos) | [nutq-tts/tts-arabic-nipponjo-ONNX](https://huggingface.co/nutq-tts/tts-arabic-nipponjo-ONNX) | 73 MB | CC BY-NC 4.0 |
| Bayan | [Bayan v1.0](https://huggingface.co/anwar-dev/Bayan-Arabic-TTS-v1.0) (MagpieTTS) | [nutq-tts/Bayan-Arabic-TTS-v1.0-ONNX](https://huggingface.co/nutq-tts/Bayan-Arabic-TTS-v1.0-ONNX) | 645 MB | NVIDIA Open Model License |

## Quick start

```bash
npm install nutq
```

```js
import { createVoice } from "nutq";

const voice = await createVoice("kareem");
const { audio, sampleRate, words } = await voice.synthesize("السَّلَامُ عَلَيْكُمْ. كَيْفَ حَالُكَ؟");
// audio: Float32Array · words: [{ text, start, end }] in seconds
```

More in the [package README](packages/nutq/README.md).

## What is here

```
packages/nutq/       the npm package: voice registry, Web Worker, createVoice() / loadEngine()
voices/<voice>/      one folder per voice
  export/            Python scripts: original weights -> ONNX, and the checks against the original
  web/               the browser engine (and G2P), a test page, dev pages that compare backends
  docs/PORT.md       what was changed, fixed and added against the original, and how it was checked
  hf/README.md       the Hugging Face model card
  listen/            recordings for checking by ear (Nabra, Kareem)
demo/                nutq.khaledelansari.com and the Hugging Face Space nutq-tts/demo
assets/nutq-brand/   logo, icons, colours and fonts (see its README for which file to use where)
tools/               fetch onnxruntime-web, build the sites, stage the Hugging Face repos, local server
```

Model files are not in git; they live on Hugging Face. To work on a voice locally, put its model files in
`voices/<voice>/web/model/` (Nipponjo: `voices/nipponjo/model/`), by running its export or by downloading them from its
Hugging Face repo's `onnx/` folder, then:

```bash
make demo        # the demo with your local model files: http://localhost:8080/?models=local
make             # every task (tests, Space version, Hugging Face staging, ...)
```

Each voice also has its own test page: `make ort`, then `python3 voices/kareem/web/serve.py 8002`.

## Altered models

Every model is altered to add what Nutq needs, mainly word timings and running well in a browser. The weights and
the voice stay the same.

For example, `mixer128_dur.onnx` is an altered version of nipponjo's `mixer128.onnx`. In other words, "same same but
different": same weights and same voice, patched to also output how long each sound lasts, which Nutq uses for word
timings.

| Voice | Altered how |
|---|---|
| Kareem | Piper's ONNX file + a `durations` output (word timings); an fp16 variant |
| nipponjo | `mixer128.onnx` + a `durations` output (word timings); the vocoder is used as published |
| Nabra | exported from PyTorch with a `durations` output, a fix for an export bug that made some takes silent on WebGPU fp16, and an fp16 variant |
| Bayan | exported from NeMo as four graphs (text encoder, decoder step with a KV cache, local transformer with sampling, audio codec), with an fp16 variant |

Each voice's `docs/PORT.md` shows the checks that the altered model still sounds like the original.

![Same same but different](https://media.tenor.com/tm4JV1Qs15AAAAAC/the-interview-james-franco.gif)

## Licence

Nutq's code is Apache-2.0 ([LICENSE](LICENSE)). The espeak-ng WebAssembly modules and the G2P code of Kareem and
Nabra are GPL-3.0-or-later; the nipponjo text front end is CC BY-NC 4.0. Each model keeps its upstream licence.
Details: [NOTICE.md](NOTICE.md).

Nutq is a personal project by [Khaled El Ansari](https://khaledelansari.com).
