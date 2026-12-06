<p align="center">
  <picture>
    <source srcset="assets/nutq-brand/logo/svg/nutqtts-horizontal.svg" media="(prefers-color-scheme: dark)">
    <img src="assets/nutq-brand/logo/svg/nutqtts-horizontal-light.svg" width="640" alt="نطق — Arabic Text to Speech">
  </picture>
</p>

# Nutq (NutqTTS)

**▶ Try it live at [nutq.khaledelansari.com](https://nutq.khaledelansari.com/?utm_source=github)**

Nutq runs Arabic text-to-speech in the browser, on the user's device, with word timings. There is no server: the
model downloads once from Hugging Face, the browser caches it, and onnxruntime-web runs it on WebGPU or WebAssembly.

Each voice is a port of an open Arabic TTS model. Every port is checked against the original Python pipeline: same
phonemes, same durations, and where the model allows it, the same audio.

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

## Voices

| Voice | Original model | Hugging Face | Download | Licence |
|---|---|---|---|---|
| Kareem | Piper `ar_JO-kareem-medium` (VITS) | [nutq-tts/piper-ar_JO-kareem-medium-ONNX](https://huggingface.co/nutq-tts/piper-ar_JO-kareem-medium-ONNX) | 37 MB | MIT |
| Nabra | [Nabra-82M](https://huggingface.co/oddadmix/Nabra-82M-v0.1) (Kokoro, MSA) | [nutq-tts/Nabra-82M-ONNX](https://huggingface.co/nutq-tts/Nabra-82M-ONNX) | 156 MB | Apache-2.0 |
| nipponjo | [tts_arabic](https://github.com/nipponjo/tts_arabic) (Mixer-TTS + Vocos) | [nutq-tts/tts-arabic-nipponjo-ONNX](https://huggingface.co/nutq-tts/tts-arabic-nipponjo-ONNX) | 73 MB | CC BY-NC 4.0 |
| Bayan | [Bayan v1.0](https://huggingface.co/anwar-dev/Bayan-Arabic-TTS-v1.0) (MagpieTTS) | [nutq-tts/Bayan-Arabic-TTS-v1.0-ONNX](https://huggingface.co/nutq-tts/Bayan-Arabic-TTS-v1.0-ONNX) | 645 MB | NVIDIA Open Model License |

### 🎙️ Kareem: the quick one

- ⚡ About 100× faster than real time on WebGPU. A sentence is ready before you notice.
- ✍️ Type with or without tashkeel: it adds the diacritics itself, with the same diacritizer Piper uses.
- 🎯 It turns text into sounds exactly like piper-tts does, matching all 2,284 sentences the voice was trained on.
- ⏱️ Word timings come from the model itself, so highlighting lines up with what you hear.
- 🔧 Fixed: «...» was read out as "fatha" and «!!» as "sukūn", and «...» made no pause. Now it's quiet punctuation
  and a real pause.
- ⚠️ The diacritizer can still guess wrong on plain text, mostly word endings. Typing the tashkeel yourself avoids it.

📖 [The full story](voices/kareem/docs/PORT.md)

### 🌙 Nabra: the clear Modern Standard Arabic voice

- ⚡ About 15× faster than real time on WebGPU.
- 🔤 ع and ح are back. The public demo dropped them; the model had learned them all along.
- 🔧 Shadda fixed: the vowel after it is no longer lost, and «ال» + sun letter isn't said three times.
- 🔧 «فَالوَقْتُ» and friends: «ال» after وَ فَ بِ كَ لِ is read properly now.
- 🌬️ No more audible breath before each sentence, and no more silent takes on WebGPU.
- ⏱️ Word timings from the model's own durations, within about 75 ms.
- ⚠️ Give it diacritized text: the diacritizer the original uses doesn't run in a browser. ض ط ص are only
  approximated (with a darker vowel).

📖 [The full story](voices/nabra/docs/PORT.md)

### 🗣️ nipponjo: four speakers, small download

- 👥 Four speakers to choose from, 73 MB in total.
- 🎧 Sounds exactly like the original: the patched model gives the very same output as nipponjo's.
- 🎯 The text front end was rewritten in JavaScript and gives the same result as the Python original on 40 test
  sentences.
- 🔇 Latin text no longer comes out as random Arabic sounds («MIT» used to be read as ط). It's just skipped.
- ⏸️ Arabic punctuation «، ؛ ؟ :» now makes a pause.
- ⚡ Fastest on the CPU: about 45× faster than real time.
- ⚠️ Non-commercial use only, like the original. Plain text works, but tashkeel sounds better.

📖 [The full story](voices/nipponjo/docs/PORT.md)

### 🐢 Bayan: the big expressive one

- 💪 The largest model here: a full MagpieTTS voice («مراد»), checked graph by graph against NeMo.
- 🐢 About real time on WebGPU, so it needs a good GPU. On the CPU it's around 9× slower than real time.
- 🔁 The model sometimes stops mid-sentence (NeMo does too, about 1 in 5 takes). Nutq notices and tries again by
  itself.
- 🔧 Fixed a buzz from the audio codec on WebGPU by running that part on the CPU.
- ⏱️ Word timings from the model's attention, within about 0.1–0.2 s.
- ⚠️ Diacritized text sounds much better, because that's how it was trained.

📖 [The full story](voices/bayan/docs/PORT.md)

🧪 Every voice has so far been tested on Apple Silicon in Chrome. Other GPUs and browsers should work, but each
voice's check page is the way to be sure.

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
make start       # the demo with your local model files: http://localhost:8080/?models=local
make clean       # remove the build output
```

Each voice also has its own test page: `tools/fetch-ort.sh`, then `python3 voices/kareem/web/serve.py 8002`.

## Licence

Nutq's code is Apache-2.0 ([LICENSE](LICENSE)). The espeak-ng WebAssembly modules and the G2P code of Kareem and
Nabra are GPL-3.0-or-later; the nipponjo text front end is CC BY-NC 4.0. Each model keeps its upstream licence.
Details: [NOTICE.md](NOTICE.md).

Nutq is a personal project by [Khaled El Ansari](https://khaledelansari.com).
