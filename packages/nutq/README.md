# nutq

**▶ Try it live at [nutq.khaledelansari.com](https://nutq.khaledelansari.com)**

Arabic text-to-speech that runs in the browser, on the user's device, with word timings. No server: the model is
downloaded once from Hugging Face, cached by the browser, and run with onnxruntime-web on WebGPU or WebAssembly.

```bash
npm install nutq
```

```js
import { createVoice } from "nutq";

const voice = await createVoice("kareem", {
  onProgress: (p) => console.log(p.stage, p.file, p.loaded, p.totalBytes),
});

// The whole text at once
const { audio, sampleRate, words } = await voice.synthesize("السَّلَامُ عَلَيْكُمْ. كَيْفَ حَالُكَ؟");
// audio: Float32Array (mono), words: [{ text, start, end }] in seconds

// Or sentence by sentence, each as soon as it is ready
for await (const part of voice.stream(longText)) {
  play(part.audio, part.sampleRate);   // part.words: times from the start of this part
}
```

Play a result with the Web Audio API:

```js
const ctx = new AudioContext();
const buffer = ctx.createBuffer(1, audio.length, sampleRate);
buffer.copyToChannel(audio, 0);
const src = ctx.createBufferSource();
src.buffer = buffer;
src.connect(ctx.destination);
src.start();
```

## Voices

| Voice | Model | Download (default) | Speed (Chrome, M4 Pro) | Text |
|---|---|---|---|---|
| `kareem` | Piper `ar_JO-kareem-medium` (VITS) | 37 MB | WebGPU RTF 0.01 | diacritized automatically |
| `nabra` | Nabra-82M (Kokoro, MSA) | 156 MB | WebGPU RTF 0.07 | needs diacritized text |
| `nipponjo` | Mixer-TTS-128 + Vocos, 4 speakers | 39 MB | WASM RTF 0.02 (default: faster than WebGPU) | best diacritized; **non-commercial only** |
| `bayan` | Bayan v1.0 (MagpieTTS) | 708 MB | WebGPU RTF 0.95 | best diacritized; slow without WebGPU |

RTF = generation time ÷ audio length; below 1 is faster than real time. `VOICES` (exported) lists each voice's
repo, licence, sample rate and default precision.

## Options

`createVoice(voice, options)`:

| Option | Default | |
|---|---|---|
| `device` | `"webgpu"` when the browser has it, else `"wasm"`; `"wasm"` for nipponjo | |
| `precision` | `"fp16"` (Bayan on the CPU: `"fp32"`) | every voice has `"fp16"` and `"fp32"`; fp32 is exact but about twice the download |
| `revision` | `"main"` | Hugging Face branch, tag or commit to load the model from |
| `baseUrl` | the voice's Hugging Face repo, `onnx/` folder | serve the model files yourself |
| `ortUrl` | onnxruntime-web 1.31.1 on jsDelivr | URL of `ort.webgpu.min.mjs` |
| `threads` | 4 when the page is cross-origin isolated and onnxruntime-web is on the same origin, else 1 | WASM threads |
| `onProgress` | | `{ stage: "download" \| "session" \| "ready", file, loaded, totalBytes }` |

Options per call (`synthesize(text, options)` / `stream(text, options)`):

- every voice: `sentenceGap` (0.2): seconds of silence between sentences; 0 for none. In `stream()` each sentence
  after the first starts with it (word times included), so parts played one after another keep it.
- `kareem`: `speed` (1), `noiseScale`, `noiseW`, `tashkeel` (true)
- `nabra`: `speed` (0.9)
- `nipponjo`: `speed` (1), `speaker` (0–3)
- `bayan`: `seed`, `temperature`, `topk`

Multi-threaded WASM needs the page to be cross-origin isolated (`Cross-Origin-Opener-Policy: same-origin`,
`Cross-Origin-Embedder-Policy: require-corp` or `credentialless`). Without it, WASM runs on one thread; WebGPU
is not affected.

### Without a worker

`loadEngine(voice, { ort, device, precision, baseUrl })` runs a voice on the current thread with an
onnxruntime-web module you pass in (also works in Node with onnxruntime-web's WASM backend). It returns
`{ engine, stream, synthesize }` with the same results.

## Licence

Nutq's code is Apache-2.0. The espeak-ng WebAssembly modules and the G2P files of `kareem` and `nabra` are
GPL-3.0-or-later; the `nipponjo` text front end and model are CC BY-NC 4.0 (non-commercial). Each model keeps its
upstream licence. See [NOTICE.md](NOTICE.md).

Source, export scripts and how each port was checked: [github.com/KhaledElAnsari/nutq](https://github.com/KhaledElAnsari/nutq).
