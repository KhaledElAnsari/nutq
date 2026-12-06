# Kareem (Piper) in the browser — what we changed, fixed and added

This is a browser port of Piper's Arabic voice [`ar_JO-kareem-medium`](https://huggingface.co/rhasspy/piper-voices/tree/main/ar/ar_JO/kareem/medium)
(VITS, one male voice, 22,050 Hz). Everything runs on the user's device with onnxruntime-web on WebGPU or WASM.
There is no server.

The model weights and graph are unchanged; one output was added. The work is in three places: word timings from
the model's durations, Piper's Arabic front end (diacritizer and espeak-ng) ported to the browser, and two fixes
on top of Piper's own pipeline. Each fix below names its setting, so you can turn it off and get Piper's
behaviour.

---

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

---

## 1. Added

### Running in the browser
- One ONNX graph: the published voice with one extra output, `durations` (frames per phoneme id). This is the same
  change piper-tts's own `patch_voice_with_alignment.py` makes. With noise off, the waveform is bit-identical to
  the original.
- **fp16 variant** (31 MB, half the size), converted so it is safe on WebGPU: the duration predictor stays fp32,
  so durations match fp32 (now and then one phoneme moves by one frame, 11.6 ms). Voicing and pitch are the same
  as on the CPU.
- **Piper's Arabic front end in the browser:**
  - the libtashkeel diacritizer that Piper runs before every Arabic sentence (ONNX, 4.6 MB). It keeps the marks
    you typed and fills in the rest.
  - espeak-ng compiled to WebAssembly (1.5 MB) from the same source commit and data files as piper-tts 1.8.0,
    called the same way: per clause, keeping the clause punctuation as a pause.
  - a line-by-line JavaScript port of the Python code around them.
- **Checked against Python:** the diacritized text, phonemes and phoneme ids are identical to piper-tts on 46 test
  sentences (punctuation, quotes, digits, Latin words, undiacritized text, Quranic text), 244 single words, and
  **all 2,284 transcripts the voice was trained on**. The phonemizer used in training (piper-phonemize 1.1.0)
  gives the same phonemes on those 2,284 transcripts, so the browser feeds the model exactly what it learned from.
- Text is split into sentences the same way Piper splits it; each sentence plays as soon as it is ready.
- A Web Worker runs everything off the main thread and caches the model files in the browser.
- Self-test, benchmark, a backend check page that compares WebGPU and fp16 with the CPU, and a repeat page that
  runs the same text 100 times per backend.

### Word timings
The model decides how many frames each phoneme lasts (one frame = 256 samples = 11.6 ms). Each word's start and
end is the sum of its phonemes' frames, so there is nothing to estimate and no offset to correct.

- `synthesize()` returns `words: [{ text, start, end }]` in seconds, the same shape as Bayan's and Nabra's.
- Each word on screen is matched to its phonemes, including numbers that espeak reads as several words
  («١٢» → «اثنا عشر») and words espeak reads differently on their own (it spells out «الى» letter by letter).
- **Checked against the audio** (8 sentences × 5 runs): every word falls on audible speech; where the voice
  pauses, the silence starts and ends a median of 0 frames from the predicted time, 90% within 59 ms.
- The speed setting is already included in the durations, so timings stay correct at every speed.
- No breath to remove: unlike Nabra, Kareem starts sentences cleanly, including before ه and ح.

---

## 2. Fixed: Piper's Arabic pipeline

### The diacritizer's marks on punctuation were read aloud (`tashkeelFix`, default on)
The diacritizer predicts a mark for every character, punctuation and spaces included, and espeak then reads the
mark as a word:

| Text | Piper gives espeak | Spoken |
|---|---|---|
| «...» | `.َ..` | **"fatha"** |
| «!!» | `!ْ!` | **"sukūn"** |
| «— بَدَأَ» | `— َبَدَأَ` (a fatha on the space) | **a**badaʔa |

The port keeps the diacritizer's marks on Arabic letters only.

### No pause at «...», and the words ran together (`ellipsisPause`, default on)
espeak ignores «...» and «…» completely, so the words on both sides merge into one, with no pause:
«حَسَنًا… سَأَذْهَب» → ħasanansaʔaðhab. The port turns an ellipsis between words into «،», a pause the voice
learned from 1,365 commas in its training text. At the end of the text it becomes «.», and at the start or after
other punctuation it is dropped.

### Not changed, on purpose
Kareem was trained on espeak's output, including its consistent mistakes. For example, «النَّاسِ» comes out as
ʔa**nnn**aːsi, with the letter three times. Because the training recordings are correct speech, the voice learned
to say these phoneme strings correctly. So the port does **not** apply Nabra's consonant and «ال» rewrites, which
would move the input away from what the voice learned. Nabra's shadda fix isn't needed either: the diacritizer
already writes the shadda first, which is also how the training text is written.

---

## Default settings

`synthesize(text)` with no options uses the recommended settings: speed 1.0, noise 0.667 and 0.8 (the voice's
own), automatic diacritization on, both fixes on, peak normalization per sentence (as Piper), fp16 model
(it sounds the same as fp32 and is half the download). The
`PIPER` preset (`tashkeelFix: false`, `ellipsisPause: false`) gives exactly piper-tts's output.

## 3. How the port was checked

- **Export vs the original:** with noise off, the waveform is bit-identical on every test sentence. The sum of
  the durations × 256 equals the number of samples, with noise on and off and at two speeds.
- **Every backend vs the CPU, exactly:** with noise off, VITS is deterministic, so there is no noise floor to
  argue about. WebGPU fp32 matches the CPU with **identical durations and identical spectra**. fp16 durations
  are identical except for one phoneme by one frame in 2 of 6 sentences.
- **Repeat test:** 100 runs per backend with Piper's default noise: 0 broken takes (NaN, silent or retried) on
  WebGPU fp16, WebGPU fp32 and WASM fp16.
- **Browser G2P vs Python:** identical character for character (§1).
- **Timings vs the audio:** §1.

## 4. Speed (Apple M4 Pro, Chrome 157, through the page)

| Backend | Precision | RTF | 7.4 s of audio |
|---|---|---|---|
| WebGPU | fp16 | 0.0097 | 57 ms |
| WebGPU | fp32 | 0.011 | 67 ms |
| WASM, 4 threads | fp16 / fp32 | 0.034 | 244 ms |

RTF is generation time divided by audio length; below 1 is faster than real time. Diacritizing and phonemizing
take 1.5–4 ms per sentence.

## 5. Known limitations

- **The diacritizer makes mistakes** on undiacritized text (case endings especially). Diacritized input avoids
  them: the marks you type are kept.
- Unchanged espeak readings: ظ is pronounced like ذ, and a few words with a shadda on ي or و are imperfect.
- Long sentences without punctuation are generated in one piece, so the first sound waits for the whole sentence
  (still about 100× faster than real time on WebGPU).
- Tested only on Apple Silicon in Chrome. Run the backend check page on other GPUs and browsers before relying
  on them.

## 6. Credits and licences

- Voice: Piper `ar_JO-kareem-medium` (rhasspy/piper-voices, **MIT**), fine-tuned from Piper's English "lessac"
  voice. Training data: github.com/AliMokhammad/arabicttstrain, **no licence stated**.
- Diacritizer: libtashkeel (mush42), MIT.
- piper-tts (whose Python code the browser front end ports) and espeak-ng: **GPL-3.0**. Check what this means for
  your use before redistributing.
- onnxruntime-web: MIT.
