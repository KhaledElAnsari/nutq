# Nabra-82M in the browser — what we changed, fixed and added

This is a browser port of [`oddadmix/Nabra-82M-v0.1`](https://huggingface.co/oddadmix/Nabra-82M-v0.1). Nabra is
Kokoro-82M fine-tuned for Modern Standard Arabic, with one female voice, `af_msa`. Everything runs on the user's
device with onnxruntime-web on WebGPU or WASM. There is no server.

The model weights are unchanged. The work is in three places: the export to ONNX, the text-to-phoneme front end,
and a few fixes on top of the model's output. Each fix below names its setting, so you can turn it off and get
the original behaviour.

---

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

---

## 1. Added

### Word timings
The model predicts how many frames each phoneme lasts. One frame is 25 ms (600 samples at 24 kHz). Each word's
start and end time is the sum of its phonemes' durations, so there is nothing to estimate and no offset to correct.

- `synthesize()` returns `words: [{ text, start, end }]` in seconds.
- Each text word is mapped to its phonemes, including numbers that espeak reads as several words:
  «١٩٨٥» is one word on screen and four spoken words.
- **Checked against the audio:** every word falls on audible speech. Where the model actually pauses, the
  silence starts and ends a median of 0 frames from the predicted time, 90% within ±75 ms, and never more than
  75 ms off.
- The speed setting is already included in the durations, so timings stay correct at every speed.

### Running in the browser
- One ONNX graph: `input_ids, style, speed → waveform (24 kHz), durations`.
- **fp16 variant** (156 MB, half the size), converted so it is safe on WebGPU (see §3). By ear it sounds the
  same as fp32. Measured against the CPU, voicing and pitch are unchanged (pitch difference median 0 cents).
- **Arabic text-to-phoneme front end in the browser:** espeak-ng **1.52.0** compiled to WebAssembly (1.5 MB),
  using the same compiled dictionary files as the Python pipeline, plus a line-by-line JavaScript port of the
  Python code around it (phonemizer, misaki, `arabic_g2p`). Its output is **identical to Python** on 51 test
  sentences and 240 words, covering punctuation in every position, quotes, brackets, Arabic and Latin digits,
  times, percentages, Latin words, citations and Quranic text.
- Long text is split into sentences, and into clauses if a sentence is over the model's 510-phoneme limit.
  Each sentence plays as soon as it is ready.
- A Web Worker runs everything off the main thread and caches the model files in the browser.
- Self-test, benchmark, and a backend check page that compares WebGPU and fp16 with the CPU reference.

---

## 2. Fixed: pronunciation

### ع and ح were dropped (`vocab: "trained"`, default)
The model was trained with its own symbols for ع (`ʕ`, id 7) and ح (`ħ`, id 8). The model card's code adds them,
but the published `config.json` leaves them out, and the public demo Space doesn't add them. Kokoro silently
skips any symbol it doesn't know, so the demo drops every ع and ح: «عَلِيٌّ» is read as «ˈaliː».

The weights confirm the two symbols were trained: their embeddings moved further from base Kokoro than those of
common symbols, while unused symbols didn't move at all. The port uses them. `vocab: "demo"` reproduces the
demo's behaviour for comparison.

### Shadda: the vowel after it was dropped (`shaddaFix`, default on)
Arabic text normally stores the short vowel before the shadda (U+064E, then U+0651). espeak-ng's Arabic rules
expect the shadda first, and when it isn't, they drop the vowel:

| | Before | After |
|---|---|---|
| إِنَّ | ʔinn | ʔinn**a** |
| مُحَمَّدٌ | muħammdun | muħamm**a**dun |
| رَبِّ | rabː | rabː**i** |
| عَلِيٌّ | ʕaliː | ʕaliː**un** |

The port puts the shadda first before calling espeak. The model was trained on the old, broken phonemes, but
the fixed ones sound correct by ear.

### «ال» + sun letter + shadda: the letter was said three times (part of `shaddaFix`)
espeak doubles the letter once for the assimilated «ل» and again for the shadda, so it comes out three times:
«السُّوقِ» → ʔa**sss**uːqi, and the same in «الزَّمَانِ»، «اللَّهُ»، «الرَّحْمَنِ», or as a double plus a length
mark: «الصَّبْرُ» → ʔa**ssː**abru. The port reduces it to exactly two: ʔa**ss**uːqi. A normal geminate
(«الطَّالِبُ» → ʔatːaːlibu) is left unchanged.

### «ال» after a prefix: the lām was dropped or the alif read aloud (part of `shaddaFix`)
espeak reads the article correctly only at the start of a word. After وَ فَ بِ كَ لِ it drops the «ل» or reads the
silent alif as a long vowel. This is also the case in the original Python pipeline.

| | Before | After |
|---|---|---|
| فَالوَقْتُ | fawaqtu | **falwaqtu** |
| فَالكِتَابُ | fakitaːbu | **falkitaːbu** |
| بِالوَقْتِ | biaːluːaqti | **bilwaqti** |
| كَالوَقْتِ | kaːluːaqti | **kalwaqti** |
| لِلوَقْتِ | liluːaqti | **lilwaqti** |
| بِالسُّوقِ | biaːsuːwqi | **bissuːqi** |

Before a moon letter, the port gives espeak the alif wasla and a sukun («فَٱلْوَقْتُ»). Before a sun letter after
بِ or كَ, it leaves out «ال», since the shadda already doubles the letter. This only applies to text where the
prefix has its vowel mark, and only to what espeak sees: the text on screen is unchanged. «ال» with no prefix and
text without tashkeel are left exactly as they are.

### ض ط ص were pronounced د ت س (`emphatics: "dark"`, default)
espeak marks the emphatic letters (ض as `dˤ`, ط and ص with a dental mark), but the original pipeline removes
those marks, so the model was trained with ض ط ص as plain د ت س. The port uses the marks to darken the vowel
next to the letter (`a` → `ɑ`), which is how emphatics colour the vowels around them in Arabic. By ear this
fixes many words. It's an approximation, not a true ض, because the model has never learned these consonants
for Arabic. ظ can't be helped, since espeak doesn't distinguish it from ذ. `"plain"` gives the original
behaviour.

---

## 3. Fixed: audio

### Silent sentences on WebGPU fp16 (export bug, fixed in the model files)
About 1 sentence in 10 came out as complete silence. The waveform was all NaN, while the word timings looked
normal.

Cause: Kokoro's vocoder takes the phase of a harmonic source with `atan2(imag, real)`. ONNX has no atan2, so the
exporter writes it as `atan(imag / real)`. On WebGPU, fp16 rounds tiny values to exactly 0, so occasionally
`0 / 0 = NaN`, and a normalization layer then spreads that one NaN over the whole sentence. The model adds fresh
random noise on every run, which is why it only happened sometimes.

Fix:
1. The exported graph now gives `atan2(0, 0) = 0`, which is PyTorch's own answer. Every other value is unchanged.
2. The small STFT kernels feeding that calculation stay in fp32.

Result: 0 broken takes in 100, where there had been about 10. The engine also checks every take: a non-finite
one is generated again, and if that fails too it raises an error instead of playing silence.

### Breath before the first word (`trimBreath`, default on)
The model learned an inhale before each sentence from its training recordings: about 100–150 ms of low noise,
and 160–225 ms before ه or ح, which are breathy sounds themselves and run into it. Before soft first sounds such
as و, it also starts a quiet hum about 75 ms early.

The port silences the audio before the first clearly audible frame, with a 12.5 ms fade-in. It never cuts past
the start of the first phoneme, and nothing moves in time, so word timings are unchanged. Breath before ه/ح goes
from 175–225 ms to 0, and the first word is as loud as before. A first consonant that is noise itself, like س,
is kept.

---

## Default settings

`synthesize(text)` with no options uses the recommended settings: speed 0.9, ع/ح kept, shadda and «ال» fixes on,
darker vowel next to ض ط ص, breath before the first word removed, fp16 model. The alternatives (`vocab: "demo"`,
`shaddaFix: false`, `emphatics: "plain"`, `trimBreath: false`) reproduce the original pipeline for comparison,
and may be removed in a later version.

## 4. How the port was checked

- **Export vs PyTorch:** durations identical on all test sentences at speed 1.0 and 1.3. Waveform length is
  exactly 600 × the sum of the durations. The spectra are as close to PyTorch as two PyTorch runs are to each
  other.
- **Why the waveform can't match sample for sample:** the vocoder adds random noise, and it turns pitch into a
  phase of thousands of radians, so float rounding alone moves samples. PyTorch's own waveform moves just as much
  when pitch is changed by one part in a million. This is a property of the model, not a porting error.
- **fp16 safety on WebGPU:** these stay in fp32: the sine source, the duration head (its rounding decides the
  timings), the iSTFT, the STFT kernels, every GELU chain (x³ overflows fp16), and any operation measured outside
  the fp16 range. fp16 durations matched fp32 on every test sentence on WebGPU.
- **Every backend vs the CPU:** WebGPU fp32, WebGPU fp16 and WASM fp16 were each compared with WASM fp32. Each
  sentence was also repeated 100 times per backend, because a fault that hits 1 take in 10 won't show in a single
  run.
- **Browser G2P vs Python:** identical character for character (§1).

## 5. Speed (Apple M4 Pro, Chrome 157, through the page)

| Backend | Precision | RTF | 5.4 s of audio |
|---|---|---|---|
| WebGPU | fp16 | 0.066 | 335 ms |
| WebGPU | fp32 | 0.108 | 565 ms |
| WASM, 4 threads | fp16 / fp32 | 0.40 | 2.2 s |

RTF is generation time divided by audio length; below 1 is faster than real time. Text to phonemes takes under
1 ms per sentence.

## 6. Known limitations

- **Give diacritized text.** The original pipeline adds tashkeel with camel-tools, which doesn't run in a
  browser. Undiacritized text works, but espeak guesses the short vowels.
- **Arabic punctuation gives no pause.** espeak drops «،», «؛» and «؟», and the model was trained that way.
  Latin `, ; ?` do reach the model.
- A shadda on ي or و is still read imperfectly by espeak («ضَيِّقٌ» is close to, but not exactly, «ḍayyiqun»).
- Emphatic letters are only approximated (see §2), and ظ is pronounced like ذ. A real fix needs a model trained
  with separate symbols for them.
- Tested only on Apple Silicon in Chrome. Run the backend check page on other GPUs and browsers before relying
  on them.

## 7. Credits and licences

- Nabra-82M: Apache-2.0, a fine-tune of [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0),
  StyleTTS2 (MIT).
- espeak-ng: **GPL-3.0-or-later**. The browser front end ships it compiled to WebAssembly with its data files.
  Check what this means for your use before redistributing it.
- onnxruntime-web: MIT.
