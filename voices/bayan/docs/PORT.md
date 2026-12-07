# Bayan Arabic TTS in the browser — what we changed, fixed and added

This is a browser port of [`anwar-dev/Bayan-Arabic-TTS-v1.0`](https://huggingface.co/anwar-dev/Bayan-Arabic-TTS-v1.0)
(voice «مراد»). Bayan is a MagpieTTS model built with NVIDIA NeMo. Everything runs on the user's device with
onnxruntime-web on WebGPU and WASM. There is no server.

The model weights are unchanged. The work covers the export to ONNX, a JavaScript generation engine that follows
NeMo's own, fixes for GPU and fp16 problems, automatic retries for sentences the model cuts short, and word
timings.

---

## At a glance

| | Original (NeMo, Python) | This port |
|---|---|---|
| Runs | Python + NeMo, GPU server | Any modern browser, on device |
| Speed (Apple M4 Pro, Chrome) | — | WebGPU: just faster than real time (RTF ≈ 0.95) |
| Download | 1.4 GB .nemo | 708 MB (fp16) or 1,275 MB (fp32), cached after the first load |
| Word timings | not provided | **per word, from the model's attention, ±0.1–0.2 s** |
| Sentences cut short (~1 take in 5) | happens in NeMo too | **detected and generated again automatically** |
| WebGPU buzz in the audio codec | — | **avoided** (codec runs on WASM) |

---

## 1. Added

### Running in the browser
- Four ONNX graphs: `text_encoder`, `decoder_step` (with a KV cache), `lt_sample` (the local transformer that
  picks the codes for each frame) and `codec_decoder` (codes → 22 kHz audio).
- A JavaScript generation engine that follows NeMo's `do_tts`: the Arabic character tokenizer, text encoder,
  decoder, local transformer, sampling rules (temperature 0.6, top-k 80, classifier-free guidance 2.5),
  attention prior, end-of-speech rules and codec.
- **fp16 variant** (708 MB), made safe for WebGPU (see §3). The codec stays fp32 in every variant: it runs on WASM
  (see §3), where fp32 is exact and a bit faster than fp16.
- Long text is read one sentence per take, never two sentences together: two-sentence takes end early more often,
  and a retry then redoes both. A sentence over 180 letters is split at clauses, then words. Each take plays as
  soon as it is ready.
- A Web Worker runs everything off the main thread and caches the model files in the browser.
- Self-test with golden codes from Python, a benchmark, and check pages comparing WebGPU and fp16 with the CPU.

### Word timings
Bayan doesn't predict durations, so the timings come from its **attention**: at each step of generation, the
letter the model is attending to is already worked out for the attention prior. A word runs from the step where
the attention, which never moves backwards, reaches its first letter to the step where it reaches the next word.

- **The attention runs ahead of the sound.** Comma pauses show this: the real silence starts a median 7 frames
  (325 ms) after the attention reaches the comma (46 takes, 5 sentences, spread 3–12). The port shifts timings
  by those 7 frames, which also fixes the first word, since the attention has already passed it at step 0.
- A plain space hands over directly from one word to the next. Only punctuation leaves a gap. The last word ends
  where the sound fades, not at the end-of-speech step.
- Accuracy is ±0.1–0.2 s. `synthesize()` returns `words: [{ start, end }]` in seconds.

### Automatic retry for sentences cut short
About 1 take in 5 ends partway through, for example 2.3 s of a 3.6 s sentence. **NeMo's own `do_tts` does the
same** on 20 seeds (4/20 in NeMo, 4/20 in the port for one sentence). It comes from random sampling landing on
end-of-speech too early. NeMo has a guard against it, but Bayan's config turns it off.

- A take counts as finished only if it reached end-of-speech with the attention on one of the last 4 letters.
  In tests, every full take met this and every cut take was 17 or more letters short.
- Otherwise the sentence is generated again with a new seed, up to 3 takes. If none finishes, it raises
  `SynthesisFailed` and the page shows "something went wrong, please try again".
- Measured on WebGPU fp16: 40 of 40 sentences full length, with about 1 retry per 20 sentences.

---

## 2. Fixed: matching NeMo

- **Tokenizer.** In NeMo 3.0, `do_tts` maps "ar-MSA" to the English tokenizer. The port uses Bayan's Arabic
  character tokenizer (`arabic_MSA_chartokenizer`) explicitly, and the reference comparisons were patched to do
  the same.
- **Exactness.** About 30 checks compare every graph with NeMo, to about 1e-6. The fp32 self-test reproduces
  Python's golden codes: 192 of 192 identical.

---

## 3. Fixed: GPU and fp16 problems

### Buzz from the codec on WebGPU
In onnxruntime-web 1.31.1, the codec decoder on WebGPU outputs a steady ~173 Hz buzz instead of speech, at any
precision (waveform error about 100% against the CPU). The text encoder, decoder and local transformer are
correct on WebGPU. **Fix:** the codec always runs on WASM, where it matches NeMo exactly. It runs once per
sentence, so this costs about a third of the generation time.

### fp16 conversion on WebGPU
The CPU backend runs most "fp16" operations in fp32 without saying so, which hides fp16 problems. On WebGPU they
really run in fp16. Found and fixed:
1. **Grouped ConvTranspose** in the codec upsampler (54 groups) is wrong in onnxruntime-web's fp16 WebGPU
   kernel: 39% error at that layer. It is kept in fp32.
2. **The fp16 converter's Cast round trips.** onnxruntime's converter puts fp32 → fp16 → fp32 casts between
   operations that were meant to stay fp32, so values still passed through fp16:
   - the codec's length arithmetic (`frames × 1024` = 83,968) overflows fp16, causing wrong lengths, "tensor
     shape too large" errors and a hang;
   - the GELU's `x³` reaches 1.8 million and becomes infinite.

   The round trips are removed, the length arithmetic and every GELU chain stay fp32, and the graph is sorted
   again so it passes the ONNX checker.
3. Attention scores, the residual stream and the output logits fit fp16 and stay fp16.

---

## 4. Known differences from NeMo

- **KV cache.** NeMo's `do_tts` recomputes the whole sequence at every step, which is far too slow in a browser.
  With the cache, the attention prior affects only the newest step, the same as NeMo's own cached path
  (`infer_batch` with `use_kv_cache_for_inference`).
- **Long text** is read one sentence per take (a sentence over 180 letters is split further), each generated on
  its own. NeMo carries a little text history from one chunk to the next.
- **Random sampling** uses a seeded random number generator with inverse-CDF sampling instead of
  `torch.multinomial`. The distribution is the same, but the random numbers differ, so takes differ from NeMo's.
- With fp16, codes differ from the fp32 reference from early frames onward, because sampling turns tiny
  differences into different choices. Judge fp16 by listening, not by comparing codes.

## 5. Speed (Apple M4 Pro, Chrome; decoder and local transformer on WebGPU, codec on WASM)

| Precision | RTF | Decoder / step | Local transformer / step | Codec (9 s of audio) |
|---|---|---|---|---|
| fp32 | 0.93–0.97 | 16–17 ms | 41–43 ms | 2.9 s |
| fp16 | 0.98–0.99 | 18 ms | 40–41 ms | 3.1 s |

One step is 2 frames, about 93 ms of audio. fp16 doesn't make it faster: each step is limited by per-call
overhead (the local transformer makes 16 small calls in a row), not by the size of the weights. fp16 halves the
download.

## 6. Known limitations

- About as fast as real time: playback can wait on generation when a long sentence starts.
- The codec runs on WASM until the WebGPU buzz is traced to the operation that causes it.
- Diacritized (مشكول) text sounds much better, because that's how the voice was trained.
- Tested only on Apple Silicon in Chrome. Run the check pages on other GPUs and browsers before relying on them.

## 7. Credits and licence

- Bayan Arabic TTS v1.0 (`anwar-dev`), based on NVIDIA MagpieTTS: **NVIDIA Open Model License**.
- Audio codec: `nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps`.
- onnxruntime-web: MIT.
