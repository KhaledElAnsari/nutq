#!/usr/bin/env python3
"""Do the model's durations match where the sound really is?

Word timings in the browser are sums of the per-token durations the model outputs (1 frame = 600 samples).
This checks that physically, on the shipped ONNX graph:
  - pauses inside a sentence (: ! … , ; ? and the space after them) of >= 6 frames (150 ms) -> the audio is
    quiet in exactly those frames; shorter ones are reported only (the model often bridges a comma);
  - each word's frames are loud (no word is placed over silence);
  - the leading/trailing pad tokens are quiet.
Also measures how far the real pause edge is from the predicted one (should be ~0, unlike Bayan's 7-frame lead).

    python check_timings.py [--model ../web/model/nabra.onnx] [--runs 5]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SENTENCES = [
    "يَا أَيُّهَا النَّاسُ: اتَّقُوا رَبَّكُمْ.",
    "هَلْ تَعْلَمُ؟ نَعَمْ! أَعْلَمُ جَيِّدًا.",
    "قَالَ: «العِلْمُ نُورٌ»، ثُمَّ سَكَتَ.",
    "ذَهَبَ الطَّالِبُ إِلَى المَدْرَسَةِ... ثُمَّ عَادَ.",
    "الشَّمْسُ, وَالقَمَرُ, وَالنُّجُومُ; كُلُّهَا آيَاتٌ.",
    "قَرَأَ الكِتَابَ: فَصْلًا فَصْلًا! ثُمَّ نَامَ.",
]
PAUSE = set(":!…,;?.")
SPF, SR = 600, 24000


def frame_rms(wav):
    n = len(wav) // SPF
    return np.sqrt((wav[: n * SPF].reshape(n, SPF) ** 2).mean(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "..", "web", "model", "nabra.onnx"))
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    import onnxruntime as ort
    from misaki import espeak
    from arabic_g2p import clean_phonemes, normalize_text

    cfg = json.load(open(os.path.join(os.path.dirname(a.model), "nabra_config.json"), encoding="utf-8"))
    vocab = cfg["vocab"]
    voice = np.fromfile(os.path.join(os.path.dirname(a.model), cfg["voice"]["file"]), "<f4").reshape(510, 256)
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    g2p = espeak.EspeakG2P(language="ar")

    fails, edge_err, pause_ratio, word_ratio, short_ratio = 0, [], [], [], []
    for text in SENTENCES:
        ps = clean_phonemes(g2p(normalize_text(text)[0])[0])
        chars = [c for c in ps if c in vocab]
        ids = [0] + [vocab[c] for c in chars] + [0]
        kinds = ["pad"] + ["pause" if c in PAUSE else "space" if c == " " else "phone" for c in chars] + ["pad"]
        for run in range(a.runs):
            wav, dur = sess.run(None, {"input_ids": np.array([ids], np.int64),
                                       "style": voice[len(ps) - 1][None], "speed": np.array([1.0], np.float32)})
            rms = frame_rms(wav)
            start = np.concatenate([[0], np.cumsum(dur)])
            speech = np.median(rms[rms > 0.1 * rms.max()])
            # pause regions: maximal runs of pause/space tokens containing at least one pause mark, mid-sentence
            k = 1
            while k < len(ids) - 1:
                if kinds[k] in ("pause", "space"):
                    j = k
                    while j < len(ids) - 1 and kinds[j] in ("pause", "space"):
                        j += 1
                    if "pause" in kinds[k:j] and j < len(ids) - 1:  # not the sentence end
                        a0, a1 = int(start[k]), int(start[j])
                        if 3 <= a1 - a0 < 6:
                            # short pause (< 150 ms): the model often bridges it (e.g. after a comma); its
                            # level is reported but not judged
                            short_ratio.append(float(rms[a0 + 1:a1 - 1].mean() / speech))
                        elif a1 - a0 >= 6:
                            inner = rms[a0 + 1:a1 - 1]
                            r = float(inner.mean() / speech)
                            pause_ratio.append(r)
                            if r > 0.25:
                                fails += 1
                                print(f"  [FAIL] {text[:25]}… run {run}: pause frames {a0}-{a1} level {r:.2f} of speech")
                        # where does the audio actually go quiet / loud again? (threshold 20% of speech)
                        # measured for every pause (>= 3 frames) that has real silence inside it
                        q = rms < 0.2 * speech
                        if a1 - a0 >= 3 and q[a0:a1].any():
                            lo = a0
                            while lo > a0 - 6 and lo - 1 >= 0 and q[lo - 1]:
                                lo -= 1
                            while lo < a1 and not q[lo]:
                                lo += 1
                            hi = a1
                            while hi > lo and not q[hi - 1]:
                                hi -= 1
                            while hi < a1 + 6 and hi < len(q) and q[hi]:
                                hi += 1
                            edge_err += [lo - a0, hi - a1]
                    k = j
                else:
                    k += 1
            # every word (run of phone tokens) must be audible
            k = 1
            while k < len(ids) - 1:
                if kinds[k] == "phone":
                    j = k
                    while j < len(ids) - 1 and kinds[j] == "phone":
                        j += 1
                    r = float(rms[int(start[k]):int(start[j])].mean() / speech)
                    word_ratio.append(r)
                    if r < 0.3:
                        fails += 1
                        print(f"  [FAIL] {text[:25]}… run {run}: word frames {int(start[k])}-{int(start[j])} level {r:.2f}")
                    k = j
                else:
                    k += 1
        print(f"[{'OK' if not fails else '..'}] {text}")

    e = np.array(edge_err)
    print(f"\npause regions: {len(pause_ratio)}, level inside pauses: median {np.median(pause_ratio):.3f} "
          f"max {max(pause_ratio):.3f} of speech")
    if short_ratio:
        print(f"short pauses (< 150 ms, not judged): {len(short_ratio)}, level median {np.median(short_ratio):.2f} "
              f"max {max(short_ratio):.2f} of speech")
    print(f"words: {len(word_ratio)}, level inside words: median {np.median(word_ratio):.2f} min {min(word_ratio):.2f}")
    print(f"pause edges, real minus predicted (frames of 25 ms): median {np.median(e):+.0f}, "
          f"90% within ±{np.percentile(np.abs(e), 90):.0f}, max |{np.abs(e).max():.0f}|")
    print("ALL TIMING CHECKS PASSED" if not fails else f"{fails} TIMING CHECK(S) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
