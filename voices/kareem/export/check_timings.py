#!/usr/bin/env python3
"""Do the model's durations match where the sound really is?

Word timings in the browser are sums of the per-id durations the model outputs (VITS w_ceil; 1 frame = 256
samples = 11.6 ms at 22,050 Hz; each phoneme id owns the pad id after it, as in piper's alignments). This checks
that physically, on the shipped ONNX graph, with Piper's default noise (0.667 / 0.8), several runs per sentence:
  - pauses inside a sentence (, : ; and the space after them) of >= 13 frames (150 ms) -> the middle half is quiet;
    shorter ones are reported only (the model may bridge them);
  - each word's frames are loud (no word is placed over silence);
  - how far the real pause edge is from the predicted one;
  - the lead-in (^ and its pad, before the first phoneme) and the tail ($): length and level, i.e. is there an
    audible breath before the first word (Nabra had one)?

    python check_timings.py [--model ../web/model/kareem.onnx] [--runs 5]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SENTENCES = [
    "يَا أَيُّهَا النَّاسُ: اتَّقُوا رَبَّكُمْ.",
    "هَلْ تَعْلَمُ؟ نَعَمْ! أَعْلَمُ جَيِّدًا.",
    "قَالَ: «العِلْمُ نُورٌ»، ثُمَّ سَكَتَ.",
    "ذَهَبَ الطَّالِبُ إِلَى المَدْرَسَةِ، ثُمَّ عَادَ إِلَى البَيْتِ ظُهْرًا.",
    "الشَّمْسُ، وَالقَمَرُ، وَالنُّجُومُ؛ كُلُّهَا آيَاتٌ.",
    "قَرَأَ الكِتَابَ: فَصْلًا فَصْلًا! ثُمَّ نَامَ.",
    "هُوَ يُحِبُّ الحَلِيبَ، وَهِيَ تُحِبُّ الحَسَاءَ.",
    "حَمَلَ الوَلَدُ الكِتَابَ وَخَرَجَ مِنَ البَيْتِ.",
]
PAUSE = set(",:;")
HOP, SR = 256, 22050
LONG, SHORT, WIN = 13, 6, 13  # frames: 150 ms, 75 ms, edge search window


def frame_rms(wav):
    n = len(wav) // HOP
    return np.sqrt((wav[: n * HOP].reshape(n, HOP) ** 2).mean(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "..", "web", "model", "kareem.onnx"))
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    import onnxruntime as ort
    from piper import PiperVoice

    voice = PiperVoice.load(os.path.join(HERE, "..", "original", "ar_JO-kareem-medium.onnx"))
    idmap = voice.config.phoneme_id_map
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])

    fails, edge_err, pause_ratio, word_ratio, short_ratio = 0, [], [], [], []
    lead_ms, lead_level, onset_err, tail_ms, tail_level = [], [], [], [], []
    for text in SENTENCES:
        for ps in voice.phonemize(text):
            # groups: one per phoneme (its id + the pad after it); kinds
            ps = [p for p in ps if p in idmap]
            kinds = ["pause" if p in PAUSE else "space" if p == " " else "end" if p in ".?!" else "phone" for p in ps]
            ids = voice.phonemes_to_ids(ps)
            for run in range(a.runs):
                wav, dur = sess.run(None, {"input": np.array([ids], np.int64), "input_lengths": np.array([len(ids)], np.int64),
                                           "scales": np.array([0.667, 1.0, 0.8], np.float32)})
                wav, dur = wav.reshape(-1), dur.reshape(-1).astype(int)
                rms = frame_rms(wav)
                speech = np.median(rms[rms > 0.1 * rms.max()])
                cum = np.concatenate([[0], np.cumsum(dur)])
                # group g (phoneme g) covers ids 2 + 2g and 3 + 2g; ^ and its pad are ids 0, 1; $ is the last id
                g0 = lambda g: int(cum[2 + 2 * g])
                g1 = lambda g: int(cum[4 + 2 * g])
                # lead-in / tail
                lead = int(cum[2])
                lead_ms.append(lead * HOP / SR * 1000)
                lead_level.append(float(rms[:lead].mean() / speech) if lead else 0.0)
                q = rms > 0.2 * speech
                onset = int(np.argmax(q))
                onset_err.append(onset - lead)
                tail = int(dur[-1])
                tail_ms.append(tail * HOP / SR * 1000)
                tail_level.append(float(rms[len(rms) - tail:].mean() / speech) if tail else 0.0)
                k = 0
                while k < len(ps):
                    if kinds[k] in ("pause", "space"):
                        j = k
                        while j < len(ps) and kinds[j] in ("pause", "space"):
                            j += 1
                        if "pause" in kinds[k:j] and j < len(ps) and kinds[j] != "end":
                            a0, a1 = g0(k), g0(j)
                            if SHORT <= a1 - a0 < LONG:
                                short_ratio.append(float(rms[a0 + 1:a1 - 1].mean() / speech))
                            elif a1 - a0 >= LONG:
                                # the middle half: at 11.6 ms per frame the word before decays and the next onset
                                # starts over a few frames (coarticulation), which the edge statistics measure
                                m = (a1 - a0) // 4
                                r = float(rms[a0 + m:a1 - m].mean() / speech)
                                pause_ratio.append(r)
                                if r > 0.25:
                                    fails += 1
                                    print(f"  [FAIL] {text[:25]}… run {run}: pause frames {a0}-{a1} level {r:.2f} of speech")
                            qq = rms < 0.2 * speech
                            if a1 - a0 >= SHORT and qq[a0:a1].any():
                                lo = a0
                                while lo > a0 - WIN and lo - 1 >= 0 and qq[lo - 1]:
                                    lo -= 1
                                while lo < a1 and not qq[lo]:
                                    lo += 1
                                hi = a1
                                while hi > lo and not qq[hi - 1]:
                                    hi -= 1
                                while hi < a1 + WIN and hi < len(qq) and qq[hi]:
                                    hi += 1
                                edge_err += [lo - a0, hi - a1]
                        k = j
                    elif kinds[k] == "phone":
                        j = k
                        while j < len(ps) and kinds[j] == "phone":
                            j += 1
                        r = float(rms[g0(k):g1(j - 1)].mean() / speech)
                        word_ratio.append(r)
                        if r < 0.3:
                            fails += 1
                            print(f"  [FAIL] {text[:25]}… run {run}: word frames {g0(k)}-{g1(j - 1)} level {r:.2f}")
                        k = j
                    else:
                        k += 1
        print(f"[{'OK' if not fails else '..'}] {text}")

    e = np.array(edge_err)
    ms = HOP / SR * 1000
    print(f"\npause regions >= 150 ms: {len(pause_ratio)}, level inside: median {np.median(pause_ratio):.3f} max {max(pause_ratio):.3f} of speech")
    if short_ratio:
        print(f"short pauses (75-150 ms, not judged): {len(short_ratio)}, level median {np.median(short_ratio):.2f} max {max(short_ratio):.2f}")
    print(f"words: {len(word_ratio)}, level inside words: median {np.median(word_ratio):.2f} min {min(word_ratio):.2f}")
    print(f"pause edges, real minus predicted: median {np.median(e):+.0f} frames, 90% within ±{np.percentile(np.abs(e), 90):.0f} "
          f"({np.percentile(np.abs(e), 90) * ms:.0f} ms), max |{np.abs(e).max():.0f}| ({np.abs(e).max() * ms:.0f} ms); n={len(e)}")
    print(f"lead-in (^ + pad): median {np.median(lead_ms):.0f} ms (max {max(lead_ms):.0f}), level median {np.median(lead_level):.3f} "
          f"max {max(lead_level):.3f} of speech; first loud frame minus first phoneme: median {np.median(onset_err):+.0f} frames, "
          f"range {min(onset_err):+d}..{max(onset_err):+d}")
    print(f"tail ($): median {np.median(tail_ms):.0f} ms, level median {np.median(tail_level):.3f} max {max(tail_level):.3f} of speech")
    print("ALL TIMING CHECKS PASSED" if not fails else f"{fails} TIMING CHECK(S) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
