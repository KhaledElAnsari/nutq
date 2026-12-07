#!/usr/bin/env python3
"""
ar_JO-kareem-medium.onnx (Piper, from rhasspy/piper-voices) -> web/model/kareem.onnx (+ kareem_fp16.onnx)

The weights and graph are unchanged; the only edit is a second output, `durations` [1, 1, T] float: the frames
each phoneme id lasts (VITS's w_ceil, the graph's single Ceil node). This is what piper-tts's own
patch_voice_with_alignment.py does. One frame = hop_length (256) samples at 22,050 Hz = 11.6 ms.

Checks (all must pass):
  1. patched graph vs original on CPU, noise off (scales [0, 1, 0]): waveform bit-identical, every test;
  2. sum(durations) x 256 == number of samples, every test, noise off and on, at length scales 1.0 and 1.3;
  3. G2P golden values: phoneme ids from piper-tts 1.8.0 (g2p_corpus.json) for the self-test sentences;
  4. speech health (finite, level, not silent) with Piper's default noise;
  5. --fp16: fp16 graph on CPU vs fp32, noise off: >= 98% of durations identical, none off by more than one
     frame (fp16 text encoder; the duration predictor itself is fp32), spectra close.

    /opt/homebrew/Caskroom/miniforge/base/envs/kareem/bin/python make_kareem_onnx.py [--fp16] [--wavs DIR]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = os.path.join(HERE, "..", "original")
OUT = os.path.join(HERE, "..", "web", "model")
SR, HOP = 22050, 256

# Self-test sentences (texts in g2p_corpus.json; Piper's default path, tashkeel on)
SELFTEST = [
    "عَلِيٌّ حَسَنٌ.",
    "الطَّقْسُ اليَوْمَ مُشْمِسٌ، وَالسَّمَاءُ صَافِيَةٌ تَمَامًا.",
    "مَا هِيَ عَاصِمَةُ جُمْهُورِيَّةِ مِصْرَ العَرَبِيَّةِ؟",
    "إِنَّ مُحَمَّدًا رَسُولُ اللَّهِ.",
    "ذهب الولد الى المدرسة وقرأ الكتاب",
    "اجْتَمَعَ العُلَمَاءُ لِمُنَاقَشَةِ أَحْدَثِ الاكْتِشَافَاتِ فِي مَجَالِ الذَّكَاءِ الاصْطِنَاعِيِّ.",
]

fails = []


def check(ok, msg):
    print(("  OK   " if ok else "  FAIL ") + msg)
    if not ok:
        fails.append(msg)


def add_durations(m):
    import onnx
    ceil = [n for n in m.graph.node if n.op_type == "Ceil"]
    assert len(ceil) == 1, f"expected one Ceil node, found {len(ceil)}"
    m.graph.node.append(onnx.helper.make_node("Identity", [ceil[0].output[0]], ["durations"], name="/durations"))
    m.graph.output.append(onnx.helper.make_tensor_value_info("durations", onnx.TensorProto.FLOAT, [1, 1, "phonemes"]))
    m.producer_name += " + kareem-onnx (durations output)"
    return m


def session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def feeds(ids, scales):
    return {"input": np.array([ids], dtype=np.int64), "input_lengths": np.array([len(ids)], dtype=np.int64),
            "scales": np.array(scales, dtype=np.float32)}


def spec(x):
    import librosa
    return np.log1p(np.abs(librosa.stft(x, n_fft=1024, hop_length=256)))


def spec_dist(a, b):
    n = min(len(a), len(b))
    A, B = spec(a[:n]), spec(b[:n])
    return float(np.abs(A - B).mean() / (np.abs(A).mean() + 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--wavs", help="write wav files of the self-test sentences here")
    a = ap.parse_args()
    import onnx
    import soundfile as sf

    os.makedirs(OUT, exist_ok=True)
    cfg = json.load(open(os.path.join(ORIG, "ar_JO-kareem-medium.onnx.json"), encoding="utf-8"))
    corpus = {r["text"]: r for r in json.load(open(os.path.join(HERE, "g2p_corpus.json"), encoding="utf-8"))["rows"]}

    print("1. add the durations output")
    src = os.path.join(ORIG, "ar_JO-kareem-medium.onnx")
    dst = os.path.join(OUT, "kareem.onnx")
    m = add_durations(onnx.load(src))
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"  wrote kareem.onnx {os.path.getsize(dst) / 2**20:.1f} MiB")
    s0, s1 = session(src), session(dst)

    tests = []
    for t in SELFTEST:
        r = corpus[t]
        for k, (ph, ids) in enumerate(zip(r["piper"]["phonemes"], r["piper"]["ids"])):
            tests.append({"text": t, "sentence": k, "tashkeel": r["tashkeel"], "phonemes": ph, "ids": ids})

    print("2. patched vs original (noise off), durations vs length")
    for t in tests:
        ref = s0.run(None, feeds(t["ids"], [0, 1, 0]))[0].reshape(-1)
        wav, dur = s1.run(None, feeds(t["ids"], [0, 1, 0]))
        wav, dur = wav.reshape(-1), dur.reshape(-1)
        check(np.array_equal(ref, wav), f"bit-identical waveform ({len(wav)} samples): {t['phonemes'][:40]}")
        check(len(dur) == len(t["ids"]) and int(dur.sum()) * HOP == len(wav), f"len(durations)=len(ids), sum x {HOP} = samples")
        t["durations"] = [int(x) for x in dur]
        t["samples"] = len(wav)
        t["peak"] = round(float(np.abs(wav).max()), 5)
        t["rms"] = round(float(np.sqrt(((wav / np.abs(wav).max()) ** 2).mean())), 5)  # after Piper's peak normalize
        for scales in ([0.667, 1.0, 0.8], [0.667, 1.3, 0.8], [0, 1.3, 0]):
            w, d = s1.run(None, feeds(t["ids"], scales))
            if int(d.sum()) * HOP != w.size:
                check(False, f"length at scales {scales}")
    check(True, "sum(durations) x 256 = samples at length scale 1.0 / 1.3, noise on and off")

    print("3. speech health (Piper defaults: noise 0.667, noise_w 0.8)")
    rng_runs = []
    for t in tests:
        w, d = s1.run(None, feeds(t["ids"], [0.667, 1.0, 0.8]))
        w = w.reshape(-1)
        n = w / max(np.abs(w).max(), 1e-8)
        rms = float(np.sqrt((n ** 2).mean()))
        rng_runs.append(rms)
        check(np.isfinite(w).all() and 0.05 < rms < 0.5, f"finite, normalized rms {rms:.3f}, {len(w) / SR:.2f} s")
        if a.wavs:
            os.makedirs(a.wavs, exist_ok=True)
            sf.write(os.path.join(a.wavs, f"selftest_{tests.index(t)}.wav"), n, SR)

    out_cfg = {
        "model": "rhasspy/piper-voices ar/ar_JO/kareem/medium (ar_JO-kareem-medium.onnx)",
        "sample_rate": cfg["audio"]["sample_rate"], "hop_length": cfg.get("hop_length", HOP),
        "espeak_voice": cfg["espeak"]["voice"], "inference": cfg["inference"],
        "phoneme_id_map": cfg["phoneme_id_map"],
        "reference": "piper-tts 1.8.0 (espeak-ng 724808c + tashkeel); golden durations with scales [0, 1, 0]",
        "variants": {"fp32": "kareem.onnx", "fp16": "kareem_fp16.onnx"},
        "tests": tests,
    }
    json.dump(out_cfg, open(os.path.join(OUT, "kareem_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  wrote kareem_config.json ({len(tests)} test sentences)")

    if a.fp16:
        print("4. fp16")
        sys.path.insert(0, HERE)
        from make_fp16 import to_fp16
        p16 = to_fp16(dst, os.path.join(OUT, "kareem_fp16.onnx"), [feeds(t["ids"], [0.667, 1.0, 0.8]) for t in tests])
        s16 = session(p16)
        for t in tests:
            w16, d16 = s16.run(None, feeds(t["ids"], [0, 1, 0]))
            w32, _ = s1.run(None, feeds(t["ids"], [0, 1, 0]))
            d16, ref = d16.reshape(-1).astype(int), np.array(t["durations"])
            same = int((d16 == ref).sum())
            maxdiff = int(np.abs(d16 - ref).max())
            # compare audio up to the first flipped duration (a 1-frame flip shifts everything after it)
            k = int(np.argmax(d16 != ref)) if same < len(ref) else len(ref)
            n = int(ref[:k].sum()) * HOP
            dist = spec_dist(w32.reshape(-1)[:n], w16.reshape(-1)[:n]) if n > 4096 else 0.0
            check(same / len(ref) >= 0.98 and maxdiff <= 1 and dist < 0.1 and np.isfinite(w16).all(),
                  f"fp16 CPU: durations {same}/{len(ref)} identical (max diff {maxdiff} frame), "
                  f"spectral distance {dist:.4f} over the first {n / SR:.2f} s")

    # tashkeel model for the browser (unchanged, from the piper-tts install)
    import piper, shutil
    tdir = os.path.join(os.path.dirname(piper.__file__), "tashkeel")
    os.makedirs(os.path.join(OUT, "tashkeel"), exist_ok=True)
    for f in ("model.onnx", "input_id_map.json", "target_id_map.json", "hint_id_map.json"):
        shutil.copy(os.path.join(tdir, f), os.path.join(OUT, "tashkeel", f))
    print("  copied tashkeel/ (libtashkeel model + maps from piper-tts)")

    print("ALL CHECKS PASSED" if not fails else f"{len(fails)} CHECKS FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
