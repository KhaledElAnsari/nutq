#!/usr/bin/env python3
"""
Export Nabra-82M (Kokoro-82M fine-tuned for MSA Arabic) to ONNX for the browser, and check the port.

    python export_nabra_onnx.py --src ../original --out ../web/model [--fp16]

Writes to --out:
    nabra.onnx            fp32 graph: (input_ids[1,T] int64, style[1,256] f32, speed[1] f32)
                          -> (waveform[N] f32 @ 24 kHz, durations[T] int64 frames; 1 frame = 600 samples)
    nabra_fp16.onnx       fp16 weights/math, fp32 inputs/outputs (with --fp16)
    voice_af_msa.bin      the voicepack, float32 [510, 256] row-major (row = phoneme-string length - 1)
    nabra_config.json     vocab, constants and golden test cases for the browser self-test

Checks (each prints [OK] / [FAIL]; the run must end with ALL CHECKS PASSED):
  1. the tokenizer here reproduces KModel.forward (demo vocab) exactly
  2. noise-free graph (random ops patched to 0) vs PyTorch noise-free: durations identical, spectra ~equal
     (sample-exact is impossible: see ../tools/diagnose_decoder.py)
  3. shipped graph vs PyTorch: durations identical; waveform length = 600 * sum(durations); spectra close
  4. speech health (voiced share, pitch spread, loudness) on the shipped graph
  5. fp16 vs fp32 on CPU: durations, spectra (CPU only: GPU problems need web/dev/check.html)
"""
import argparse
import contextlib
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 600  # duration frame -> F0 frame x2 -> generator x60 x istft hop 5
EXTRA_SYMBOLS = {"ʕ": 7, "ħ": 8}  # trained slots for ع / ح, missing from the published config.json

# Fully diacritized test sentences (MSA). Short ones first.
TEST_TEXTS = [
    "عَلِيٌّ حَسَنٌ.",
    "الطَّقْسُ اليَوْمَ مُشْمِسٌ، وَالسَّمَاءُ صَافِيَةٌ تَمَامًا.",
    "مَا هِيَ عَاصِمَةُ جُمْهُورِيَّةِ مِصْرَ العَرَبِيَّةِ؟",
    "قَرَأْتُ كِتَابًا رَائِعًا عَنْ تَارِيخِ الحَضَارَةِ العَرَبِيَّةِ.",
    "هَلْ يُمْكِنُكَ أَنْ تُرْشِدَنِي إِلَى أَقْرَبِ مَحَطَّةٍ لِلْقِطَارِ مِنْ فَضْلِكَ؟",
    "اجْتَمَعَ العُلَمَاءُ لِمُنَاقَشَةِ أَحْدَثِ الاكْتِشَافَاتِ فِي مَجَالِ الذَّكَاءِ الاصْطِنَاعِيِّ.",
]

FAILS = []


def check(ok, msg):
    print(("[OK]   " if ok else "[FAIL] ") + msg)
    if not ok:
        FAILS.append(msg)


@contextlib.contextmanager
def no_noise():
    """Make Kokoro's decoder deterministic: initial phase and NSF noise -> 0."""
    saved = torch.rand, torch.randn_like
    torch.rand = lambda *a, **k: torch.zeros(*a, **{x: y for x, y in k.items() if x in ("device", "dtype")})
    torch.randn_like = lambda t, **k: torch.zeros_like(t)
    try:
        yield
    finally:
        torch.rand, torch.randn_like = saved


@contextlib.contextmanager
def safe_atan2():
    """PyTorch: atan2(0, 0) = 0. The ONNX export of atan2 is Atan(y / x) plus sign fixes, so 0/0 gives NaN.
    Kokoro's CustomSTFT takes atan2 of the harmonic source's spectrum; on WebGPU fp16 tiny bins round to exactly
    0 and about 1 take in 10 became all-NaN (one NaN spreads through InstanceNorm). Where x = y = 0, use x = 1:
    atan2(0, 1) = 0, PyTorch's value; every other input is unchanged."""
    orig = torch.atan2

    def atan2(y, x, **kw):
        both_zero = (x == 0) & (y == 0)
        return orig(y, torch.where(both_zero, torch.ones_like(x), x), **kw)

    torch.atan2 = atan2
    try:
        yield
    finally:
        torch.atan2 = orig


def tokenize(ps, vocab):
    return [0] + [vocab[c] for c in ps if c in vocab] + [0]


def export(model, path, example):
    with safe_atan2():
        _export(model, path, example)


def _export(model, path, example):
    torch.onnx.export(
        model, example, path,
        input_names=["input_ids", "style", "speed"],
        output_names=["waveform", "durations"],
        dynamic_axes={"input_ids": {1: "T"}, "waveform": {0: "N"}, "durations": {0: "T"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    import onnx
    m = onnx.load(path)
    n = _inline_squeeze_ifs(m)
    onnx.checker.check_model(m)
    onnx.save(m, path)
    print(f"  exported {os.path.basename(path)} ({n} squeeze-If nodes inlined)")


def _inline_squeeze_ifs(m):
    """x.squeeze(1) on F0_proj / N_proj (Conv1d with 1 output channel) exports as If(dim1 == 1, Squeeze, Identity).
    The condition is always true; an If also forces a GPU->CPU round trip and confuses the fp16 converter.
    Replace each with the Squeeze from its then-branch."""
    import onnx
    from onnx import numpy_helper
    g, count = m.graph, 0
    conv_out = {}
    inits = {i.name: i for i in g.initializer}
    for nd in g.node:
        if nd.op_type == "Conv" and nd.input[1] in inits:
            conv_out[nd.output[0]] = inits[nd.input[1]].dims[0]
    for k, nd in enumerate(g.node):
        if nd.op_type != "If":
            continue
        br = {a.name: a.g for a in nd.attribute}
        then, other = br["then_branch"].node, br["else_branch"].node
        if not (len(then) == 2 and then[0].op_type == "Constant" and then[1].op_type == "Squeeze"
                and len(other) == 1 and other[0].op_type == "Identity" and other[0].input[0] == then[1].input[0]):
            continue
        x = then[1].input[0]
        axes = numpy_helper.to_array(then[0].attribute[0].t)
        assert conv_out.get(x) == 1 and axes.tolist() in ([1], 1), (nd.name, conv_out.get(x), axes)
        axes_name = nd.name + "_axes"
        g.initializer.append(numpy_helper.from_array(axes.reshape(-1).astype(np.int64), axes_name))
        g.node[k].CopyFrom(onnx.helper.make_node("Squeeze", [x, axes_name], list(nd.output), name=nd.name + "_inlined"))
        count += 1
    return count


def log_mel(wav):
    import librosa
    m = librosa.feature.melspectrogram(y=wav, sr=SAMPLE_RATE, n_fft=1024, hop_length=256, n_mels=80)
    return np.log(m + 1e-5)


def mel_distance(a, b):
    """Mean |log-mel| difference in dB-like units over frames where either is not silent."""
    n = min(len(a), len(b))
    A, B = log_mel(a[:n]), log_mel(b[:n])
    loud = (A > np.log(1e-3)) | (B > np.log(1e-3))
    return float(np.abs(A - B)[loud].mean())


def speech_health(wav):
    import librosa
    f0, voiced, _ = librosa.pyin(wav, fmin=60, fmax=500, sr=SAMPLE_RATE, frame_length=1024)
    rms = librosa.feature.rms(y=wav, frame_length=1024, hop_length=256)[0]
    loud = rms[rms > 0.1 * np.median(rms)]
    return {
        "voiced": float(np.mean(voiced)),
        "pitch_spread": float(np.nanstd(f0[voiced])) if voiced.any() else 0.0,
        "rms": float(np.sqrt(np.mean(wav ** 2))),
        "modulation": float(np.std(loud) / np.mean(loud)) if len(loud) else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "..", "original"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "web", "model"))
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--wavs", default=None, help="folder for wav files to listen to")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import onnxruntime as ort
    import soundfile as sf
    from kokoro import KModel
    from kokoro.model import KModelForONNX
    from misaki import espeak
    from arabic_g2p import clean_phonemes

    cfg_path = os.path.join(args.src, "config.json")
    config = json.load(open(cfg_path, encoding="utf-8"))
    demo_vocab = config["vocab"]
    vocab = {**demo_vocab, **EXTRA_SYMBOLS}
    assert not set(EXTRA_SYMBOLS.values()) & set(demo_vocab.values())

    kmodel = KModel(repo_id="oddadmix/Nabra-82M-v0.1", config=cfg_path,
                    model=os.path.join(args.src, "kokoro_arabic.pth"), disable_complex=True).eval()
    wrapper = KModelForONNX(kmodel).eval()
    pack = torch.load(os.path.join(args.src, "af_msa.pt"), map_location="cpu", weights_only=True)
    print("voicepack", tuple(pack.shape))

    g2p = espeak.EspeakG2P(language="ar")
    cases = []
    for t in TEST_TEXTS:
        raw, _ = g2p(t)
        ps = clean_phonemes(raw)
        cases.append({"text": t, "espeak": raw, "phonemes": ps,
                      "ids": tokenize(ps, vocab), "ids_demo": tokenize(ps, demo_vocab)})
        print(f"  {t}\n    {ps}")

    def feeds(case, key="ids", speed=1.0):
        ids = torch.LongTensor([case[key]])
        style = pack[len(case["phonemes"]) - 1].reshape(1, 256).float()
        return ids, style, torch.FloatTensor([speed])

    # 1. our tokenizer == KModel.forward (what the demo runs)
    with torch.no_grad(), no_noise():
        for c in cases[:2]:
            ids, style, sp = feeds(c, "ids_demo")
            ref = kmodel(c["phonemes"], style, 1.0, return_output=True)
            mine, dur = wrapper(ids, style, sp)
            check(torch.equal(ref.pred_dur, dur) and torch.allclose(ref.audio, mine, atol=1e-6),
                  f"tokenizer reproduces KModel.forward (demo vocab): {c['text'][:20]}…")

    ex = feeds(cases[1])
    # 2. noise-free graph vs PyTorch noise-free
    det_path = os.path.join(args.out, "_check_nonoise.onnx")
    with torch.no_grad(), no_noise():
        export(wrapper, det_path, ex)
    det = ort.InferenceSession(det_path, providers=["CPUExecutionProvider"])
    for c in cases:
        for speed in (1.0, 1.3):
            ids, style, sp = feeds(c, speed=speed)
            with torch.no_grad(), no_noise():
                rw, rd = wrapper(ids, style, sp)
            ow, od = det.run(None, {"input_ids": ids.numpy(), "style": style.numpy(), "speed": sp.numpy()})
            # Sample-exact equality is not possible: the sine source takes sin() of a phase that grows to
            # thousands of radians, so float32 rounding (F0 differs ~4e-6 relative) moves samples by ~0.05.
            # PyTorch itself moves as much when F0 is scaled by 1+1e-6 (../tools/diagnose_decoder.py). So: durations
            # exact, waveform the same length, and the spectra no further from PyTorch than twice what that
            # 1e-6 F0 nudge does to PyTorch itself (measured per sentence).
            orig = kmodel.predictor.F0Ntrain
            kmodel.predictor.F0Ntrain = lambda *a: (lambda f, n: (f * (1 + 1e-6), n))(*orig(*a))
            try:
                with torch.no_grad(), no_noise():
                    pw, _ = wrapper(ids, style, sp)
            finally:
                kmodel.predictor.F0Ntrain = orig
            floor = mel_distance(pw.numpy(), rw.numpy())
            same_len = ow.shape == rw.shape
            md = mel_distance(ow, rw.numpy())
            check(np.array_equal(od, rd.numpy()) and same_len and md < 2 * floor + 0.005,
                  f"no-noise graph = PyTorch (speed {speed}, T={ids.shape[1]}): durations equal, "
                  f"same length, spectra {md:.4f} (PyTorch vs itself with F0 x (1+1e-6): {floor:.4f})")
    os.remove(det_path)

    # 3./4. shipped graph
    path = os.path.join(args.out, "nabra.onnx")
    with torch.no_grad():
        export(wrapper, path, ex)
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    golden = []
    for i, c in enumerate(cases):
        ids, style, sp = feeds(c)
        with torch.no_grad():
            rw, rd = wrapper(ids, style, sp)
        ow, od = sess.run(None, {"input_ids": ids.numpy(), "style": style.numpy(), "speed": sp.numpy()})
        check(np.array_equal(od, rd.numpy()), f"shipped graph durations = PyTorch ({len(od)} tokens)")
        check(len(ow) == SAMPLES_PER_FRAME * int(od.sum()),
              f"waveform length {len(ow)} = 600 x sum(durations) {int(od.sum())}")
        md = mel_distance(ow, rw.numpy())
        # reference: two PyTorch runs differ only by their noise
        with torch.no_grad():
            rw2, _ = wrapper(ids, style, sp)
        md_ref = mel_distance(rw2.numpy(), rw.numpy())
        check(md < max(2 * md_ref, 0.1), f"spectra ONNX vs PyTorch {md:.3f} (PyTorch vs itself {md_ref:.3f})")
        h = speech_health(ow)
        check(h["voiced"] > 0.4 and h["pitch_spread"] > 10 and h["rms"] > 0.02 and h["modulation"] > 0.3,
              "speech health: voiced {voiced:.0%}, pitch spread {pitch_spread:.0f} Hz, rms {rms:.3f}, "
              "modulation {modulation:.2f}".format(**h))
        golden.append({"durations": od.tolist(), "samples": len(ow), "rms": round(h["rms"], 4)})
        if args.wavs:
            os.makedirs(args.wavs, exist_ok=True)
            sf.write(os.path.join(args.wavs, f"{i}_onnx.wav"), ow, SAMPLE_RATE)
            # demo behaviour (ع/ح dropped) for comparison by ear
            ids_d, style_d, sp_d = feeds(c, "ids_demo")
            wd, _ = sess.run(None, {"input_ids": ids_d.numpy(), "style": style_d.numpy(), "speed": sp_d.numpy()})
            sf.write(os.path.join(args.wavs, f"{i}_demo_vocab.wav"), wd, SAMPLE_RATE)

    # 5. fp16
    variants = {"fp32": "nabra.onnx"}
    if args.fp16:
        from make_fp16 import to_fp16
        p16 = os.path.join(args.out, "nabra_fp16.onnx")
        to_fp16(path, p16, [dict(zip(["input_ids", "style", "speed"], (x.numpy() for x in feeds(c))))
                            for c in cases])
        s16 = ort.InferenceSession(p16, providers=["CPUExecutionProvider"])
        for c, g in zip(cases, golden):
            ids, style, sp = feeds(c)
            w16, d16 = s16.run(None, {"input_ids": ids.numpy(), "style": style.numpy(), "speed": sp.numpy()})
            same = float(np.mean(np.array(d16) == np.array(g["durations"]))) if len(d16) == len(g["durations"]) else 0
            w32, _ = sess.run(None, {"input_ids": ids.numpy(), "style": style.numpy(), "speed": sp.numpy()})
            md = mel_distance(w16, w32)
            h = speech_health(w16)
            check(same >= 0.9 and md < 0.6 and h["voiced"] > 0.4 and h["rms"] > 0.02,
                  f"fp16 (CPU): durations {same:.0%} equal, spectra vs fp32 {md:.3f}, voiced {h['voiced']:.0%}, rms {h['rms']:.3f}")
        variants["fp16"] = "nabra_fp16.onnx"

    # voicepack + config
    pack.reshape(510, 256).float().numpy().astype("<f4").tofile(os.path.join(args.out, "voice_af_msa.bin"))
    out_cfg = {
        "model": "oddadmix/Nabra-82M-v0.1",
        "sample_rate": SAMPLE_RATE,
        "samples_per_frame": SAMPLES_PER_FRAME,
        "max_phonemes": 510,
        "voice": {"file": "voice_af_msa.bin", "rows": 510, "dim": 256},
        "variants": variants,
        "vocab": vocab,
        "extra_symbols": EXTRA_SYMBOLS,
        "tests": [{"text": c["text"], "espeak": c["espeak"], "phonemes": c["phonemes"], "ids": c["ids"], **g}
                  for c, g in zip(cases, golden)],
    }
    with open(os.path.join(args.out, "nabra_config.json"), "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, ensure_ascii=False, indent=1)

    print()
    if FAILS:
        print(f"{len(FAILS)} CHECK(S) FAILED")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
