#!/usr/bin/env python3
"""
Finds which ONNX graph breaks in fp16 with the real weights and builds a "mixed" variant
(fp16 where it is safe, fp32 where it is not). Runs on CPU, no NeMo needed.

  python fix_fp16.py --onnx ../web/model
Then in the page choose precision "mixed".
"""
import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_bayan_onnx as ex  # noqa: E402

TEXT = "إِنَّ الْعِلْمَ نُورٌ يُضِيءُ طَرِيقَ الْإِنْسَانِيَّةِ."
GRAPHS = ["text_encoder", "decoder_step", "lt_sample", "codec_decoder"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="../web/model")
    ap.add_argument("--steps", type=int, default=8, help="decoder steps compared exactly")
    a = ap.parse_args()
    cfg_path = os.path.join(a.onnx, "bayan_config.json")
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    v32, v16 = cfg["variants"]["fp32"], cfg["variants"].get("fp16")
    if not v16:
        sys.exit("no fp16 variant in bayan_config.json — re-run the exporter with --fp16")
    t = cfg["tokenizer"]
    ids = ex.ArabicTokenizerPort(t["tokens"], t["offset"], t["punct"], t["pad_with_space"], t["eos_id"]).encode(TEXT)
    ctx = np.fromfile(os.path.join(a.onnx, "voice_ctx.bin"), "<f4").reshape(cfg["ctx_len"], cfg["d_model"])
    bos = np.fromfile(os.path.join(a.onnx, "bos_emb.bin"), "<f4")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    cache = {}

    def sess(f):
        if f not in cache:
            cache[f] = ort.InferenceSession(os.path.join(a.onnx, f), so, providers=["CPUExecutionProvider"])
        return cache[f]

    def run(variant, steps):
        s = {k: sess(f) for k, f in variant.items()}
        return ex.run_engine(s, cfg, ctx, bos, ids, ex.Mulberry32(7), steps), s

    ref, _ = run(v32, a.steps)
    ref_codes = np.array(ref["codes"])
    S = cfg["frame_stacking"]

    # text encoder / decoder / LT: compare generated codes against fp32
    safe = {}
    for g in ["text_encoder", "decoder_step", "lt_sample"]:
        trial = dict(v32)
        trial[g] = v16[g]
        r, _ = run(trial, a.steps)
        c = np.array(r["codes"])
        n = min(c.shape[1], ref_codes.shape[1])
        same = int((c[:, :n] == ref_codes[:, :n]).sum())
        diff = np.where((c[:, :n] != ref_codes[:, :n]).any(0))[0]
        first = int(diff[0]) if len(diff) else None
        safe[g] = first is None or first >= 2 * S  # a late flip from rounding is fine; frame 0-3 is not
        print(f"  {g:14s} fp16: {same}/{c[:, :n].size} codes identical, first difference at frame {first} "
              f"-> {'fp16 OK' if safe[g] else 'keep fp32'}")

    # codec: compare waveforms on the fp32 codes
    full, s32 = run(v32, cfg["inference"]["max_decoder_steps"] // S)
    nfr = full["eos_frame"] or len(full["codes"][0])
    codes = np.array([r[:nfr] for r in full["codes"]], np.int64)[None]
    w32 = s32["codec_decoder"].run(None, {"codes": codes})[0][0]
    w16 = sess(v16["codec_decoder"]).run(None, {"codes": codes})[0][0]
    rel = float(np.abs(w32 - w16).max() / (np.abs(w32).max() + 1e-9))
    safe["codec_decoder"] = bool(np.isfinite(w16).all()) and rel < 0.05
    print(f"  {'codec_decoder':14s} fp16: waveform rel. error {rel:.4f}, nan={bool(np.isnan(w16).any())} "
          f"-> {'fp16 OK' if safe['codec_decoder'] else 'keep fp32'}")

    mixed = {g: (v16[g] if safe[g] else v32[g]) for g in GRAPHS}
    cfg["variants"]["mixed"] = mixed
    json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    mb = sum(os.path.getsize(os.path.join(a.onnx, f)) for f in mixed.values()) / 2**20
    print(f"\nmixed variant: {mixed}\n  total {mb:.0f} MB  (saved to bayan_config.json)")

    r, s = run(mixed, cfg["inference"]["max_decoder_steps"] // S)
    nfr = r["eos_frame"] or len(r["codes"][0])
    w = s["codec_decoder"].run(None, {"codes": np.array([x[:nfr] for x in r["codes"]], np.int64)[None]})[0][0]
    sf.write("onnx_engine_mixed.wav", w, cfg["sample_rate"])
    print(f"  onnx_engine_mixed.wav: {len(w) / cfg['sample_rate']:.2f} s, eos frame {r['eos_frame']} — listen to it")


if __name__ == "__main__":
    main()
