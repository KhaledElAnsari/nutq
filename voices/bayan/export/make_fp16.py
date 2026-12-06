#!/usr/bin/env python3
"""
(Re)builds the WebGPU-safe fp16 variant from the fp32 ONNX files already in the model folder, without NeMo.
Same conversion as the exporter's --fp16 (to_fp16), but activation ranges are measured on a real run of the
test sentence (every decoder step) instead of the exporter's single example step.

  python make_fp16.py --onnx ../web/model [--suffix _fp16gpu] [--variant fp16]

Writes <graph><suffix>.onnx and points variants[<variant>] in bayan_config.json at them.
Judge the result on WebGPU (web/dev/fp16-check.html), not on CPU: the CPU EP runs most fp16 ops in fp32.
"""
import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_bayan_onnx as ex  # noqa: E402

GRAPHS = ["text_encoder", "decoder_step", "lt_sample", "codec_decoder"]


class Recorder:
    def __init__(self, sess, keep):
        self.sess, self.keep, self.feeds, self.calls = sess, keep, [], 0

    def run(self, names, feeds):
        if self.keep(self.calls):
            self.feeds.append({k: np.array(v) for k, v in feeds.items()})
        self.calls += 1
        return self.sess.run(names, feeds)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", default="../web/model")
    ap.add_argument("--suffix", default="_fp16")
    ap.add_argument("--variant", default="fp16")
    a = ap.parse_args()
    cfg_path = os.path.join(a.onnx, "bayan_config.json")
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    files = cfg["variants"]["fp32"]
    t = cfg["tokenizer"]
    port = ex.ArabicTokenizerPort(t["tokens"], t["offset"], t["punct"], t["pad_with_space"], t["eos_id"])
    ctx = np.fromfile(os.path.join(a.onnx, "voice_ctx.bin"), "<f4").reshape(cfg["ctx_len"], cfg["d_model"])
    bos = np.fromfile(os.path.join(a.onnx, "bos_emb.bin"), "<f4")

    print("Recording real inputs (fp32, CPU)")
    so = ort.SessionOptions()
    so.log_severity_level = 3
    keep = {"text_encoder": lambda i: True, "decoder_step": lambda i: i < 3 or i % 8 == 0,
            "lt_sample": lambda i: i % 8 == 0, "codec_decoder": lambda i: True}
    rec = {g: Recorder(ort.InferenceSession(os.path.join(a.onnx, files[g]), so, providers=["CPUExecutionProvider"]),
                       keep[g]) for g in GRAPHS}
    feeds = {g: [] for g in GRAPHS}
    S = cfg["frame_stacking"]
    for text, seed in [(ex.GOLDEN_TEXTS[0], 7), (ex.GOLDEN_TEXTS[2], 3)]:
        r = ex.run_engine(rec, cfg, ctx, bos, port.encode(text), ex.Mulberry32(seed),
                          cfg["inference"]["max_decoder_steps"] // S)
        n = r["eos_frame"] or len(r["codes"][0])
        rec["codec_decoder"].run(None, {"codes": np.array([c[:n] for c in r["codes"]], np.int64)[None]})
        print(f"  {text[:30]}: {n} frames")
    for g in GRAPHS:
        feeds[g] = rec[g].feeds
        del rec[g]

    print("Converting")
    out = {g: os.path.basename(ex.to_fp16(os.path.join(a.onnx, files[g]), feeds[g], suffix=a.suffix)) for g in GRAPHS}
    cfg["variants"][a.variant] = out
    json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    mb = sum(os.path.getsize(os.path.join(a.onnx, f)) for f in out.values()) / 2**20
    print(f"variants[{a.variant!r}] = {out}  ({mb:.0f} MB) saved to bayan_config.json")


if __name__ == "__main__":
    main()
