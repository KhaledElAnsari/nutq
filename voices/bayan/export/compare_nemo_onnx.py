#!/usr/bin/env python3
"""
Same sentence two ways:
  nemo_arabic.wav   NeMo's own do_tts, forced onto the Arabic tokenizer (NeMo 3.0 maps ar-MSA to English)
  onnx_engine.wav   the exported ONNX files, run with the exact loop the browser uses

  python compare_nemo_onnx.py --nemo ~/Downloads/Bayan-Arabic-TTS-v1.0.nemo --onnx ../web/model
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_bayan_onnx as ex  # noqa: E402

TEXT = "إِنَّ الْعِلْمَ نُورٌ يُضِيءُ طَرِيقَ الْإِنْسَانِيَّةِ."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--onnx", default="../web/model")
    ap.add_argument("--text", default=TEXT)
    ap.add_argument("--variant", default="fp32", help="fp32 | fp16 | q4 (ONNX files to test)")
    ap.add_argument("--skip-nemo", action="store_true")
    a = ap.parse_args()

    import nemo.collections.tts.models.magpietts as mt
    from nemo.collections.tts.models import MagpieTTSModel

    if a.skip_nemo:
        return run_onnx(a, None)
    orig = mt.get_tokenizer_for_language
    mt.get_tokenizer_for_language = lambda lang, avail, *x, **k: (
        "arabic_MSA_chartokenizer" if lang.startswith("ar") and "arabic_MSA_chartokenizer" in avail else orig(lang, avail, *x, **k))

    m = MagpieTTSModel.restore_from(a.nemo, map_location="cpu", strict=False).eval()
    ip = m.inference_parameters
    ip.cfg_scale, ip.temperature, ip.topk, ip.max_decoder_steps = 2.5, 0.6, 80, 800
    print("NeMo inference params:", {k: getattr(ip, k) for k in vars(ip)})
    torch.manual_seed(0)
    with torch.no_grad():
        audio, alen = m.do_tts(a.text, language="ar-MSA", apply_TN=False, use_cfg=True, speaker_index=5)
    wav = audio[0, : int(alen[0])].float().numpy()
    sf.write("nemo_arabic.wav", wav, 22050)
    print(f"nemo_arabic.wav: {len(wav) / 22050:.2f} s, peak {np.abs(wav).max():.2f}")

    run_onnx(a, m)


def run_onnx(a, m):
    import onnxruntime as ort

    cfg = json.load(open(os.path.join(a.onnx, "bayan_config.json"), encoding="utf-8"))
    sess = {k: ort.InferenceSession(os.path.join(a.onnx, f), providers=["CPUExecutionProvider"])
            for k, f in cfg.get("variants", {}).get(a.variant, cfg["files"]).items()}
    t = cfg["tokenizer"]
    port = ex.ArabicTokenizerPort(t["tokens"], t["offset"], t["punct"], t["pad_with_space"], t["eos_id"])
    ids = port.encode(a.text)
    if m is not None:
        ref_ids = list(m.tokenizer.encode(text=a.text, tokenizer_name="arabic_MSA_chartokenizer")) + [int(m.eos_id)]
        print("token ids match NeMo:", ids == ref_ids, f"({len(ids)} tokens)")
    ctx = np.fromfile(os.path.join(a.onnx, "voice_ctx.bin"), "<f4").reshape(cfg["ctx_len"], cfg["d_model"])
    bos = np.fromfile(os.path.join(a.onnx, "bos_emb.bin"), "<f4")
    r = ex.run_engine(sess, cfg, ctx, bos, ids, ex.Mulberry32(1), cfg["inference"]["max_decoder_steps"] // cfg["frame_stacking"])
    n = r["eos_frame"] if r["eos_frame"] is not None else len(r["codes"][0])
    codes = np.array([row[:n] for row in r["codes"]], np.int64)[None]
    out = sess["codec_decoder"].run(None, {"codes": codes})[0][0]
    name = f"onnx_engine_{a.variant}.wav"
    sf.write(name, out, 22050)
    print(f"{name}: nan={bool(np.isnan(out).any())} {len(out) / 22050:.2f} s, eos frame {r['eos_frame']}, peak {np.abs(out).max():.2f}")
    print("first frame codes (8 codebooks):", codes[0, :, 0].tolist())


if __name__ == "__main__":
    main()
