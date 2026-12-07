#!/usr/bin/env python3
"""
Does NeMo itself load Bayan correctly?  Prints which checkpoint weights NeMo used / dropped and
synthesizes one sentence with NeMo's own do_tts (no ONNX involved).

  python diagnose_weights.py --nemo ~/Downloads/Bayan-Arabic-TTS-v1.0.nemo
Writes: nemo_as_loaded.wav  (and nemo_lora_merged.wav if LoRA weights are found)
"""
import argparse
import os
import re
import tarfile
import tempfile

import soundfile as sf
import torch

TEXT = "إِنَّ الْعِلْمَ نُورٌ يُضِيءُ طَرِيقَ الْإِنْسَانِيَّةِ."


def load_ckpt(nemo):
    with tarfile.open(nemo) as t:
        mem = next(m for m in t.getmembers() if m.name.endswith("model_weights.ckpt"))
        d = tempfile.mkdtemp()
        t.extract(mem, d)
        sd = torch.load(os.path.join(d, mem.name), map_location="cpu", weights_only=False)
    return sd.get("state_dict", sd)


def tts(m, path):
    m.inference_parameters.cfg_scale, m.inference_parameters.temperature, m.inference_parameters.topk = 2.5, 0.6, 80
    torch.manual_seed(0)
    with torch.no_grad():
        audio, alen = m.do_tts(TEXT, language="ar-MSA", apply_TN=False, use_cfg=True, speaker_index=5)
    a = audio[0, : int(alen[0])].float().cpu().numpy()
    sf.write(path, a, 22050)
    print(f"  wrote {path}: {len(a) / 22050:.2f} s")


def merge_lora(sd, scale):
    """PEFT-style keys: X.base_layer.weight + X.lora_A[.default].weight + X.lora_B[.default].weight -> X.weight"""
    out, n = {}, 0
    for k, v in sd.items():
        if "lora_" in k:
            continue
        if ".base_layer." in k:
            prefix = k.split(".base_layer.")[0]
            A = next((sd[x] for x in sd if x.startswith(prefix + ".lora_A") and x.endswith("weight")), None)
            B = next((sd[x] for x in sd if x.startswith(prefix + ".lora_B") and x.endswith("weight")), None)
            nk = k.replace(".base_layer.", ".")
            if A is not None and B is not None and nk.endswith("weight"):
                w = v.float() + scale * (B.float().reshape(B.shape[0], -1) @ A.float().reshape(A.shape[0], -1)).reshape(v.shape)
                out[nk] = w.to(v.dtype)
                n += 1
            else:
                out[nk] = v
        else:
            out[k] = v
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemo", required=True)
    ap.add_argument("--lora-scale", type=float, default=64 / 32, help="alpha / r (model card: 64/32)")
    a = ap.parse_args()
    from nemo.collections.tts.models import MagpieTTSModel

    import nemo
    print("nemo", nemo.__version__, "| torch", torch.__version__)
    sd = load_ckpt(a.nemo)
    lora = [k for k in sd if "lora" in k.lower()]
    base = [k for k in sd if "base_layer" in k]
    print(f"checkpoint keys: {len(sd)}  lora keys: {len(lora)}  base_layer keys: {len(base)}")
    for k in (lora[:6] + base[:4]):
        print("   ", k, tuple(sd[k].shape))
    other = [k for k in sd if re.search(r"adapter|peft|scaling", k.lower())]
    if other:
        print("  other adapter-like keys:", other[:6])

    m = MagpieTTSModel.restore_from(a.nemo, map_location="cpu", strict=False).eval()
    msd = m.state_dict()
    used = [k for k in sd if k in msd and tuple(sd[k].shape) == tuple(msd[k].shape)]
    unexpected = [k for k in sd if k not in msd]
    missing = [k for k in msd if k not in sd and not k.startswith("_codec_model.")]
    print(f"NeMo used {len(used)} checkpoint tensors, DROPPED {len(unexpected)}, left {len(missing)} model tensors unloaded")
    for k in unexpected[:8]:
        print("   dropped:", k)
    for k in missing[:8]:
        print("   not loaded:", k)
    print("NeMo do_tts as loaded:")
    tts(m, "nemo_as_loaded.wav")

    if base or lora:
        merged, n = merge_lora(sd, a.lora_scale)
        res = m.load_state_dict(merged, strict=False)
        print(f"Merged {n} LoRA layers (scale {a.lora_scale}); still missing {len([k for k in res.missing_keys if not k.startswith('_codec_model.')])}")
        tts(m, "nemo_lora_merged.wav")


if __name__ == "__main__":
    main()
