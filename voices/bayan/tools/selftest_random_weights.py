#!/usr/bin/env python3
"""
Self-test of the exporter WITHOUT the real weights: builds a MagpieTTS model with Bayan's exact
model_config.yaml (random weights), a 21.5 fps / 8-codebook NeMo codec (random weights), a baked
6-speaker context, runs the full export + all NeMo-vs-PyTorch-vs-ONNX checks, and writes the files.

  python selftest_random_weights.py --config model_config.yaml --codec-config audio_codec_low_frame_rate_22050.yaml \
      --dicts-dir bayan_cfg --out ./random-onnx
"""
import argparse
import os
import sys

import torch
from omegaconf import OmegaConf, open_dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_bayan_onnx as ex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--codec-config", required=True)
    ap.add_argument("--dicts-dir", required=True)
    ap.add_argument("--out", default="random-onnx")
    ap.add_argument("--short-ctx", type=int, default=8, help="speaker 5 context shorter than T by this (tests masking)")
    a = ap.parse_args()
    torch.manual_seed(0)

    from nemo.collections.tts.models import AudioCodecModel, MagpieTTSModel

    root = OmegaConf.load(a.codec_config)
    with open_dict(root):
        for k in ["max_epochs", "train_ds_meta", "val_ds_meta", "log_ds_meta", "log_dir"]:
            if k in root and OmegaConf.is_missing(root, k):
                root[k] = 1 if k == "max_epochs" else "unused"
        for k in ["train_ds", "validation_ds", "test_ds", "log_config"]:
            if "model" in root:
                root.model.pop(k, None)
    OmegaConf.resolve(root)
    ccfg = root.model if "model" in root else root
    with open_dict(ccfg):
        for k in ["train_ds", "validation_ds", "test_ds", "discriminator", "optim", "log_config"]:
            ccfg.pop(k, None)
        ccfg.sample_rate = 22050
        ccfg.samples_per_frame = 1024

    def fake_from_pretrained(*_a, **_k):
        try:
            return AudioCodecModel(cfg=ccfg)
        except Exception:
            with open_dict(ccfg):
                ccfg.discriminator = {"_target_": "nemo.collections.tts.modules.audio_codec_modules.Discriminator",
                                      "discriminators": []}
            return AudioCodecModel(cfg=ccfg)

    AudioCodecModel.from_pretrained = staticmethod(fake_from_pretrained)
    if not hasattr(AudioCodecModel, "discriminator"):
        pass

    cfg = OmegaConf.load(a.config)
    with open_dict(cfg):
        keep = "arabic_MSA_chartokenizer"
        cfg.text_tokenizers = {"english_phoneme": cfg.text_tokenizers["english_phoneme"], keep: cfg.text_tokenizers[keep]}
        g2p = cfg.text_tokenizers["english_phoneme"].g2p
        for key in ["phoneme_dict", "heteronyms"]:
            g2p[key] = os.path.join(a.dicts_dir, str(g2p[key]).replace("nemo:", ""))
        cfg.language_to_tokenizer_mapping = {"en": ["english_phoneme"], "ar-MSA": [keep]}
        cfg.text_conditioning_tokenizer_name = keep
        cfg.use_text_conditioning_encoder = False
        for k in ["train_ds", "validation_ds", "test_ds"]:
            cfg.pop(k, None)
    m = MagpieTTSModel(cfg=cfg).eval()

    # baked voice context: 6 speakers x 217 frames x 768
    T, D, N = 217, cfg.embedding_dim, 6
    m.baked_context_embedding = torch.nn.Embedding(N, T * D)
    torch.nn.init.normal_(m.baked_context_embedding.weight, std=0.5)
    m._baked_embedding_T = torch.tensor(T)
    m._baked_embedding_D = torch.tensor(D)
    m.baked_context_embedding_len = torch.tensor([T] * (N - 1) + [T - a.short_ctx])
    # random init leaves small logits; scale the heads so sampling is non-trivial
    with torch.no_grad():
        m.final_proj.weight.mul_(20)
        for p in m.local_transformer_out_projections:
            p.weight.mul_(20)
    # inference params from the real config (NeMo 3.0 keeps unknown keys out)
    ok = ex.build_and_export(m, a.out, speaker=5, opset=18, fp16=True, check=True, max_steps=40, q4=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
