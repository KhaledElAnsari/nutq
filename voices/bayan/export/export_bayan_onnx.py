#!/usr/bin/env python3
"""
Export anwar-dev/Bayan-Arabic-TTS-v1.0 (NeMo MagpieTTS, decoder_ce + baked voice) to ONNX
for in-browser inference with onnxruntime-web.

Graphs produced (all batch-2 internally: row 0 = conditional, row 1 = CFG unconditional):

  text_encoder.onnx   text ids [1,T]            -> per decoder layer cross K/V      (once per sentence)
  decoder_step.onnx   embeddings + KV cache     -> last hidden, EOS argmax, align, new KV  (once per step)
  lt_sample.onnx      last hidden + uniforms    -> 16 sampled codes + next frame embedding (once per step)
  codec_decoder.onnx  codes [1,8,F]             -> waveform 22.05 kHz                (once per sentence)

plus bayan_config.json, voice_ctx.bin (baked speaker context), bos_emb.bin, golden test data.

Every graph is checked against the original NeMo modules on the real weights before the script
finishes. If a check fails, the script says which one and exits non-zero.

Usage:
  python export_bayan_onnx.py --nemo Bayan-Arabic-TTS-v1.0.nemo --out ./bayan-onnx
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import unicodedata

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1.0e4  # finite "minus infinity" for additive masks (fp16-safe, never makes NaN rows)


# --------------------------------------------------------------------------- helpers ----
def gelu(x):
    return F.gelu(x, approximate="tanh")


def conv_ff(ff, x):
    """NeMo PositionwiseConvFF with an all-ones mask. x: [B, T, D]."""
    k = ff.proj.kernel_size
    if k == 1:
        h = gelu(F.linear(x, ff.proj.conv.weight.squeeze(-1), ff.proj.conv.bias))
        return F.linear(h, ff.o_net.conv.weight.squeeze(-1), ff.o_net.conv.bias)
    pad = (k - 1, 0) if ff.proj.is_causal else ((k - 1) // 2, (k - 1) // 2)
    h = x.transpose(1, 2)
    h = gelu(F.conv1d(F.pad(h, pad), ff.proj.conv.weight, ff.proj.conv.bias))
    h = F.conv1d(F.pad(h, pad), ff.o_net.conv.weight, ff.o_net.conv.bias)
    return h.transpose(1, 2)


def causal_bias(tq: int | torch.Tensor, past: int | torch.Tensor, device):
    """[Tq, past+Tq] additive mask: query i (absolute past+i) may see keys j <= past+i."""
    qpos = torch.arange(tq, device=device) + past
    kpos = torch.arange(past + tq, device=device)
    return torch.where(kpos[None, :] <= qpos[:, None], 0.0, NEG)


def self_attention_full(sa, h, causal: bool):
    B, T, _ = h.shape
    qkv = sa.qkv_net(h).reshape(B, T, 3, sa.n_heads, sa.d_head)
    q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
    s = torch.matmul(q, k.transpose(-1, -2)) * sa.scale
    if causal:
        s = s + causal_bias(T, 0, h.device)
    p = s.softmax(-1)
    y = torch.matmul(p, v).transpose(1, 2).reshape(B, T, -1)
    return sa.o_net(y)


def transformer_full(tr, x, causal: bool):
    """NeMo transformer_2501.Transformer without cross-attention, all-ones mask."""
    if tr.position_embeddings is not None:
        x = x + tr.position_embeddings(torch.arange(x.shape[1], device=x.device))[None]
    for L in tr.layers:
        x = x + self_attention_full(L.self_attention, L.norm_self(x), causal)
        x = x + conv_ff(L.pos_ff, L.norm_pos_ff(x))
    return tr.norm_out(x)


# --------------------------------------------------------------------------- graphs -----
class TextEncoder(nn.Module):
    """text ids [1, T] -> (cross_k_0, cross_v_0, ..., cross_k_11, cross_v_11), each [1, H, T, Dh]."""

    def __init__(self, m):
        super().__init__()
        self.emb = m.text_embedding
        self.enc = m.encoder
        self.dec_layers = m.decoder.layers
        self.enc_causal = m.encoder.layers[0].self_attention.is_causal

    def forward(self, text_ids):
        x = transformer_full(self.enc, self.emb(text_ids), self.enc_causal)
        T = x.shape[1]
        out = []
        for L in self.dec_layers:
            ca = L.cross_attention
            kv = ca.kv_net(L.norm_xattn_memory(x)).reshape(1, T, 2, ca.n_heads, ca.d_head)
            out += [kv[:, :, 0].transpose(1, 2), kv[:, :, 1].transpose(1, 2)]
        return tuple(out)


class DecoderStep(nn.Module):
    """
    One cached decoder step for the CFG pair (row 0 conditional, row 1 unconditional).

    Inputs
      x            [2, Tn, D]   new decoder input embeddings
      position_ids [Tn]         absolute positions of the new inputs
      attn_mask    [2, P+Tn]    1 = valid key, 0 = ignore (past + new)
      prior        [Tt]         attention prior for row 0 (row 1 is uniform)
      cfg_scale    [1]
      forbid_mask  [V]          0 or -inf per token (special tokens)
      past_k_i / past_v_i   [2, H, P, Dh]
      cross_k_i / cross_v_i [1, Hx, Tt, Dhx]   (row 1 uses zeros, as NeMo's dummy cond)
    Outputs
      dec_last [2, D], eos_codes [S*C] (argmax of CFG logits), align [Tt], present_k_i / present_v_i
    """

    def __init__(self, m, prior_layers, align_layers):
        super().__init__()
        self.dec = m.decoder
        self.final_proj = m.final_proj
        self.n = len(m.decoder.layers)
        self.V = m.num_all_tokens_per_codebook
        self.prior_layers = set(prior_layers)
        self.align_layers = list(align_layers)

    def forward(self, x, position_ids, attn_mask, prior, cfg_scale, forbid_mask, *kv):
        n = self.n
        past, cross = kv[: 2 * n], kv[2 * n:]
        B, Tn, _ = x.shape
        P = past[0].shape[2]
        Tt = cross[0].shape[2]
        x = x + self.dec.position_embeddings(position_ids)[None]

        qmask = attn_mask[:, -Tn:].unsqueeze(-1)                                  # [2, Tn, 1]
        sbias = ((1.0 - attn_mask) * NEG)[:, None, None, :] + causal_bias(Tn, P, x.device)[None, None]
        cvalid = torch.cat([torch.ones(1, Tt, device=x.device),
                            (torch.arange(Tt, device=x.device) == 0).float()[None]], 0)  # [2, Tt]
        cbias = ((1.0 - cvalid) * NEG)[:, None, None, :]
        prior2 = torch.stack([prior, torch.ones_like(prior)], 0)[:, None, None, :]
        tiny = torch.finfo(torch.float32).tiny

        presents, aligns = [], []
        for i, L in enumerate(self.dec.layers):
            x = x * qmask
            sa = L.self_attention
            qkv = sa.qkv_net(L.norm_self(x)).reshape(B, Tn, 3, sa.n_heads, sa.d_head)
            q, k, v = (qkv[:, :, j].transpose(1, 2) for j in range(3))
            k = torch.cat([past[2 * i], k], 2)
            v = torch.cat([past[2 * i + 1], v], 2)
            presents += [k, v]
            p = (torch.matmul(q, k.transpose(-1, -2)) * sa.scale + sbias).softmax(-1)
            x = x + sa.o_net(torch.matmul(p, v).transpose(1, 2).reshape(B, Tn, -1))

            ca = L.cross_attention
            q = ca.q_net(L.norm_xattn_query(x)).reshape(B, Tn, ca.n_heads, ca.d_head).transpose(1, 2)
            ck = torch.cat([cross[2 * i], torch.zeros_like(cross[2 * i])], 0)
            cv = torch.cat([cross[2 * i + 1], torch.zeros_like(cross[2 * i + 1])], 0)
            p = (torch.matmul(q, ck.transpose(-1, -2)) * ca.scale + cbias).softmax(-1)
            if i in self.prior_layers:
                p = p * (prior2 + tiny)
                p = p / p.sum(-1, keepdim=True)
            p = p * cvalid[:, None, None, :]
            if i in self.align_layers:
                aligns.append(p[0, :, -1, :].mean(0))
            x = x + ca.o_net(torch.matmul(p, cv).transpose(1, 2).reshape(B, Tn, -1))

            x = x + conv_ff(L.pos_ff, L.norm_pos_ff(x))
            x = x * qmask

        x = self.dec.norm_out(x)
        last = x[:, -1]
        logits = self.final_proj(last)
        cfg = (1.0 - cfg_scale) * logits[1] + cfg_scale * logits[0]
        eos_codes = (cfg.reshape(-1, self.V) + forbid_mask[None]).argmax(-1)
        align = torch.stack(aligns, 0).mean(0)
        return (last, eos_codes, align, *presents)


class LTSample(nn.Module):
    """
    Autoregressive local transformer over the 16 (= S*C) codes of one decoder step, with CFG,
    forbidden-token masking, top-k, temperature and inverse-CDF sampling from given uniforms.
    Inputs : dec_last [2, D], uniforms [16], temperature [1], topk [1] (int64), cfg_scale [1], forbid_mask [V]
    Outputs: codes [16] (int64, order k = s*C + c), frame_emb [D] (decoder input for the next step)
    """

    def __init__(self, m):
        super().__init__()
        self.lt = m.local_transformer
        self.lt_causal = m.local_transformer.layers[0].self_attention.is_causal
        self.in_proj = m.local_transformer_in_projection
        self.audio_in = m.audio_in_projection
        self.out_proj = m.local_transformer_audio_out_projection
        self.K = m.num_audio_codebooks * m.frame_stacking_factor
        self.V = m.num_all_tokens_per_codebook
        self.W = nn.Parameter(torch.stack([p.weight for p in m.local_transformer_out_projections]), requires_grad=False)
        self.b = nn.Parameter(torch.stack([p.bias for p in m.local_transformer_out_projections]), requires_grad=False)
        self.E = nn.Parameter(torch.stack([e.weight for e in m.audio_embeddings]), requires_grad=False)

    def forward(self, dec_last, uniforms, temperature, topk, cfg_scale, forbid_mask):
        seq = self.in_proj(dec_last).unsqueeze(1)
        codes, embs = [], []
        for k in range(self.K):
            h = self.out_proj(transformer_full(self.lt, seq, self.lt_causal)[:, -1])
            logits = torch.matmul(h, self.W[k].t()) + self.b[k]                      # [2, V]
            l = cfg_scale * logits[0] + (1.0 - cfg_scale) * logits[1] + forbid_mask
            thr = torch.sort(l, descending=True).values.gather(0, topk - 1)
            l = torch.where(l < thr, torch.full_like(l, float("-inf")), l)
            p = (l / temperature).softmax(-1)
            cdf = torch.cumsum(p, 0)
            idx = (cdf < uniforms[k] * cdf[-1]).long().sum().clamp(max=self.V - 1)
            e = self.E[k].index_select(0, idx.reshape(1))                           # [1, D]
            codes.append(idx)
            embs.append(e[0])
            nxt = self.in_proj(self.audio_in(e))[None].expand(2, 1, -1)
            seq = torch.cat([seq, nxt], 1)
        return torch.stack(codes), torch.stack(embs).mean(0)


class CodecDecoder(nn.Module):
    """codes [1, C, F] (int64) -> audio [1, F * samples_per_frame]."""

    def __init__(self, codec):
        super().__init__()
        self.codec = codec

    def forward(self, tokens):
        tl = torch.ones(1, dtype=torch.long, device=tokens.device) * tokens.shape[2]
        deq = self.codec.vector_quantizer.decode(indices=tokens.transpose(0, 1), input_len=tl)
        audio, _ = self.codec.audio_decoder(inputs=deq, input_len=tl)
        return audio


# --------------------------------------------------------------------------- tokenizer --
class ArabicTokenizerPort:
    """Python twin of the JS tokenizer (checked against NeMo's tokenizer below)."""

    def __init__(self, tokens, offset, punct, pad_with_space, eos_id):
        self.tokens, self.offset, self.punct = tokens, offset, set(punct)
        self.tok2id = {t: i for i, t in enumerate(tokens)}
        self.space = tokens[0]
        self.pad_with_space, self.eos_id = pad_with_space, eos_id

    def encode(self, text):
        text = unicodedata.normalize("NFC", text).replace("’", "'")
        cs, toks = [], set(self.tokens)
        for c in text:
            if c == self.space and cs and cs[-1] != self.space:
                cs.append(c)
            elif c in toks and c != self.space:
                cs.append(c)
            elif c in self.punct:
                cs.append(c)
        while cs and cs[-1] == self.space:
            cs.pop()
        if self.pad_with_space:
            cs = [self.space] + cs + [self.space]
        return [self.offset + self.tok2id[c] for c in cs] + [self.eos_id]


GOLDEN_TEXTS = [
    "إِنَّ الْعِلْمَ نُورٌ يُضِيءُ طَرِيقَ الْإِنْسَانِيَّةِ.",
    "مرحبا بكم في مقروء",
    "هل قرأتَ الكتابَ؟ نعم، قرأتُه!",
    "النص فيه English words و أرقام ١٢٣ 456",
    "  مسافات   زائدة  ",
]


# --------------------------------------------------------------------------- export -----
def export_graph(module, args, path, input_names, output_names, dynamic_shapes, opset):
    t0 = time.time()
    try:
        prog = torch.onnx.export(
            module, args, None, dynamo=True, input_names=input_names, output_names=output_names,
            dynamic_shapes=dynamic_shapes, opset_version=opset, optimize=True,
        )
        prog.save(path, external_data=False)
    except Exception as e:  # older torch: fall back to the TorchScript exporter
        print(f"  dynamo export failed ({type(e).__name__}: {e}); trying the TorchScript exporter")
        dyn, flat = {}, []
        for spec in (dynamic_shapes if isinstance(dynamic_shapes, (list, tuple)) else []):
            flat.extend(spec if isinstance(spec, tuple) else [spec])
        for name, spec in zip(input_names, flat):
            if spec:
                dyn[name] = {ax: f"{name}_{ax}" for ax in spec}
        torch.onnx.export(module, args, path, input_names=input_names, output_names=output_names,
                          dynamic_axes=dyn, opset_version=opset, dynamo=False)
    mb = os.path.getsize(path) / 2**20
    print(f"  wrote {os.path.basename(path)}  {mb:.0f} MB  ({time.time() - t0:.0f}s)")


FP16_OP_BLOCK = ["Softmax", "CumSum", "TopK", "ReduceSum", "ArgMax", "Less", "Where", "Div", "LayerNormalization",
                 "ReduceMean", "ReduceL2", "Gather", "GatherElements", "Cast", "Ceil", "Mod", "Range",
                 # codec upsampler: onnxruntime-web's fp16 WebGPU ConvTranspose is wrong for the grouped
                 # (54 groups, 2 in-channels/group, k=4, s=2) layer: 39% error vs 3% on WASM. Weights < 1 MB.
                 "ConvTranspose"]


def _gelu_chain_nodes(g):
    """Names of the nodes in every tanh-GELU 'x + 0.044715 * Pow(x, 3) -> * sqrt(2/pi) -> Tanh' chain.
    Pow(x, 3) overflows fp16 (decoder activations reach |x| ~ 120 -> x^3 ~ 1.8e6). onnxruntime's CPU EP has no
    fp16 kernels for these ops and silently runs them in fp32, so this only breaks on WebGPU."""
    from onnx import numpy_helper

    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    for nd in g.node:
        if nd.op_type == "Constant":
            for a in nd.attribute:
                if a.name == "value":
                    consts[nd.output[0]] = numpy_helper.to_array(a.t)
    users = {}
    for nd in g.node:
        for i in nd.input:
            users.setdefault(i, []).append(nd)
    names = set()
    for nd in g.node:
        e = consts.get(nd.input[1]) if nd.op_type == "Pow" and len(nd.input) > 1 else None
        if e is None or e.size != 1 or float(e.reshape(-1)[0]) != 3.0:
            continue
        path, frontier = [nd], [nd]
        for _ in range(4):  # Pow -> Mul -> Add -> Mul -> Tanh
            frontier = [u for f in frontier for u in users.get(f.output[0], []) if u.op_type in ("Mul", "Add", "Tanh")]
            path += frontier
            if any(u.op_type == "Tanh" for u in frontier):
                names.update(p.name for p in path)
                break
    return names


def _measured_block_nodes(m, feeds_list, max_abs, tiny_numel):
    """Run the fp32 graph on CPU with every float intermediate exposed. Nodes whose outputs exceed max_abs, or
    are tiny (<= tiny_numel elements: shape/length arithmetic such as the codec's 'frames * 1024' padding math,
    where fp16 loses integers above 2048 and overflows above 65504) stay fp32. Tiny ops cost nothing in fp32."""
    import onnx
    import onnxruntime as ort

    mi = onnx.shape_inference.infer_shapes(m)
    ftype = {v.name: v.type.tensor_type.elem_type for v in list(mi.graph.value_info) + list(mi.graph.output)}
    outs = {o.name for o in mi.graph.output}
    prod = {}
    for nd in mi.graph.node:
        for o in nd.output:
            prod[o] = nd.name
            if o and o not in outs and ftype.get(o) == onnx.TensorProto.FLOAT:
                mi.graph.output.append(onnx.helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, None))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    s = ort.InferenceSession(mi.SerializeToString(), so, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in s.get_inputs()]
    out_names = [o.name for o in s.get_outputs()]
    big, tiny_or_absent = set(), {}
    for feeds in feeds_list:
        if not isinstance(feeds, dict):
            feeds = {n: (v.cpu().numpy() if torch.is_tensor(v) else v) for n, v in zip(in_names, feeds)}
        for n, v in zip(out_names, s.run(None, feeds)):
            if n not in prod or v.dtype != np.float32:
                continue
            fin = np.abs(v[np.isfinite(v)])
            if fin.size and float(fin.max()) > max_abs:
                big.add(prod[n])
            tiny_or_absent[prod[n]] = tiny_or_absent.get(prod[n], True) and v.size <= tiny_numel
    return big | {k for k, t in tiny_or_absent.items() if t}


def to_fp16(path, feeds_list=(), suffix="_fp16", max_abs=16384.0, tiny_numel=16):
    """fp16 weights/activations for WebGPU; inputs/outputs, sampling/normalisation ops and every op that leaves
    the fp16 range (see _gelu_chain_nodes / _measured_block_nodes) stay fp32. MatMul/Conv weights stay fp16.
    feeds_list: example inputs (tuples in graph-input order, or dicts) used to measure activation ranges."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    m = onnx.load(path)
    del m.graph.value_info[:]  # stale fp32 annotations otherwise produce an invalid graph
    for i, nd in enumerate(m.graph.node):
        if not nd.name:
            nd.name = f"n{i}_{nd.op_type}"
    nodes = _gelu_chain_nodes(m.graph)
    n_gelu = len(nodes)
    if feeds_list:
        nodes |= _measured_block_nodes(m, feeds_list, max_abs, tiny_numel)
    m16 = convert_float_to_float16(m, keep_io_types=True, op_block_list=FP16_OP_BLOCK, node_block_list=sorted(nodes),
                                   force_fp16_initializers=True)
    n_rt = _drop_cast_roundtrips(m16.graph)
    out = path.replace(".onnx", f"{suffix}.onnx")
    onnx.save(m16, out)
    print(f"  wrote {os.path.basename(out)}  {os.path.getsize(out) / 2**20:.0f} MB  "
          f"(kept fp32: {n_gelu} GELU-chain nodes, {len(nodes) - n_gelu} measured out-of-range/scalar nodes; "
          f"removed {n_rt} fp32->fp16->fp32 cast round trips)")
    return out


def _drop_cast_roundtrips(g):
    """convert_float_to_float16 puts Cast(->fp16) -> Cast(->fp32) between two directly connected fp32 (blocked)
    nodes, so their values still pass through fp16: x^3 of the GELU chain and the codec's 'frames * 1024' length
    math overflow there anyway. Rewire the consumers of every such pair to the original fp32 tensor."""
    import onnx

    def cast_to(nd):
        return next((a.i for a in nd.attribute if a.name == "to"), None) if nd.op_type == "Cast" else None

    prod = {o: nd for nd in g.node for o in nd.output}
    ftype = {v.name: v.type.tensor_type.elem_type for v in list(g.input) + list(g.value_info)}
    rename = {}
    for nd in g.node:
        if cast_to(nd) != onnx.TensorProto.FLOAT:
            continue
        first = prod.get(nd.input[0])
        if first is None or cast_to(first) != onnx.TensorProto.FLOAT16:
            continue
        src = first.input[0]
        src_prod = prod.get(src)
        src_is_f32 = (ftype.get(src) == onnx.TensorProto.FLOAT if src_prod is None
                      else (cast_to(src_prod) == onnx.TensorProto.FLOAT or src_prod.op_type != "Cast"))
        if src_is_f32:
            rename[nd.output[0]] = src
    if not rename:
        return 0
    outs = {o.name for o in g.output}
    keep = []
    for nd in g.node:
        if nd.output and nd.output[0] in rename:
            if nd.output[0] not in outs:
                continue  # the fp16->fp32 half of a round trip
            src = rename.pop(nd.output[0])  # a graph output: keep its name, take the fp32 value directly
            nd.CopyFrom(onnx.helper.make_node("Identity", [src], [nd.output[0]], name=nd.name))
        for k, i in enumerate(nd.input):
            while i in rename:
                i = rename[i]
            nd.input[k] = i
        keep.append(nd)
    used = {i for nd in keep for i in nd.input} | outs
    keep = [nd for nd in keep if not (nd.op_type == "Cast" and nd.output[0] not in used)]  # now-unused ->fp16 halves
    # topological order (the converter appends its Casts after their consumers; onnx.checker rejects that)
    avail = {i.name for i in g.input} | {i.name for i in g.initializer} | {""}
    ordered, pending = [], keep
    while pending:
        rest = []
        for nd in pending:
            if all(i in avail for i in nd.input):
                ordered.append(nd)
                avail.update(nd.output)
            else:
                rest.append(nd)
        if len(rest) == len(pending):
            raise RuntimeError(f"fp16 graph has unresolved inputs, e.g. {rest[0].name}: {list(rest[0].input)}")
        pending = rest
    del g.node[:]
    g.node.extend(ordered)
    return len(rename)


def check_variant(paths, variant, out, dec_args, tol, fatal=True):
    """Decoder hidden state of a reduced-precision variant vs fp32 (relative max error)."""
    import onnxruntime as ort

    feeds_names = None
    res = {}
    for tag, path in [("fp32", paths["decoder_step"]), ("var", os.path.join(out, variant["decoder_step"]))]:
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        feeds_names = [i.name for i in s.get_inputs()]
        res[tag] = s.run(None, {n: v.cpu().numpy() for n, v in zip(feeds_names, dec_args)})
    ref, var = res["fp32"][0], res["var"][0]
    rel = float(np.abs(ref - var).max() / (np.abs(ref).max() + 1e-9))
    ok = rel < tol
    print(f"  [{'OK' if ok else ('FAIL' if fatal else 'WARN')}] {variant['decoder_step']}: hidden rel. error {rel:.3f} (limit {tol})")
    return ok or not fatal


def close(name, a, b, atol, rtol=1e-3):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    err = float(np.max(np.abs(a - b))) if a.size else 0.0
    ok = a.shape == b.shape and np.allclose(a, b, atol=atol, rtol=rtol)
    print(f"  [{'OK' if ok else 'FAIL'}] {name}: max abs diff {err:.2e}")
    return ok


# --------------------------------------------------------------------------- main -------
def load_model(path, device):
    from nemo.collections.tts.models import MagpieTTSModel

    m = MagpieTTSModel.restore_from(path, map_location=device, strict=False)
    return m.eval()


def build_and_export(m, out, speaker, opset=18, fp16=False, check=True, max_steps=None, q4=False):
    os.makedirs(out, exist_ok=True)
    torch.set_grad_enabled(False)
    dev = next(m.parameters()).device
    ip = m.inference_parameters
    C, S, V = m.num_audio_codebooks, m.frame_stacking_factor, m.num_all_tokens_per_codebook
    n_layers = len(m.decoder.layers)
    prior_layers = list(ip.apply_prior_to_layers) if ip.apply_prior_to_layers is not None else list(range(n_layers))
    align_layers = list(ip.estimate_alignment_from_layers) if ip.estimate_alignment_from_layers is not None \
        else list(range(n_layers))
    assert m.model_type == "decoder_ce" and m.has_baked_context_embedding, "expects a baked-voice decoder_ce model"
    assert m.local_transformer_type.value == "autoregressive", "expects the autoregressive local transformer"
    for L in m.decoder.layers:
        assert L.pos_ff.proj.kernel_size == 1, "decoder FFN kernel must be 1 for KV caching"

    enc, dec = TextEncoder(m).eval(), DecoderStep(m, prior_layers, align_layers).eval()
    lt, codec = LTSample(m).eval(), CodecDecoder(m._codec_model).eval()
    sa0, ca0 = m.decoder.layers[0].self_attention, m.decoder.layers[0].cross_attention
    H, Dh, Hx, Dhx, D = sa0.n_heads, sa0.d_head, ca0.n_heads, ca0.d_head, m.decoder.layers[0].norm_self.normalized_shape[0]

    # ---- voice context + BOS embedding ----
    ctx, ctx_len = m.get_baked_context_embeddings_batch(1, speaker)
    ctx = ctx[0].float().cpu().numpy()
    ctx_valid = int(ctx_len[0])
    bos = torch.stack([m.audio_embeddings[k].weight[m.audio_bos_id] for k in range(C * S)]).mean(0)
    ctx.astype("<f4").tofile(os.path.join(out, "voice_ctx.bin"))
    bos.float().cpu().numpy().astype("<f4").tofile(os.path.join(out, "bos_emb.bin"))

    # ---- tokenizer ----
    tok_name = "arabic_MSA_chartokenizer"
    agg = m.tokenizer
    t = agg.tokenizers[tok_name]
    port = ArabicTokenizerPort(list(t.tokens), int(agg.tokenizer_offsets[tok_name]), list(t.PUNCT_LIST),
                               bool(t.pad_with_space), int(m.eos_id))
    golden_tok = []
    ok_all = True
    print("Tokenizer")
    for s in GOLDEN_TEXTS:
        ref = list(agg.encode(text=s, tokenizer_name=tok_name)) + [int(m.eos_id)]
        mine = port.encode(s)
        ok = ref == mine
        ok_all &= ok
        print(f"  [{'OK' if ok else 'FAIL'}] {s[:30]!r}")
        golden_tok.append({"text": s, "ids": ref})

    # ---- example inputs ----
    ids = torch.tensor([port.encode(GOLDEN_TEXTS[0])], dtype=torch.long, device=dev)
    Tt = ids.shape[1]
    cross = enc(ids)
    P0 = 1  # one masked dummy slot so the cache is never empty
    past0 = [torch.zeros(2, H, P0, Dh, device=dev) for _ in range(2 * n_layers)]
    Tc = ctx.shape[0]
    ctx_t = torch.from_numpy(ctx).to(dev)
    x0 = torch.stack([torch.cat([ctx_t, bos[None]], 0), torch.cat([torch.zeros_like(ctx_t), bos[None]], 0)], 0)
    mask0 = torch.ones(2, P0 + Tc + 1, device=dev)
    mask0[:, 0] = 0
    mask0[0, 1 + ctx_valid:1 + Tc] = 0
    pos0 = torch.arange(Tc + 1, device=dev)
    prior0 = torch.ones(Tt, device=dev)
    cfg_s = torch.tensor([float(ip.cfg_scale)], device=dev)
    forbid = torch.zeros(V, device=dev)
    for tkn in range(m.codebook_size, V):
        if tkn != m.audio_eos_id:
            forbid[tkn] = float("-inf")
    forbid_eos = forbid.clone()
    forbid_eos[m.audio_eos_id] = float("-inf")

    # ---- export ----
    print("Exporting ONNX graphs")
    from torch.export import Dim

    paths = {k: os.path.join(out, f"{k}.onnx") for k in ["text_encoder", "decoder_step", "lt_sample", "codec_decoder"]}
    T = Dim("T", min=2, max=2000)
    export_graph(enc, (ids,), paths["text_encoder"], ["text_ids"],
                 [f"cross_{kv}_{i}" for i in range(n_layers) for kv in "kv"], ({1: T},), opset)

    A = Dim.AUTO
    dec_in = ["x", "position_ids", "attn_mask", "prior", "cfg_scale", "forbid_mask"] + \
             [f"past_{kv}_{i}" for i in range(n_layers) for kv in "kv"] + \
             [f"cross_{kv}_{i}" for i in range(n_layers) for kv in "kv"]
    dec_out = ["dec_last", "eos_codes", "align"] + [f"present_{kv}_{i}" for i in range(n_layers) for kv in "kv"]
    dec_args = (x0, pos0, mask0, prior0, cfg_s, forbid, *past0, *cross)
    dyn = ({1: A}, {0: A}, {1: A}, {0: A}, None, None,
           tuple({2: A} for _ in past0) + tuple({2: A} for _ in cross))
    export_graph(dec, dec_args, paths["decoder_step"], dec_in, dec_out, dyn, opset)

    last0 = dec(*dec_args)[0]
    gen = torch.Generator().manual_seed(0)
    uni = torch.rand(C * S, generator=gen).to(dev)
    lt_args = (last0, uni, torch.tensor([float(ip.temperature)], device=dev),
               torch.tensor([int(ip.topk)], device=dev), cfg_s, forbid_eos)
    export_graph(lt, lt_args, paths["lt_sample"],
                 ["dec_last", "uniforms", "temperature", "topk", "cfg_scale", "forbid_mask"],
                 ["codes", "frame_emb"], None, opset)

    toks = torch.randint(0, m.codebook_size, (1, C, 40), device=dev)
    F_ = Dim("F", min=4, max=4000)
    export_graph(codec, (toks,), paths["codec_decoder"], ["codes"], ["audio"], ({2: F_},), opset)

    print("Folding constant weight ops")
    for k in ["text_encoder", "decoder_step", "lt_sample"]:
        fold_constants(paths[k])

    # ---- checks against NeMo ----
    if check:
        ok_all &= verify(m, enc, dec, lt, codec, paths, ids, cross, dec_args, lt_args, toks, prior_layers,
                         align_layers, ctx_t, ctx_valid, bos, cfg_s, forbid, forbid_eos)

    # ---- golden end-to-end codes (python ORT reference of the JS loop) ----
    cfg = {
        "format": 1,
        "sample_rate": int(m.output_sample_rate),
        "samples_per_frame": int(m.codec_model_samples_per_frame) if hasattr(m, "codec_model_samples_per_frame") else 1024,
        "num_codebooks": C, "frame_stacking": S, "codebook_size": int(m.codebook_size), "num_tokens": V,
        "audio_bos_id": int(m.audio_bos_id), "audio_eos_id": int(m.audio_eos_id),
        "n_layers": n_layers, "n_heads": H, "d_head": Dh, "d_model": D, "xa_heads": Hx, "xa_d_head": Dhx,
        "ctx_len": Tc, "ctx_valid_len": ctx_valid, "speaker_index": speaker,
        "inference": {
            "temperature": float(ip.temperature), "topk": int(ip.topk), "cfg_scale": float(ip.cfg_scale),
            "max_decoder_steps": int(max_steps or ip.max_decoder_steps),
            "min_generated_frames": int(getattr(ip, "min_generated_frames", 4)),
            "apply_attention_prior": bool(ip.apply_attention_prior),
            "prior_epsilon": float(ip.attention_prior_epsilon),
            "lookahead_window": int(ip.attention_prior_lookahead_window),
            "eos_detection": str(getattr(ip.eos_detection_method, "value", ip.eos_detection_method)),
            "sink_move_threshold": 8, "sink_penalty_threshold": 10, "short_text_len": 5,
        },
        "tokenizer": {"name": tok_name, "tokens": port.tokens, "offset": port.offset, "punct": sorted(port.punct),
                      "pad_with_space": port.pad_with_space, "eos_id": port.eos_id},
        "golden_tokenizer": golden_tok,
        "files": {k: os.path.basename(v) for k, v in paths.items()},
        "nemo_version": __import__("nemo").__version__,
    }
    print("Golden run (ONNX Runtime, CPU)")
    cfg["golden_run"] = golden_run(paths, cfg, ctx, np.fromfile(os.path.join(out, "bos_emb.bin"), "<f4"),
                                   GOLDEN_TEXTS[0], seed=1234, steps=12)
    cfg["variants"] = {"fp32": dict(cfg["files"])}
    if fp16:
        print("fp16 variant (inputs/outputs stay fp32)")
        ex_feeds = {"text_encoder": [(ids,)], "decoder_step": [dec_args], "lt_sample": [lt_args],
                    "codec_decoder": [(toks,)]}
        cfg["variants"]["fp16"] = {k: os.path.basename(to_fp16(p, ex_feeds[k])) for k, p in paths.items()}
        ok_all &= check_variant(paths, cfg["variants"]["fp16"], out, dec_args, 0.02)
    if q4:
        print("q4 variant (4-bit MatMulNBits weights; codec stays fp32)")
        v = {k: os.path.basename(quantize_q4(paths[k])) for k in ["text_encoder", "decoder_step", "lt_sample"]}
        v["codec_decoder"] = cfg["files"]["codec_decoder"]
        cfg["variants"]["q4"] = v
        check_variant(paths, v, out, dec_args, 0.10, fatal=False)
    with open(os.path.join(out, "bayan_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)
    print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED — do not ship these files")
    return ok_all


def verify(m, enc, dec, lt, codec, paths, ids, cross, dec_args, lt_args, toks, prior_layers, align_layers,
           ctx_t, ctx_valid, bos, cfg_s, forbid, forbid_eos):
    import onnxruntime as ort

    ok = True
    dev = ids.device
    n = len(m.decoder.layers)
    C, S, V = m.num_audio_codebooks, m.frame_stacking_factor, m.num_all_tokens_per_codebook

    print("PyTorch re-implementation vs NeMo modules")
    # encoder
    mask = torch.ones_like(ids, dtype=torch.bool)
    enc_ref = m.encoder(m.text_embedding(ids), mask, cond=None, cond_mask=None)["output"]
    L0 = m.decoder.layers[0]
    kv = L0.cross_attention.kv_net(L0.norm_xattn_memory(enc_ref)).reshape(1, ids.shape[1], 2, -1, L0.cross_attention.d_head)
    ok &= close("text encoder (layer-0 cross K)", cross[0], kv[:, :, 0].transpose(1, 2), 1e-4)

    # decoder: NeMo full forward (no cache) on prefix+frames vs our cached steps, prior on from step 2
    Tt = ids.shape[1]
    Tc = ctx_t.shape[0]
    ctx_mask = torch.zeros(1, Tc, dtype=torch.bool, device=dev)
    ctx_mask[0, :ctx_valid] = True
    cond = torch.cat([enc_ref, torch.zeros_like(enc_ref)], 0)
    cond_mask = torch.zeros(2, Tt, dtype=torch.bool, device=dev)
    cond_mask[0] = True
    cond_mask[1, 0] = True
    frames = [bos]
    g = torch.Generator().manual_seed(7)
    for _ in range(3):
        codes = torch.randint(0, m.codebook_size, (C * S,), generator=g).to(dev)
        frames.append(torch.stack([m.audio_embeddings[k].weight[codes[k]] for k in range(C * S)]).mean(0))
    priors = [None, torch.rand(Tt, generator=g).to(dev) + 0.1, torch.rand(Tt, generator=g).to(dev) + 0.1,
              torch.rand(Tt, generator=g).to(dev) + 0.1]

    # A) cache mechanics + context masking: NeMo uncached forward (the do_tts path), no prior
    # B) attention prior: a prefill step with a random prior, NeMo uncached forward with the same prior
    m.decoder.reset_cache(use_cache=False)

    def nemo_full(n_frames, prior_vec):
        seq = torch.stack(frames[:n_frames], 0)
        x_full = torch.cat([torch.stack([ctx_t, torch.zeros_like(ctx_t)], 0), seq[None].expand(2, -1, -1)], 1)
        m_full = torch.cat([torch.cat([ctx_mask, torch.ones(1, Tc, dtype=torch.bool, device=dev)], 0),
                            torch.ones(2, n_frames, dtype=torch.bool, device=dev)], 1)
        pr = None
        if prior_vec is not None:
            p2 = torch.stack([prior_vec, torch.full_like(prior_vec, 0.1)], 0)[:, None, :]
            pr = [p2 if i in prior_layers else None for i in range(n)]
        logits, attn, dout, _ = m.forward(x_full, m_full, cond, cond_mask, pr, None)
        scores, _ = m.get_cross_attention_scores(attn, filter_layers=align_layers)
        cfg_logits = (1 - cfg_s) * logits[1, -1] + cfg_s * logits[0, -1]
        return dout[:, -1], scores[0], (cfg_logits.reshape(-1, V) + forbid[None]).argmax(-1)

    def check_step(tag, out, ref):
        r = close(f"{tag}: hidden", out[0], ref[0], 2e-3)
        r &= close(f"{tag}: align", out[2], ref[1], 1e-4)
        same = torch.equal(out[1], ref[2])
        print(f"  [{'OK' if same else 'FAIL'}] {tag}: EOS argmax codes")
        return r & same

    past = list(dec_args[6:6 + 2 * n])
    mask_ours = dec_args[2]
    for step in range(4):
        if step == 0:
            out = dec(*dec_args)
        else:
            x = frames[step][None, None].expand(2, 1, -1)
            mask_ours = torch.cat([mask_ours, torch.ones(2, 1, device=dev)], 1)
            pos = torch.tensor([Tc + step], device=dev)
            out = dec(x, pos, mask_ours, torch.ones(Tt, device=dev), cfg_s, forbid, *past, *cross)
        past = list(out[3:])
        ok &= check_step(f"decoder cached step {step} vs NeMo", out, nemo_full(step + 1, None))
    pr = priors[1]
    out = dec(dec_args[0], dec_args[1], dec_args[2], pr, *dec_args[4:])
    ok &= check_step("decoder with attention prior vs NeMo", out, nemo_full(1, pr))

    # local transformer: replay NeMo LT on our sampled prefix, apply the same sampler to NeMo logits
    codes, _ = lt(*lt_args)
    dl, uni, temp, topk = lt_args[0], lt_args[1], lt_args[2], lt_args[3]
    seq = m.local_transformer_in_projection(dl).unsqueeze(1)
    same = True
    for k in range(C * S):
        o = m.local_transformer(seq, torch.ones(2, seq.shape[1], device=dev))["output"][:, -1]
        lg = m.local_transformer_out_projections[k](m.local_transformer_audio_out_projection(o))
        l = cfg_s * lg[0] + (1 - cfg_s) * lg[1] + forbid_eos
        thr = torch.sort(l, descending=True).values[int(topk) - 1]
        l = torch.where(l < thr, torch.full_like(l, float("-inf")), l)
        cdf = torch.cumsum((l / temp).softmax(-1), 0)
        idx = int((cdf < uni[k] * cdf[-1]).sum().clamp(max=V - 1))
        same &= idx == int(codes[k])
        e = m.audio_embeddings[k](codes[k:k + 1])
        seq = torch.cat([seq, m.local_transformer_in_projection(m.audio_in_projection(e))[None].expand(2, 1, -1)], 1)
    print(f"  [{'OK' if same else 'FAIL'}] local transformer codes vs NeMo LT")
    ok &= same

    # codec
    audio_ref, _ = m._codec_model.decode(tokens=toks, tokens_len=torch.tensor([toks.shape[2]], device=dev))
    ok &= close("codec decoder vs NeMo decode", codec(toks), audio_ref, 1e-4)

    print("ONNX Runtime vs PyTorch")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def run(path, feeds):
        s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        names = [i.name for i in s.get_inputs()]
        return s.run(None, {nm: (v.cpu().numpy() if torch.is_tensor(v) else v) for nm, v in zip(names, feeds)})

    o = run(paths["text_encoder"], [ids])
    ok &= close("text_encoder.onnx", o[0], cross[0], 1e-4)
    o = run(paths["decoder_step"], list(dec_args))
    ref = dec(*dec_args)
    ok &= close("decoder_step.onnx hidden", o[0], ref[0], 1e-3)
    ok &= close("decoder_step.onnx align", o[2], ref[2], 1e-4)
    ok &= close("decoder_step.onnx present_k_11", o[-2], ref[-2], 1e-3)
    o = run(paths["lt_sample"], list(lt_args))
    ref = lt(*lt_args)
    same = np.array_equal(o[0], ref[0].cpu().numpy())
    print(f"  [{'OK' if same else 'FAIL'}] lt_sample.onnx codes identical")
    ok &= same
    ok &= close("lt_sample.onnx frame_emb", o[1], ref[1], 1e-4)
    o = run(paths["codec_decoder"], [toks])
    ok &= close("codec_decoder.onnx", o[0], codec(toks), 1e-3)
    return ok


def golden_run(paths, cfg, ctx, bos, text, seed, steps):
    """Python twin of web/bayan-engine.js. The browser self-test must reproduce these codes."""
    import onnxruntime as ort

    sess = {k: ort.InferenceSession(p, providers=["CPUExecutionProvider"]) for k, p in paths.items()}
    port = ArabicTokenizerPort(cfg["tokenizer"]["tokens"], cfg["tokenizer"]["offset"], cfg["tokenizer"]["punct"],
                               cfg["tokenizer"]["pad_with_space"], cfg["tokenizer"]["eos_id"])
    res = run_engine(sess, cfg, ctx, bos, port.encode(text), Mulberry32(seed), steps)
    print(f"  {len(res['codes'][0])} frames, eos at {res['eos_frame']}")
    return {"text": text, "seed": seed, "steps": steps, "codes": res["codes"], "eos_frame": res["eos_frame"]}


class Mulberry32:
    """Same PRNG as the JS engine so the golden test is reproducible bit-for-bit."""

    def __init__(self, seed):
        self.a = seed & 0xFFFFFFFF

    def next(self):
        self.a = (self.a + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.a
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0


def run_engine(sess, cfg, ctx, bos, ids, rng, max_steps):
    inf = cfg["inference"]
    C, S, V, D = cfg["num_codebooks"], cfg["frame_stacking"], cfg["num_tokens"], cfg["d_model"]
    n, H, Dh = cfg["n_layers"], cfg["n_heads"], cfg["d_head"]
    K = C * S
    Tt = len(ids)
    eos = cfg["audio_eos_id"]
    cross = sess["text_encoder"].run(None, {"text_ids": np.array([ids], np.int64)})
    forbid = np.zeros(V, np.float32)
    forbid[cfg["codebook_size"]:] = -np.inf
    forbid[eos] = 0
    forbid_eos = forbid.copy()
    forbid_eos[eos] = -np.inf

    Tc = cfg["ctx_len"]
    x = np.zeros((2, Tc + 1, D), np.float32)
    x[0, :Tc] = ctx
    x[:, Tc] = bos
    mask = np.ones((2, Tc + 2), np.float32)
    mask[:, 0] = 0
    mask[0, 1 + cfg["ctx_valid_len"]:1 + Tc] = 0
    pos = np.arange(Tc + 1, dtype=np.int64)
    past = [np.zeros((2, H, 1, Dh), np.float32) for _ in range(2 * n)]
    prior = np.ones(Tt, np.float32)
    cfg_s = np.array([inf["cfg_scale"]], np.float32)
    last_att, counter = 1, {}
    att_steps = []
    codes_all, eos_frame = [], None
    for idx in range(max_steps):
        feeds = {"x": x, "position_ids": pos, "attn_mask": mask, "prior": prior, "cfg_scale": cfg_s,
                 "forbid_mask": forbid_eos if idx * S < inf["min_generated_frames"] else forbid}
        for i in range(n):
            feeds[f"past_k_{i}"], feeds[f"past_v_{i}"] = past[2 * i], past[2 * i + 1]
            feeds[f"cross_k_{i}"], feeds[f"cross_v_{i}"] = cross[2 * i], cross[2 * i + 1]
        out = sess["decoder_step"].run(None, feeds)
        dec_last, eos_codes, align, past = out[0], out[1], out[2], out[3:]
        if inf["apply_attention_prior"]:
            last_att, prior = next_prior(align, last_att, counter, Tt, inf)
        att_steps.append(last_att)  # letter attended while this step's frames are made (word timings)
        uni = np.array([rng.next() for _ in range(K)], np.float32)
        codes, frame_emb = sess["lt_sample"].run(None, {
            "dec_last": dec_last, "uniforms": uni, "temperature": np.array([inf["temperature"]], np.float32),
            "topk": np.array([inf["topk"]], np.int64), "cfg_scale": cfg_s,
            "forbid_mask": feeds["forbid_mask"]})
        codes_all.append(codes.tolist())
        end = None
        for s in range(S):
            if any(codes[s * C + c] == eos or eos_codes[s * C + c] == eos for c in range(C)):
                end = s
                break
        if end is not None:
            eos_frame = idx * S + end
            break
        x = np.broadcast_to(frame_emb, (2, 1, D)).astype(np.float32).copy()
        pos = np.array([Tc + 1 + idx], np.int64)
        mask = np.concatenate([mask, np.ones((2, 1), np.float32)], 1)
    frames = [[step[s * C + c] for step in codes_all for s in range(S)] for c in range(C)]
    return {"codes": frames, "eos_frame": eos_frame, "last_att": last_att, "text_len": Tt, "att_steps": att_steps}


def next_prior(align, last_att, counter, Tt, inf):
    """NeMo get_most_attended_text_timestep + construct_inference_prior, single sentence, row 0."""
    if counter.get(last_att, 0) >= inf["sink_move_threshold"]:
        last_att += 1
    end = min(last_att + inf["lookahead_window"], Tt - 3)
    att = Tt - 1 if end <= last_att else int(np.argmax(align[last_att:end])) + last_att
    counter[att] = counter.get(att, 0) + 1
    eps = inf["prior_epsilon"]
    prior = np.full(Tt, eps, np.float32)
    if Tt <= inf["short_text_len"]:
        prior[:] = 1.0
    else:
        prior[max(1, att - 1)] = 1.0
        prior[att] = 1.0
        for j in range(1, inf["lookahead_window"] + 1):
            prior[min(att + j, Tt - 1)] = 1.0
    for ts, cnt in counter.items():
        if cnt >= inf["sink_penalty_threshold"]:
            prior[: ts + 1] = eps
    return att, prior


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nemo", required=True, help="path to Bayan-Arabic-TTS-v1.0.nemo")
    ap.add_argument("--out", default="bayan-onnx")
    ap.add_argument("--speaker", type=int, default=5, help="5 = مراد (the Bayan voice)")
    ap.add_argument("--max-steps", type=int, default=800, help="max decoder frames (model card: 800 ≈ 37 s)")
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--fp16", action="store_true", help="also write *_fp16.onnx (half the download; best for WebGPU)")
    ap.add_argument("--q4", action="store_true", help="also write 4-bit *_q4.onnx (smallest; may change the voice)")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    m = load_model(a.nemo, "cpu")
    ok = build_and_export(m, a.out, a.speaker, a.opset, a.fp16, not a.no_check, a.max_steps, a.q4)
    sys.exit(0 if ok else 1)



# --------------------------------------------------------------------------- post-processing ---
FOLDABLE = {"Transpose", "Squeeze", "Unsqueeze", "Gather", "Reshape", "Cast", "Identity", "Slice", "Concat",
            "Mul", "Div", "Add", "Sub", "Neg", "Shape", "Expand"}


def fold_constants(path):
    """Fold ops whose inputs are all constants (weight transposes, per-codebook slices, ...).
    torch's optimizer skips large tensors, which leaves e.g. Transpose(weight) running every step."""
    import onnx
    from onnx import numpy_helper, helper
    from onnx.reference import ReferenceEvaluator

    m = onnx.load(path)
    g = m.graph
    consts = {i.name: i for i in g.initializer}
    for nd in g.node:
        if nd.op_type == "Constant" and nd.output[0] not in consts:
            t = next((a.t for a in nd.attribute if a.name == "value"), None)
            if t is not None:
                t = onnx.TensorProto.FromString(t.SerializeToString())
                t.name = nd.output[0]
                consts[nd.output[0]] = t
    folded = 0
    changed = True
    while changed:
        changed = False
        keep = []
        for nd in g.node:
            ins = [i for i in nd.input if i]
            if nd.op_type in FOLDABLE and ins and all(i in consts for i in ins) and len(nd.output) == 1:
                vals = [numpy_helper.to_array(consts[i]) for i in ins]
                single = helper.make_model(
                    helper.make_graph([nd], "f", [helper.make_tensor_value_info(i, consts[i].data_type, None) for i in ins],
                                      [helper.make_tensor_value_info(nd.output[0], 0, None)]),
                    opset_imports=m.opset_import)
                try:
                    out = ReferenceEvaluator(single).run(None, dict(zip(ins, vals)))[0]
                except Exception:
                    keep.append(nd)
                    continue
                t = numpy_helper.from_array(np.asarray(out), nd.output[0])
                consts[nd.output[0]] = t
                folded += 1
                changed = True
            else:
                keep.append(nd)
        del g.node[:]
        g.node.extend(keep)
    used = {i for nd in g.node for i in nd.input} | {o.name for o in g.output}
    new_inits = [t for name, t in consts.items() if name in used]
    keep = [nd for nd in g.node if not (nd.op_type == "Constant" and nd.output[0] in consts and nd.output[0] in used)]
    del g.node[:]
    g.node.extend(keep)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    onnx.save(m, path)
    print(f"  folded {folded} constant ops in {os.path.basename(path)} -> {os.path.getsize(path) / 2**20:.0f} MB")


def quantize_q4(path, block_size=32, accuracy_level=4):
    """4-bit weight-only quantization of every MatMul with a constant weight (MatMulNBits)."""
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    q = MatMulNBitsQuantizer(onnx.load(path), bits=4, block_size=block_size, is_symmetric=True,
                             accuracy_level=accuracy_level)
    q.process()
    out = path.replace(".onnx", "_q4.onnx")
    q.model.save_model_to_file(out, use_external_data_format=False)
    print(f"  wrote {os.path.basename(out)}  {os.path.getsize(out) / 2**20:.0f} MB")
    return out


if __name__ == "__main__":
    main()
