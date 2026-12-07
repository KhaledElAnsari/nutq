#!/usr/bin/env python3
"""
mixer128_dur.onnx + vocos22.onnx (fp32) -> mixer128_dur_fp16.onnx + vocos22_fp16.onnx: fp16 weights and math,
fp32 inputs/outputs, WebGPU-safe. Then compares fp16 with fp32 on the golden sentences.

    python3 -I export/make_fp16.py [--model model] [--vocoder original/vocos22.onnx]

Same approach as the Bayan, Nabra and Kareem converters (and the same helper functions, copied here so this
folder stands on its own). Kept in fp32:
  - Mixer-TTS: the duration predictor (/duration_predictor/) and every top-level node (Exp -> Clip -> Div -> Floor
    -> Cast turns its output into frames per token, and the length regulator): rounding there flips durations,
    which are the word timings;
  - Vocos: the inverse STFT at the end (Exp of the magnitude, Cos/Sin of the phase, ConvTranspose);
  - every node whose output exceeds |16384| on real inputs, or is tiny (<= 16 elements: shape/length math);
  - normalisation/reduction/index ops (FP16_OP_BLOCK).
onnxruntime's float16 converter puts Cast fp32->fp16->fp32 between two blocked nodes; those are removed.
The CPU EP runs most fp16 ops in fp32, so a CPU check cannot catch GPU-only fp16 faults: check in a browser too.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FP16_OP_BLOCK = ["Softmax", "CumSum", "TopK", "ReduceSum", "ReduceMean", "ReduceMax", "ReduceProd", "ArgMax",
                 "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Equal", "And", "Not", "Where",
                 "LayerNormalization", "Gather", "GatherElements", "ScatterND", "Cast", "Range", "Round", "Clip",
                 "Floor", "Ceil", "Mod", "Exp", "Cos", "Sin", "Pad", "Expand", "ConstantOfShape", "Sqrt",
                 "Reciprocal", "ConvTranspose"]
TOP_LEVEL = re.compile(r"^/[A-Za-z]+(_\d+)?$")  # /Exp, /Floor, /Cast_4 ... (not inside a module)
FP32_NAME_PARTS = {"acoustic": ["/duration_predictor/"], "vocoder": []}
PACE, DENOISE = 1.0, 0.005


# ── converter helpers (the same as in the Bayan, Nabra and Kareem converters) ──────────────────────────────────

def _gelu_chain_nodes(g):
    """Names of the nodes in every tanh-GELU 'x + 0.044715 * Pow(x, 3) -> * sqrt(2/pi) -> Tanh' chain."""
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


def _measured_block_nodes(m, feeds_list, max_abs=16384.0, tiny_numel=16):
    """Run the fp32 graph on CPU with every float intermediate exposed; nodes whose outputs exceed max_abs or
    are tiny (shape/length arithmetic) stay fp32."""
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
    out_names = [o.name for o in s.get_outputs()]
    big, tiny = set(), {}
    for feeds in feeds_list:
        for n, v in zip(out_names, s.run(None, feeds)):
            if n not in prod or v.dtype != np.float32:
                continue
            fin = np.abs(v[np.isfinite(v)])
            if fin.size and float(fin.max()) > max_abs:
                big.add(prod[n])
            tiny[prod[n]] = tiny.get(prod[n], True) and v.size <= tiny_numel
    return big | {k for k, t in tiny.items() if t}


def _drop_cast_roundtrips(g):
    """Rewire consumers of every converter-made Cast(->fp16) -> Cast(->fp32) pair to the original fp32 tensor,
    then topologically sort the graph."""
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
    outs = {o.name for o in g.output}
    keep = []
    for nd in g.node:
        if nd.output and nd.output[0] in rename:
            if nd.output[0] not in outs:
                continue
            src = rename.pop(nd.output[0])
            nd.CopyFrom(onnx.helper.make_node("Identity", [src], [nd.output[0]], name=nd.name))
        for k, i in enumerate(nd.input):
            while i in rename:
                i = rename[i]
            nd.input[k] = i
        keep.append(nd)
    used = {i for nd in keep for i in nd.input} | outs
    # subgraph (Loop/If body) inputs that refer to outer-scope names count as used
    for nd in keep:
        used |= set(_outer_refs(nd))
    keep = [nd for nd in keep if not (nd.op_type == "Cast" and nd.output[0] not in used)]
    avail = {i.name for i in g.input} | {i.name for i in g.initializer} | {""}
    deps = {id(nd): list(nd.input) + _outer_refs(nd) for nd in keep}
    ordered, pending = [], keep
    while pending:
        rest = []
        for nd in pending:
            if all(i in avail for i in deps[id(nd)]):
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


def _outer_refs(nd):
    """Outer-scope names a Loop/If body reads (not produced inside it, not its own inputs/initializers)."""
    import onnx
    refs = []
    for a in nd.attribute:
        if a.type == onnx.AttributeProto.GRAPH:
            inner = {i.name for i in a.g.input} | {i.name for i in a.g.initializer} | {""}
            for sn in a.g.node:
                refs += [i for i in list(sn.input) + _outer_refs(sn) if i not in inner]
                inner.update(sn.output)
    return refs


# ── Nipponjo ───────────────────────────────────────────────────────────────────────────────────────────────────

def acoustic_feeds(ids_list, speakers=(0, 1, 2, 3)):
    return [{"token_ids": np.array([ids], dtype=np.int64), "pace": np.array([PACE], dtype=np.float32),
             "speaker": np.array([speakers[i % len(speakers)]], dtype=np.int32),
             "pitch_mul": np.array([1.0], dtype=np.float32), "pitch_add": np.array([0.0], dtype=np.float32)}
            for i, ids in enumerate(ids_list)]


def convert(path, out, kind, feeds_list):
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    m = onnx.load(path)
    del m.graph.value_info[:]
    for i, nd in enumerate(m.graph.node):
        if not nd.name:
            nd.name = f"n{i}_{nd.op_type}"
    named = {nd.name for nd in m.graph.node
             if any(p in nd.name for p in FP32_NAME_PARTS[kind]) or (kind == "acoustic" and TOP_LEVEL.match(nd.name))}
    gelu = _gelu_chain_nodes(m.graph)
    measured = _measured_block_nodes(m, feeds_list)
    nodes = named | gelu | measured
    m16 = convert_float_to_float16(m, keep_io_types=True, op_block_list=FP16_OP_BLOCK,
                                   node_block_list=sorted(nodes), force_fp16_initializers=True)
    n_rt = _drop_cast_roundtrips(m16.graph)
    onnx.checker.check_model(m16)
    onnx.save(m16, out)
    print(f"  wrote {os.path.basename(out)}  {os.path.getsize(out) / 1e6:.0f} MB  (kept fp32 by name: {len(named)}, "
          f"GELU chains: {len(gelu)}, measured big/tiny: {len(measured)}; removed {n_rt} cast round trips)")


def log_mel_distance(a, b, floor_db=60.0):
    """Mean |difference| of the log-magnitude spectra (dB) over the common length, ignoring everything more than
    floor_db below the loudest bin (else near-silent noise dominates)."""
    n = min(len(a), len(b))
    win = np.hanning(1024)

    def spec(x):
        frames = [x[i:i + 1024] * win for i in range(0, n - 1024, 256)]
        return 20 * np.log10(np.abs(np.fft.rfft(np.array(frames), axis=1)) + 1e-9)
    sa, sb = spec(a[:n]), spec(b[:n])
    top = max(sa.max(), sb.max())
    return float(np.mean(np.abs(np.maximum(sa, top - floor_db) - np.maximum(sb, top - floor_db))))


def check(model_dir, vocoder32, vocoder16, ids_list):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s = lambda p: ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
    a32, a16 = s(os.path.join(model_dir, "mixer128_dur.onnx")), s(os.path.join(model_dir, "mixer128_dur_fp16.onnx"))
    v32, v16 = s(vocoder32), s(vocoder16)
    same_tokens = total_tokens = 0
    worst_frame = 0
    dists = []
    for feeds in acoustic_feeds(ids_list):
        mel32, d32 = a32.run(None, feeds)
        mel16, d16 = a16.run(None, feeds)
        same_tokens += int((d32 == d16).sum())
        total_tokens += d32.size
        worst_frame = max(worst_frame, int(np.abs(d32 - d16).max()))
        den = {"denoise": np.array([DENOISE], dtype=np.float32)}
        w32 = v32.run(None, {"mel_spec": mel32, **den})[0][0]
        w16 = v16.run(None, {"mel_spec": mel16, **den})[0][0]
        assert np.isfinite(w16).all(), "fp16 waveform is not finite"
        dists.append(log_mel_distance(w32, w16))
    ok = same_tokens / total_tokens >= 0.98 and worst_frame <= 1 and np.mean(dists) < 0.5
    print(f"  durations: {same_tokens}/{total_tokens} tokens identical, worst {worst_frame} frame; "
          f"spectral distance fp16 vs fp32: mean {np.mean(dists):.2f} dB, max {np.max(dists):.2f} dB")
    print("ALL FP16 CHECKS PASSED" if ok else "FP16 CHECKS FAILED")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "..", "model"), help="folder with mixer128_dur.onnx")
    ap.add_argument("--vocoder", default=os.path.join(HERE, "..", "original", "vocos22.onnx"))
    a = ap.parse_args()
    import onnxruntime as ort

    golden = json.load(open(os.path.join(HERE, "..", "frontend", "fixtures", "phonetiser-golden.json"), encoding="utf-8"))
    ids_list = [c["ids"] for c in golden["cases"]]
    print("Mixer-TTS:")
    convert(os.path.join(a.model, "mixer128_dur.onnx"), os.path.join(a.model, "mixer128_dur_fp16.onnx"), "acoustic",
            acoustic_feeds(ids_list[:12]))
    # Vocos inputs: real mels from the fp32 acoustic model
    acoustic = ort.InferenceSession(os.path.join(a.model, "mixer128_dur.onnx"), providers=["CPUExecutionProvider"])
    mels = [acoustic.run(None, f)[0] for f in acoustic_feeds(ids_list[:12])]
    print("Vocos:")
    vocoder16 = os.path.join(a.model, "vocos22_fp16.onnx")
    convert(a.vocoder, vocoder16, "vocoder", [{"mel_spec": mel, "denoise": np.array([DENOISE], dtype=np.float32)} for mel in mels])
    print("fp16 vs fp32 on all", len(ids_list), "golden sentences:")
    sys.exit(0 if check(a.model, a.vocoder, vocoder16, ids_list) else 1)
