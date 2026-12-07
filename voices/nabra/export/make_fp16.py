#!/usr/bin/env python3
"""
nabra.onnx (fp32) -> nabra_fp16.onnx: fp16 weights and math, fp32 inputs/outputs, WebGPU-safe.

    python make_fp16.py --onnx ../web/model          (uses the golden inputs in nabra_config.json)

Kept in fp32 (lessons from the Bayan port, see ../../bayan/docs/PORT.md, plus Kokoro specifics):
  - the harmonic sine source (decoder/generator/m_source, f0_upsamp): it sums the phase over the whole
    utterance (thousands of radians) and takes sin() of it; fp16 would turn the voice to noise;
  - the duration head (predictor lstm -> duration_proj -> sigmoid -> sum -> round): fp16 rounding flips
    durations, which are the word timings;
  - the iSTFT (CustomSTFT: atan/exp/sin/cos) and the STFT kernels feeding atan2 (_atan2_nodes): in fp16 on
    WebGPU their outputs round to exactly 0, and 0/0 made ~1 in 10 takes all-NaN (2026-11-18);
  - every tanh-GELU chain (Pow(x,3) overflows fp16; ALBERT uses gelu_new);
  - every node whose output exceeds |16384| on real inputs, or is tiny (<= 16 elements: shape/length math);
  - normalisation/softmax/reduction/index ops (FP16_OP_BLOCK).
onnxruntime's float16 converter puts Cast fp32->fp16->fp32 between two blocked nodes; those are removed.
The CPU EP runs most fp16 ops in fp32, so a CPU check cannot catch GPU-only fp16 faults: use web/dev/check.html.
"""
import argparse
import json
import os

import numpy as np

FP16_OP_BLOCK = ["Softmax", "CumSum", "TopK", "ReduceSum", "ReduceMean", "ReduceMax", "ReduceProd", "ArgMax",
                 "Less", "Greater", "GreaterOrEqual", "Equal", "Where", "LayerNormalization",
                 "InstanceNormalization", "Gather", "GatherElements", "ScatterND", "ScatterElements", "Cast",
                 "Range", "Round", "Clip", "Floor", "Ceil", "Mod", "Sigmoid", "RandomUniformLike",
                 "RandomNormalLike", "Atan", "Exp", "Cos", "Resize", "Loop", "If", "Expand", "ConstantOfShape",
                 "Pad", "IsNaN", "Sqrt", "Reciprocal",
                 # Bayan: onnxruntime-web's fp16 WebGPU ConvTranspose was wrong for a grouped layer. Kokoro's
                 # are small (upsamplers / iSTFT); keep them fp32 until a GPU check says otherwise.
                 "ConvTranspose"]

FP32_NAME_PARTS = ["/m_source/", "/f0_upsamp/", "/stft/", "/duration_proj/", "/lstm/LSTM", "/Round"]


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


def _atan2_nodes(g):
    """Every Conv feeding the Div of an exported atan2 (Div -> Atan), plus that Div and Atan: CustomSTFT's
    real/imag kernels ([11,1,20], tiny). In fp16 on WebGPU their outputs round to exactly 0 and 0/0 = NaN."""
    prod = {o: nd for nd in g.node for o in nd.output}
    users = {}
    for nd in g.node:
        for i in nd.input:
            users.setdefault(i, []).append(nd)
    names = set()
    for nd in g.node:
        if nd.op_type == "Div" and any(u.op_type == "Atan" for u in users.get(nd.output[0], [])):
            names.add(nd.name)
            names.update(u.name for u in users[nd.output[0]] if u.op_type == "Atan")
            for i in nd.input:
                # walk back through the safe-atan2 Where to the Conv
                stack, seen = [i], set()
                while stack:
                    t = stack.pop()
                    p = prod.get(t)
                    if p is None or p.name in seen:
                        continue
                    seen.add(p.name)
                    if p.op_type == "Conv":
                        names.add(p.name)
                    elif p.op_type in ("Where", "Identity", "Cast"):
                        stack.extend(p.input)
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


def golden_feeds(model_dir):
    cfg = json.load(open(os.path.join(model_dir, "nabra_config.json"), encoding="utf-8"))
    voice = np.fromfile(os.path.join(model_dir, cfg["voice"]["file"]), dtype="<f4").reshape(510, 256)
    return [{"input_ids": np.array([t["ids"]], dtype=np.int64),
             "style": voice[len(t["phonemes"]) - 1][None].copy(),
             "speed": np.array([1.0], dtype=np.float32)} for t in cfg["tests"]]


def to_fp16(path, out, feeds_list=None):
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    if feeds_list is None:
        feeds_list = golden_feeds(os.path.dirname(path))
    m = onnx.load(path)
    del m.graph.value_info[:]
    for i, nd in enumerate(m.graph.node):
        if not nd.name:
            nd.name = f"n{i}_{nd.op_type}"
    named = {nd.name for nd in m.graph.node if any(p in nd.name for p in FP32_NAME_PARTS)}
    atan2 = _atan2_nodes(m.graph)
    named |= atan2
    gelu = _gelu_chain_nodes(m.graph)
    measured = _measured_block_nodes(m, feeds_list)
    nodes = named | gelu | measured
    m16 = convert_float_to_float16(m, keep_io_types=True, op_block_list=FP16_OP_BLOCK,
                                   node_block_list=sorted(nodes), force_fp16_initializers=True)
    n_rt = _drop_cast_roundtrips(m16.graph)
    onnx.checker.check_model(m16)
    onnx.save(m16, out)
    print(f"  wrote {os.path.basename(out)}  {os.path.getsize(out) / 2**20:.0f} MiB  (atan2 path: {len(atan2)}, kept fp32 by name: {len(named)}, "
          f"GELU chains: {len(gelu)}, measured big/tiny: {len(measured)}; removed {n_rt} cast round trips)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=os.path.join(os.path.dirname(__file__), "..", "web", "model"))
    a = ap.parse_args()
    to_fp16(os.path.join(a.onnx, "nabra.onnx"), os.path.join(a.onnx, "nabra_fp16.onnx"))
