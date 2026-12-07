#!/usr/bin/env python3
"""Debug copy of an ONNX graph that also outputs internal tensors, to find where NaN/Inf first appears on a
backend Python can't run (WebGPU). Used with web/dev/nan-debug.html.

    python debug_nan_graph.py ../web/model/nabra_fp16.onnx ../web/model/_debug.onnx

Exposed: the inputs of every InstanceNormalization / LayerNormalization (one Inf there turns the whole
sequence into NaN), the outputs of Exp/Atan/Div/Sqrt/Reciprocal/Pow/Sin/Cos, every Conv/ConvTranspose output
in the decoder, and the LSTM outputs. Names are listed in graph order in <out>.json.
"""
import json
import sys

import onnx

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
mi = onnx.shape_inference.infer_shapes(m)
etype = {v.name: v.type.tensor_type.elem_type for v in list(mi.graph.value_info) + list(mi.graph.input) + list(mi.graph.output)}
inits = {i.name for i in m.graph.initializer}
FLOATS = (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16)
picked, seen = [], {o.name for o in m.graph.output}


def add(name, node):
    if name and name not in seen and name not in inits and etype.get(name) in FLOATS:
        seen.add(name)
        picked.append({"name": name, "node": node.name, "op": node.op_type})


for nd in m.graph.node:
    if nd.op_type in ("InstanceNormalization", "LayerNormalization"):
        add(nd.input[0], nd)
    if nd.op_type in ("Exp", "Atan", "Div", "Sqrt", "Reciprocal", "Pow", "Sin", "Cos", "LSTM"):
        add(nd.output[0], nd)
    if nd.op_type in ("Conv", "ConvTranspose") and "/decoder/" in nd.name:
        add(nd.output[0], nd)

for p in picked:
    m.graph.output.append(onnx.helper.make_tensor_value_info(p["name"], etype[p["name"]], None))
onnx.save(m, dst)
json.dump(picked, open(dst.replace(".onnx", ".json"), "w"), indent=0)
print(f"{len(picked)} debug outputs -> {dst}")
