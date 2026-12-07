#!/usr/bin/env python3
"""
mixer128_dur.onnx + vocos22.onnx (fp32) -> mixer128_dur_fp16.onnx + vocos22_fp16.onnx: fp16 weights and math,
fp32 inputs/outputs, WebGPU-safe. Then compares fp16 with fp32 on the golden sentences.

    python3 -I export/make_fp16.py [--model model] [--vocoder original/vocos22.onnx]

Same approach as ../../kareem-onnx/export/make_fp16.py (lessons from Bayan, Nabra and Kareem). Kept in fp32:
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
# Kareem's converter helpers: ../../kareem-onnx/export here, ../../kareem/export in the Nutq repo
for kareem in ("kareem-onnx", "kareem"):
    if os.path.exists(os.path.join(HERE, "..", "..", kareem, "export", "make_fp16.py")):
        sys.path.insert(0, os.path.join(HERE, "..", "..", kareem, "export"))
        break
from make_fp16 import _drop_cast_roundtrips, _gelu_chain_nodes, _measured_block_nodes  # noqa: E402

FP16_OP_BLOCK = ["Softmax", "CumSum", "TopK", "ReduceSum", "ReduceMean", "ReduceMax", "ReduceProd", "ArgMax",
                 "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Equal", "And", "Not", "Where",
                 "LayerNormalization", "Gather", "GatherElements", "ScatterND", "Cast", "Range", "Round", "Clip",
                 "Floor", "Ceil", "Mod", "Exp", "Cos", "Sin", "Pad", "Expand", "ConstantOfShape", "Sqrt",
                 "Reciprocal", "ConvTranspose"]
TOP_LEVEL = re.compile(r"^/[A-Za-z]+(_\d+)?$")  # /Exp, /Floor, /Cast_4 ... (not inside a module)
FP32_NAME_PARTS = {"acoustic": ["/duration_predictor/"], "vocoder": []}
PACE, DENOISE = 1.0, 0.005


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
