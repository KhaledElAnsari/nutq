"""Where do ONNX and PyTorch differ? Exports a graph that also returns F0, N, asr and the harmonic source,
compares each with PyTorch (noise off), and measures how much the PyTorch waveform itself moves when F0 is
scaled by 1+1e-6. Usage: python diagnose_decoder.py <export dir> <original dir> <scratch .onnx path>"""
import sys, json, torch, numpy as np, onnxruntime as ort
sys.path.insert(0, sys.argv[1])
from export_nabra_onnx import no_noise, tokenize, EXTRA_SYMBOLS
from kokoro import KModel
src = sys.argv[2]
km = KModel(repo_id="oddadmix/Nabra-82M-v0.1", config=f"{src}/config.json", model=f"{src}/kokoro_arabic.pth", disable_complex=True).eval()
dec = km.decoder; gen = dec.generator
class Diag(torch.nn.Module):
    def __init__(s, k): super().__init__(); s.k = k
    def forward(s, ids, ref_s, speed):
        k = s.k
        L = torch.full((1,), ids.shape[-1], dtype=torch.long)
        m = torch.gt(torch.arange(ids.shape[-1]).unsqueeze(0) + 1, L.unsqueeze(1))
        bd = k.bert(ids, attention_mask=(~m).int()); d_en = k.bert_encoder(bd).transpose(-1, -2)
        st = ref_s[:, 128:]; d = k.predictor.text_encoder(d_en, st, L, m)
        x, _ = k.predictor.lstm(d); dur = torch.sigmoid(k.predictor.duration_proj(x)).sum(-1) / speed
        pd = torch.round(dur).clamp(min=1).long().squeeze()
        idx = torch.repeat_interleave(torch.arange(ids.shape[1]), pd)
        aln = torch.zeros((ids.shape[1], idx.shape[0])); aln[idx, torch.arange(idx.shape[0])] = 1; aln = aln.unsqueeze(0)
        en = d.transpose(-1, -2) @ aln
        F0, N = k.predictor.F0Ntrain(en, st)
        asr = k.text_encoder(ids, L, m) @ aln
        f0 = gen.f0_upsamp(F0[:, None]).transpose(1, 2)
        har, _, _ = gen.m_source(f0)
        audio = k.decoder(asr, F0, N, ref_s[:, :128]).squeeze()
        return F0, N, asr, har, audio
ids = torch.LongTensor([[0]+list(np.random.RandomState(0).randint(43, 69, 60))+[0]])
pack = torch.load(f"{src}/af_msa.pt", weights_only=True); style = pack[60].reshape(1, 256); sp = torch.FloatTensor([1.0])
m = Diag(km).eval()
with torch.no_grad(), no_noise():
    ref = m(ids, style, sp)
    torch.onnx.export(m, (ids, style, sp), sys.argv[3], input_names=["ids","style","speed"], output_names=["F0","N","asr","har","audio"],
        dynamic_axes={"ids": {1: "T"}}, opset_version=17, dynamo=False)
out = ort.InferenceSession(sys.argv[3]).run(None, {"ids": ids.numpy(), "style": style.numpy(), "speed": sp.numpy()})
for n, r, o in zip(["F0","N","asr","har","audio"], ref, out):
    r = r.numpy(); print(f"{n:6s} shape {r.shape} max abs err {np.abs(r-o).max():.2e}  max |ref| {np.abs(r).max():.2e}")
# sensitivity: perturb F0 by 1e-6 relative in torch itself
with torch.no_grad(), no_noise():
    F0, N, asr = ref[0], ref[1], ref[2]
    a1 = km.decoder(asr, F0, N, style[:, :128]).squeeze()
    a2 = km.decoder(asr, F0 * (1 + 1e-6), N, style[:, :128]).squeeze()
    a3 = km.decoder(torch.from_numpy(out[2]), torch.from_numpy(out[0]), torch.from_numpy(out[1]), style[:, :128]).squeeze()
print("torch audio, F0 x (1+1e-6): max diff", float((a1-a2).abs().max()))
print("torch decoder fed ONNX's F0/N/asr vs ONNX audio: max diff", float((a3-torch.from_numpy(out[4])).abs().max()))
