"""Fixture step 2 for originals with no transformers remote code whose release the MERGED PR itself loads (DeepSeek's
inference-code releases: deepseek_v32, deepseek_v4): the reference writes its weights back in the release's names.

  PYTHONPATH=<merge tree>/src <ref venv python> fixture-builder/native_ref.py <env> <dir>      (<dir>/ref.pt from fixture.py --native)

  1. the reference model (tiny config) holds ref.pt's weights; `revert_weight_conversion` (what save_pretrained's
     save_original_format does) gives them the release's names and layout;
  2. each tensor is stored in the release's dtype (models/<env>/release_manifest.json):
       F8_E4M3 + a block scale (128x128): `<w>_scale_inv` F32 (v32) or `<module>.scale` F8_E8M0 (v4, ue8m0),
       I8 = FP4 e2m1, two values per byte (first value in the low nibble) + `<module>.scale` F8_E8M0 per 32 values;
     every scale is the constant SCALE: fixture.py rounded the weights onto the FP4/FP8 grid times SCALE, so they are
     stored exactly whatever the block size;
     release tensors the reference doesn't build (v4's multi-token-prediction block `mtp.*`) are synthesized at tiny
     sizes; they can't change the outputs;
  3. check: the files, dequantized as the merged PR's own loader does, go back through the reference's conversion
     mapping (from_pretrained on the release names) and reproduce ref.pt's outputs.
Writes <dir>/native/ (model*.safetensors [+ index] + config.json in the release's format, tiny sizes).
"""
import json
import os
import re
import shutil
import sys
import tempfile

import torch

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
sys.path.insert(0, os.path.join(R, "task-template", "tests"))
import equivalence  # noqa: E402
import grade  # noqa: E402

m, d = sys.argv[1], sys.argv[2]
spec = json.load(open(os.path.join(R, "models", f"{m}.json")))
o = spec["original"]
odir = os.path.join(R, "tasks", m, "environment", "original", o["dir"])
sys.path.insert(0, os.path.join(R, "task-template", "tests", "mic"))  # common.py (the grader's)
from common import tiny_path  # noqa: E402

cfg_path = tiny_path(m)
man = json.load(open(os.path.join(R, "models", m, "release_manifest.json")))
want = man["patterns"]
env = json.load(open(os.path.join(R, "tasks", m, "tests", "env.json")))
tol = float(env.get("tolerance", 1e-4))
ref = torch.load(os.path.join(d, "ref.pt"), weights_only=False)
SCALE = 2.0 ** -5  # fixture.py: weights on the FP4 grid (FP8- and BF16-exact too) times this
FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
pat = lambda k: re.sub(r"\.\d+\.", ".N.", re.sub(r"^(mtp)\.\d+\.", r"\1.N.", k))

from transformers.core_model_loading import revert_weight_conversion  # noqa: E402

torch.manual_seed(equivalence.SEED)
model, config, raw = grade.build(cfg_path)
res = model.load_state_dict(ref["state_dict"], strict=False)
assert not res.missing_keys, res.missing_keys[:5]
# the merged mapping's patterns are anchored on names without the base-model prefix when the release has none (v4)
strip = not any(p.startswith("model.") for p in want)
sd = {(k[len("model."):] if strip and k.startswith("model.") else k): v.detach().float() for k, v in model.state_dict().items()}
orig = revert_weight_conversion(model, sd)
# what the automatic reverse doesn't undo (v4): its mapping flattens `attn.indexer.compressor.*` into
# `self_attn.compressor.indexer.*` and renames the leaves (wkv -> kv_proj, wgate -> gate_proj, wq_b -> q_b_proj,
# norm -> kv_norm, ape -> position_bias): inverted here, rule by rule
UNDO = [(r"\.attn\.indexer\.kv_proj\.", ".attn.indexer.compressor.wkv."),
        (r"\.attn\.indexer\.gate_proj\.", ".attn.indexer.compressor.wgate."),
        (r"\.attn\.indexer\.kv_norm\.", ".attn.indexer.compressor.norm."),
        (r"\.attn\.indexer\.position_bias$", ".attn.indexer.compressor.ape"),
        (r"\.attn\.indexer\.q_b_proj\.", ".attn.indexer.wq_b."),
        (r"\.attn\.compressor\.kv_proj\.", ".attn.compressor.wkv."),
        (r"\.attn\.compressor\.gate_proj\.", ".attn.compressor.wgate."),
        (r"\.attn\.compressor\.kv_norm\.", ".attn.compressor.norm."),
        (r"\.attn\.compressor\.position_bias$", ".attn.compressor.ape")]
fixed = {}
for k, v in orig.items():
    if pat(k) not in want:
        for a_, b_ in UNDO:
            k2 = re.sub(a_, b_, k)
            if k2 != k and pat(k2) in want:
                k = k2
                break
    fixed[k] = v
unplaced = sorted(k for k in fixed if pat(k) not in want)
print("reverse: release names for", sum(pat(k) in want for k in fixed), "tensors; unplaced:", unplaced[:10], flush=True)
orig = {k: v for k, v in fixed.items() if pat(k) in want}


def scale_name(k):
    base = k[: -len(".weight")]
    for cand in (k + "_scale_inv", base + ".weight_scale_inv", base + ".scale"):
        if pat(cand) in want:
            return cand
    raise KeyError(f"no scale pattern for {k}")


def fp4_pack(v):
    """float (on the FP4 grid x SCALE) -> int8 [.., n/2]: e2m1 codes, first value in the low nibble."""
    x = v / SCALE
    mag = x.abs()
    idx = (mag.unsqueeze(-1) - FP4).abs().argmin(-1)
    assert torch.equal(FP4[idx], mag), "not on the FP4 grid (fixture.py --native rounds it)"
    code = idx + 8 * (x < 0).long()
    code = code.reshape(*code.shape[:-1], -1, 2)
    return (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8).view(torch.int8)


state = {}
for k, v in orig.items():
    dt = want[pat(k)]["dtype"]
    if dt == "F8_E4M3":
        q = (v / SCALE).to(torch.float8_e4m3fn)
        assert torch.equal(q.float() * SCALE, v), f"{k}: not FP8-exact"
        state[k] = q.contiguous()
        sn = scale_name(k)
        r, c = v.shape[-2:]
        sdt = torch.float8_e8m0fnu if want[pat(sn)]["dtype"] == "F8_E8M0" else torch.float32
        state[sn] = torch.full(((r + 127) // 128, (c + 127) // 128), SCALE).to(sdt)
    elif dt == "I8":  # FP4
        state[k] = fp4_pack(v).contiguous()
        sn = scale_name(k)
        state[sn] = torch.full((*v.shape[:-1], (v.shape[-1] + 31) // 32), SCALE).to(torch.float8_e8m0fnu)
    else:
        state[k] = v.to({"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}[dt]).contiguous()

# release tensors the reference doesn't build: tiny-size stand-ins (shapes through the dims both sides share)
got = {pat(k) for k in state}
tiny_dims = {}
for k, v in state.items():
    for a, b in zip(want[pat(k)]["example_shape"], v.shape):
        tiny_dims.setdefault(a, b)
g = torch.Generator().manual_seed(1)
synthesized = []
for p_, w in want.items():
    if p_ in got or p_.endswith((".scale", "_scale_inv")):
        continue
    # an MTP block's tensor takes its main-layer twin's tiny shape (real dims can be shared by two sizes: V4's
    # q_lora_rank and o_lora_rank are both 1024)
    twin = next((k for k in state if pat(k) == "layers.N." + p_.split(".", 2)[-1]), None) if p_.startswith("mtp.N.") else None
    shape = list(state[twin].shape) if twin is not None else [tiny_dims.get(a, min(a, 128)) for a in w["example_shape"]]
    name = re.sub(r"\.N\.", ".0.", p_)
    if w["dtype"] in ("F8_E4M3", "I8"):
        v = (torch.randn(shape[:-1] + [shape[-1] * (2 if w["dtype"] == "I8" else 1)], generator=g) * 0.5 / SCALE).clamp(-6, 6)
        v = FP4[(v.abs().unsqueeze(-1) - FP4).abs().argmin(-1)] * v.sign() * SCALE
        state[name] = fp4_pack(v) if w["dtype"] == "I8" else (v / SCALE).to(torch.float8_e4m3fn)
        sn = scale_name(name)
        r, c = v.shape[-2:]
        state[sn] = (torch.full((*v.shape[:-1], (c + 31) // 32), SCALE) if w["dtype"] == "I8"
                     else torch.full(((r + 127) // 128, (c + 127) // 128), SCALE)).to(
            torch.float8_e8m0fnu if want[pat(sn)]["dtype"] == "F8_E8M0" else torch.float32)
        synthesized += [name, sn]
    else:
        state[name] = (torch.randn(shape, generator=g) * 0.02).to(
            {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}[w["dtype"]]) \
            if w["dtype"] != "I64" else torch.zeros(shape, dtype=torch.int64)
        synthesized.append(name)
missing_vs_release = sorted(set(want) - {pat(k) for k in state})

# save as the release does (sharded in 2 when the release is sharded)
from safetensors.torch import load_file, save_file  # noqa: E402

nd = os.path.join(d, "native")
shutil.rmtree(nd, ignore_errors=True)
os.makedirs(nd)
names = sorted(state)
if man.get("sharded"):
    half = (len(names) + 1) // 2
    wmap, total = {}, 0
    for i, chunk in enumerate((names[:half], names[half:])):
        f = f"model-{i + 1:05d}-of-00002.safetensors"
        save_file({k: state[k] for k in chunk}, os.path.join(nd, f), metadata={"format": "pt"})
        wmap.update({k: f for k in chunk})
        total += sum(state[k].numel() * state[k].element_size() for k in chunk)
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(wmap.items()))},
              open(os.path.join(nd, "model.safetensors.index.json"), "w"), indent=2)
else:
    save_file(state, os.path.join(nd, "model.safetensors"), metadata={"format": "pt"})
# config.json: the release's, with the tiny sizes where the keys are shared
vcfg = json.load(open(os.path.join(odir, "config.json")))
vcfg.update({k: v for k, v in raw.items() if k in vcfg and k not in ("architectures", "model_type")})
json.dump(vcfg, open(os.path.join(nd, "config.json"), "w"), indent=1, default=str)
json.dump(json.load(open(cfg_path)), open(os.path.join(d, "config.json"), "w"), indent=1)

# check: dequantize as the merged loader does, back through the reference's own conversion mapping
loaded = {}
for f in sorted(os.listdir(nd)):
    if f.endswith(".safetensors"):
        loaded.update(load_file(os.path.join(nd, f)))


def dequant(k, v):
    if v.dtype == torch.int8:  # FP4
        u = v.view(torch.uint8)
        lut = torch.cat([FP4, -FP4])
        x = torch.stack([lut[(u & 0xF).long()], lut[(u >> 4).long()]], -1).reshape(*v.shape[:-1], -1)
        s = loaded[scale_name(k)].float().repeat_interleave(32, -1)[..., : x.shape[-1]]
        return x * s
    if v.dtype == torch.float8_e4m3fn:
        s = loaded[scale_name(k)].float().repeat_interleave(128, 0).repeat_interleave(128, 1)[: v.shape[-2], : v.shape[-1]]
        return v.float() * s
    return v.float()


plain = {k: dequant(k, v) for k, v in loaded.items()
         if not k.endswith((".scale", "_scale_inv")) and k not in set(synthesized)}
tmp = tempfile.mkdtemp()
save_file({k: v.contiguous() for k, v in plain.items()}, os.path.join(tmp, "model.safetensors"), metadata={"format": "pt"})
cfg = json.load(open(cfg_path))
cfg.pop("quantization_config", None)
json.dump(cfg, open(os.path.join(tmp, "config.json"), "w"))
import transformers  # noqa: E402

fresh, info = transformers.AutoModelForCausalLM.from_pretrained(tmp, dtype=torch.float32, attn_implementation="eager",
                                                                 output_loading_info=True)
fresh = fresh.float().eval()
x, exp = ref["inputs"], ref["outputs"]
with torch.no_grad():
    lp = grade.lp_diff(fresh(input_ids=x["ids"]).logits.float(), exp["logits"])["max_abs"]
shutil.rmtree(tmp)
out = {"env": m, "release": f"{man['repo']}@{man['sha'][:8]}", "n_tensors": len(state), "synthesized": synthesized,
       "missing_vs_release": missing_vs_release, "reload_missing": sorted(map(str, info.get("missing_keys") or [])),
       "reload_unexpected": sorted(map(str, info.get("unexpected_keys") or []))[:20],
       "reloaded_vs_reference_max_abs": lp, "tolerance": tol, "files": sorted(os.listdir(nd))}
out["ok"] = lp < tol and not out["reload_missing"] and not missing_vs_release
json.dump(out, open(os.path.join(d, "native_info.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if out["ok"] else 1)
