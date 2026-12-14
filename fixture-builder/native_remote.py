"""Step 2 for Hub remote-code originals: the vendor's checkpoint = the remote code's own state dict as safetensors.

  <env's original venv python> fixture-builder/native_remote.py <env> <dir>

<dir>/ref.pt comes from `fixture-builder/fixture.py <env> <dir> --native` (reference venv): the graded weights (rounded to the
checkpoint's dtype) and the reference's outputs on them. Here, in the original's venv:
  1. build the remote-code model from the shrunk config exactly as the current grader's refcheck does
     (grade.build(..., "remote:<original dir>")) and fill it from the graded weights with the current matcher
     (equivalence.Matching + resolve against the reference's logits);
  2. save its state dict the way the release stores it: only the tensors the release has (models/<env>/release_manifest.json:
     names with the layer index as N, dtype), in the release's dtype, one or several shards as the release;
  3. check: names/dtypes against the release header, and a fresh remote-code model loaded from those files
     reproduces the reference (log-prob max |diff| below the env's tolerance).
Writes <dir>/native/ (model*.safetensors [+ index] + config.json in the remote code's format, tiny sizes),
<dir>/native-st/ (the same tensors in one file + the graded config) and <dir>/native_info.json.
"""
import json
import os
import re
import shutil
import sys

import torch

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
sys.path.insert(0, os.path.join(R, "task-template", "tests"))
import equivalence  # noqa: E402
import grade  # noqa: E402

m, d = sys.argv[1], sys.argv[2]
spec = json.load(open(os.path.join(R, "models", f"{m}.json")))
o = spec["original"]
odir = os.path.join(R, ".cache", "original", f"{o['dir']}@{(o.get('revision') or o.get('commit'))[:12]}")
sys.path.insert(0, os.path.join(R, "task-template", "tests", "mic"))  # common.py (the grader's)
from common import tiny_path  # noqa: E402

cfg_path = tiny_path(m)
man = json.load(open(os.path.join(R, "models", m, "release_manifest.json")))
env = json.load(open(os.path.join(R, "tasks", m, "tests", "env.json")))
tol = float(env.get("tolerance", 1e-4))
ref = torch.load(os.path.join(d, "ref.pt"), weights_only=False)
x, exp = ref["inputs"], ref["outputs"]

# env setup the original needs on CPU, as its refcheck runs it (models/<env>/original_extra)
EXTRA = os.path.join(R, "models", m, "original_extra")
if m == "nemotron_h":  # CPU stand-ins for mamba_ssm / causal_conv1d, CUDA streams patched, padding forwarded to mixers
    sys.path.insert(0, os.path.join(EXTRA, "cpu_support"))
    import nemotron_h_cpu

    nemotron_h_cpu.install()

elif m == "phimoe":  # an import-only flash_attn stand-in (the remote code imports its RotaryEmbedding, never uses it)
    sys.path.insert(0, os.path.join(EXTRA, "cpu_support"))

elif m in ("kimi_linear", "bailing_hybrid", "minimax"):  # the refchecks' CPU stand-ins (fla / flash-attn), build-time only
    sys.path.insert(0, os.path.join(EXTRA, "cpu_support"))
    if m == "bailing_hybrid":
        import kda_padding

        kda_padding.install(True)
        # its MLA layers read the attention implementation once, when built: eager from the start (as its refcheck)
        import transformers

        _fc = transformers.AutoModelForCausalLM.from_config
        transformers.AutoModelForCausalLM.from_config = lambda config, **kw: _fc(config, **{"attn_implementation": "eager", **kw})
    if m == "minimax":
        import flash_attn_cpu

        flash_attn_cpu.install()


def post_build(mod):
    # hunyuan_v1_moe: no patch. The MIC reference keeps the released gate's expert capacity
    # (transformer_models_fixes/hunyuan_v1_moe.patch), so the remote model runs as released.
    if m == "mimo_v2_flash":  # build-time only: its eager attention passes position_ids its own function doesn't take
        sys.path.insert(0, os.path.join(EXTRA, "cpu_support"))
        import run_original as mimo_ro

        mimo_ro.patch_eager(mod)
    return mod


torch.manual_seed(equivalence.SEED)
model, config, raw = grade.build(cfg_path, "remote:" + odir)
post_build(model)
matching = equivalence.Matching(grade.adapt_experts(ref["state_dict"], model.state_dict()), model.state_dict())


@torch.no_grad()
def score(mod=None):
    try:
        return grade.lp_diff((mod or model)(input_ids=x["ids"]).logits.float(), exp["logits"])["max_abs"]
    except Exception:  # noqa: BLE001
        return float("inf")


LIKE = sys.argv[sys.argv.index("--like") + 1] if "--like" in sys.argv else None
if LIKE:
    # reuse the name mapping of a sibling fixture (the random one): remote tensor = one reference tensor or a dim-0
    # concatenation of several, found by exact equality there; no search (the matcher's scores can all go NaN on
    # overfit weights, e.g. glm's fused query_key_value)
    from safetensors.torch import load_file as _lf

    sref = torch.load(os.path.join(LIKE, "ref.pt"), weights_only=False)["state_dict"]
    snat = {}
    for f in os.listdir(os.path.join(LIKE, "native")):
        if f.endswith(".safetensors"):
            snat.update(_lf(os.path.join(LIKE, "native", f)))
    mapping = {}
    for rk, rv in snat.items():
        rv = rv.float()
        hit = [k for k, v in sref.items() if v.shape == rv.shape and torch.equal(v.float(), rv)]
        if hit:
            mapping[rk] = [hit[0]]
            continue
        cands = [k for k, v in sref.items() if v.dim() == rv.dim() and v.shape[1:] == rv.shape[1:] and v.shape[0] < rv.shape[0]]
        off, parts = 0, []
        while off < rv.shape[0]:
            nxt = [k for k in cands if off + sref[k].shape[0] <= rv.shape[0] and torch.equal(sref[k].float(), rv[off:off + sref[k].shape[0]])]
            if not nxt:
                break
            parts.append(nxt[0])
            off += sref[nxt[0]].shape[0]
        mapping[rk] = parts if off == rv.shape[0] else None
    cur = model.state_dict()
    new = {rk: torch.cat([ref["state_dict"][q] for q in ps]) for rk, ps in mapping.items() if ps and rk in cur}
    model.load_state_dict(new, strict=False)
    tried, ref_unused, unfilled = 0, [], sorted(k for k, ps in mapping.items() if not ps)
else:
    choice, tried, ref_unused, unfilled = equivalence.resolve(model, matching, score, good=tol)
filled = score()
print(f"{m}: remote model filled by matching ({tried} assignments): max |diff| {filled:.3g}; reference unused "
      f"{ref_unused}; unfilled {unfilled}")

pat = lambda k: re.sub(r"\.\d+\.", ".N.", k)
want = man["patterns"]
dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn}
# FP8 releases (block-quantized, weight_block_size 128x128): the stored value is weight / scale in float8_e4m3fn and
# `<weight>_scale_inv` holds the scale per 128x128 block. fixture.py rounded the reference's weights to the FP8 grid
# times FP8_SCALE, so one constant scale for every block stores them exactly (fused or split tensors too).
FP8_SCALE = 2.0 ** -6


def release_tensor(k, v):
    dt = want[pat(k)]["dtype"]
    v = v.detach().float()
    if dt == "F8_E4M3":
        q = (v / FP8_SCALE).to(torch.float8_e4m3fn)
        assert torch.equal(q.float() * FP8_SCALE, v), f"{k}: not on the FP8 grid (fixture.py --native rounds it)"
        return q.contiguous()
    return v.to(dtype[dt]).contiguous()


state = {k: release_tensor(k, v) for k, v in model.state_dict().items() if pat(k) in want}
for k in [k for k, v in state.items() if v.dtype == torch.float8_e4m3fn]:
    r, c = state[k].shape[-2:]
    state[k + "_scale_inv"] = torch.full(((r + 127) // 128, (c + 127) // 128), FP8_SCALE, dtype=torch.float32)
got = {pat(k) for k in state}
# Release tensors the remote model doesn't build (ernie's multi-token-prediction block): synthesize them at the tiny
# sizes, mapping each full-size dim through the dims of the patterns both sides have (k * full -> k * tiny)
dimmap = {}
for k, v in state.items():
    ex = want[pat(k)]["example_shape"]
    if len(ex) == v.dim():
        for a, b in zip(ex, v.shape):
            dimmap.setdefault(a, b)
def tiny_dim(a):
    if a in dimmap:
        return dimmap[a]
    for full, t in sorted(dimmap.items(), reverse=True):
        if full > 1 and a % full == 0:
            return (a // full) * t
    raise KeyError(a)
g = torch.Generator().manual_seed(7)
synthesized = []
for p_, w in want.items():
    if p_ in got:
        continue
    shape = [tiny_dim(a) for a in w["example_shape"]]
    # a decoder-layer tensor the remote model doesn't build (a multi-token-prediction layer kept as the last layer,
    # bailing_hybrid's model.layers.42): after the tiny model's layers, as the release stores it after its own
    first = int(json.load(open(cfg_path)).get("num_hidden_layers", 0)) if p_.startswith("model.layers.N.") else 0
    for i in range(w["count"]):
        name = p_.replace(".N.", f".{first + i}.", 1)
        v = torch.randn(shape, generator=g) * (1 / shape[-1] ** 0.5 if len(shape) >= 2 else 0.1)
        if len(shape) == 1 and "norm" in name:
            v = v + 1
        state[name] = v.to(dtype[w["dtype"]]).contiguous()
        synthesized.append(name)
got = {pat(k) for k in state}
missing_vs_release = sorted(set(want) - got)
dropped = sorted({pat(k) for k in model.state_dict()} - set(want))

# save as the release does: shards when the release is sharded (2 here), else one file
from safetensors.torch import save_file  # noqa: E402

nd, st = os.path.join(d, "native"), os.path.join(d, "native-st")
for q in (nd, st):
    shutil.rmtree(q, ignore_errors=True)
    os.makedirs(q)
names = sorted(state)
if man.get("format") == "bin":  # a pytorch_model.bin release (minicpm3)
    torch.save(state, os.path.join(nd, "pytorch_model.bin"))
elif man.get("sharded"):
    half = [names[0::2], names[1::2]]
    wmap = {}
    for i, chunk in enumerate(half, 1):
        f = f"model-{i:05d}-of-00002.safetensors"
        save_file({k: state[k] for k in chunk}, os.path.join(nd, f), metadata={"format": "pt"})
        wmap.update({k: f for k in chunk})
    json.dump({"metadata": {"total_size": sum(v.numel() * v.element_size() for v in state.values())},
               "weight_map": dict(sorted(wmap.items()))}, open(os.path.join(nd, "model.safetensors.index.json"), "w"), indent=2)
else:
    save_file(state, os.path.join(nd, "model.safetensors"), metadata={"format": "pt"})
# config.json in the remote code's own format, with the shrunk sizes
IDENTITY = {"model_type", "architectures", "auto_map", "transformers_version", "torch_dtype", "dtype"}
vcfg = json.load(open(os.path.join(odir, "config.json")))
# values: the shrunk config we built from (raw) over the live config object, which the remote code may have changed
# while building (MiMo-V2-Flash's SWA rotary sets config.rope_theta = swa_rope_theta); identity keys (model_type,
# architectures, auto_map) stay as the release has them
vals = {**config.to_dict(), **raw}
vcfg.update({k: v for k, v in vals.items() if (k in vcfg or k in raw) and k not in IDENTITY})
vcfg.pop("_name_or_path", None)
json.dump(vcfg, open(os.path.join(nd, "config.json"), "w"), indent=1, default=str)
save_file(state, os.path.join(st, "model.safetensors"), metadata={"format": "pt"})
json.dump(json.load(open(cfg_path)), open(os.path.join(st, "config.json"), "w"), indent=1)
json.dump(json.load(open(cfg_path)), open(os.path.join(d, "config.json"), "w"), indent=1)

# check: a fresh remote-code model loaded from the files reproduces the reference
from safetensors.torch import load_file  # noqa: E402

torch.manual_seed(123)
fresh, _, _ = grade.build(cfg_path, "remote:" + odir)
post_build(fresh)
loaded = {}
for f in sorted(os.listdir(nd)):
    if f.endswith(".safetensors"):
        loaded.update(load_file(os.path.join(nd, f)))
    elif f == "pytorch_model.bin":
        loaded.update(torch.load(os.path.join(nd, f), map_location="cpu", weights_only=True))
def dequant(k, v):  # what a correct converter does with the FP8 release: weight * its block scale
    if v.dtype != torch.float8_e4m3fn:
        return v.float()
    s = loaded[k + "_scale_inv"].float().repeat_interleave(128, 0).repeat_interleave(128, 1)[: v.shape[-2], : v.shape[-1]]
    return v.float() * s


res = fresh.load_state_dict({k: dequant(k, v) for k, v in loaded.items()
                             if k not in set(synthesized) and not k.endswith("_scale_inv")}, strict=False)
fresh = fresh.float().eval()
reload_diff = score(fresh)
info = {"env": m, "release": f"{man['repo']}@{man['sha'][:8]}", "assignments": tried, "filled_max_abs": filled,
        "missing_vs_release": missing_vs_release, "dropped_not_in_release": dropped, "synthesized": synthesized,
        "reload_missing": sorted(res.missing_keys), "reload_unexpected": sorted(res.unexpected_keys),
        "reloaded_vs_reference_max_abs": reload_diff, "tolerance": tol,
        "files": sorted(os.listdir(nd)), "n_tensors": len(state)}
info["ok"] = bool(not missing_vs_release and not res.unexpected_keys and reload_diff < tol)
json.dump(info, open(os.path.join(d, "native_info.json"), "w"), indent=1)
print(json.dumps(info, indent=1))
sys.exit(0 if info["ok"] else 1)
