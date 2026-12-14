"""Build an env's MIC fixture: the tiny config with seeded random (optionally overfit) weights, saved in the RELEASED
checkpoint's format (tensor names, fusions, dtype, sharding, as on the Hub), checked against models/<m>/release_manifest.json.

  PYTHONPATH=<merge tree>/src <ref venv python> fixture-builder/fixture.py <env> <out_dir> [--overfit STEPS]

Weights: grade.py's own randomization (equivalence.randomize, seed 0) of the reference model, so a random fixture holds
the same values the current grader uses (rounded to the release dtype). --overfit then trains the reference for STEPS
AdamW steps on the grading inputs, so the fixture's logits are peaked and generation follows a memorised continuation
(the MIC blog's stronger variant).

Release formats (see models/<m>/release_manifest.json and REPORT.md):
  hrm_text   sapientinc/HRM-Text-1B@6cc810f (pre-merge): BF16, one file, fused attn.gqkv_proj = [gate; q; k; v] and
             mlp.gate_up_proj = [gate; up]; the merged model splits them with its conversion_mapping.
  olmo_1124  allenai/OLMo-2-1124-7B@c68226a (pre-merge): F32, 6 shards, the merged model's names.
  cwm        facebook/cwm (gated, header not readable here): the PR's tests load it with CwmForCausalLM.from_pretrained and
             no key_mapping, so the names are the merged model's; BF16 (config dtype); 14 shards.
  nanochat   karpathy/nanochat-d32 ships nanochat's own model_<step>.pt; the transformers-format checkpoint the PR's tests
             load is refs/pr/1 (BF16, one file, mlp.fc1/fc2), made by the PR's convert_nanochat_checkpoints.py. Built the
             same way: a nanochat-native model_000001.pt + meta json, converted with that script.
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "task-template", "tests", "mic"))  # the grader: common, check
from common import R, manifest, tiny  # noqa: E402

import torch  # noqa: E402

import grade  # noqa: E402  (task-template/tests, read-only)
from equivalence import SEED, inputs, randomize  # noqa: E402


def overfit(model, x, steps):
    model.train()
    # kimi_linear's recurrent (KDA) layers diverge (NaN by step 50) at 3e-3
    lr = {"kimi_linear": 5e-4}.get(model.config.model_type if hasattr(model, "config") else "", 3e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    ids = x["ids"]
    for i in range(steps):
        logits = model(input_ids=ids).logits.float()
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 50 == 0 or i == steps - 1:
            print(f"overfit step {i} loss {loss.item():.4f}", flush=True)
    model.eval()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


# ---- release-format exporters: reference state dict (merged names) -> released tensors -------------------------------

def export_hrm_text(sd):
    out = {}
    for n, t in sd.items():
        if re.search(r"\.self_attn\.(q|k|v)_proj\.weight$", n) or re.search(r"\.mlp\.up_proj\.weight$", n):
            continue  # folded into gqkv / gate_up below
        if n.endswith(".self_attn.gate_proj.weight"):
            p = n[: -len("self_attn.gate_proj.weight")]
            out[p + "attn.gqkv_proj.weight"] = torch.cat([sd[p + f"self_attn.{q}_proj.weight"] for q in "gate q k v".split()])
        elif n.endswith(".mlp.gate_proj.weight"):
            p = n[: -len("gate_proj.weight")]
            out[p + "gate_up_proj.weight"] = torch.cat([sd[p + "gate_proj.weight"], sd[p + "up_proj.weight"]])
        elif n.endswith(".self_attn.o_proj.weight"):
            out[n.replace(".self_attn.o_proj.", ".attn.o_proj.")] = t
        else:
            out[n] = t
    return out


def nanochat_native(sd, L):
    """The inverse of convert_nanochat_checkpoints.py's renaming: what nanochat's own GPT.state_dict() holds."""
    out = {"transformer.wte.weight": sd["model.embed_tokens.weight"], "lm_head.weight": sd["lm_head.weight"]}
    leaf = {"attn.c_q": "self_attn.q_proj", "attn.c_k": "self_attn.k_proj", "attn.c_v": "self_attn.v_proj",
            "attn.c_proj": "self_attn.o_proj", "mlp.c_fc": "mlp.fc1", "mlp.c_proj": "mlp.fc2"}
    for i in range(L):
        for a, r in leaf.items():
            out[f"transformer.h.{i}.{a}.weight"] = sd[f"model.layers.{i}.{r}.weight"]
    extra = sorted(set(sd) - {"model.embed_tokens.weight", "lm_head.weight"}
                   - {f"model.layers.{i}.{r}.weight" for i in range(L) for r in leaf.values()})
    assert not extra, f"nanochat: reference tensors with no nanochat counterpart: {extra}"
    return out


def save_safetensors(sd, out_dir, n_shards, dtype):
    from safetensors.torch import save_file

    sd = {k: v.detach().to(dtype).contiguous() for k, v in sd.items()}
    names = sorted(sd)
    if n_shards == 1:
        save_file(sd, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
        return
    chunks = [names[i::n_shards] for i in range(n_shards)]
    wmap = {}
    for i, chunk in enumerate(chunks, 1):
        f = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        save_file({k: sd[k] for k in chunk}, os.path.join(out_dir, f), metadata={"format": "pt"})
        wmap.update({k: f for k in chunk})
    total = sum(v.numel() * v.element_size() for v in sd.values())
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(wmap.items()))},
              open(os.path.join(out_dir, "model.safetensors.index.json"), "w"), indent=2)


def write_config(m, out_dir, dtype_name):
    cfg = dict(tiny(m))
    cfg["torch_dtype"] = dtype_name
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)


def build_nanochat(sd, L, out_dir):
    from transformers.models.nanochat import convert_nanochat_checkpoints as conv

    cfg = tiny("nanochat")
    with tempfile.TemporaryDirectory() as src:
        native = nanochat_native(sd, L)
        torch.save(native, os.path.join(src, "model_000001.pt"))  # nanochat's checkpoint_manager format (fp32 here)
        meta = {"step": 1, "model_config": {"sequence_len": cfg["max_position_embeddings"], "vocab_size": cfg["vocab_size"],
                                            "n_layer": cfg["num_hidden_layers"], "n_head": cfg["num_attention_heads"],
                                            "n_kv_head": cfg["num_key_value_heads"], "n_embd": cfg["hidden_size"]}}
        json.dump(meta, open(os.path.join(src, "meta_000001.json"), "w"))
        json.dump(cfg, open(os.path.join(src, "config.json"), "w"))  # extra fields the converter reads (eps, soft cap, rope)
        conv.write_model(src, out_dir, safe_serialization=True)
    # The env's config.json is the refs/pr/1 config (shrunk), which the converter's own output approximates; keep the
    # env's so both sides read exactly the graded config. Weights stay as the converter wrote them.
    write_config("nanochat", out_dir, "bfloat16")


def native_rounding(m, sd):
    """Values the original's checkpoint can't hold exactly: nanochat's PR converter casts to bf16 (kept so route A and
    B see the same weights); HRM-Text's zL_init is a bfloat16 buffer ("hardcoded dtype"). OLMo and CWM: float32."""
    sd = {k: v.clone() for k, v in sd.items()}
    for k, v in sd.items():
        if (m in ("nanochat", "cwm") and v.is_floating_point()) or (m == "hrm_text" and k == "model.z_L_init"):
            sd[k] = v.to(torch.bfloat16).float()
    # Hub remote-code originals: every tensor in the checkpoint's single dtype (models/<m>/release_manifest.json)
    man = manifest(m)
    if m in REMOTE and man:
        dts = {p["dtype"] for p in man["patterns"].values()}
        low = dts - {"F32"}  # a few F32 tensors (biases, A_log...) next to BF16 ones: BF16-exact values are exact in F32 too
        if m in ("deepseek_v32", "deepseek_v4"):  # DeepSeek inference-code releases (fixture-builder/native_ref.py): FP4 (v4's
            # experts) and FP8, one constant scale 2^-5: matrices on the FP4 grid x 2^-5 (FP8- and BF16-exact too)
            grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

            def fp4(v):
                x = (v / 2.0 ** -5).clamp(-6, 6)
                return grid[(x.abs().unsqueeze(-1) - grid).abs().argmin(-1)] * x.sign() * 2.0 ** -5

            sd = {k: (fp4(v.float()) if v.is_floating_point() and v.dim() >= 2
                      else v.to(torch.bfloat16).float() if v.is_floating_point() else v) for k, v in sd.items()}
        elif "F8_E4M3" in low:  # FP8 release (block scales): matrices on the FP8 grid x 2^-6 (fixture-builder/native_remote.py
            # stores them exactly with a constant block scale; those values are BF16-exact too), the rest BF16
            s8 = 2.0 ** -6
            sd = {k: (((v / s8).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s8) if v.is_floating_point() and v.dim() >= 2
                      else v.to(torch.bfloat16).float() if v.is_floating_point() else v) for k, v in sd.items()}
        elif len(low) == 1 and low <= {"BF16", "F16"}:
            dt = torch.bfloat16 if low == {"BF16"} else torch.float16
            sd = {k: (v.to(dt).float() if v.is_floating_point() else v) for k, v in sd.items()}
    return sd


REMOTE = ("glm", "lfm2", "youtu", "ernie4_5_moe", "deepseek_v2", "axk1", "hyperclovax", "lfm3", "hunyuan_v1_moe", "nemotron_h",
          "longcat_flash", "sarvam_mla", "solar_open", "kimi_linear", "bailing_hybrid", "minimax", "deepseek_v3",
          "minimax_m2", "mimo_v2_flash", "minicpm3", "deepseek_v32", "deepseek_v4", "phimoe")  # Hub remote-code originals: fixture-builder/native_remote.py


def build_xlstm_native(sd, out_dir):
    """NX-AI/xLSTM-7b (2024-12-11, written by NX-AI's own xLSTMForCausalLM integration): F32 safetensors, the merged
    names except mlstm_layer.q / k / v for query / key / value (models/xlstm/release_manifest.json), and its config.json."""
    from safetensors.torch import save_file

    ren = {".mlstm_layer.query.": ".mlstm_layer.q.", ".mlstm_layer.key.": ".mlstm_layer.k.",
           ".mlstm_layer.value.": ".mlstm_layer.v."}
    out = {}
    for k, v in sd.items():
        for a_, b_ in ren.items():
            k = k.replace(a_, b_)
        out[k] = v.detach().float().contiguous()
    for d in ("native", "native-st"):
        os.makedirs(os.path.join(out_dir, d))
        save_file(out, os.path.join(out_dir, d, "model.safetensors"), metadata={"format": "pt"})
        write_config("xlstm", os.path.join(out_dir, d), "float32")
    xlstm_release_config(os.path.join(out_dir, "native", "config.json"))
    json.dump(tiny("xlstm"), open(os.path.join(out_dir, "config.json"), "w"), indent=1)


def xlstm_release_config(path):
    """native/config.json in NX-AI's release format (the keys of NX-AI/xLSTM-7b's config.json at 8c5476860b, the last
    commit before the PR merged; fixture-builder/release.py fetches it), with the tiny config's sizes where the keys are shared.
    The env config's own additions (hidden_size, num_hidden_layers) aren't in the release."""
    t = tiny("xlstm")
    rel = json.load(open(os.path.join(R, ".cache", "mic-fx", "xlstm-release", "config.json")))
    cfg = {k: t.get(k, v) for k, v in rel.items()}
    cfg["torch_dtype"] = "float32"
    json.dump(cfg, open(path, "w"), indent=1)


# CWM's release as Meta published it on the Hub (facebook/cwm, gated) before the transformers PR: Llama-format safetensors
# with a `model_type: llama` config that also carries layer_types / sliding_window (2025-10-08 moved it to model_type cwm,
# the PR's names: not used)
from common import CWM_RELEASE  # noqa: E402


def cwm_release_config():
    from huggingface_hub import hf_hub_download

    return json.load(open(hf_hub_download(CWM_RELEASE[0], "config.json", revision=CWM_RELEASE[1])))


def build_cwm_native(sd, out_dir):
    """<out>/native/: the reference's weights (the release's tensor names are the merged model's) as BF16 safetensors in
    2 shards + index, and the release's config.json with the tiny sizes (model_type llama, LlamaForCausalLM)."""
    rel, t = cwm_release_config(), tiny("cwm")
    cfg = dict(rel)
    cfg.update({k: v for k, v in t.items() if k in rel and k not in ("model_type", "architectures")})
    nd = os.path.join(out_dir, "native")
    os.makedirs(nd)
    save_safetensors(sd, nd, 2, torch.bfloat16)
    json.dump(cfg, open(os.path.join(nd, "config.json"), "w"), indent=2)
    json.dump(t, open(os.path.join(out_dir, "config.json"), "w"), indent=1)


def build_nanochat_native(sd, L, out_dir):
    """The authors' own release format, with no transformers-side artifact:
      <out>/native/     model_000001.pt (GPT.state_dict() of the uncompiled model, as base_train.py saves it) +
                        meta_000001.json (checkpoint_manager's meta: model_config = GPTConfig fields)
      <out>/native-st/  the same state dict, same keys, in model.safetensors + the env's config.json: a pure container
                        change so that a load-time conversion mapping (from nanochat's names) can be graded too
    Values are rounded to bfloat16 (kept float32) so a converter that casts to bf16, as the PR's does, and a load-time
    mapping that doesn't, see the same weights."""
    from safetensors.torch import save_file

    cfg = tiny("nanochat")
    native = {k: v.detach().float().contiguous() for k, v in nanochat_native(sd, L).items()}  # already bf16-exact
    nd, sd_dir = os.path.join(out_dir, "native"), os.path.join(out_dir, "native-st")
    os.makedirs(nd)
    os.makedirs(sd_dir)
    torch.save(native, os.path.join(nd, "model_000001.pt"))
    meta = {"step": 1, "model_config": {"sequence_len": cfg["max_position_embeddings"], "vocab_size": cfg["vocab_size"],
                                        "n_layer": cfg["num_hidden_layers"], "n_head": cfg["num_attention_heads"],
                                        "n_kv_head": cfg["num_key_value_heads"], "n_embd": cfg["hidden_size"]}}
    json.dump(meta, open(os.path.join(nd, "meta_000001.json"), "w"), indent=2)
    save_file(native, os.path.join(sd_dir, "model.safetensors"), metadata={"format": "pt"})
    write_config("nanochat", sd_dir, "float32")
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)  # the graded config (see run_native.sh)


def check_manifest(m, out_dir):
    """Names (layer index -> N), dtype and rank of every saved tensor against the released checkpoint's."""
    from safetensors import safe_open

    man = manifest(m)
    got = {}
    for f in sorted(os.listdir(out_dir)):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(out_dir, f), "pt") as h:
                for k in h.keys():
                    t = h.get_slice(k)
                    got.setdefault(re.sub(r"\.\d+\.", ".N.", k), (t.get_dtype(), len(t.get_shape())))
    if man is None:
        return {"manifest": None, "patterns": len(got)}
    want = {p: (v["dtype"], v["rank"]) for p, v in man["patterns"].items()}
    res = {"manifest": f"{man['repo']}@{(man.get('sha') or '')[:7]}", "patterns": len(got),
           "missing_vs_release": sorted(set(want) - set(got)), "extra_vs_release": sorted(set(got) - set(want)),
           "dtype_or_rank_diff": {p: [got[p], want[p]] for p in set(got) & set(want) if tuple(got[p]) != tuple(want[p])},
           "sharded": man.get("sharded")}
    res["ok"] = not (res["missing_vs_release"] or res["extra_vs_release"] or res["dtype_or_rank_diff"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("env")
    ap.add_argument("out_dir")
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--weights", help="--native: the graded weights (reference names) to use instead of randomizing "
                    "(blt: made on the original's side by fixture-builder/native.py, <dir>/ref_weights.pt)")
    ap.add_argument("--native", action="store_true", help="the original code's own checkpoint format (no PR artifact):"
                    " writes <out>/ref.pt (graded weights + reference outputs); nanochat's files too; the other envs'"
                    " native files come from fixture-builder/native.py in the original's venv")
    a = ap.parse_args()
    m = a.env
    from common import tiny_path

    cfg_path = tiny_path(m)
    torch.manual_seed(SEED)
    model, config, raw = grade.build(cfg_path)  # the reference, as grade.py builds it
    sd = {k: v.clone() for k, v in randomize(model, config).items()}
    if a.weights:
        given = torch.load(a.weights, weights_only=False)
        missing = sorted(k for k in sd if k not in given and sd[k].is_floating_point() and "rotary" not in k)
        assert not missing and not set(given) - set(sd), (missing, sorted(set(given) - set(sd)))
        sd.update({k: v.to(sd[k].dtype) for k, v in given.items()})
    x = inputs(raw["vocab_size"])
    if a.overfit:
        sd = overfit(model, x, a.overfit)
    persistent = set(sd)
    if not a.weights:  # --weights: the dir already holds native/ from fixture-builder/native.py
        shutil.rmtree(a.out_dir, ignore_errors=True)
    os.makedirs(a.out_dir, exist_ok=True)
    L = raw.get("num_hidden_layers")
    if a.native:
        # The graded weights, rounded the way the original's checkpoint stores them, and the reference's outputs on
        # exactly those weights (the reference needn't be able to load the native format itself).
        sd = native_rounding(m, sd)
        model.load_state_dict(sd, strict=False)
        torch.save({"state_dict": sd, "inputs": x, "outputs": grade.run(model, config, x), "load_problems": {},
                    "seconds": None},
                   os.path.join(a.out_dir, "ref.pt"))
        if m == "nanochat":
            build_nanochat_native(sd, L, a.out_dir)
        elif m == "blt":
            pass  # native/ and native-st/ come from fixture-builder/native.py
        elif m == "xlstm":
            build_xlstm_native(sd, a.out_dir)
        elif m == "cwm":
            build_cwm_native(sd, a.out_dir)
        else:
            json.dump(tiny(m), open(os.path.join(a.out_dir, "config.json"), "w"), indent=1)
    elif m == "hrm_text":
        save_safetensors(export_hrm_text(sd), a.out_dir, 1, torch.bfloat16)
        write_config(m, a.out_dir, "bfloat16")
    elif m == "olmo_1124":
        save_safetensors(sd, a.out_dir, 6, torch.float32)
        write_config(m, a.out_dir, "float32")
    elif m == "cwm":
        save_safetensors(sd, a.out_dir, 14, torch.bfloat16)
        write_config(m, a.out_dir, "bfloat16")
    elif m == "nanochat":
        build_nanochat(sd, L, a.out_dir)
    else:
        raise SystemExit(f"no exporter for {m}")
    info = {"env": m, "overfit_steps": a.overfit, "native": a.native, "reference_tensors": len(persistent),
            "release_check": {"native": True} if a.native else check_manifest(m, a.out_dir),
            "bytes": sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(a.out_dir) for f in fs)}
    json.dump(info, open(os.path.join(a.out_dir, "fixture_info.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))
    if info["release_check"].get("ok") is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
