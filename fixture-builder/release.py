"""Full-size release configs, no weights: .cache/mic-fx/<m>-release/ (shipped as tests/mic/release/).

  python3 fixture-builder/release.py <env>...     (olmo_1124 / blt run their part in the env's original venv)

The checkpoint folder as the vendor released it, minus the weights: what the fidelity check (task-template/tests/mic/fidelity_mic.py) gives
the agent's converter, which must then write its own config (the parameter count of the model it builds is graded).
Same formats as the fixtures' native/ (fixture-builder/fixture.py, fixture-builder/native.py, fixture-builder/native_remote.py), real sizes:
  Hub remote-code releases   config.json of the released repo (tasks/<m>/environment/original/<dir>/)
  xlstm                      NX-AI/xLSTM-7b config.json at 8c5476860b (2025-02-13, the last commit before the PR merged)
  hrm_text                   config.json as the vendor's Hub release has it (the same keys as the env's config)
  cwm                        facebook/cwm config.json at 35e58094e5 (Llama format, model_type llama; pre 2025-10-08)
  nanochat                   meta_000001.json (checkpoint_manager's meta) + model_000001.pt with meta tensors
                             (keys, shapes, bf16, no data: the PR's converter reads the weights)
  olmo_1124                  config.yaml (OLMo's TrainConfig, peteish7 with the env config's sizes; fixture-builder/native.py) +
                             model.pt with meta tensors (the PR's converter reads it)
  blt                        config.json {"args"} + train_args.json + entropy_model/params.json (bytelatent/hf.py)
"""
import json
import os
import shutil
import subprocess
import sys
import urllib.request

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
FX = os.path.join(R, ".cache", "mic-fx")
REMOTE = ("glm", "lfm2", "youtu", "ernie4_5_moe", "deepseek_v2", "axk1", "hyperclovax", "lfm3", "hunyuan_v1_moe",
          "nemotron_h", "longcat_flash", "sarvam_mla", "solar_open", "kimi_linear", "bailing_hybrid",
          "minimax", "deepseek_v3", "minimax_m2", "mimo_v2_flash", "minicpm3", "deepseek_v4", "deepseek_v32", "phimoe")
XLSTM_REV = "8c5476860b"


def real(m):
    return json.load(open(os.path.join(R, "tasks", m, "tests", "config.json")))


def write(m, out):
    if m in REMOTE:
        d = json.load(open(os.path.join(R, "models", f"{m}.json")))["original"]["dir"]
        shutil.copy(os.path.join(R, "tasks", m, "environment", "original", d, "config.json"), out)
    elif m == "xlstm":
        url = f"https://huggingface.co/NX-AI/xLSTM-7b/raw/{XLSTM_REV}/config.json"
        open(os.path.join(out, "config.json"), "wb").write(urllib.request.urlopen(url, timeout=30).read())
    elif m == "hrm_text":
        json.dump(real(m), open(os.path.join(out, "config.json"), "w"), indent=2)
    elif m == "cwm":  # facebook/cwm as released (Llama format, model_type llama): fixture-builder/fixture.py CWM_RELEASE
        sys.path.insert(0, os.path.join(R, "task-template", "tests", "mic"))
        from huggingface_hub import hf_hub_download
        from fb_common import CWM_RELEASE

        shutil.copy(hf_hub_download(CWM_RELEASE[0], "config.json", revision=CWM_RELEASE[1]), os.path.join(out, "config.json"))
    elif m == "nanochat":
        c = real(m)
        meta = {"step": 1, "model_config": {"sequence_len": c["max_position_embeddings"], "vocab_size": c["vocab_size"],
                                            "n_layer": c["num_hidden_layers"], "n_head": c["num_attention_heads"],
                                            "n_kv_head": c["num_key_value_heads"], "n_embd": c["hidden_size"]}}
        json.dump(meta, open(os.path.join(out, "meta_000001.json"), "w"), indent=2)
        # the weights as shape-only (meta) tensors: a converter may read them (the PR's infers n_kv_head from c_k)
        py = os.path.join(R, ".cache", "venvs", "nanochat-ref", "bin", "python")
        subprocess.run([py, os.path.abspath(__file__), "--stub", m, out], check=True, cwd="/tmp")
    elif m in ("olmo_1124", "blt"):
        py = os.path.join(R, ".cache", "venvs", f"{m}-orig" if m == "olmo_1124" else "blt-ref", "bin", "python")
        subprocess.run([py, os.path.abspath(__file__), "--inner", m, out], check=True, cwd="/tmp")
        if m == "olmo_1124":  # model.pt as weight stub (the PR's converter reads it to write its config)
            subprocess.run([py, os.path.abspath(__file__), "--stub", m, out], check=True, cwd="/tmp")
    else:
        raise SystemExit(f"no release format for {m}")


def save_stub(shapes, path, dtype, m):
    """The weights as shape-only (meta) tensors: the vendor's file name, keys, shapes and dtype, no data (KBs). A
    converter that reads the weights to build its config runs on it; saving converted weights fails, which the
    fidelity check doesn't need. The total must be the checkpoint's parameter count."""
    import torch

    with torch.device("meta"):
        sd = {k: torch.empty(*v, dtype=dtype) for k, v in shapes.items()}
    want = json.load(open(os.path.join(R, "tasks", m, "tests", "env.json")))["checkpoint"]["param_total"]
    got = sum(t.numel() for t in sd.values())
    assert got == want, f"{m} stub: {got:,} parameters, the checkpoint has {want:,}"
    torch.save(sd, path)


def nanochat_stub(out):
    """model_000001.pt as nanochat's checkpoint_manager saves it (GPT.state_dict(), bf16)."""
    import torch

    c = json.load(open(os.path.join(out, "meta_000001.json")))["model_config"]
    L, d, h, kv, V = c["n_layer"], c["n_embd"], c["n_head"], c["n_kv_head"], c["vocab_size"]
    hd = d // h
    shapes = {"transformer.wte.weight": (V, d), "lm_head.weight": (V, d)}
    for i in range(L):
        p = f"transformer.h.{i}."
        shapes.update({p + "attn.c_q.weight": (h * hd, d), p + "attn.c_k.weight": (kv * hd, d),
                       p + "attn.c_v.weight": (kv * hd, d), p + "attn.c_proj.weight": (d, d),
                       p + "mlp.c_fc.weight": (4 * d, d), p + "mlp.c_proj.weight": (d, 4 * d)})
    save_stub(shapes, os.path.join(out, "model_000001.pt"), torch.bfloat16, "nanochat")


def olmo_stub(out):
    """model.pt as OLMo's unsharded checkpoint holds it (Olmo.state_dict(), float32: fused att_proj = [q; k; v],
    ff_proj = [up; gate])."""
    import torch
    import yaml

    c = yaml.safe_load(open(os.path.join(out, "config.yaml")))["model"]
    d, h, L = c["d_model"], c["n_heads"], c["n_layers"]
    kv = (c.get("n_kv_heads") or h) * (d // h)
    ff = c.get("mlp_hidden_size") or c["mlp_ratio"] * d
    V = c.get("embedding_size") or c["vocab_size"]
    shapes = {"transformer.wte.weight": (V, d), "transformer.ln_f.weight": (d,)}
    if not c["weight_tying"]:
        shapes["transformer.ff_out.weight"] = (V, d)
    for i in range(L):
        p = f"transformer.blocks.{i}."
        shapes.update({p + "att_proj.weight": (d + 2 * kv, d), p + "attn_out.weight": (d, d), p + "q_norm.weight": (d,),
                       p + "k_norm.weight": (kv,), p + "ff_proj.weight": (ff, d), p + "ff_out.weight": (d, ff // 2),
                       p + "attn_norm.weight": (d,), p + "ff_norm.weight": (d,)})
    save_stub(shapes, os.path.join(out, "model.pt"), torch.float32, "olmo_1124")


STUBS = {"nanochat": nanochat_stub, "olmo_1124": olmo_stub}


def inner(m, out):
    """olmo_1124 / blt: the vendor's own config classes write the file (as in fixture-builder/native.py)."""
    import tempfile

    sys.path.insert(0, os.path.join(R, "models", m))
    import refcheck

    c = real(m)
    orig = os.path.join(R, ".cache", "original", next(x for x in os.listdir(os.path.join(R, ".cache", "original"))
                                                        if x.startswith({"olmo_1124": "OLMo@", "blt": "blt@"}[m])))
    extra = os.path.join(R, "models", m, "original_extra")
    app = tempfile.mkdtemp()
    if m == "olmo_1124":
        os.symlink(orig, os.path.join(app, "OLMo"))
        shutil.copy(os.path.join(extra, "run_original.py"), app)
        sys.path.insert(0, app)
        import run_original as ro
        from olmo.config import TrainConfig

        oc = refcheck.olmo_config(c)
        oc.update(eos_token_id=c.get("eos_token_id", 0), pad_token_id=c.get("pad_token_id", 0))
        cfg = ro.model_config(os.path.join(app, "OLMo", "configs", "peteish7-weka.yaml"), **oc)
        tc = TrainConfig.load(os.path.join(app, "OLMo", "configs", "peteish7-weka.yaml"), validate_paths=False)
        tc.model = cfg
        tc.save(os.path.join(out, "config.yaml"))
    else:
        os.symlink(orig, os.path.join(app, "blt"))
        os.symlink(os.path.join(extra, "cpu_support"), os.path.join(app, "cpu_support"))
        sys.path.insert(0, os.path.join(app, "cpu_support"))
        import run_original as ro

        ro.load_modules()
        from bytelatent.model.blt import ByteLatentTransformerArgs
        from bytelatent.transformer import LMTransformerArgs

        args, eargs = refcheck.blt_args(c)
        args = ByteLatentTransformerArgs(**args).model_dump()
        eargs = LMTransformerArgs(**eargs).model_dump()
        json.dump({"args": args}, open(os.path.join(out, "config.json"), "w"), indent=1, default=str)
        os.makedirs(os.path.join(out, "entropy_model"))
        json.dump({"entropy_model": eargs}, open(os.path.join(out, "entropy_model", "params.json"), "w"), indent=1,
                  default=str)
        json.dump({"model": args, "entropy_model": eargs,
                   "data": {"patcher_args": {"patching_mode": args["patching_mode"], "threshold": args["patching_threshold"],
                                             "threshold_add": args["patching_threshold_add"],
                                             "patch_size": args["patch_size"], "monotonicity": args["monotonicity"],
                                             "max_patch_length": args["max_patch_length"]}}},
                  open(os.path.join(out, "train_args.json"), "w"), indent=1, default=str)
    shutil.rmtree(app)


def main(envs):
    for m in envs:
        out = os.path.join(FX, f"{m}-release")
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        write(m, out)
        print(m, "->", out, sorted(os.path.relpath(os.path.join(a, f), out) for a, _, fs in os.walk(out) for f in fs))


if __name__ == "__main__":
    if sys.argv[1] == "--inner":
        inner(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "--stub":
        STUBS[sys.argv[2]](sys.argv[3])
    else:
        main(sys.argv[1:])
