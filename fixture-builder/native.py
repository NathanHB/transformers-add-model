"""Write a fixture in the ORIGINAL code's own checkpoint format (step 2; step 1 is `fixture-builder/fixture.py <env> <dir> --native`
in the reference venv, which writes <dir>/ref.pt: the graded weights and the reference's outputs on them).

  <env's original venv python> fixture-builder/native.py <env> <dir>

Builds the original model (the env's run_original.py, CPU), loads the graded weights mapped to the original's names by
the env's validated refcheck mapping (models/<env>/refcheck.py), saves them the way the original code saves a
checkpoint, then checks the fixture: the original's own loader reads it back into a fresh model with every tensor
equal, and that model reproduces the reference's log-probs (< 1e-4) — so the fixture is right before anyone is graded.

  <dir>/native/     the original's format
    olmo_1124  model.pt (torch.save of OLMo.state_dict(), as olmo/checkpoint.py's unsharded save) + config.yaml
               (TrainConfig.save, the `model:` section the training run would write)
    cwm        dcp/ (torch.distributed.checkpoint of {"model": get_model_state_dict(Transformer)}, what cwm's
               Checkpointer.save_to_path writes) + params.json ({"model": TransformerArgs})
    hrm_text   fsdp2_epoch_1/ (torch.distributed.checkpoint of {"model": LMHead(HierarchicalReasoningModel)
               .state_dict(), "optim": {}}: pretrain.py's save, optimizer state left out — AdamATan2 isn't installable
               on CPU) + all_config.yaml / train_metadata.yaml (written as JSON, valid YAML: no pyyaml in the venv)
  <dir>/native-st/  the same state dict (same keys) as model.safetensors + the env's config.json: a pure container
                    change, so a load-time conversion mapping from the original's names can be graded (route B)
"""
import json
import os
import shutil
import sys
import tempfile

import torch

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
m, d = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(R, "models", m))
import refcheck  # noqa: E402  (the env's validated mapping, reference names -> the original's)

c = json.load(open(os.path.join(R, "tasks", m, "tests", "tiny_config.json")))
ref = torch.load(os.path.join(d, "ref.pt"), weights_only=False) if m != "blt" else {"state_dict": None, "outputs": None}
sd, exp = ref["state_dict"], ref["outputs"]
app = tempfile.mkdtemp()  # the task's /app/original layout, with symlinks
nd, st = os.path.join(d, "native"), os.path.join(d, "native-st")
os.makedirs(d, exist_ok=True)
if m == "blt" and not os.path.exists(os.path.join(d, "config.json")):
    json.dump(c, open(os.path.join(d, "config.json"), "w"), indent=1)
shutil.rmtree(nd, ignore_errors=True)
shutil.rmtree(st, ignore_errors=True)
os.makedirs(nd)
os.makedirs(st)
orig_dir = os.path.join(R, ".cache", "original", next(x for x in os.listdir(os.path.join(R, ".cache", "original"))
                                                        if x.startswith({"olmo_1124": "OLMo@", "cwm": "cwm@", "blt": "blt@",
                                                                         "hrm_text": "HRM-Text@"}[m])))
extra = os.path.join(R, "models", m, "original_extra")


def dcp_save(state, path):
    import torch.distributed.checkpoint as dcp

    dcp.save(state, checkpoint_id=path, no_dist=True)


def dcp_load(state, path):
    import torch.distributed.checkpoint as dcp

    dcp.load(state, checkpoint_id=path, no_dist=True)


if m == "olmo_1124":
    os.symlink(orig_dir, os.path.join(app, "OLMo"))
    shutil.copy(os.path.join(extra, "run_original.py"), app)
    sys.path.insert(0, app)
    import run_original as ro
    from olmo.config import TrainConfig

    cfg = ro.model_config(os.path.join(app, "OLMo", "configs", "peteish7-weka.yaml"), **refcheck.olmo_config(c))
    model = ro.build(cfg)
    model.load_state_dict(refcheck.to_olmo(sd, c), strict=True)
    state = model.state_dict()
    torch.save(state, os.path.join(nd, "model.pt"))
    tc = TrainConfig.load(os.path.join(app, "OLMo", "configs", "peteish7-weka.yaml"), validate_paths=False)
    tc.model = cfg
    tc.save(os.path.join(nd, "config.yaml"))
    # read back the way OLMo's checkpointer does (torch.load of model.pt into a fresh OLMo built from config.yaml)
    fresh = ro.build(ro.model_config(os.path.join(nd, "config.yaml")))
    fresh.load_state_dict(torch.load(os.path.join(nd, "model.pt"), map_location="cpu"), strict=True)
elif m == "cwm":
    os.symlink(orig_dir, os.path.join(app, "cwm"))
    os.symlink(os.path.join(extra, "cpu_support"), os.path.join(app, "cpu_support"))
    sys.path.insert(0, os.path.join(app, "cpu_support"))
    import run_original as ro
    from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict, StateDictOptions

    args = refcheck.cwm_args(c)
    model = ro.build(args)
    ro.load(model, refcheck.to_cwm(sd, c))
    state = get_model_state_dict(model)
    dcp_save({"model": state}, os.path.join(nd, "dcp"))
    json.dump({"model": args}, open(os.path.join(nd, "params.json"), "w"), indent=2)
    # read back like cwm's Checkpointer.load_from_path + DCPModelWrapper.load_state_dict (strict=False there; checked)
    fresh = ro.build(json.load(open(os.path.join(nd, "params.json")))["model"], seed=123)
    target = {"model": get_model_state_dict(fresh)}
    dcp_load(target, os.path.join(nd, "dcp"))
    set_model_state_dict(fresh, target["model"], options=StateDictOptions(strict=True))
    fresh.rope_freqs = model.rope_freqs
elif m == "hrm_text":
    os.symlink(orig_dir, os.path.join(app, "HRM-Text"))
    os.symlink(os.path.join(extra, "cpu_support"), os.path.join(app, "cpu_support"))
    sys.path.insert(0, os.path.join(app, "cpu_support"))
    import run_original as ro

    hcfg = refcheck.hrm_config(c)
    model = ro.build(hcfg)  # LMHead(HierarchicalReasoningModel): what pretrain.py checkpoints (zL_init a bf16 buffer)
    ro.load(model, refcheck.to_hrm(sd))
    state = model.state_dict()
    dcp_save({"model": state, "optim": {}}, os.path.join(nd, "fsdp2_epoch_1"))
    arch = {"name": "baselines.hrm_nocarry_bp_warmup@HierarchicalReasoningModel", "head": "lm_head@LMHead",
            **{k: v for k, v in (ro.DEFAULTS | hcfg).items() if k != "vocab_size"}}
    json.dump({"arch": arch}, open(os.path.join(nd, "all_config.yaml"), "w"), indent=1)
    json.dump({"vocab_size": hcfg["vocab_size"]}, open(os.path.join(nd, "train_metadata.yaml"), "w"), indent=1)
    fresh = ro.build(hcfg, seed=123)
    target = {"model": fresh.state_dict(), "optim": {}}
    dcp_load(target, os.path.join(nd, "fsdp2_epoch_1"))  # what simple_inference_engine.inference_load_checkpoint does
    fresh.load_state_dict(target["model"], strict=True)
elif m == "blt":
    # Weights are made on the original's side (BLT's own modules), saved as facebook/blt-1b is laid out (bytelatent/hf.py
    # convert_to_transformers: ByteLatentTransformer.save_pretrained + train_args.json, entropy_model/ =
    # LMTransformer.save_pretrained), and the reference's weights come from refcheck.to_hf (the PR converter's logic,
    # validated by the env's refcheck). fixture.py --native --weights then records the reference's outputs on them.
    os.symlink(orig_dir, os.path.join(app, "blt"))
    os.symlink(os.path.join(extra, "cpu_support"), os.path.join(app, "cpu_support"))
    sys.path.insert(0, os.path.join(app, "cpu_support"))
    import run_original as ro

    args, eargs = refcheck.blt_args(c)
    model = ro.build(args, eargs, seed=0)  # puts BLT's repo on the path
    from bytelatent.model.blt import ByteLatentTransformer, ByteLatentTransformerArgs
    from bytelatent.transformer import LMTransformer, LMTransformerArgs

    g = torch.Generator().manual_seed(0)  # the grader's randomization rule (equivalence.randomize)
    with torch.no_grad():
        for name, t in model.state_dict().items():
            if t.is_floating_point() and not name.endswith("freqs_cis"):
                v = torch.randn(t.shape, generator=g) * (1 / t.shape[-1] ** 0.5 if t.dim() >= 2 else 0.1)
                t.copy_(v + 1 if (t.dim() == 1 and "norm" in name) else v)
    entropy = model.entropy_model
    blt_only = {k: v for k, v in model.state_dict().items() if not k.startswith("entropy_model.")}
    del model.entropy_model  # the release keeps the entropy model in its own folder
    model.save_pretrained(nd, config={"args": ByteLatentTransformerArgs(**args).model_dump()})
    # entropy_model/ on the Hub is BLT's consolidated format (2025-04-15): params.json + consolidated.pth {"model": ...}
    # (+ consolidated_with_rope.pth, the same with the rotary buffers), read by bytelatent/entropy_model.load_entropy_model
    ed = os.path.join(nd, "entropy_model")
    os.makedirs(ed)
    edump = LMTransformerArgs(**eargs).model_dump()
    json.dump({"entropy_model": edump}, open(os.path.join(ed, "params.json"), "w"), indent=1, default=str)
    esd = entropy.state_dict()
    torch.save({"model": {k: v for k, v in esd.items() if not k.endswith("freqs_cis")}}, os.path.join(ed, "consolidated.pth"))
    torch.save({"model": dict(esd)}, os.path.join(ed, "consolidated_with_rope.pth"))
    json.dump({"model": ByteLatentTransformerArgs(**args).model_dump(), "entropy_model": LMTransformerArgs(**eargs).model_dump(),
               "data": {"patcher_args": {"patching_mode": args["patching_mode"], "threshold": args["patching_threshold"],
                                         "threshold_add": args["patching_threshold_add"], "patch_size": args["patch_size"],
                                         "monotonicity": args["monotonicity"], "max_patch_length": args["max_patch_length"]}}},
              open(os.path.join(nd, "train_args.json"), "w"), indent=1, default=str)
    for f in ("README.md",):
        for q in (os.path.join(nd, f), os.path.join(nd, "entropy_model", f)):
            if os.path.exists(q):
                os.remove(q)
    model.entropy_model = entropy
    # read back the way bytelatent/hf.py does
    back_blt = ByteLatentTransformer.from_pretrained(nd)
    # BLT's load_entropy_model reads consolidated.pth the same way (torch.load(...)["model"] into an LMTransformer) but
    # rebuilds the args from six params.json fields only (no n_kv_heads / multiple_of): fine for the released 1B, not for
    # a tiny config off those defaults. So the file is read here as it does, into LMTransformer built from the full args.
    back_ent = LMTransformer(LMTransformerArgs(**eargs))
    back_ent.load_state_dict(torch.load(os.path.join(ed, "consolidated.pth"), map_location="cpu")["model"], strict=False)
    bad = [k for k, v in blt_only.items() if not k.endswith("freqs_cis") and not torch.equal(v, back_blt.state_dict()[k])]
    bad += ["entropy_model." + k for k, v in entropy.state_dict().items()
            if not k.endswith("freqs_cis") and not torch.equal(v, back_ent.state_dict()[k])]
    state = {**{k: v for k, v in blt_only.items() if not k.endswith("freqs_cis")},
             **{"entropy_model." + k: v for k, v in entropy.state_dict().items() if not k.endswith("freqs_cis")}}
    orig_names = {("patcher." + k[len("entropy_model."):] if k.startswith("entropy_model.") else k): v for k, v in state.items()}
    torch.save({k: v.clone() for k, v in refcheck.to_hf(orig_names, c).items()}, os.path.join(d, "ref_weights.pt"))
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(st, "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(os.path.join(d, "config.json"), os.path.join(st, "config.json"))
    info = {"env": m, "native_files": sorted(os.path.relpath(os.path.join(r, f), nd) for r, _, fs in os.walk(nd) for f in fs),
            "n_tensors": len(state), "roundtrip_bad": bad,
            "note": "native-st: one state dict, entropy_model/ keys prefixed `entropy_model.`; outputs checked by the reference"}
    json.dump(info, open(os.path.join(d, "native_info.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))
    shutil.rmtree(app)
    sys.exit(0 if not bad else 1)
else:
    raise SystemExit(f"no native format for {m}")

# 1) the original's own loader got every tensor back
back = fresh.state_dict()
bad = [k for k, v in state.items() if not torch.equal(v, back[k])]
# 2) and the original, loaded from the fixture, computes the reference's outputs (refcheck's comparison, full batch)
ids = ref["inputs"]
lp = ro.logprobs(fresh, ids["ids"]).double()
want = torch.log_softmax(exp["logits"].double(), -1)
diff = (lp - want).abs().max().item()
from safetensors.torch import save_file  # noqa: E402

save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(st, "model.safetensors"), metadata={"format": "pt"})
shutil.copy(os.path.join(d, "config.json"), os.path.join(st, "config.json"))
info = {"env": m, "native_files": sorted(os.path.relpath(os.path.join(r, f), nd) for r, _, fs in os.walk(nd) for f in fs),
        "keys": sorted(state)[:6] + ["..."], "n_tensors": len(state),
        "dtypes": sorted({str(v.dtype) for v in state.values()}),
        "roundtrip_bad": bad, "original_from_fixture_vs_reference_logprob_max": diff}
json.dump(info, open(os.path.join(d, "native_info.json"), "w"), indent=1)
print(json.dumps(info, indent=1))
shutil.rmtree(app)
sys.exit(0 if not bad and diff < 1e-4 else 1)
