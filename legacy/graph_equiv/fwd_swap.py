"""Forward-swap test: would `class New(Cand)` with New's own forward deleted compute the same thing?

For one target class in a tree:
  1. build the full tiny model from the model's own test ModelTester, run it once and capture the
     target block's real (args, kwargs) with a forward pre-hook (every instance, up to MAX_INST);
  2. for every class in the tree whose name matches the role regex and that defines `forward`,
     bind `Cand.forward` to the *new* instance (so __init__, submodules and weights stay New's),
     with the candidate module's helpers renamed as the modular converter would (attn_atlas.modular_patch);
  3. compare numerically (bitwise / allclose) and by canonical graph (ge.py) with New's own forward.

usage: PYTHONPATH=trees/<case>/src:trees/<case> .venv/bin/python fwd_swap.py <case>
"""

import copy
import importlib
import json
import os
import pkgutil
import re
import sys
import time
import types
import warnings

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attn_atlas as A  # noqa: E402
import ge  # noqa: E402

warnings.filterwarnings("ignore")
MAX_INST = 4

CASES = {
    "gte": dict(
        test="tests.models.gte.test_modeling_gte", tester="GteModelTester", model="GteModel",
        target="GteMLP", role=r"MLP$", gt=["t5gemma:T5GemmaMLP"], orig="gemma:GemmaMLP",
    ),
    "moss_transcribe_diarize": dict(
        test="tests.models.moss_transcribe_diarize.test_modeling_moss_transcribe_diarize",
        tester="MossTranscribeDiarizeModelTester", model="MossTranscribeDiarizeModel",
        target="MossTranscribeDiarizeAudioModel", role=r"(Encoder|AudioModel|AudioTower)$",
        gt=["voxtral:VoxtralEncoder"], orig="qwen2_audio:Qwen2AudioEncoder",
    ),
    "step3p7": dict(
        test="tests.models.step3p7.test_modeling_step3p7", tester="Step3p7VisionText2TextModelTester",
        model="Step3p7Model", target="Step3p7VisionAttention", role=r"Attention$",
        gt=["mlcd:MLCDAttention"], orig="clip:CLIPAttention",
    ),
    # same, on a tree where only #50905's rewrite of MLCDAttention.forward is applied
    "step3p7_mlcd50905": dict(
        test="tests.models.step3p7.test_modeling_step3p7", tester="Step3p7VisionText2TextModelTester",
        model="Step3p7Model", target="Step3p7VisionAttention", role=r"Attention$",
        gt=["mlcd:MLCDAttention"], orig="clip:CLIPAttention",
    ),
    # step3p7 on the Nov 17 tree (lara_mini merge), where the vision rope no longer has a batch dim of 1
    "step3p7_nov": dict(
        test="tests.models.step3p7.test_modeling_step3p7", tester="Step3p7VisionText2TextModelTester",
        model="Step3p7Model", target="Step3p7VisionAttention", role=r"Attention$",
        gt=["mlcd:MLCDAttention"], orig="clip:CLIPAttention",
    ),
    "step3p7_nov_mlcd50905": dict(
        test="tests.models.step3p7.test_modeling_step3p7", tester="Step3p7VisionText2TextModelTester",
        model="Step3p7Model", target="Step3p7VisionAttention", role=r"Attention$",
        gt=["mlcd:MLCDAttention"], orig="clip:CLIPAttention",
    ),
    "hyperclovax_vision_v2": dict(
        test="tests.models.hyperclovax_vision_v2.test_modeling_hyperclovax_vision_v2",
        tester="HCXVisionV2VisionText2TextModelTester", model="HyperCLOVAXVisionV2Model",
        target="HyperCLOVAXVisionV2Model", role=r"Model$",
        gt=["exaone4_5:Exaone4_5_Model"], orig="video_llama_3:VideoLlama3Model",
    ),
    "lara_mini": dict(
        test="tests.models.lara_mini.test_modeling_lara_mini", tester="LaraMiniModelTester", model="LaraMiniModel",
        target="LaraMiniAttention", role=r"Attention$", gt=["exaone4:Exaone4Attention"], orig="qwen3:Qwen3Attention",
    ),
    "lfm3": dict(
        test="tests.models.lfm3.test_modeling_lfm3", tester="Lfm3ModelTester", model="Lfm3Model",
        target="Lfm3Attention", role=r"Attention$", gt=["step3p7:Step3p7Attention"], orig="qwen3:Qwen3Attention",
    ),
    "molmo2": dict(
        test="tests.models.molmo2.test_modeling_molmo2", tester="Molmo2VisionText2TextModelTester", model="Molmo2Model",
        target="Molmo2Attention", role=r"Attention$", gt=["olmo2:Olmo2Attention", "qwen3:Qwen3Attention"],
        orig="olmo2:Olmo2Attention",
    ),
}


class _Parent:
    """Stand-in for the unittest.TestCase the testers expect as `parent`."""

    def __getattr__(self, name):
        return lambda *a, **k: None


def tiny_model_and_inputs(spec):
    import random

    import numpy as np

    # testers draw ids/pixels from python's and torch's global RNGs: fix them for reproducible inputs
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    tmod = importlib.import_module(spec["test"])
    tester = getattr(tmod, spec["tester"])(_Parent())
    config, inputs = tester.prepare_config_and_inputs_for_common()
    if hasattr(config, "_attn_implementation"):
        config._attn_implementation = "eager"
    for sub in ("text_config", "vision_config", "audio_config"):
        if getattr(config, sub, None) is not None:
            getattr(config, sub)._attn_implementation = "eager"
    import transformers

    model_cls = getattr(transformers, spec["model"])
    torch.manual_seed(0)
    model = model_cls(config).eval()
    return model, inputs


def capture(model, inputs, target):
    """(instance, args, kwargs) for each instance of `target` (up to MAX_INST), first call only."""
    seen, hooks = [], []

    def make(mod):
        def hook(m, args, kwargs):
            if not any(s[0] is m for s in seen):
                seen.append((m, copy.deepcopy(args), copy.deepcopy(kwargs)))

        return hook

    insts = [m for m in model.modules() if type(m).__name__ == target][:MAX_INST]
    if not insts and type(model).__name__ == target:
        insts = [model]
    for m in insts:
        hooks.append(m.register_forward_pre_hook(make(m), with_kwargs=True))
    with torch.no_grad():
        model(**inputs)
    for h in hooks:
        h.remove()
    return seen


def first_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state
    if isinstance(out, (tuple, list)):
        return first_tensor(out[0])
    if hasattr(out, "to_tuple"):
        return first_tensor(out.to_tuple()[0])
    raise TypeError(f"no tensor in {type(out)}")


class Swap(nn.Module):
    def __init__(self, inst, fwd):
        super().__init__()
        self.inst = inst
        self.fwd = fwd

    def forward(self, *args, **kwargs):
        return first_tensor(self.fwd(*args, **kwargs))


def bound(cls, inst):
    return cls.__dict__["forward"].__get__(inst, type(inst))


def discover(role):
    import transformers.models as tm

    out = []
    for info in pkgutil.iter_modules(tm.__path__):
        mt = info.name
        try:
            mod = importlib.import_module(f"transformers.models.{mt}.modeling_{mt}")
        except Exception:
            continue
        for name, cls in vars(mod).items():
            if (
                isinstance(cls, type)
                and issubclass(cls, nn.Module)
                and cls.__module__ == mod.__name__
                and re.search(role, name)
                and "forward" in cls.__dict__
            ):
                out.append((mt, name, cls))
    return out


TRAIN = False  # --train: dropout active; RNG re-seeded before every call so outputs stay comparable


def call(w, args, kwargs):
    w.train(TRAIN)
    torch.manual_seed(1234)
    with torch.no_grad():
        return w(*copy.deepcopy(args), **copy.deepcopy(kwargs))


USE_MAKE_FX = False  # set when torch.export of the new class fails (data-dependent shapes)


def export(w, args, kwargs):
    w.train(TRAIN)
    if not USE_MAKE_FX:
        return torch.export.export(w, tuple(args), kwargs=kwargs, strict=False)
    # real-execution trace (ge.trace_real) specializes every data-dependent size on these inputs
    from torch.utils import _pytree as pytree

    leaves, spec = pytree.tree_flatten((tuple(args), kwargs))
    idx = [i for i, x in enumerate(leaves) if isinstance(x, torch.Tensor)]

    def f(*ts):
        full = list(leaves)
        for i, t in zip(idx, ts):
            full[i] = t
        a, k = pytree.tree_unflatten(full, spec)
        torch.manual_seed(1234)
        return w(*a, **k)

    params = list(w.parameters()) + list(w.buffers())
    return ge.trace_real(f, copy.deepcopy([leaves[i] for i in idx]), params)


def run_one(inst, fwd, args, kwargs, ref_out, ref_graph, do_graph=True):
    w = Swap(inst, fwd)
    out = call(w, args, kwargs)
    if out.shape != ref_out.shape:
        return {"numeric": {"bitwise": False, "allclose": False, "note": f"shape {list(out.shape)}"}}, None
    num = {
        "bitwise": bool(torch.equal(out, ref_out)),
        "allclose": bool(torch.allclose(out, ref_out, atol=1e-5, rtol=1e-4)),
        "maxabs": (out - ref_out).abs().max().item(),
    }
    res = {"numeric": num}
    if do_graph and ref_graph is not None:
        ep, err = A.safe(export, w, args, kwargs)
        if err:
            res["graph_error"] = err
            return res, None
        g = ge.first_output_only(ge.canon(ep))
        res.update(ge.compare_graphs(ref_graph, g))
        return res, g
    return res, None


def main():
    global TRAIN, USE_MAKE_FX
    case = sys.argv[1]
    TRAIN = "--train" in sys.argv
    tag = case + ("_train" if TRAIN else "")
    spec = CASES[case]
    t0 = time.time()
    model, inputs = tiny_model_and_inputs(spec)
    caps = capture(model, inputs, spec["target"])
    assert caps, "target never called"
    new_cls = type(caps[0][0])
    new_mod = sys.modules[new_cls.__module__]
    mt_new = new_cls.__module__.split(".")[-2]

    os.makedirs("results/graphs", exist_ok=True)
    refs, notes = [], []
    for inst, args, kwargs in caps:
        w = Swap(inst, bound(new_cls, inst))
        ref_out = call(w, args, kwargs)
        ep, err = A.safe(export, w, args, kwargs)
        if err:
            notes.append(f"torch.export of {new_cls.__name__} failed ({err}); using ge.trace_real (TorchDispatchMode op log)")
            USE_MAKE_FX = True
            ep, err = A.safe(export, w, args, kwargs)
            if err:
                notes.append(f"trace_real failed too: {err}")
        g = ge.first_output_only(ge.canon(ep)) if ep is not None else None
        refs.append((inst, args, kwargs, ref_out, g))
    for k, (_, _, _, _, g) in enumerate(refs):
        if g is not None:
            open(f"results/graphs/fwd_{tag}__{new_cls.__name__}__{k}.txt", "w").write(ge.text(ge.normalize(g)))

    rows, incompatible = [], []
    for cmt, cname, ccls in discover(spec["role"]):
        key = f"{cmt}:{cname}"
        if ccls is new_cls or cmt == mt_new:
            continue
        r = {"cand": key, "gt": key in spec["gt"], "orig": key == spec["orig"], "inst": []}
        with A.modular_patch(sys.modules[ccls.__module__], new_mod) as p:
            r["substituted"] = sorted(p.saved)
            for k, (inst, args, kwargs, ref_out, g) in enumerate(refs):
                res, err = A.safe(run_one, inst, bound(ccls, inst), args, kwargs, ref_out, g)
                if err:
                    incompatible.append((key, k, err))
                    r = None
                    break
                res, cg = res
                r["inst"].append(res)
                if cg is not None and (r["gt"] or r["orig"]):
                    open(f"results/graphs/fwd_{tag}__{cname}__{k}.txt", "w").write(ge.text(ge.normalize(cg)))
        if r is None:
            continue
        I = r["inst"]
        r["bitwise"] = all(x["numeric"]["bitwise"] for x in I)
        r["allclose"] = all(x["numeric"]["allclose"] for x in I)
        has_g = all("exact" in x for x in I)
        r["graph"] = has_g
        r["raw_exact"] = has_g and all(x["raw_exact"] for x in I)
        r["exact"] = has_g and all(x["exact"] for x in I)
        r["wl_sim"] = round(sum(x["wl_sim"] for x in I) / len(I), 4) if has_g else 0.0
        r["op_sim"] = round(sum(x["sim"] for x in I) / len(I), 4) if has_g else 0.0
        rows.append(r)

    keyf = lambda r: (not r["exact"], -r["wl_sim"], -r["op_sim"])  # noqa: E731
    for r in rows:
        r["rank"] = 1 + sum(keyf(o) < keyf(r) for o in rows)
        r["tied"] = sum(keyf(o) == keyf(r) for o in rows)
    rows.sort(key=lambda r: (r["rank"], r["cand"]))
    res = {
        "case": case, "train": TRAIN, "new": f"{mt_new}:{new_cls.__name__}", "gt": spec["gt"], "orig": spec["orig"],
        "n_instances": len(refs), "n_compatible": len(rows), "n_incompatible": len(incompatible),
        "notes": notes, "rows": rows, "incompatible": incompatible, "seconds": round(time.time() - t0, 1),
    }
    json.dump(res, open(f"results/fwd_{tag}.json", "w"), indent=1, default=str)
    print(f"fwd_{tag}: {len(refs)} instances, {len(rows)} compatible forwards, {len(incompatible)} incompatible, {res['seconds']}s")
    for n in notes:
        print("  note:", n)
    print(f"{'rank':>4} {'tie':>3} {'candidate':48} {'raw':5} {'exact':5} {'wl':6} {'bit':5} {'close':5}")
    print(f"  bitwise-equal forwards: {sum(r['bitwise'] for r in rows)}, exact-graph forwards: {sum(r['exact'] for r in rows)}")
    for i, r in enumerate(rows):
        if i < 8 or r["gt"] or r["orig"]:
            tag = " <GT" if r["gt"] else (" <orig" if r["orig"] else "")
            print(f"{r['rank']:>4} {r['tied']:>3} {r['cand'][:48]:48} {r['raw_exact']!s:5} {r['exact']!s:5} {r['wl_sim']:<6} {r['bitwise']!s:5} {r['allclose']!s:5}{tag}")
    for key, k, err in incompatible:
        if key in spec["gt"] or key == spec["orig"]:
            print(f"  {key} incompatible on instance {k}: {err}")


if __name__ == "__main__":
    main()
