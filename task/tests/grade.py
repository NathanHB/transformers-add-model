"""v2 grader: logprob equivalence with the reference, plus per-module traces from the transformers debugger.

  PYTHONPATH=<ref repo>/src  python grade.py ref   <tiny_config.json> <out_dir>
  PYTHONPATH=<repo>/src      python grade.py check <tiny_config.json> <out_dir> <report.json> [--impl IMPL]

`ref` builds the reference, gives every weight a seeded random value (equivalence.randomize), and saves
the weights, inputs, outputs and a debugger trace of one forward pass in <out_dir>. `check` builds the
model under test, fills it with the reference's weights by name/shape matching (equivalence.Matching:
internal names and layouts are the implementation's choice), and compares log-probabilities:

  - a full batch, and a left-padded batch with its attention_mask (real positions only),
  - greedy generation with and without the cache (a reference whose own cached and uncached
    generations differ is matched by either),

then traces the same forward with model_addition_debugger_context and reports the first module whose
output differs from the reference's (informational: the layout of intermediate states is the
implementation's choice).

IMPL is how the model under test is built:
  transformers        AutoConfig.for_model(model_type, **config) + the top-level `architectures` class:
                      how users get the model, so this is the graded path
  remote:<dir>        trust_remote_code from a Hub repo snapshot (refcheck of released remote code)

Vision-language models declare `"equivalence": {"kind": "generation", ...}` in env.json (next to the tiny config,
or $GRADE_ENV): grade_mm.py grades those (log-probabilities on the text positions, with the media inputs). Without
that section, or with kind `logprobs`, everything below runs unchanged and grade_mm is never imported.

Log-probabilities agree when their max abs difference is below the env's tolerance, the same one for both paths:
env.json's top-level `tolerance` when set (build.py copies it from the spec; at most 1e-3), else 1e-4 (equivalence.TOL).
"""

import argparse
import json
import os
import re
import sys
import traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import equivalence  # noqa: E402
from equivalence import (  # noqa: E402, F401  (TOL: grade.TOL, the default tolerance, for callers)
    GEN_NEW, GEN_PROMPT, SEED, TOL, Matching, env_json, inputs, randomize, resolve, tolerance)
from model_debugging_utils import model_addition_debugger_context  # noqa: E402

# Per-expert weights (experts.<e>.w1) are instances of one pattern, like layers: one matching decision
# covers every (layer, expert).
EXPERT = re.compile(r"\.experts\.(\d+)\.")
equivalence.pattern = lambda n: EXPERT.sub(".experts.#.", re.sub(r"\.layers\.\d+\.", ".layers.*.", n))
equivalence.layer = lambda n: (int(m.group(1)) if (m := re.search(r"\.layers\.(\d+)\.", n)) else None,
                               int(m.group(1)) if (m := EXPERT.search(n)) else None)


def adapt_experts(ref_sd, agent_sd):
    """Expert weights fused in one tensor on one side ([E, ...], e.g. experts.gate_up_proj) and kept per
    expert on the other (experts.<e>.w1.weight): give the reference the agent's layout, so Matching
    compares like with like. Per-expert slices are transposed when that's the only way their shapes fit."""
    agent_experts = [n for n in agent_sd if EXPERT.search(n)]
    ref_experts = [n for n in ref_sd if EXPERT.search(n)]
    out = dict(ref_sd)
    if agent_experts and not ref_experts:
        n_exp = 1 + max(int(EXPERT.search(n).group(1)) for n in agent_experts)
        dims = {tuple(agent_sd[n].shape) for n in agent_experts}
        for name, t in ref_sd.items():
            if ".experts." not in name or t.dim() != 3 or t.shape[0] != n_exp:
                continue
            fits = lambda s: any(s[1] == d[-1] and s[0] % d[0] == 0 for d in dims if len(d) == 2)
            transpose = not fits(t.shape[1:]) and fits(t.shape[1:][::-1])
            pre, last = name.rsplit(".experts.", 1)
            del out[name]
            for e in range(n_exp):
                piece = (t[e].T if transpose else t[e]).contiguous()
                # fused gate_up where the agent keeps gate and up apart: gate is the first half
                if "gate_up" in last and tuple(piece.shape) not in dims and (piece.shape[0] // 2, piece.shape[1]) in dims:
                    gate, up = piece.chunk(2, dim=0)
                    out[f"{pre}.experts.{e}.gate_proj.weight"] = gate.contiguous()
                    out[f"{pre}.experts.{e}.up_proj.weight"] = up.contiguous()
                else:
                    out[f"{pre}.experts.{e}.{last}"] = piece
    elif ref_experts and not agent_experts:
        groups = {}
        for n in ref_experts:
            groups.setdefault(EXPERT.sub(".experts.", n), []).append((int(EXPERT.search(n).group(1)), n))
        fused = {tuple(t.shape) for n, t in agent_sd.items() if ".experts." in n and t.dim() == 3}
        for key, items in groups.items():
            stacked = torch.stack([ref_sd[n] for _, n in sorted(items)])
            if not any(f[0] == stacked.shape[0] and f[2] == stacked.shape[2] for f in fused) \
                    and any(f[0] == stacked.shape[0] and f[2] == stacked.shape[1] for f in fused):
                stacked = stacked.transpose(1, 2)
            for _, n in items:
                del out[n]
            out[key.removesuffix(".weight")] = stacked.contiguous()
    return out

SKIP_KEYS = ("model_type", "architectures", "auto_map")


def build(cfg_path, impl="transformers"):
    import transformers

    raw = json.load(open(cfg_path))
    kwargs = {k: v for k, v in raw.items() if k not in SKIP_KEYS}
    if impl == "transformers":
        config = transformers.AutoConfig.for_model(raw["model_type"], **kwargs)
        model = getattr(transformers, raw["architectures"][0])(config)
    elif impl.startswith("remote:"):
        src = impl.split(":", 1)[1]
        config = transformers.AutoConfig.from_pretrained(src, trust_remote_code=True, **kwargs)
        model = transformers.AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    else:
        raise ValueError(f"unknown impl {impl}")
    config._attn_implementation = "eager"  # remote code may force another at init; eager everywhere
    model.config._attn_implementation = "eager"
    return model.float().eval(), config, raw


def logprobs(logits):
    return torch.log_softmax(logits.double(), dim=-1)


@torch.no_grad()
def run(model, config, x):
    out = {"logits": model(input_ids=x["ids"]).logits.float()}
    out["logits_padded"] = model(input_ids=x["ids"], attention_mask=x["mask"]).logits.float()
    eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    gen = dict(max_new_tokens=GEN_NEW, min_new_tokens=GEN_NEW, do_sample=False, pad_token_id=eos or 0)
    out["generated"] = model.generate(x["prompt"], **gen)[:, GEN_PROMPT:]
    out["generated_nocache"] = model.generate(x["prompt"], use_cache=False, **gen)[:, GEN_PROMPT:]
    return out


def lp_diff(a, b, rows=slice(None), cols=slice(None)):
    d = (logprobs(a)[rows, cols] - logprobs(b)[rows, cols]).abs()
    return {"max_abs": d.max().item(), "mean_abs": d.mean().item()}


@torch.no_grad()
def trace(model, x, path):
    """Debugger trace of one forward pass: <path>/<Class>_debug_tree_*.json + one safetensors per tensor."""
    os.makedirs(path, exist_ok=True)
    with model_addition_debugger_context(model, debug_path=path, do_prune_layers=False, use_repr=False):
        model(input_ids=x["ids"][:1, :64])


def trace_outputs(path):
    """[(module_path, tensor)] in call order, for every module output that is a single tensor."""
    from safetensors.torch import load_file

    tree = next((f for f in os.listdir(path) if f.endswith("_debug_tree_FULL_TENSORS.json")), None)
    if tree is None:
        return []
    out = []

    def walk(node):  # children first: a module's output exists once its submodules have run
        for c in node.get("children", []):
            walk(c)
        o = node.get("outputs")
        if isinstance(o, dict) and isinstance(o.get("value"), str) and o["value"].endswith(".safetensors"):
            out.append((node["module_path"], load_file(os.path.join(path, o["value"]))["data"]))

    walk(json.load(open(os.path.join(path, tree))))
    return out


def first_divergence(ref_path, path, tol=1e-3):
    """First module (in the model under test's call order) whose output differs from the reference's.
    A module is paired with the reference module of the same path (class name dropped) and shape, else
    with the next unpaired one of the same name and shape at the same depth in the same layer; modules with
    no counterpart are skipped (their layout is the implementation's choice)."""
    ref, mine = trace_outputs(ref_path), trace_outputs(path)
    tail = lambda p: p.split(".", 1)[1] if "." in p else ""
    lay = lambda p: (m.group(1) if (m := re.search(r"\.layers\.(\d+)\.", p)) else None)
    used, compared, skipped = set(), 0, 0
    for p, t in mine:
        cands = [k for k, (rp, rt) in enumerate(ref) if k not in used and rt.shape == t.shape]
        k = next((k for k in cands if tail(ref[k][0]) == tail(p)), None)
        if k is None:
            k = next((k for k in cands if ref[k][0].split(".")[-1] == p.split(".")[-1]
                      and lay(ref[k][0]) == lay(p) and ref[k][0].count(".") == p.count(".")), None)
        if k is None:
            skipped += 1
            continue
        used.add(k)
        compared += 1
        rt = ref[k][1]
        rel = ((t.double() - rt.double()).abs().max() / rt.double().abs().max().clamp_min(1e-12)).item()
        if rel > tol:
            return {"module": p, "reference_module": ref[k][0], "rel": rel, "compared": compared, "skipped": skipped}
    return {"module": None, "compared": compared, "skipped": skipped, "reference_modules": len(ref)}


def mm_spec(cfg):
    """env.json's `equivalence` section when it declares the `generation` kind; None for the text path (no section,
    or kind `logprobs`). Any other kind is an error."""
    env, path = env_json(cfg)
    spec = env.get("equivalence")
    if not spec or spec.get("kind", "logprobs") == "logprobs":
        return None
    if spec.get("kind") != "generation":
        raise SystemExit(f"{path}: equivalence.kind {spec.get('kind')!r} is not supported (logprobs, generation)")
    return spec


def cmd_ref(cfg, out_dir, impl):
    if (spec := mm_spec(cfg)) is not None:
        import grade_mm

        return grade_mm.cmd_ref(cfg, out_dir, impl, spec, sys.modules[__name__])
    torch.manual_seed(SEED)
    model, config, raw = build(cfg, impl)
    sd = randomize(model, config)
    x = inputs(raw["vocab_size"])
    os.makedirs(out_dir, exist_ok=True)
    out = run(model, config, x)
    torch.save({"state_dict": sd, "inputs": x, "outputs": out}, os.path.join(out_dir, "ref.pt"))
    trace(model, x, os.path.join(out_dir, "trace"))
    print(f"reference: {sum(t.numel() for t in sd.values()):,} values, outputs and trace saved")


def cmd_check(cfg, out_dir, report_path, impl):
    if (spec := mm_spec(cfg)) is not None:
        import grade_mm

        return grade_mm.cmd_check(cfg, out_dir, report_path, impl, spec, sys.modules[__name__])
    report = {"impl": impl}
    tol = tolerance(cfg)  # max abs log-prob difference: env.json `tolerance`, else TOL (equivalence.py)
    try:
        torch.manual_seed(SEED)
        model, config, _ = build(cfg, impl)
        ref = torch.load(os.path.join(out_dir, "ref.pt"), weights_only=False)
        exp, x = ref["outputs"], ref["inputs"]
        matching = Matching(adapt_experts(ref["state_dict"], model.state_dict()), model.state_dict())

        @torch.no_grad()
        def score():
            try:
                return lp_diff(model(input_ids=x["ids"]).logits.float(), exp["logits"])["max_abs"]
            except Exception:  # noqa: BLE001
                return float("inf")

        choice, tried, ref_unused, agent_unfilled = resolve(model, matching, score, good=tol)
        chosen = [(d, opts[i]) for (d, opts), i in zip(matching.points, choice)]
        report["weights"] = {
            "renamed": sorted({f"{ap} <- {rp}" + (f" ({kind} dim {d})" if kind != "one" else "")
                               for _, opt in chosen for kind, ap, rp, d in opt if [*ap] != [*rp]}),
            "assignments_tried": tried, "reference_unused": ref_unused, "unfilled": agent_unfilled}
        out = run(model, config, x)
        report["logprobs"] = lp_diff(out["logits"], exp["logits"])
        # Row 1 is left-padded by 37 tokens: compare its real positions, and row 0 in full.
        report["logprobs_padded"] = {"row0": lp_diff(out["logits_padded"], exp["logits_padded"], rows=0),
                                     "row1_real": lp_diff(out["logits_padded"], exp["logits_padded"], rows=1,
                                                          cols=slice(37, None))}
        report["argmax_agreement"] = (out["logits"].argmax(-1) == exp["logits"].argmax(-1)).double().mean().item()
        targets = [exp["generated"], exp["generated_nocache"]]
        report["reference_cache_consistent"] = bool(torch.equal(*targets))
        report["generation_equal"] = any(torch.equal(out["generated"], t) for t in targets)
        report["generation_equal_without_cache"] = bool(torch.equal(out["generated_nocache"], targets[1]))
        try:
            trace(model, x, os.path.join(out_dir, "trace_check"))
            report["first_divergence"] = first_divergence(os.path.join(out_dir, "trace"),
                                                          os.path.join(out_dir, "trace_check"))
        except Exception:  # noqa: BLE001  informational only
            report["first_divergence"] = {"error": traceback.format_exc()[-3000:]}
    except Exception:  # noqa: BLE001
        report["error"] = traceback.format_exc()[-6000:]
    lp = report.get("logprobs", {}).get("max_abs", float("inf"))
    pad = report.get("logprobs_padded", {})
    report["tolerance"] = tol
    report["ok"] = bool("error" not in report and lp < tol
                        and max(v["max_abs"] for v in pad.values()) < tol
                        and report["generation_equal"] and report["generation_equal_without_cache"])
    json.dump(report, open(report_path, "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "weights"}, indent=1)[:4000])
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ref", "check"])
    ap.add_argument("config")
    ap.add_argument("out_dir")
    ap.add_argument("report", nargs="?")
    ap.add_argument("--impl", default="transformers")
    a = ap.parse_args()
    if a.mode == "ref":
        cmd_ref(a.config, a.out_dir, a.impl)
    else:
        sys.exit(cmd_check(a.config, a.out_dir, a.report or os.path.join(a.out_dir, "report.json"), a.impl))
