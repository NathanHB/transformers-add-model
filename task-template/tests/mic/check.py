"""Load a MIC fixture through the tree's own from_pretrained (conversion mapping included) and record the graded outputs.

  PYTHONPATH=<tree>/src <ref venv python> tests/mic/check.py <fixture_dir> <out.pt> [--stress <variant>]

The model is AutoModelForCausalLM.from_pretrained(fixture, float32, eager), with output_loading_info: any missing,
unexpected or mismatched key, or a load error, is recorded (the comparison fails on it). Then the same outputs as
grade.py's run(): logits on the full batch, on the left-padded batch, greedy generation with and without the cache, on
grade.py's inputs. Run once with the reference tree, once with the agent's tree; tests/mic/compare.py compares the two files.

--save-sd: also store the loaded state dict (reference runs: the diagnostic below needs it).
--diagnose <ref.pt>: when loading reported a problem or the outputs differ from the reference's, ALSO run today's
weight matching (equivalence.Matching + resolve) from the reference's loaded weights into this model and record those
outputs as `diag_outputs`: a diagnostic only (does the model compute the right thing once its weights are placed right?),
never the grade.

--stress <env>:<variant>: the model under test is a correct-but-renamed agent built by mic/stress.py (in the reference
tree), which loads the fixture through its own conversion mapping.
"""
import argparse
import inspect
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402,F401  (puts task-template/tests on sys.path)

import torch  # noqa: E402

import grade  # noqa: E402
from equivalence import SEED, inputs  # noqa: E402


def _keep_conversion_errors():
    """v5's output_loading_info drops `conversion_errors` (LoadStateDictInfo.to_dict, "coherent with legacy
    reporting"): a conversion op that raised leaves its targets uninitialised with no missing key. Keep them."""
    try:
        from transformers.utils.loading_report import LoadStateDictInfo
    except ImportError:
        return
    if getattr(LoadStateDictInfo.to_dict, "_mic", False):
        return
    orig = LoadStateDictInfo.to_dict

    def to_dict(self):
        d = orig(self)
        d["conversion_errors"] = dict(getattr(self, "conversion_errors", {}) or {})
        return d

    to_dict._mic = True
    LoadStateDictInfo.to_dict = to_dict


def not_from_checkpoint(fixture, cls, sd):
    """Mechanism-agnostic completeness check: load again under another init seed; a tensor that differs between the
    two loads was initialised, not loaded (whatever the loader's own bookkeeping says)."""
    torch.manual_seed(12345)
    other, _ = load(fixture, cls, _check=False)
    o = other.float().state_dict()
    return sorted(k for k, v in sd.items() if k in o and v.is_floating_point() and not torch.equal(v, o[k]))


def load(fixture, cls=None, _check=True):
    import transformers

    _keep_conversion_errors()
    cls = cls or transformers.AutoModelForCausalLM
    params = inspect.signature(transformers.PreTrainedModel.from_pretrained).parameters
    kw = {"attn_implementation": "eager", "output_loading_info": True}
    # `dtype` on v5 trees, `torch_dtype` before (both accepted for a while; the 2024 tree only knows torch_dtype)
    kw["dtype" if "dtype" in params or _knows_dtype(transformers) else "torch_dtype"] = torch.float32
    try:
        model, info = cls.from_pretrained(fixture, **kw)
    except TypeError as e:  # a tree whose from_pretrained doesn't consume `dtype` yet passes it on to __init__
        if "dtype" not in kw or "unexpected keyword argument 'dtype'" not in str(e):
            raise
        kw["torch_dtype"] = kw.pop("dtype")
        model, info = cls.from_pretrained(fixture, **kw)
    info = dict(info)
    if _check:
        info["not_from_checkpoint"] = not_from_checkpoint(fixture, cls, model.float().state_dict())
        # A buffer the release doesn't hold (an agent's persistent inv_freq, ...) is computed by the agent's code: report
        # it, don't fail on it, when it's identical across the two seeded loads. Missing parameters always fail.
        bufs = {n for n, _ in model.named_buffers()}
        miss = set(map(str, info.get("missing_keys") or []))
        computed = sorted(k for k in miss if k in bufs and k not in set(info["not_from_checkpoint"]))
        info["missing_keys"] = sorted(miss - set(computed))
        info["missing_buffers_computed"] = computed
        # Unexpected checkpoint tensors (a release's extra heads the model doesn't build, e.g. multi-token prediction)
        # can't change the outputs: reported, not failed, when nothing is missing and every weight came from the
        # checkpoint. Weights the model actually needs surface as missing keys or wrong outputs.
        if not info["missing_keys"] and not info["not_from_checkpoint"] and info.get("unexpected_keys"):
            info["unexpected_ignored"] = sorted(map(str, info.pop("unexpected_keys")))
    return model, info


def _knows_dtype(transformers):
    v = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    return v >= (4, 56)


def loading_problems(info):
    out = {}
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "not_from_checkpoint"):
        v = info.get(k)
        if v:
            out[k] = sorted(map(str, v))
    # v5 records conversion errors (an op that raised on a tensor) under `conversion_errors` / misc
    for k in ("conversion_errors",):
        if info.get(k):
            out[k] = {str(a): str(b)[:300] for a, b in dict(info[k]).items()}
    return out


def diagnose(model, x, ref, rec, cfg):
    from compare import tolerance_of

    tol = tolerance_of(cfg)
    e = ref["outputs"]
    first = grade.lp_diff(rec["outputs"]["logits"], e["logits"])["max_abs"]
    if not rec["load_problems"] and first < tol:
        return
    import equivalence

    t0 = time.time()
    sd = model.state_dict()
    matching = equivalence.Matching(grade.adapt_experts(ref["state_dict"], sd), sd)

    @torch.no_grad()
    def score():
        try:
            return grade.lp_diff(model(input_ids=x["ids"]).logits.float(), e["logits"])["max_abs"]
        except Exception:  # noqa: BLE001
            return float("inf")

    choice, tried, ref_unused, unfilled = equivalence.resolve(model, matching, score, good=tol)
    chosen = [(d, opts[i]) for (d, opts), i in zip(matching.points, choice)]
    rec["diag_weights"] = {"renamed": sorted({f"{ap} <- {rp}" + (f" ({kind} dim {d})" if kind != "one" else "")
                                              for _, opt in chosen for kind, ap, rp, d in opt if [*ap] != [*rp]}),
                           "assignments_tried": tried, "reference_unused": ref_unused, "unfilled": unfilled,
                           "seconds": round(time.time() - t0, 1)}
    rec["diag_outputs"] = grade.run(model, model.config, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture")
    ap.add_argument("out")
    ap.add_argument("--stress")
    ap.add_argument("--save-sd", action="store_true")
    ap.add_argument("--diagnose")
    # MIC: the model's config.json is the agent's own (its converter's, or the release's through its mapping), so the
    # inputs come from the reference's ref.pt and the generation EOS from the grader's private config
    ap.add_argument("--ref")
    ap.add_argument("--graded-config")
    a = ap.parse_args()
    import transformers

    rec = {"fixture": a.fixture, "transformers": transformers.__version__, "stress": a.stress}
    t0 = time.time()
    try:
        torch.manual_seed(SEED)
        if a.stress:
            import stress

            model, info = stress.load(a.stress, a.fixture)
        else:
            model, info = load(a.fixture)
        model = model.float().eval()
        model.config._attn_implementation = "eager"
        rec["class"] = type(model).__name__
        rec["load_problems"] = loading_problems(info)
        rec["missing_buffers_computed"] = info.get("missing_buffers_computed") or []
        rec["unexpected_ignored"] = info.get("unexpected_ignored") or []
        rec["n_tensors"] = len(model.state_dict())
        cfg = json.load(open(a.graded_config or os.path.join(a.fixture, "config.json")))
        ref_inputs = torch.load(a.ref, weights_only=False).get("inputs") if a.ref else None
        x = ref_inputs if ref_inputs is not None else inputs(cfg["vocab_size"])  # (older ref.pt: same seeded inputs)
        gen_cfg = model.config
        if a.graded_config:  # the reference's EOS (min_new_tokens suppresses it): not the agent's naming of it
            import types

            gen_cfg = types.SimpleNamespace(eos_token_id=cfg.get("eos_token_id"))
            if getattr(model, "generation_config", None) is not None:
                model.generation_config.eos_token_id = cfg.get("eos_token_id")
        rec["outputs"] = grade.run(model, gen_cfg, x)
        if a.save_sd:
            rec["state_dict"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if a.diagnose:
            diagnose(model, x, torch.load(a.diagnose, weights_only=False), rec, cfg)
    except Exception:  # noqa: BLE001
        rec["error"] = traceback.format_exc()[-4000:]
    rec["seconds"] = round(time.time() - t0, 1)
    torch.save(rec, a.out)
    print(json.dumps({k: v for k, v in rec.items() if k != "outputs"}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
