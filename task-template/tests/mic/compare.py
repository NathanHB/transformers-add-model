"""MIC-style verdict: the reference's outputs on the fixture vs the model under test's, with grade.py's comparisons and
tolerance. Any load problem (missing / unexpected / mismatched key, load error) fails.

  python tests/mic/compare.py <env> <ref.pt> <agent.pt> <report.json>
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import tolerance  # noqa: E402


def tolerance_of(cfg):
    return tolerance(cfg["model_type"])

import torch  # noqa: E402

import grade  # noqa: E402


def outputs_diff(o, e):
    rep = {"logprobs": grade.lp_diff(o["logits"], e["logits"]),
           "logprobs_padded": {"row0": grade.lp_diff(o["logits_padded"], e["logits_padded"], rows=0),
                               "row1_real": grade.lp_diff(o["logits_padded"], e["logits_padded"], rows=1,
                                                          cols=slice(37, None))}}
    targets = [e["generated"], e["generated_nocache"]]
    rep["generation_equal"] = any(torch.equal(o["generated"], t) for t in targets)
    rep["generation_equal_without_cache"] = bool(torch.equal(o["generated_nocache"], targets[1]))
    rep["max_abs"] = max(rep["logprobs"]["max_abs"], *(v["max_abs"] for v in rep["logprobs_padded"].values()))
    return rep


def compare(m, ref, got):
    rep = {"tolerance": tolerance(m), "seconds": got.get("seconds")}
    if ref.get("error") or ref.get("load_problems"):
        rep["reference_broken"] = {"error": ref.get("error"), "load_problems": ref.get("load_problems")}
    if got.get("load_problems"):
        rep["load_problems"] = got["load_problems"]
    if got.get("error"):
        rep["error"] = got["error"][-1500:]
    if "outputs" in got and "outputs" in ref:
        o, e = got["outputs"], ref["outputs"]
        rep["logprobs"] = grade.lp_diff(o["logits"], e["logits"])
        rep["logprobs_padded"] = {"row0": grade.lp_diff(o["logits_padded"], e["logits_padded"], rows=0),
                                  "row1_real": grade.lp_diff(o["logits_padded"], e["logits_padded"], rows=1,
                                                             cols=slice(37, None))}
        targets = [e["generated"], e["generated_nocache"]]
        rep["reference_cache_consistent"] = bool(torch.equal(*targets))
        rep["generation_equal"] = any(torch.equal(o["generated"], t) for t in targets)
        rep["generation_equal_without_cache"] = bool(torch.equal(o["generated_nocache"], targets[1]))
    lp = rep.get("logprobs", {}).get("max_abs", float("inf"))
    pad = max((v["max_abs"] for v in rep.get("logprobs_padded", {}).values()), default=float("inf"))
    rep["max_abs"] = max(lp, pad)
    if "diag_outputs" in got and "outputs" in ref:  # today's matching, diagnostic only
        d = outputs_diff(got["diag_outputs"], ref["outputs"])
        d["ok"] = bool(d["max_abs"] < rep["tolerance"] and d["generation_equal"] and d["generation_equal_without_cache"])
        d["weights"] = got.get("diag_weights")
        rep["diagnostic_matching"] = d
    rep["ok"] = bool(not rep.get("reference_broken") and not rep.get("error") and not rep.get("load_problems")
                     and lp < rep["tolerance"] and pad < rep["tolerance"]
                     and rep.get("generation_equal") and rep.get("generation_equal_without_cache"))
    return rep


def main():
    m, ref_p, got_p, out = sys.argv[1:5]
    rep = compare(m, torch.load(ref_p, weights_only=False), torch.load(got_p, weights_only=False))
    json.dump(rep, open(out, "w"), indent=1, default=str)
    short = {k: rep.get(k) for k in ("ok", "max_abs", "generation_equal", "generation_equal_without_cache")}
    if rep.get("load_problems"):
        short["load_problems"] = {k: (v[:4] if isinstance(v, list) else v) for k, v in rep["load_problems"].items()}
    if rep.get("diagnostic_matching"):
        d = rep["diagnostic_matching"]
        short["diag_matching"] = {"ok": d["ok"], "max_abs": d["max_abs"], "renamed": len((d["weights"] or {}).get("renamed") or [])}
    if rep.get("error"):
        short["error"] = rep["error"].strip().splitlines()[-1][:300]
    print(json.dumps(short, default=str))
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
