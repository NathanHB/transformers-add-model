"""Decoder-attention cases (lara_mini, lfm3, molmo2): new class vs every discovered *Attention class.

usage: PYTHONPATH=trees/<case>/src .venv/bin/python run_attn_case.py <case> <model_type> <NewClass>
         --gt mt:Cls[,mt:Cls] --orig mt:Cls [--no-rope-on full_attention] [--extra '{"k": v}']
Writes results/<case>.json and prints a ranked table.
"""

import argparse
import json
import os
import sys
import time
import warnings

import torch

sys.path.insert(0, os.path.dirname(__file__))
import attn_atlas as A  # noqa: E402
import ge  # noqa: E402

warnings.filterwarnings("ignore")
torch.manual_seed(0)

LAYERS = {"sliding_attention": 0, "full_attention": 1}
DTYPE = torch.float32


def graphs_and_blocks(cls, cfg_cls, mt, no_rope_on=(), extra=None):
    out = {}
    for lt, idx in LAYERS.items():
        block = A.build(cls, cfg_cls, mt, idx, extra)
        w = A.Call(block, rope=lt not in no_rope_on).eval().to(DTYPE)
        out[lt] = w
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("model_type")
    ap.add_argument("new_cls")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--no-rope-on", default="")
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--layers", default="sliding_attention,full_attention")
    ap.add_argument("--dtype", default="float32")
    a = ap.parse_args()
    extra = json.loads(a.extra)
    global LAYERS, DTYPE
    DTYPE = getattr(torch, a.dtype)
    LAYERS = {k: v for k, v in LAYERS.items() if k in a.layers.split(",")}
    no_rope = tuple(x for x in a.no_rope_on.split(",") if x)
    gt = set(a.gt.split(","))
    dtype = getattr(torch, a.dtype)
    inp = A.inputs(dtype=dtype)

    cands = A.discover()
    new = [c for c in cands if c[0] == a.model_type and c[1] == a.new_cls]
    assert new, f"{a.new_cls} not discovered"
    mt, name, cls, cfg_cls = new[0]
    new_w = graphs_and_blocks(cls, cfg_cls, mt, no_rope, extra)
    new_g, new_ep = {}, {}
    for lt, w in new_w.items():
        ge.randomize(w, seed=1)
        new_ep[lt] = ge.export(w, inp[lt])
        new_g[lt] = ge.first_output_only(ge.canon(new_ep[lt]))
    os.makedirs("results/graphs", exist_ok=True)
    for lt, g in new_g.items():
        open(f"results/graphs/{a.case}__{name}__{lt}.txt", "w").write(ge.text(ge.normalize(g)))

    new_mod = sys.modules[cls.__module__]
    rows, skipped = [], []
    t0 = time.time()
    for cmt, cname, ccls, ccfg in cands:
        key = f"{cmt}:{cname}"
        if cmt == a.model_type:
            continue
        r = {"cand": key, "gt": key in gt, "orig": key == a.orig}
        for mode in ("plain", "modular"):
            patch = A.modular_patch(sys.modules[ccls.__module__], new_mod) if mode == "modular" else None
            if patch:
                patch.__enter__()
            try:
                res, err = evaluate(ccls, ccfg, cmt, extra, inp, new_w, new_g, new_ep)
            finally:
                if patch:
                    patch.__exit__()
            if err and mode == "modular" and "plain" in r:
                # substitution broke the candidate (e.g. a renamed helper with another signature)
                r["modular"] = {**r["plain"], "substitution_failed": err}
                continue
            if err:
                skipped.append((key, mode, *err))
                break
            r[mode] = res
            if patch:
                r["substituted"] = sorted(patch.substitutions())
            if r["gt"] or r["orig"]:
                for lt, g in res.pop("_graphs").items():
                    open(f"results/graphs/{a.case}__{cname}__{mode}__{lt}.txt", "w").write(ge.text(ge.normalize(g)))
            else:
                res.pop("_graphs")
        else:
            rows.append(r)

    for mode in ("plain", "modular"):
        keyf = lambda r: (not r[mode]["exact"], not r[mode]["iso"], -r[mode]["wl_sim"], -r[mode]["op_sim"])  # noqa: E731
        for r in rows:
            k = keyf(r)
            r[mode]["rank"] = 1 + sum(keyf(o) < k for o in rows)  # rank of its equivalence class
            r[mode]["tied"] = sum(keyf(o) == k for o in rows)
    rows.sort(key=lambda r: (r["modular"]["rank"], r["cand"]))
    res = {
        "case": a.case,
        "new": f"{a.model_type}:{a.new_cls}",
        "gt": sorted(gt),
        "orig": a.orig,
        "dtype": a.dtype,
        "n_candidates": len(rows),
        "n_skipped": len(skipped),
        "rows": rows,
        "skipped": skipped,
        "seconds": round(time.time() - t0, 1),
    }
    json.dump(res, open(f"results/{a.case}.json", "w"), indent=1, default=str)
    print(f"{a.case}: {len(rows)} candidates exported, {len(skipped)} skipped, {res['seconds']}s")
    show = [r for r in rows if r["modular"]["rank"] <= 6 or r["plain"]["rank"] <= 3 or r["gt"] or r["orig"]]
    hdr = "rank tie raw   exact wl     bit   close"
    print(f"{'candidate':42} | plain: {hdr} | modular: {hdr}")
    for r in show:
        tag = " <GT" if r["gt"] else (" <orig" if r["orig"] else "")
        cells = []
        for mode in ("plain", "modular"):
            x = r[mode]
            cells.append(f"{x['rank']:>4} {x['tied']:>3} {x['raw_exact']!s:5} {x['exact']!s:5} {x['wl_sim']:<6} {x['bitwise']!s:5} {x['allclose']!s:5}")
        print(f"{r['cand'][:42]:42} |        {cells[0]} |          {cells[1]}{tag}")


def evaluate(ccls, ccfg, cmt, extra, inp, new_w, new_g, new_ep):
    out, graphs = {"layers": {}}, {}
    for lt in LAYERS:
        w, err = A.safe(lambda: A.Call(A.build(ccls, ccfg, cmt, LAYERS[lt], extra), rope=True).eval().to(DTYPE))
        if err:
            return None, ("build", err)
        ep, err = A.safe(ge.export, w, inp[lt])
        if err:
            return None, ("export", err)
        g, err = A.safe(lambda: ge.first_output_only(ge.canon(ep)))
        if err:
            return None, ("canon", err)
        graphs[lt] = g
        cmp = ge.compare_graphs(new_g[lt], g)
        mapping, how = ge.map_weights(new_w[lt], w, new_ep[lt], ep)
        num, err = A.safe(ge.numeric, new_w[lt], w, inp[lt])
        out["layers"][lt] = {**cmp, "weights": how, "n_mapped": len(mapping), "numeric": num or {"error": err}}
    L = out["layers"].values()
    out["raw_exact"] = all(x["raw_exact"] for x in L)
    out["exact"] = all(x["exact"] for x in L)
    out["iso"] = all(x["iso"] is True for x in L)
    out["wl_sim"] = round(sum(x["wl_sim"] for x in L) / len(L), 4)
    out["op_sim"] = round(sum(x["sim"] for x in L) / len(L), 4)
    out["bitwise"] = all(x["numeric"].get("bitwise") is True for x in L)
    out["allclose"] = all(x["numeric"].get("allclose") is True for x in L)
    out["_graphs"] = graphs
    return out, None


if __name__ == "__main__":
    main()
