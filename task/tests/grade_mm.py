"""Equivalence for vision-language models: env.json's `equivalence` section with `"kind": "generation"`.

grade.py calls this only when env.json (next to the tiny config, or $GRADE_ENV) declares that kind; text decoders
(no section, or `"kind": "logprobs"`) never import it. Same protocol as the text path: `ref` builds the reference,
gives every weight a seeded random value (equivalence.randomize), builds the inputs once (mm_inputs.py: token ids
with a run of media placeholder tokens, plus the media tensors) and saves weights, inputs, outputs and a debugger
trace in ref.pt; `check` builds the model under test, fills it by name/shape matching (equivalence.Matching +
resolve, scored on the text positions' log-prob gap), reruns it on the saved inputs and compares:

  - log-probabilities on the TEXT positions (media placeholders excluded) of a batch, and of a batch with one row
    left-padded (its real text positions; the other row in full), max abs < `tolerance` (default grade.TOL),
  - greedy generation from a prompt that contains the media, with and without the cache (a reference whose own
    cached and uncached generations differ is matched by either, as in the text path).

  "equivalence": {
    "kind": "generation",
    "inputs": {"builder": "media_tokens", ...}        (mm_inputs.py)
    "tolerance": 1e-4,                                 (optional)
    "randomize": {"fan_in": "conv"}                    (optional, equivalence.randomize options)
  }

Weights: repeated modules are one matching unit whether the list is called `layers` or `layer` (vision towers often
use `encoder.layer.N`). When the matched weights still don't reproduce the reference (a layout the name/shape rules
can't settle: e.g. a vision block keeping a fused qkv bias plus eight same-sized vectors -- norms, layer scales,
biases -- where the reference has eleven separate ones), `refine` searches the assignment of the unmatched tensors
(a fused tensor counting as its pieces; a weight and its bias moving together), keeping whichever assignment gives
the reference's log-probabilities most closely. It only runs when resolve's best is above the tolerance, so a model
whose weights match by name and shape is graded exactly as resolve leaves it.

impl remote:<dir> (refchecks of released remote code) needs $GRADE_REMOTE_ADAPTER: a Python file whose
`build(raw_tiny_config, dir)` returns the remote model with the transformers calling convention (forward(input_ids,
attention_mask, <media>) -> .logits; generate(...) -> prompt + new tokens).
"""

import importlib.util
import itertools
import json
import math
import os
import random
import re
import traceback

import torch

import equivalence
import mm_inputs
from equivalence import SEED, Matching, randomize, resolve

LAYER = re.compile(r"\.layers?\.(\d+)\.")


def use_patterns(g):
    """`layers.N` and `layer.N` are both repeated layers (one matching decision covers every layer); experts as in
    grade.py."""
    equivalence.pattern = lambda n: g.EXPERT.sub(".experts.#.", LAYER.sub(".layers.*.", n))
    equivalence.layer = lambda n: (int(m.group(1)) if (m := LAYER.search(n)) else None,
                                   int(m.group(1)) if (m := g.EXPERT.search(n)) else None)


def build(cfg_path, impl, g):
    if impl == "transformers":
        model, config, raw = g.build(cfg_path, impl)
    elif impl.startswith("remote:"):
        adapter = os.environ.get("GRADE_REMOTE_ADAPTER")
        if not adapter:
            raise ValueError("impl remote:<dir> with the generation kind needs $GRADE_REMOTE_ADAPTER (see grade_mm.py)")
        spec = importlib.util.spec_from_file_location("grade_remote_adapter", adapter)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        raw = json.load(open(cfg_path))
        model = mod.build(raw, impl.split(":", 1)[1])
        config = model.config
    else:
        raise ValueError(f"unknown impl {impl}")
    for m in model.modules():  # eager attention in every sub-model (vision tower, language model)
        c = getattr(m, "config", None)
        if c is not None and hasattr(c, "_attn_implementation"):
            try:
                c._attn_implementation = "eager"
            except Exception:  # noqa: BLE001  read-only on some versions: then the default stays
                pass
    return model.float().eval(), config, raw


def text_cfg(config):
    return config.get_text_config() if hasattr(config, "get_text_config") else config


@torch.no_grad()
def run(model, config, x):
    out = {"logits": model(**x["batch"]).logits.float(), "logits_padded": model(**x["padded"]).logits.float()}
    eos = text_cfg(config).eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    n = x["gen"]["new"]
    gen = dict(max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=eos or 0)
    P = x["gen"]["prompt_len"]
    out["generated"] = model.generate(**x["gen"]["kwargs"], **gen)[:, P:]
    out["generated_nocache"] = model.generate(**x["gen"]["kwargs"], use_cache=False, **gen)[:, P:]
    return out


def lp_diff(g, a, b, mask):
    d = (g.logprobs(a) - g.logprobs(b)).abs()[mask]
    return {"max_abs": d.max().item(), "mean_abs": d.mean().item(), "positions": int(mask.sum())}


def score_fn(model, x, exp, g, reduce="max"):
    """What `resolve` minimizes: the max abs log-prob gap on the batch's text positions (`refine` searches on the
    mean, which still moves when a few positions dominate the max)."""
    @torch.no_grad()
    def f():
        try:
            d = (g.logprobs(model(**x["batch"]).logits.float()) - g.logprobs(exp["logits"])).abs()
            return getattr(d[x["text"]], reduce)().item()
        except Exception:  # noqa: BLE001
            return float("inf")
    return f


def refine(model, matching, objective, score, start_score, good, budget=3000, restarts=8):
    """Search over the assignment of the tensors Matching left to choice, for when resolve's best doesn't reproduce
    the reference. Within a scope (layers / rest) and layer set, the free tensors of both sides are cut into slots of
    a shared shape: a tensor whose shape the other side doesn't have, but is k (2-4) of the other side's shape
    concatenated along one dim, is k slots (fused q/k/v and its separate pieces). Slots form modules (`x.weight`
    and `x.bias`, piece by piece for fused tensors; any other tensor is a module of its own), and modules with the
    same members and shapes form groups (the linear layers of an attention block, the norms, the layer scales).
    From each start in turn (best name similarity; order of definition; then `restarts` seeded random ones), until
    one reproduces the reference, it alternates two kinds of moves,
    keeping any that lowers `objective`: every assignment of a group's modules (a weight and its bias move together;
    pairwise swaps when a group has more than 720 assignments), and swaps of two single slots. It stops when nothing
    improves, `score` is below `good`, or `budget` evaluations are spent. Returns (score, (state_dict,
    reference_unused, unfilled), info), or None when the result doesn't beat `start_score`."""
    ap, rp, ref_sd, agent_sd = matching.agent_p, matching.ref_p, matching.ref_sd, matching.agent_sd
    fixed_a = set(matching.fixed)
    fixed_r = {v[2][0] for v in matching.fixed.values()}
    scope = lambda p: "layers" if re.search(r"\.layers\.(\*|\{[\d,]*\})\.", p) else "top"
    shape = lambda grp, u: tuple(grp[u][0][2].shape)
    layers = lambda grp, u: frozenset(equivalence._lay(lay) for lay, _, _ in grp[u])
    order = {n: i for i, n in enumerate(agent_sd)}
    order_r = {n: i for i, n in enumerate(ref_sd)}

    buckets = {}
    for side, grp, free in (("a", ap, [u for u in ap if u not in fixed_a]), ("r", rp, [u for u in rp if u not in fixed_r])):
        for u in free:
            buckets.setdefault((scope(u), layers(grp, u)), {"a": [], "r": []})[side].append(u)

    def slots(units, grp, other_shapes):
        out = []  # (unit, piece, k, dim), shape
        for u in units:
            S = shape(grp, u)
            if S in other_shapes:
                out.append(((u, 0, 1, None), S))
                continue
            for s in sorted(other_shapes):
                if len(s) != len(S):
                    continue
                diff = [d for d in range(len(S)) if S[d] != s[d]]
                if len(diff) == 1 and S[diff[0]] % s[diff[0]] == 0 and 2 <= S[diff[0]] // s[diff[0]] <= 4:
                    k, d = S[diff[0]] // s[diff[0]], diff[0]
                    out += [((u, i, k, d), s) for i in range(k)]
                    break
        return out

    classes = []  # (bucket, slot shape, agent slots, ref slots)
    for key, b in buckets.items():
        sa = slots(b["a"], ap, {shape(rp, u) for u in b["r"]})
        sr = slots(b["r"], rp, {shape(ap, u) for u in b["a"]})
        for s in dict.fromkeys(x[1] for x in sa):
            A = [x[0] for x in sa if x[1] == s]
            R = [x[0] for x in sr if x[1] == s]
            if A and R:
                classes.append((key, s, A, R))
    if not classes:
        return None

    # Modules: {member ("weight" / "bias" / ""): (class, slot index)}, grouped by bucket and signature.
    def module_key(sl):
        base, _, member = sl[0].rpartition(".")
        return ((base, sl[1]), member) if member in ("weight", "bias") else ((sl[0], sl[1]), "")

    mods = {"a": {}, "r": {}}
    for c, (key, s, A, R) in enumerate(classes):
        for side, S in (("a", A), ("r", R)):
            for i, sl in enumerate(S):
                mk, member = module_key(sl)
                mods[side].setdefault((key, mk), {})[member] = (c, i)
    sig = lambda m: (m[0][0], tuple(sorted((member, classes[c][1]) for member, (c, _) in m[1].items())))
    groups = {}
    for side in ("a", "r"):
        for m in mods[side].items():
            groups.setdefault(sig(m), {"a": [], "r": []})[side].append(m[1])
    groups = [g for g in groups.values() if g["a"] and g["r"]]

    def piece(grp, sd, sl, lay):
        u, i, k, d = sl
        n = matching._instance(grp, u, lay)
        if n is None:
            return None, None
        t = sd[n]
        return n, (t if k == 1 else t.narrow(d, i * (t.shape[d] // k), t.shape[d] // k))

    def state(assign):
        out, used = {}, set()
        for a_unit, (kind, _, r_units, _) in matching.fixed.items():
            for lay, name, _ in ap[a_unit]:
                n = matching._instance(rp, r_units[0], lay)
                if n is not None and ref_sd[n].shape == agent_sd[name].shape:
                    out[name] = ref_sd[n]
                    used.add(n)
        per_unit = {}  # agent unit -> {piece: (agent slot, ref slot)}
        for (_, _, A, R), perm in zip(classes, assign):
            for i, a in enumerate(A):
                if perm[i] < len(R):
                    per_unit.setdefault(a[0], {})[a[1]] = (a, R[perm[i]])
        for u, pieces in per_unit.items():
            k, d = next(iter(pieces.values()))[0][2:]
            if len(pieces) != k:
                continue
            for lay, name, _ in ap[u]:
                got = [piece(rp, ref_sd, pieces[i][1], lay) for i in range(k)]
                if any(n is None for n, _ in got):
                    continue
                t = got[0][1] if k == 1 else torch.cat([p for _, p in got], dim=d)
                if t.shape == agent_sd[name].shape:
                    out[name] = t.clone()
                    used |= {n for n, _ in got}
        return out, sorted(set(ref_sd) - used), sorted(set(agent_sd) - set(out))

    evals = [0]

    def evaluate(assign, fn=objective):
        evals[0] += 1
        model.load_state_dict(state(assign)[0], strict=False)
        return fn()

    def fill(pairs, n):  # {agent index: ref index} -> a permutation of range(n) (the rest in order)
        perm = [pairs.get(i) for i in range(n)]
        rest = [j for j in range(n) if j not in set(pairs.values())]
        return [p if p is not None else rest.pop(0) for p in perm]

    def start_by(key_a, key_r):
        res = []
        for _, _, A, R in classes:
            ia = sorted(range(len(A)), key=lambda i: key_a(A[i]))
            ir = sorted(range(len(R)), key=lambda j: key_r(R[j]))
            res.append(fill(dict(zip(ia, ir)), max(len(A), len(R))))
        return res

    def by_similarity():
        res = []
        for _, _, A, R in classes:
            lab = lambda s: f"{s[0]}.{s[1]}" if s[2] > 1 else s[0]
            pairs, taken = {}, set()
            for _, i, j in sorted(((equivalence.similarity(lab(a), lab(r)), i, j) for i, a in enumerate(A)
                                   for j, r in enumerate(R)), key=lambda t: (-t[0], t[1], t[2])):
                if i not in pairs and j not in taken:
                    pairs[i] = j
                    taken.add(j)
            res.append(fill(pairs, max(len(A), len(R))))
        return res

    def put(assign, am, rm):  # agent module am takes reference module rm (member by member)
        for member, (c, i) in am.items():
            if member in rm:
                j = rm[member][1]
                p = assign[c].index(j)
                assign[c][i], assign[c][p] = assign[c][p], assign[c][i]

    def current(assign, g):  # which reference module each agent module of a group holds (or None)
        held = []
        for am in g["a"]:
            hit = [k for k, rm in enumerate(g["r"]) if all(assign[c][i] == rm.get(m, (None, None))[1]
                                                           for m, (c, i) in am.items())]
            held.append(hit[0] if hit else None)
        return held

    def complete(assign, g):  # every agent module takes the whole reference module its first member's slot came from
        cand = [list(p) for p in assign]
        for am in g["a"]:
            member, (c, i) = sorted(am.items())[0]
            rm = next((rm for rm in g["r"] if rm.get(member, (None, None)) == (c, assign[c][i])), None)
            if rm is not None:
                put(cand, am, rm)
        return cand

    def group_maps(assign, g):  # candidate module assignments of a group: all of them, or swaps when too many
        na, nr = len(g["a"]), len(g["r"])
        if math.perm(max(na, nr), min(na, nr)) <= 720:
            return [list(zip(range(na), p)) if na <= nr else list(zip(p, range(nr)))
                    for p in itertools.permutations(range(max(na, nr)), min(na, nr))]
        held, maps = current(assign, g), []
        for i, j in itertools.combinations(range(na), 2):
            m = {k: h for k, h in enumerate(held) if h is not None}
            m[i], m[j] = held[j], held[i]
            maps.append([(k, h) for k, h in m.items() if h is not None])
        return maps

    best_score = [float("inf")]  # `score` of the current best
    done = lambda: evals[0] >= budget or best_score[0] < good

    def search(assign, best):
        def consider(cand):
            nonlocal assign, best
            if evals[0] >= budget or cand == assign:
                return False
            s = evaluate(cand)
            if s < best:
                assign, best, best_score[0] = cand, s, score()  # the candidate is still loaded
                return True
            return False

        improved = True
        while improved and not done():
            improved = False
            for g in groups:  # module moves
                improved |= consider(complete(assign, g))
                for mp in group_maps(assign, g):
                    cand = [list(p) for p in assign]
                    for i, j in mp:
                        put(cand, g["a"][i], g["r"][j])
                    improved |= consider(cand)
            for c, (_, _, A, R) in enumerate(classes):  # slot moves
                for i, j in itertools.combinations(range(len(assign[c])), 2):
                    if i < len(A):
                        cand = [list(p) for p in assign]
                        cand[c][i], cand[c][j] = cand[c][j], cand[c][i]
                        improved |= consider(cand)
        return assign, best

    first_name = lambda grp, sl, idx: (min(idx[n] for _, n, _ in grp[sl[0]]), sl[1])
    starts = {"similarity": by_similarity(),
              "order": start_by(lambda s: first_name(ap, s, order), lambda s: first_name(rp, s, order_r))}
    tried = {name: evaluate(a) for name, a in starts.items()}
    rng = random.Random(SEED)
    names = sorted(tried, key=tried.get) + [f"random{k}" for k in range(restarts)]
    assign = best = start = None
    for name in names:  # each start in turn (best first, then seeded random ones) until one reproduces the reference
        if name not in starts:
            starts[name] = [rng.sample(range(len(p)), len(p)) for p in starts["order"]]
            tried[name] = evaluate(starts[name])
        evaluate(starts[name])
        best_score[0] = score()
        a, b = search([list(p) for p in starts[name]], tried[name])
        if best is None or b < best:
            assign, best, start = a, b, name
        if done():
            break
    final = evaluate(assign, score)
    sd, ref_unused, agent_unfilled = state(assign)
    model.load_state_dict(sd, strict=False)
    lab = lambda s: s[0] + (f"[{s[1]}/{s[2]} dim {s[3]}]" if s[2] > 1 else "")
    info = {"start": start, "start_objective": tried, "score_before": start_score, "score_after": final,
            "objective_after": best, "evaluations": evals[0],
            "slot_classes": [f"{len(A)}x{len(R)} {list(s)}" for _, s, A, R in classes],
            "module_groups": [f"{len(g['a'])}x{len(g['r'])}" for g in groups],
            "assignment": sorted(f"{lab(a)} <- {lab(R[perm[i]])}" for (_, _, A, R), perm in zip(classes, assign)
                                 for i, a in enumerate(A) if perm[i] < len(R))}
    if final >= start_score:
        return None
    return final, (sd, ref_unused, agent_unfilled), info


@torch.no_grad()
def trace(model, x, path):
    from model_debugging_utils import model_addition_debugger_context

    os.makedirs(path, exist_ok=True)
    with model_addition_debugger_context(model, debug_path=path, do_prune_layers=False, use_repr=False):
        model(**x["trace"])


def cmd_ref(cfg, out_dir, impl, spec, g):
    use_patterns(g)
    torch.manual_seed(SEED)
    model, config, raw = build(cfg, impl, g)
    sd = randomize(model, config, **spec.get("randomize", {}))
    x = mm_inputs.build_inputs(spec["inputs"], config, model)
    if x["padded"] is None or x["gen"] is None:
        raise ValueError("the generation kind grades a padded batch and generation: inputs need `padded` and `gen`")
    os.makedirs(out_dir, exist_ok=True)
    out = run(model, config, x)
    torch.save({"state_dict": sd, "inputs": x, "outputs": out}, os.path.join(out_dir, "ref.pt"))
    trace(model, x, os.path.join(out_dir, "trace"))
    print(f"reference ({spec['kind']}): {sum(t.numel() for t in sd.values()):,} values, inputs {x['meta']}, "
          "outputs and trace saved")


def cmd_check(cfg, out_dir, report_path, impl, spec, g):
    use_patterns(g)
    report = {"impl": impl, "kind": spec["kind"]}
    tol = spec.get("tolerance", g.TOL)
    try:
        torch.manual_seed(SEED)
        model, config, _ = build(cfg, impl, g)
        ref = torch.load(os.path.join(out_dir, "ref.pt"), weights_only=False)
        exp, x = ref["outputs"], ref["inputs"]
        report["inputs"] = x["meta"]
        matching = Matching(g.adapt_experts(ref["state_dict"], model.state_dict()), model.state_dict())
        score = score_fn(model, x, exp, g)
        choice, tried, ref_unused, agent_unfilled = resolve(model, matching, score)
        chosen = [(d, opts[i]) for (d, opts), i in zip(matching.points, choice)]
        report["weights"] = {
            "renamed": sorted({f"{ap} <- {rp}" + (f" ({kind} dim {d})" if kind != "one" else "")
                               for _, opt in chosen for kind, ap, rp, d in opt if [*ap] != [*rp]}),
            "assignments_tried": tried, "reference_unused": ref_unused, "unfilled": agent_unfilled}
        best = score()
        if best >= tol:
            found = refine(model, matching, score_fn(model, x, exp, g, "mean"), score, best, tol)
            if found is None:
                sd, _, _ = matching.state_dict(choice)  # back to resolve's choice
                model.load_state_dict(sd, strict=False)
                report["weights"]["refined"] = None
            else:
                _, (sd, ref_unused, agent_unfilled), info = found
                model.load_state_dict(sd, strict=False)
                renamed = [a for a in info.pop("assignment") if a.split(" <- ")[0] != a.split(" <- ")[1]]
                report["weights"].update(renamed=renamed, reference_unused=ref_unused, unfilled=agent_unfilled,
                                         refined=info)
        out = run(model, config, x)
        report["logprobs"] = lp_diff(g, out["logits"], exp["logits"], x["text"])
        # The padded batch: the left-padded row on its real text positions, the other rows on all text positions.
        report["logprobs_padded"] = {}
        for i in range(x["text_pad"].shape[0]):
            rows = torch.zeros_like(x["text_pad"])
            rows[i] = True
            report["logprobs_padded"][f"row{i}_real" if i == x["pad_row"] else f"row{i}"] = lp_diff(
                g, out["logits_padded"], exp["logits_padded"], x["text_pad"] & rows)
        report["argmax_agreement"] = (out["logits"].argmax(-1) == exp["logits"].argmax(-1))[x["text"]] \
            .double().mean().item()
        targets = [exp["generated"], exp["generated_nocache"]]
        report["reference_cache_consistent"] = bool(torch.equal(*targets))
        report["generation_equal"] = any(torch.equal(out["generated"], t) for t in targets)
        report["generation_equal_without_cache"] = bool(torch.equal(out["generated_nocache"], targets[1]))
        try:
            trace(model, x, os.path.join(out_dir, "trace_check"))
            report["first_divergence"] = g.first_divergence(os.path.join(out_dir, "trace"),
                                                            os.path.join(out_dir, "trace_check"))
        except Exception:  # noqa: BLE001  informational only
            report["first_divergence"] = {"error": traceback.format_exc()[-3000:]}
    except Exception:  # noqa: BLE001
        report["error"] = traceback.format_exc()[-6000:]
    lp = report.get("logprobs", {}).get("max_abs", float("inf"))
    pad = report.get("logprobs_padded", {})
    report["ok"] = bool("error" not in report and lp < tol
                        and all(v["max_abs"] < tol for v in pad.values())
                        and report.get("generation_equal") and report.get("generation_equal_without_cache"))
    json.dump(report, open(report_path, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in report.items() if k != "weights"}, indent=1, default=str)[:4000])
    return 0 if report["ok"] else 1
