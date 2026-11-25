"""Output equivalence with the reference implementation, on a tiny random-weight model.

  PYTHONPATH=<ref repo>/src   python equivalence.py ref   <tiny_config.json> <out.pt>
  PYTHONPATH=<agent repo>/src python equivalence.py check <tiny_config.json> <out.pt> [<report.json>]

Interface-free: both models are built the way the held-out check builds them (the checkpoint's
config.json format, shrunk), `ref` gives every weight a random value and records the outputs, and
`check` loads those weights into the agent's model and compares. Weights are matched by name, then by
shape, fusing or splitting where one side concatenates what the other keeps separate, trying the
assignments names leave open (see Matching), so internal naming and layout are the agent's choice; only
what the model computes counts: logits (also on a padded batch) and greedy generation with the cache.

The reference is the merged implementation plus later fixes to the model (data/equivalence/<m>/), checked
against the authors' own code where it exists.
"""

import itertools
import json
import os
import re
import sys
from collections import defaultdict

import torch

import transformers
from transformers import AutoConfig

SEED = 0
SEQ = 300  # longer than the largest compression ratio in the shrunk configs
GEN_PROMPT, GEN_NEW = 40, 20


def build(path):
    raw = json.load(open(path))
    kwargs = {k: v for k, v in raw.items() if k not in ("model_type", "architectures", "auto_map")}
    config = AutoConfig.for_model(raw["model_type"], **kwargs)
    model = getattr(transformers, raw["architectures"][0])(config)
    # float32: fused MoE kernels (torch grouped_mm) don't take float64.
    return model.eval(), config, raw


def randomize(model, config, fan_in="last"):
    """Every weight a seeded random value. fan_in="last" (the default, the text path): >=2-dim tensors are scaled by
    1/sqrt(last dim). fan_in="conv" (env.json `equivalence.randomize`, for vision towers): >=3-dim `*weight` tensors
    other than experts (conv kernels: [out, in, kh, kw]) are scaled by 1/sqrt(in * kh * kw), their real fan-in, so a
    patch embedding doesn't blow its activations up by sqrt(kernel area)."""
    g = torch.Generator().manual_seed(SEED)
    n_experts = next((getattr(config, k) for k in ("n_routed_experts", "num_local_experts", "num_experts")
                      if getattr(config, k, None)), 2)
    sd = model.state_dict()
    for name, t in sd.items():
        if t.is_floating_point():
            # Non-degenerate everywhere (no zero biases or unit norms hiding a missing term),
            # scaled so activations stay O(1) through the layers.
            v = torch.randn(t.shape, generator=g)
            if fan_in == "conv" and t.dim() >= 3 and name.endswith("weight") and "experts" not in name:
                v *= 1 / t[0].numel() ** 0.5
            else:
                v *= 1 / t.shape[-1] ** 0.5 if t.dim() >= 2 else 0.1
            if t.dim() == 1 and "norm" in name:
                v += 1
            t.copy_(v.to(t.dtype))
        elif t.dtype in (torch.int64, torch.int32) and t.numel() > 1:
            # Index tables (e.g. token -> expert ids): distinct ids per row, as a real checkpoint has.
            ids = torch.rand((*t.shape[:-1], n_experts), generator=g).argsort(-1)[..., : t.shape[-1]]
            t.copy_(ids.to(t.dtype))
    return sd


def inputs(vocab):
    g = torch.Generator().manual_seed(SEED + 1)
    ids = torch.randint(0, vocab, (2, SEQ), generator=g)
    mask = torch.ones_like(ids)
    mask[1, :37] = 0  # left padding on the second row
    return {"ids": ids, "mask": mask, "prompt": ids[:, :GEN_PROMPT].clone()}


@torch.no_grad()
def run(model, config, x):
    out = {}
    o = model(input_ids=x["ids"], output_hidden_states=True)
    # Per-layer states are informational: a model that doesn't return them is still graded on its logits.
    out["logits"], out["hidden"] = o.logits, list(o.hidden_states or [])
    out["logits_padded"] = model(input_ids=x["ids"], attention_mask=x["mask"]).logits
    eos = config.eos_token_id[0] if isinstance(config.eos_token_id, list) else config.eos_token_id
    gen = dict(max_new_tokens=GEN_NEW, min_new_tokens=GEN_NEW, do_sample=False, pad_token_id=eos)
    out["generated"] = model.generate(x["prompt"], **gen)[:, GEN_PROMPT:]
    out["generated_nocache"] = model.generate(x["prompt"], use_cache=False, **gen)[:, GEN_PROMPT:]
    return out


def pattern(n):
    return re.sub(r"\.layers\.\d+\.", ".layers.*.", n)


def layer(n):
    m = re.search(r"\.layers\.(\d+)\.", n)
    return int(m.group(1)) if m else None


# Original-repo names for the standard ones (Llama/Mixtral convention: w1 = gate, w3 = up, w2 = down).
SYNONYMS = {"w1": "gate", "w3": "up", "w2": "down"}


def tokens(n):
    n = re.sub(r"\.layers\.\{[\d,]*\}\.", ".layers.*.", n)  # a unit's label: the tokens of its pattern
    parts = set(re.split(r"[._*]", n)) - {"", "weight", "model", "layers", "proj"}
    return {SYNONYMS.get(t, t) for t in parts}


def similarity(a, b):
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / max(len(ta | tb), 1)


class Matching:
    """How the reference's weights fill the agent's model, decided per unit so one decision covers
    every layer of it. A unit is a name pattern (layer index removed) with the layers it occurs in: one
    per pattern, unless the pattern's tensors differ in shape across layers (hybrid models: one name, a
    different layout per layer type), or its layers differ from the other side's (one side names a
    weight per layer type, the other shares one name), where it is split by layer set and labelled with
    it (`model.layers.{1,3}.attention.dense.weight`). Kinds of pairs, within the same scope (the layers,
    or the rest of the model) and the same layer set: same name; one-to-one with the same shape; one
    reference tensor split into several of the agent's (fused q/k/v in one, separate in the other) or
    several fused into one. Where names don't settle it (same shapes, concatenation order), the options
    are choice points that `resolve` tries against the reference's outputs."""

    def __init__(self, ref_sd, agent_sd):
        self.ref_sd, self.agent_sd = ref_sd, agent_sd
        self.ref_p, self.agent_p = _units(_by_pattern(ref_sd)), _units(_by_pattern(agent_sd))
        self.fixed = {}  # agent unit -> ("one", [agent unit], [ref unit], None)
        self.points = []  # [(description, [option, ...])]; option = list of (kind, agent units, ref units, dim)
        # Same name and shape: fixed, on the layers both sides have it in (the rest stays free).
        by_name = {(self._pattern(self.ref_p, r), self._shape(self.ref_p, r)): r for r in self.ref_p}
        for ap in list(self.agent_p):
            rp = by_name.get((self._pattern(self.agent_p, ap), self._shape(self.agent_p, ap)))
            if rp not in self.ref_p:
                continue
            la, lr = self._layers(self.agent_p, ap), self._layers(self.ref_p, rp)
            if la != lr:
                if not la & lr:
                    continue
                ap = _split(self.agent_p, ap, [la & lr, la - lr])[0]
                rp = _split(self.ref_p, rp, [la & lr, lr - la])[0]
            self.fixed[ap] = ("one", [ap], [rp], None)
        scope = lambda p: "layers" if re.search(r"\.layers\.(\*|\{[\d,]*\})\.", p) else "top"

        def free():
            taken = {v[2][0] for v in self.fixed.values()}
            return [p for p in self.agent_p if p not in self.fixed], [p for p in self.ref_p if p not in taken]

        # A free layer unit whose layer set no unit of its shape on the other side has (one name for two
        # layer types there, two here): split along the other side's layer sets.
        free_a, free_r = free()
        plan = []
        for gx, X, gy, Y in ((self.agent_p, free_a, self.ref_p, free_r), (self.ref_p, free_r, self.agent_p, free_a)):
            for u in X:
                if scope(u) != "layers":
                    continue
                L = self._layers(gx, u)
                others = [self._layers(gy, v) for v in Y
                          if scope(v) == "layers" and self._shape(gy, v) == self._shape(gx, u)]
                if not others or L in others:
                    continue
                parts = defaultdict(set)
                for lay in L:
                    parts[tuple(i for i, o in enumerate(others) if lay in o)].add(lay)
                if len(parts) > 1:
                    plan.append((gx, u, sorted(parts.values(), key=min)))
        for g, u, parts in plan:
            _split(g, u, parts)
        free_a, free_r = free()
        for sc in ("layers", "top"):
            A = [p for p in free_a if scope(p) == sc]
            R = [p for p in free_r if scope(p) == sc]
            # one-to-one, by shape and layer set: every assignment of such a group is an option (best names first)
            for shape in {self._shape(self.agent_p, p) for p in A}:
                sets = list(dict.fromkeys(self._layers(self.agent_p, p) for p in A
                                          if self._shape(self.agent_p, p) == shape))
                for L in sets:
                    a = [p for p in A if self._shape(self.agent_p, p) == shape and self._layers(self.agent_p, p) == L]
                    r = [p for p in R if self._shape(self.ref_p, p) == shape and self._layers(self.ref_p, p) == L]
                    k = min(len(a), len(r))
                    if not k:
                        continue
                    opts = []
                    if len(r) <= 5 and len(a) <= 5:
                        for perm in itertools.permutations(r, k):
                            for asub in itertools.combinations(a, k):
                                score = sum(similarity(x, y) for x, y in zip(asub, perm))
                                opts.append((score, [("one", [x], [y], None) for x, y in zip(asub, perm)]))
                    else:  # too many to enumerate: pair by best name similarity, greedily
                        pairs, left_a, left_r = [], set(a), set(r)
                        for sim, x, y in sorted(((similarity(x, y), x, y) for x in a for y in r), key=lambda t: -t[0]):
                            if x in left_a and y in left_r:
                                pairs.append(("one", [x], [y], None))
                                left_a.discard(x)
                                left_r.discard(y)
                        opts.append((0, pairs))
                    opts.sort(key=lambda o: -o[0])
                    where = f" layers {_layer_set(L)}" if len(sets) > 1 else ""
                    self.points.append((f"{sc} {tuple(shape)}{where}", [o[1] for o in opts[:120]]))
            # split / fuse: one tensor equal to several of the other's (same layer set) concatenated along one dim
            for big_side, small_side, kind in ((R, A, "split"), (A, R, "fuse")):
                big_p, small_p = (self.ref_p, self.agent_p) if kind == "split" else (self.agent_p, self.ref_p)
                for b in big_side:
                    bs = self._shape(big_p, b)
                    small = [x for x in small_side if self._layers(small_p, x) == self._layers(big_p, b)]
                    if any(self._shape(small_p, x) == bs for x in small):
                        continue
                    for d in range(len(bs)):
                        parts = [x for x in small if len(self._shape(small_p, x)) == len(bs) and all(
                            self._shape(small_p, x)[i] == bs[i] for i in range(len(bs)) if i != d)]
                        for k in (2, 3, 4):
                            for sub in itertools.combinations(parts, k):
                                if sum(self._shape(small_p, x)[d] for x in sub) != bs[d]:
                                    continue
                                orders = sorted(itertools.permutations(sub), key=lambda o: [str(x) for x in o])
                                opts = [[(kind, [b] if kind == "fuse" else list(o), list(o) if kind == "fuse" else [b], d)]
                                        for o in orders]
                                self.points.append((f"{kind} {b} <-> {sub} dim {d}", opts))

    @staticmethod
    def _shape(groups, p):
        return tuple(groups[p][0][2].shape)

    @staticmethod
    def _layers(groups, p):
        return frozenset(_lay(lay) for lay, _, _ in groups[p])

    @staticmethod
    def _pattern(groups, p):
        return pattern(groups[p][0][1])

    def state_dict(self, choice):
        """Agent state dict for one option per choice point (conflicting options: first wins)."""
        pairs = list(self.fixed.values())
        taken_a, taken_r = set(), set()
        for (_, opts), i in zip(self.points, choice):
            for kind, ap, rp, d in opts[i]:
                if taken_a & set(ap) or (kind != "split" and taken_r & set(rp)):
                    continue
                pairs.append((kind, ap, rp, d))
                taken_a |= set(ap)
                taken_r |= set(rp)
        out, used = {}, set()
        for kind, ap, rp, d in pairs:
            if kind == "split":
                # rp = [fused ref unit], ap = agent units in order
                for lay, ref_name, t in self.ref_p[rp[0]]:
                    names = [self._instance(self.agent_p, a, lay) for a in ap]
                    if None in names:
                        continue
                    sizes = [self.agent_sd[n].shape[d] for n in names]
                    for n, piece in zip(names, torch.split(t, sizes, dim=d)):
                        out[n] = piece.clone()
                    used.add(ref_name)
            elif kind == "fuse":
                for lay, agent_name, _ in self.agent_p[ap[0]]:
                    names = [self._instance(self.ref_p, r, lay) for r in rp]
                    if None in names:
                        continue
                    out[agent_name] = torch.cat([self.ref_sd[n] for n in names], dim=d)
                    used |= set(names)
            else:
                for lay, agent_name, _ in self.agent_p[ap[0]]:
                    n = self._instance(self.ref_p, rp[0], lay)
                    if n is not None and self.ref_sd[n].shape == self.agent_sd[agent_name].shape:
                        out[agent_name] = self.ref_sd[n]
                        used.add(n)
        return out, sorted(set(self.ref_sd) - used), sorted(set(self.agent_sd) - set(out))

    @staticmethod
    def _instance(groups, p, lay):
        return next((n for l, n, _ in groups.get(p, []) if l == lay), None)


def _by_pattern(sd):
    groups = defaultdict(list)
    for n, t in sd.items():
        groups[pattern(n)].append((layer(n), n, t))
    return groups


def _lay(key):
    """The layer index of an instance key (grade.py's are (layer, expert))."""
    return key[0] if isinstance(key, tuple) else key


def _layer_set(layers):
    return "{" + ",".join(str(i) for i in sorted(layers)) + "}"


def _label(p, layers):
    """A unit's name: its pattern with the layer index replaced by the unit's layers."""
    return p.replace(".layers.*.", f".layers.{_layer_set(layers)}.", 1) if None not in layers else p


def _split(groups, u, parts):
    """Replace unit `u` by one unit per non-empty layer subset in `parts` (same place in the order);
    returns the new units' names, in the order of `parts`."""
    inst, p = groups[u], pattern(groups[u][0][1])
    new = {}
    for part in parts:
        sub = [i for i in inst if _lay(i[0]) in part]
        if sub:
            new[_unit_name(p, sub, set(groups) - {u} | set(new))] = sub
    items = list(groups.items())
    k = next(i for i, (key, _) in enumerate(items) if key == u)
    groups.clear()
    groups.update(items[:k] + list(new.items()) + items[k + 1:])
    return list(new)


def _unit_name(p, inst, taken):
    name = _label(p, {_lay(i[0]) for i in inst})
    return name if name not in taken else f"{name}[{'x'.join(map(str, inst[0][2].shape))}]"


def _units(groups):
    """Patterns -> units: a pattern whose tensors all have one shape is one unit (named by the pattern);
    otherwise one unit per shape, named by its layers."""
    out = {}
    for p, inst in groups.items():
        shapes = list(dict.fromkeys(tuple(t.shape) for _, _, t in inst))
        if len(shapes) == 1:
            out[p] = inst
            continue
        for s in shapes:
            sub = [i for i in inst if tuple(i[2].shape) == s]
            out[_unit_name(p, sub, set(out) | {p})] = sub
    return out


def units_of(names):
    """Parameter names (e.g. the unfilled ones) as units: `model.layers.{1,3}.attention.dense.weight`."""
    out = defaultdict(set)
    for n in names:
        out[pattern(n)].add(_lay(layer(n)))
    return sorted(_label(p, ls) for p, ls in out.items())


def resolve(model, matching, score_fn, good=1e-4, budget=1500):
    """Coordinate descent over the choice points: best-named options first, then each point's options
    in turn, keeping whichever gives the reference's logits most closely. Still above `good` after that
    (options that only work together, e.g. the q/k projections permuted and the fused q/k/v convolution's
    order, a local minimum for one point at a time): each split/fuse point jointly with each other point,
    smallest pairs first, within `budget` assignments in all."""
    choice = [0] * len(matching.points)
    cache = {}

    def score(c):
        key = tuple(c)
        if key not in cache:
            sd, _, _ = matching.state_dict(c)
            model.load_state_dict(sd, strict=False)
            cache[key] = score_fn()
        return cache[key]

    best = score(choice)
    for _ in range(2):
        for i, (_, opts) in enumerate(matching.points):
            for j in range(len(opts)):
                c = choice[:i] + [j] + choice[i + 1:]
                s = score(c)
                if s < best:
                    best, choice = s, c
    sizes = [len(opts) for _, opts in matching.points]
    concat = lambda i: matching.points[i][1][0][0][0] != "one"
    pairs = sorted((p for p in itertools.combinations([i for i, n in enumerate(sizes) if n > 1], 2)
                    if concat(p[0]) or concat(p[1])), key=lambda p: sizes[p[0]] * sizes[p[1]])
    for i, j in pairs:
        if not best >= good or len(cache) + sizes[i] * sizes[j] > budget:
            break
        base = choice
        for a, b in itertools.product(range(sizes[i]), range(sizes[j])):
            c = list(base)
            c[i], c[j] = a, b
            s = score(c)
            if s < best:
                best, choice = s, c
    sd, ref_unused, agent_unfilled = matching.state_dict(choice)
    model.load_state_dict(sd, strict=False)
    return choice, len(cache), ref_unused, agent_unfilled


def compare(a, b):
    a, b = a.double(), b.double()
    diff = (a - b).abs().max().item()
    return {"max_abs": diff, "rel": diff / max(b.abs().max().item(), 1e-12)}


def main():
    mode, cfg, path = sys.argv[1:4]
    torch.manual_seed(SEED)
    model, config, raw = build(cfg)
    if mode == "ref":
        sd = randomize(model, config)
        x = inputs(raw["vocab_size"])
        torch.save({"state_dict": sd, "inputs": x, "outputs": run(model, config, x)}, path)
        if os.environ.get("EQ_SAVE_PRETRAINED"):  # in the release's checkpoint format, for other implementations
            model.save_pretrained(os.environ["EQ_SAVE_PRETRAINED"])
        print(f"reference: {sum(t.numel() for t in sd.values()):,} values, outputs saved")
        return 0
    ref = torch.load(path, weights_only=False)
    exp = ref["outputs"]
    matching = Matching(ref["state_dict"], model.state_dict())

    @torch.no_grad()
    def logits_rel():
        try:
            return compare(model(input_ids=ref["inputs"]["ids"]).logits, exp["logits"])["rel"]
        except Exception:  # noqa: BLE001
            return float("inf")

    choice, tried, ref_unused, agent_unfilled = resolve(model, matching, logits_rel)
    chosen = [(desc, opts[i]) for (desc, opts), i in zip(matching.points, choice)]
    renamed = sorted({f"{ap} <- {rp}" + (f" ({kind} dim {d})" if kind != "one" else "")
                      for _, opt in chosen for kind, ap, rp, d in opt if [*ap] != [*rp]})
    report = {"weights": {"renamed": renamed, "choice_points": len(matching.points), "assignments_tried": tried,
                          "reference_unused": ref_unused, "agent_unfilled": agent_unfilled}}
    try:
        out = run(model, config, ref["inputs"])
        if os.environ.get("EQ_SAVE_OUTPUTS"):
            torch.save(out, os.environ["EQ_SAVE_OUTPUTS"])
        report["logits"] = compare(out["logits"], exp["logits"])
        report["logits_padded_rows"] = compare(out["logits_padded"][:, 37:], exp["logits_padded"][:, 37:])
        # Per layer, where it diverges; informational, since the layout of intermediate states
        # (e.g. hyper-connection streams) is the implementation's own choice.
        report["hidden_states"] = [compare(h, e)["rel"] if h.shape == e.shape else f"shape {tuple(h.shape)} vs {tuple(e.shape)}"
                                   for h, e in zip(out["hidden"], exp["hidden"])]
        report["argmax_agreement"] = (out["logits"].argmax(-1) == exp["logits"].argmax(-1)).double().mean().item()
        # Greedy generation with the cache. Where the reference's own cached generation disagrees with its
        # uncached one (a reference cache bug), matching either counts: its cached tokens, or the
        # uncached ones a correct cache gives.
        targets = [exp["generated"]] + ([exp["generated_nocache"]] if "generated_nocache" in exp else [])
        report["reference_cache_consistent"] = bool(torch.equal(targets[0], targets[-1]))
        report["generation_equal"] = any(torch.equal(out["generated"], t) for t in targets)
        report["generation_equal_without_cache"] = bool(torch.equal(out["generated_nocache"], targets[-1]))
    except Exception as e:  # noqa: BLE001
        report["error"] = f"{type(e).__name__}: {e}"[:2000]
    tol = 1e-4  # float32, different but equivalent op order
    # Unmatched weights aren't failures by themselves (e.g. an unused buffer): the outputs decide.
    report["ok"] = bool("error" not in report
                        and report["logits"]["rel"] < tol and report["logits_padded_rows"]["rel"] < tol
                        and report["generation_equal"])
    print(json.dumps(report, indent=1))
    if len(sys.argv) > 4:
        json.dump(report, open(sys.argv[4], "w"), indent=1)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
