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
# The log-prob tolerance: max abs log-prob difference (float32, different but equivalent op order). One setting for
# every comparison (grade.py, grade_mm.py, resolve's stopping point, main below): TOL by default, or env.json's
# top-level `tolerance` (build.py copies it from the spec) for an env whose reference has more float32 noise (e.g. a
# recurrence over the whole sequence). Never above TOL_MAX, so it can't become a loophole. build.py reads these two
# constants from this file.
TOL = 1e-4
TOL_MAX = 1e-3


def env_json(cfg):
    """The env.json next to the tiny config (or $GRADE_ENV); {} when there is none (e.g. a refcheck's own config)."""
    path = os.environ.get("GRADE_ENV") or os.path.join(os.path.dirname(os.path.abspath(cfg)), "env.json")
    return (json.load(open(path)) if os.path.isfile(path) else {}), path


def tolerance(cfg):
    """The env's log-prob tolerance: env.json `tolerance`, else TOL."""
    env, path = env_json(cfg)
    if "tolerance" in (env.get("equivalence") or {}):
        raise SystemExit(f"{path}: `equivalence.tolerance` is not read; the log-prob tolerance is the top-level "
                         "`tolerance` (one setting for every equivalence kind)")
    tol = env.get("tolerance", TOL)
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not 0 < tol <= TOL_MAX:
        raise SystemExit(f"{path}: tolerance {tol!r} must be a number in (0, {TOL_MAX}]")
    return float(tol)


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


# Repeated modules under other names than `layers` (AIMv2's `trunk.blocks.N`, xLSTM's `backbone.blocks.N`): a whole
# numeric path segment `.N.` is a layer index when its list's children all have the same parameters (names and
# shapes) and there are at least two; a list whose children differ (an nn.Sequential of different modules, a hybrid
# kept under another name) keeps its exact names. Set by Matching from both state dicts; read by index_rule's pattern.
INDEX = re.compile(r"\.(\d+)(?=\.)")
EXPERT = re.compile(r"\.experts\.(\d+)\.")
REPEATED = set()


def repeated_lists(sd):
    """Path prefixes (e.g. `model.vision.trunk.blocks`) whose numbered children are copies of one module."""
    kids = defaultdict(lambda: defaultdict(set))
    for n, t in sd.items():
        for m in INDEX.finditer(n):
            c = n[:m.start()]
            if not c.endswith(".experts"):
                kids[c][m.group(1)].add((n[m.end() + 1:], tuple(t.shape)))
    return {c for c, ch in kids.items() if len(ch) >= 2 and len({frozenset(v) for v in ch.values()}) == 1}


def index_rule(always, repl):
    """(pattern, layer) for grade.py / grade_mm.py. A name matching `always` (`.layers.N.`) is handled exactly as
    before: every such segment replaced by `repl`, the first one's N its layer. Otherwise the first `.N.` segment of a
    list in REPEATED is the layer index (`trunk.blocks.*`; later numeric segments stay literal: one decision per
    role, not per sub-index). Experts (`.experts.N.`) are instances of one pattern, the key's second element."""
    always = re.compile(always)

    def generic(n):
        return next((m for m in INDEX.finditer(n) if n[:m.start()] in REPEATED), None)

    def pattern_(n):
        if always.search(n):
            n = always.sub(repl, n)
        elif m := generic(n):
            n = n[:m.start()] + ".*" + n[m.end():]
        return EXPERT.sub(".experts.#.", n)

    def layer_(n):
        m = always.search(n) or generic(n)
        e = EXPERT.search(n)
        return int(m.group(1)) if m else None, int(e.group(1)) if e else None

    return pattern_, layer_


# A unit in the layers scope: its pattern has a layer index (`.*.`) or a layer set (`.{0,2}.`).
LAYERS = re.compile(r"\.(\*|\{[\d,]*\})\.")


# Original-repo names for the standard ones (Llama/Mixtral convention: w1 = gate, w3 = up, w2 = down).
SYNONYMS = {"w1": "gate", "w3": "up", "w2": "down"}


def tokens(n):
    n = re.sub(r"\.\{[\d,]*\}\.", ".*.", n)  # a unit's label: the tokens of its pattern
    parts = set(re.split(r"[._*]", n)) - {"", "weight", "model", "layers", "proj"}
    return {SYNONYMS.get(t, t) for t in parts}


def similarity(a, b):
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / max(len(ta | tb), 1)


LATE_PAIRS = 5000  # resolve: joint assignments of two late points, at most
# resolve: assignments after the first coordinate descent (restart, pairs, other matchings), at most
SEARCH_BUDGET = 2000
AMBIGUOUS_OPTIONS = 240  # splits/fuses of a tensor that also has a same-shape counterpart: beyond, one-to-one only


class Matching:
    """How the reference's weights fill the agent's model, decided per unit so one decision covers
    every layer of it. A unit is a name pattern (layer index removed) with the layers it occurs in: one
    per pattern, unless the pattern's tensors differ in shape across layers (hybrid models: one name, a
    different layout per layer type), or its layers differ from the other side's (one side names a
    weight per layer type, the other shares one name), where it is split by layer set and labelled with
    it (`model.layers.{1,3}.attention.dense.weight`). Kinds of pairs, within the same scope (the layers,
    or the rest of the model), the same layer set and, when both sides have the same stacks of layers (HRM's
    H_module.layers / L_module.layers), the same stack: same name; one-to-one with the same shape; one
    reference tensor split into several of the agent's (fused q/k/v in one, separate in the other) or
    several fused into one. Where names don't settle it (same shapes, concatenation order), the options
    are choice points that `resolve` tries against the reference's outputs."""

    def __init__(self, ref_sd, agent_sd, renamed_stacks=False, refine=True):
        self.ref_sd, self.agent_sd = ref_sd, agent_sd
        # The agent's tensors before any assignment (agent_sd may be the live model's): what resolve's restart gives a
        # tensor it leaves unfilled.
        self.agent_init = {n: t.detach().clone() for n, t in agent_sd.items()}
        REPEATED.clear()
        REPEATED.update(repeated_lists(ref_sd) | repeated_lists(agent_sd))
        self.ref_p, self.agent_p = _units(_by_pattern(ref_sd)), _units(_by_pattern(agent_sd))
        self.fixed = {}  # agent unit -> ("one", [agent unit], [ref unit], None)
        self.points = []  # [(description, [option, ...])]; option = list of (kind, agent units, ref units, dim)
        self.leave_out = set()  # one-to-one points whose last option leaves an ambiguous tensor to its split/fuse
        self.declined = set()  # competing split/fuse points: declined on resolve's restart (a late point has them all)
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
        scope = lambda p: "layers" if LAYERS.search(p) else "top"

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
        # (A unit split by an unrelated same-shape tensor in other layers loses its splits/fuses: resolve's last
        # matching, when nothing else reaches the reference, skips this.)
        self.refined = bool(plan) and refine
        for g, u, parts in plan if refine else []:
            _split(g, u, parts)
        free_a, free_r = free()
        # Several stacks of layers with the same shapes (HRM: model.H_module.layers.*, model.L_module.layers.*):
        # when both sides have the same stacks, a stack's weights come from the same stack.
        stack = lambda p: p[:LAYERS.search(p).start()].rsplit(".", 1)[0]
        stacks = lambda g: {stack(p) for p in g if scope(p) == "layers"}
        same = stacks(self.agent_p) == stacks(self.ref_p)
        pairing = None if same else self._pair_stacks(stack, scope)
        # Stacks named differently on the two sides are paired only in the second matching resolve tries when the
        # first (stacks pooled, as before) can't reach the reference.
        self.renamed_stacks = pairing is not None and not renamed_stacks
        stack_of = {s: s for s in stacks(self.agent_p)} if same else pairing if renamed_stacks else None
        by_stack = len(stacks(self.agent_p)) > 1 and stack_of is not None
        deferred, ambiguous = [], set()  # split/fuse of a tensor that also has a same-shape counterpart
        deferred_any = []  # one point per tensor with competing splits/fuses: none, or any of them
        restart = {}  # point -> its option when resolve starts again with every option open
        for sc in ("layers", "top"):
            A = [p for p in free_a if scope(p) == sc]
            R = [p for p in free_r if scope(p) == sc]
            gA = {p: (self._layers(self.agent_p, p), stack_of[stack(p)] if by_stack and sc == "layers" else None)
                  for p in A}
            gR = {p: (self._layers(self.ref_p, p), stack(p) if by_stack and sc == "layers" else None) for p in R}
            # split / fuse: one tensor equal to several of the other's (same layer set and stack) concatenated
            # along one dim. A tensor with a same-shape counterpart there is one-to-one first; its splits/fuses
            # (at most AMBIGUOUS_OPTIONS options) come after every other point, with a one-to-one option that
            # leaves it out.
            concat, competing = [], []
            for big_side, small_side, kind in ((R, A, "split"), (A, R, "fuse")):
                big_p, small_p = (self.ref_p, self.agent_p) if kind == "split" else (self.agent_p, self.ref_p)
                g_big, g_small = (gR, gA) if kind == "split" else (gA, gR)
                for b in big_side:
                    bs = self._shape(big_p, b)
                    small = [x for x in small_side if g_small[x] == g_big[b] and _twins(b, x)]
                    # Parts on more layers than the big tensor (hybrid layer types; a unit split by layer set):
                    # candidates using one are kept for a late point (below).
                    wider = [x for x in small_side if g_small[x][1] == g_big[b][1] and g_small[x][0] > g_big[b][0]
                             and _twins(b, x)]
                    paired = any(self._shape(small_p, x) == bs for x in small)
                    found, found_wide = [], []
                    for d in range(len(bs)):
                        parts = [x for x in small + wider if len(self._shape(small_p, x)) == len(bs) and all(
                            self._shape(small_p, x)[i] == bs[i] for i in range(len(bs)) if i != d)]
                        for k in (2, 3, 4):
                            for sub in itertools.combinations(parts, k):
                                if sum(self._shape(small_p, x)[d] for x in sub) != bs[d]:
                                    continue
                                if set(sub) & set(wider):
                                    found_wide += [[(kind, [b] if kind == "fuse" else list(o), list(o) if kind == "fuse"
                                                     else [b], d)] for o in itertools.permutations(sub)]
                                    continue
                                orders = sorted(itertools.permutations(sub), key=lambda o: [str(x) for x in o])
                                opts = [[(kind, [b] if kind == "fuse" else list(o), list(o) if kind == "fuse" else [b], d)]
                                        for o in orders]
                                found.append((f"{kind} {b} <-> {sub} dim {d}", opts))
                    if found_wide and len(found_wide) <= AMBIGUOUS_OPTIONS:
                        deferred_any.append((f"{kind} {b}: any of {len(found_wide)} with parts on more layers",
                                             [[]] + found_wide))
                        if paired:  # its one-to-one point gets an option that leaves it out
                            ambiguous.add(("r" if kind == "split" else "a", b))
                    if paired and found and sum(len(o) for _, o in found) <= AMBIGUOUS_OPTIONS:
                        deferred += found
                        ambiguous.add(("r" if kind == "split" else "a", b))
                    elif not paired:
                        if found and sum(len(o) for _, o in found) <= AMBIGUOUS_OPTIONS:
                            # Splits/fuses that can compete, for one tensor (tiny sizes that are multiples of each
                            # other) or for its parts: each gets a last option that declines, and one late point holds
                            # them all.
                            competing.append((len(concat), len(found), kind, b))
                            found = [(d, opts + [[]]) for d, opts in found]
                            deferred_any.append((f"{kind} {b}: any of {len(found)}",
                                                 [[]] + [o for _, opts in found for o in opts[:-1]]))
                        concat += found
            # one-to-one, by shape, layer set and stack: every assignment of such a group is an option (best names first)
            for shape in {self._shape(self.agent_p, p) for p in A}:
                sets = list(dict.fromkeys(gA[p] for p in A if self._shape(self.agent_p, p) == shape))
                for G in sets:
                    a = [p for p in A if self._shape(self.agent_p, p) == shape and gA[p] == G]
                    r = [p for p in R if self._shape(self.ref_p, p) == shape and gR[p] == G]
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
                    opts = [o[1] for o in opts[:120]]
                    if any(("a", x) in ambiguous for x in a) or any(("r", y) in ambiguous for y in r):
                        opts.append([q for q in opts[0] if ("a", q[1][0]) not in ambiguous and ("r", q[2][0]) not in ambiguous])
                        self.leave_out.add(len(self.points))
                    where = f" layers {_layer_set(G[0])}" if len(sets) > 1 else ""
                    where += f" in {G[1]}" if G[1] is not None and len(sets) > 1 else ""
                    self.points.append((f"{sc} {tuple(shape)}{where}", opts))
            for at, n, _, _ in competing:
                for i in range(len(self.points) + at, len(self.points) + at + n):
                    self.leave_out.add(i)
                    self.declined.add(i)
                    restart[i] = len(concat[i - len(self.points)][1]) - 1
            self.points += concat
        # After the others, each with a first option that does nothing: resolve only tries them (and the
        # leave-out options) when the rest can't reach the reference.
        self.n_regular = len(self.points)
        for i in range(len(deferred)):
            restart[self.n_regular + i] = 1
        self.points += [(d, [[]] + opts) for d, opts in deferred] + deferred_any
        self.restart = [restart.get(i, 0) for i in range(len(self.points))]
        # A competing tensor's chosen split/fuse (first option: none) takes its parts before any other point.
        first = range(len(self.points) - len(deferred_any), len(self.points))
        self.any_points = list(first)
        self.order = list(first) + [i for i in range(len(self.points)) if i not in first]

    def _pair_stacks(self, stack, scope):
        """Several stacks of layers named differently on the two sides (HRM's H_level.core / L_level.core vs
        H_module / L_module): pair them by structure (layer count, values per stack), and among stacks of the same
        structure by name similarity, then order. None (stacks pooled, as before) unless they pair one to one."""
        def structure(g):
            out = {}
            for u, inst in g.items():
                if scope(u) == "layers":
                    lay, numel = out.setdefault(stack(u), (set(), [0]))
                    for k, _, t in inst:
                        lay.add(_lay(k))
                        numel[0] += t.numel()
            return {s: (len(lay), numel[0]) for s, (lay, numel) in out.items()}
        sa, sr = structure(self.agent_p), structure(self.ref_p)
        if len(sa) < 2 or len(sa) != len(sr) or sorted(sa.values()) != sorted(sr.values()):
            return None
        out, left = {}, list(sr)
        for a in sa:
            cands = [r for r in left if sr[r] == sa[a]]
            r = max(cands, key=lambda r: (similarity(a, r), -left.index(r)))
            out[a] = r
            left.remove(r)
        return out

    @staticmethod
    def _shape(groups, p):
        return tuple(groups[p][0][2].shape)

    @staticmethod
    def _layers(groups, p):
        return frozenset(_lay(lay) for lay, _, _ in groups[p])

    @staticmethod
    def _pattern(groups, p):
        return pattern(groups[p][0][1])

    def state_dict(self, choice, repair=False):
        """Agent state dict for one option per choice point (conflicting options: first wins). With `repair` (resolve's
        restart on), a one-to-one pair whose reference tensor another option took goes to the free reference unit of
        its shape and layers with the closest name instead (a fuse claiming q leaves o for the agent's o_proj)."""
        pairs = list(self.fixed.values())
        skipped = []
        # A reference unit is taken on the agent units' layers (splits included: one reference tensor fills one
        # set of agent tensors), so a unit covering more layers than the agent's can fill each of its layer sets.
        taken_a, taken_r = set(), {}
        for k in getattr(self, "order", range(len(self.points))):
            opts, i = self.points[k][1], choice[k]
            for kind, ap, rp, d in opts[i]:
                lay = frozenset().union(*(self._layers(self.agent_p, a) for a in ap))
                if taken_a & set(ap) or any(taken_r.get(r, frozenset()) & lay for r in rp):
                    if kind == "one" and not taken_a & set(ap):
                        skipped.append(ap[0])
                    continue
                pairs.append((kind, ap, rp, d))
                taken_a |= set(ap)
                for r in rp:
                    taken_r[r] = taken_r.get(r, frozenset()) | lay
        fixed_r = {v[2][0] for v in self.fixed.values()}
        for a in skipped if repair else []:
            if a in taken_a:
                continue
            lay, shape = self._layers(self.agent_p, a), self._shape(self.agent_p, a)
            free = [r for r in self.ref_p if r not in fixed_r and self._shape(self.ref_p, r) == shape
                    and self._layers(self.ref_p, r) >= lay and not taken_r.get(r, frozenset()) & lay]
            if free:
                r = max(free, key=lambda r: similarity(a, r))
                pairs.append(("one", [a], [r], None))
                taken_a.add(a)
                taken_r[r] = taken_r.get(r, frozenset()) | lay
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


def _twins(a, b):
    """False when two names sit in different copies of a sub-block numbered inside a layer (longcat_flash's
    `self_attn.0` / `self_attn.1`): a split or fuse stays within one copy."""
    inner = lambda n: dict(re.findall(r"\.([A-Za-z_]\w*)\.(\d+)(?=\.)", n))
    x, y = inner(a), inner(b)
    return all(x[k] == y[k] for k in x.keys() & y.keys())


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
    return p.replace(".*.", f".{_layer_set(layers)}.", 1) if None not in layers else p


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


def resolve(model, matching, score_fn, good=TOL, budget=1500):
    """`_resolve` on `matching`; still above `good`, the same on other matchings, while one is needed: one that pairs
    stacks of layers named differently on the two sides by structure (Matching.renamed_stacks: HRM's H_level.core /
    L_level.core vs H_module / L_module), then one that also doesn't split units by layer set for a same-shape tensor
    in other layers (Matching.refined). The best stands; if it isn't `matching`'s, `matching` becomes that matching,
    in place, so the caller's choice indices refer to it. Returns (choice, assignments tried in all, reference unused,
    agent unfilled)."""
    extra = {"left": SEARCH_BUDGET}
    best, choice, tried, ref_unused, agent_unfilled, sd = _resolve(model, matching, score_fn, good, budget, extra)
    alts = [dict(renamed_stacks=True)] if getattr(matching, "renamed_stacks", False) else []
    if getattr(matching, "refined", False):
        alts.append(dict(renamed_stacks=bool(alts), refine=False))
    winner = matching
    for kw in alts:
        if best < good or extra["left"] <= 0:
            break
        alt = Matching(matching.ref_sd, matching.agent_init, **kw)
        alt.agent_sd = matching.agent_sd
        extra["all"] = True  # another matching: every assignment counts
        best2, choice2, tried2, ref_unused2, agent_unfilled2, sd2 = _resolve(model, alt, score_fn, good, budget, extra)
        tried += tried2
        if best2 < best:
            winner, best, choice, sd = alt, best2, choice2, sd2
            ref_unused, agent_unfilled = ref_unused2, agent_unfilled2
    if winner is not matching:
        matching.__dict__.update(winner.__dict__)
    if alts:
        model.load_state_dict(sd, strict=False)
    return choice, tried, ref_unused, agent_unfilled


def _resolve(model, matching, score_fn, good=TOL, budget=1500, extra=None):
    """Coordinate descent over the choice points: best-named options first, then each point's options
    in turn, keeping whichever gives the reference's logits most closely. Still above `good` after that:
    the same again from Matching.restart with the points and options kept for that case (Matching.n_regular,
    leave_out: splits/fuses of a tensor that also has a same-shape counterpart, the decline option of competing
    splits/fuses; two sweeps, so at most twice the options); then (options that only work together, e.g. the q/k
    projections permuted and the fused q/k/v convolution's order, a local minimum for one point at a time) each
    split/fuse point jointly with each other point, smallest pairs first, within `budget` assignments in all."""
    choice = [0] * len(matching.points)
    cache = {}
    n_regular = getattr(matching, "n_regular", len(matching.points))
    leave_out = getattr(matching, "leave_out", set())
    declined = getattr(matching, "declined", set())
    order = getattr(matching, "order", range(len(matching.points)))  # competing tensors' late points first

    extra = extra if extra is not None else {"left": SEARCH_BUDGET}

    def score(c):
        key = (best_full, *c)
        if key not in cache and (best_full or extra.get("all")):
            if extra["left"] <= 0:  # SEARCH_BUDGET spent: no more assignments beyond the first descent
                return float("inf")
            extra["left"] -= 1
        if key not in cache:
            sd, _, unfilled = matching.state_dict(c, repair=best_full)
            if best_full:  # from the restart on, a tensor left unfilled holds its initial value, not the last one's
                sd = {**{n: init[n] for n in unfilled if n in init}, **sd}
            model.load_state_dict(sd, strict=False)
            cache[key] = score_fn()
        return cache[key]

    def descend(full):
        nonlocal best, choice
        for _ in range(2):
            for i in order if full else range(len(matching.points)):
                opts = matching.points[i][1]
                if full and i in declined:
                    continue
                n = len(opts) if full else 1 if i >= n_regular else len(opts) - (i in leave_out)
                for j in range(n):
                    c = choice[:i] + [j] + choice[i + 1:]
                    s = score(c)
                    if s < best:
                        best, choice = s, c

    best_full = False
    init = matching.agent_init
    best = score(choice)
    descend(False)
    if best >= good and (n_regular < len(matching.points) or leave_out):
        # Again from the start, every point and option open and the deferred splits/fuses on their first real
        # option; the better of the two stands.
        best_full = True
        first = (best, choice)
        choice = list(getattr(matching, "restart", [0] * n_regular + [1] * (len(matching.points) - n_regular)))
        best = score(choice)
        descend(True)
        # Late points that only work together (two fused tensors competing for parts: olmo's att_proj [q;k;v] and
        # ff_proj [up;gate]): pairs of them jointly, their options using disjoint reference tensors, within
        # LATE_PAIRS assignments; then the descent again.
        late = getattr(matching, "any_points", [])
        spent = len(cache)
        size = lambda i: len(matching.points[i][1])
        for i, j in sorted(itertools.combinations(late, 2), key=lambda p: size(p[0]) * size(p[1])):
            if best < good:
                break
            oi, oj = matching.points[i][1], matching.points[j][1]
            if len(cache) - spent + len(oi) * len(oj) > LATE_PAIRS:
                continue
            base = choice
            for a, b in itertools.product(range(len(oi)), range(len(oj))):
                if {r for q in oi[a] for r in q[2]} & {r for q in oj[b] for r in q[2]}:
                    continue
                c = list(base)
                c[i], c[j] = a, b
                s_ = score(c)
                if s_ < best:
                    best, choice = s_, c
        if len(cache) > spent and best >= good:
            descend(True)
        if first[0] <= best:
            best, choice = first
    sizes = [1 if i in declined and best_full else len(opts) for i, (_, opts) in enumerate(matching.points)]
    concat = lambda i: any(q[0] != "one" for o in matching.points[i][1] for q in o)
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
    sd, ref_unused, agent_unfilled = matching.state_dict(choice, repair=best_full)
    if best_full:
        sd = {**{n: init[n] for n in agent_unfilled if n in init}, **sd}
    model.load_state_dict(sd, strict=False)
    return best, choice, len(cache), ref_unused, agent_unfilled, sd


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

    choice, tried, ref_unused, agent_unfilled = resolve(model, matching, logits_rel, good=tolerance(cfg))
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
    tol = tolerance(cfg)  # see TOL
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
