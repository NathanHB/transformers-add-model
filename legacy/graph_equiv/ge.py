"""Graph-equivalence harness: export a block, canonicalize its ATen graph, compare with candidates.

Used by the per-case scripts (case_*.py). A case supplies, for each class, a wrapper nn.Module with a
common positional signature (it calls the block the way that block's own model calls it) and the
example inputs. This module then
  1. maps weights from the new block onto each candidate by role and shape (`map_weights`),
  2. compares outputs numerically (`numeric`),
  3. exports each wrapper with torch.export, decomposes to core ATen, canonicalizes (`canon`) and
     compares graphs at three levels (`compare_graphs`): exact (same canonical sequence), isomorphic
     (same DAG up to node order), and an op-multiset similarity used for ranking.
"""

import hashlib
import json
from collections import Counter

import networkx as nx
import torch
from networkx.algorithms.isomorphism import DiGraphMatcher

# ---------------------------------------------------------------------------- weights


def _first_use_order(ep):
    """Parameter/buffer FQNs in order of first use in the exported graph (the 'role' of a weight)."""
    sig = ep.graph_signature
    ph2fqn = {**sig.inputs_to_parameters, **sig.inputs_to_buffers}
    order = []
    for node in ep.graph.nodes:
        if node.op != "call_function":
            continue
        for a in node.all_input_nodes:
            fqn = ph2fqn.get(a.name)
            if fqn is not None and fqn not in order:
                order.append(fqn)
    return order


def _norm_name(n):
    # role by name, model prefixes stripped: "self_attn.q_proj.weight" -> "q_proj.weight"
    parts = n.split(".")
    return ".".join(parts[-2:])


def map_weights(src_mod, dst_mod, src_ep, dst_ep):
    """Copy src weights into dst. Roles: normalized name if names agree, else first-use order + shape.

    Returns (mapping, how) where mapping is {dst_fqn: src_fqn}.
    """
    src = dict(src_mod.state_dict())
    dst = dict(dst_mod.state_dict())
    mapping, how = {}, "name"
    src_by_norm = {}
    for k in src:
        src_by_norm.setdefault(_norm_name(k), []).append(k)
    for k, v in dst.items():
        cands = [s for s in src_by_norm.get(_norm_name(k), []) if src[s].shape == v.shape]
        if len(cands) == 1:
            mapping[k] = cands[0]
    unmapped_dst = [k for k in dst if k not in mapping]
    if unmapped_dst:
        how = "name+first-use"
        used = set(mapping.values())
        src_order = [k for k in _first_use_order(src_ep) if k not in used]
        dst_order = [k for k in _first_use_order(dst_ep) if k in unmapped_dst]
        for k in dst_order:
            for s in src_order:
                if src[s].shape == dst[k].shape:
                    mapping[k] = s
                    src_order.remove(s)
                    break
    # weights never used in the graph (e.g. a dead pooler) are left at their init: they cannot matter
    with torch.no_grad():
        new_sd = {k: src[s].clone() for k, s in mapping.items()}
        dst_mod.load_state_dict(new_sd, strict=False)
    return mapping, how


def randomize(mod, seed=0):
    """Non-trivial weights (norm weights at 1 and zero biases would hide differences)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in sorted(mod.named_parameters()):
            p.copy_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.2 + (1.0 if p.ndim == 1 else 0.0))


# ---------------------------------------------------------------------------- numeric


def _flat(out):
    if isinstance(out, torch.Tensor):
        return [out]
    if isinstance(out, (tuple, list)):
        return [t for o in out for t in _flat(o)]
    if hasattr(out, "to_tuple"):
        return _flat(out.to_tuple())
    return []


def numeric(a, b, inputs):
    """Compare the first output tensor (the block output). Returns dict(bitwise, allclose, maxabs)."""
    with torch.no_grad():
        oa, ob = _flat(a(*inputs))[0], _flat(b(*inputs))[0]
    if oa.shape != ob.shape:
        return {"bitwise": False, "allclose": False, "maxabs": None, "note": f"shape {oa.shape} vs {ob.shape}"}
    d = (oa - ob).abs().max().item()
    return {"bitwise": bool(torch.equal(oa, ob)), "allclose": bool(torch.allclose(oa, ob, atol=1e-5, rtol=1e-4)), "maxabs": d}


# ---------------------------------------------------------------------------- export + canonical form

# ops that do not change values or only re-label memory
_DROP = {
    "aten.alias.default",
    "aten.clone.default",
    "aten.detach.default",
    "aten.lift_fresh_copy.default",
    "aten._assert_tensor_metadata.default",
    "aten.contiguous.default",
    "aten.dropout.default",  # eval mode: identity (p is a constant)
}
_VIEW = {
    "aten.view.default", "aten._unsafe_view.default", "aten.reshape.default", "aten.expand.default",
    "aten.unsqueeze.default", "aten.squeeze.dim", "aten.squeeze.dims", "aten.squeeze.default",
}
_SKIP_OPS = {"aten._assert_scalar.default", "aten.sym_constrain_range_for_size.default"}


def export(wrapper, inputs):
    wrapper.eval()
    ep = torch.export.export(wrapper, tuple(inputs), strict=False)
    return ep


def trace_real(fn, inputs, params):
    """Fallback when torch.export fails: run `fn(*inputs)` on real tensors under a TorchDispatchMode,
    log every ATen op, and rebuild an fx.GraphModule from the log for canon().

    Data-dependent values (.item(), nonzero sizes) are simply specialized to this run, as make_fx's
    real mode would, but without its refusal to read values out of traced tensors. `params` are the
    weights (become get_attr / 'param' leaves); other pre-existing tensors become constants.
    """
    import operator

    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_map

    g = torch.fx.Graph()
    root = torch.nn.Module()
    env, keep = {}, []
    for i, t in enumerate(inputs):
        node = g.placeholder(f"in{i}")
        node.meta["val"] = t
        env[id(t)] = node
    for i, p in enumerate(params):
        if id(p) not in env:
            root.register_buffer(f"p{i}", p.detach())
            env[id(p)] = g.get_attr(f"p{i}")

    def node_of(t):
        if id(t) not in env:  # tensor created outside the trace (buffer, cached rope table...)
            name = f"c{len(keep)}"
            root.register_buffer(name, t.detach())
            env[id(t)] = g.get_attr(name)
            keep.append(t)
        return env[id(t)]

    class Rec(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            if func in (torch.ops.aten._local_scalar_dense.default,):
                return out
            fa = tree_map(lambda x: node_of(x) if isinstance(x, torch.Tensor) else x, args)
            fk = tree_map(lambda x: node_of(x) if isinstance(x, torch.Tensor) else x, kwargs)
            node = g.call_function(func, tuple(fa), fk)
            node.meta["val"] = out
            keep.append(out)
            if isinstance(out, torch.Tensor):
                env[id(out)] = node
            elif isinstance(out, (tuple, list)):
                for k, t in enumerate(out):
                    if isinstance(t, torch.Tensor):
                        gi = g.call_function(operator.getitem, (node, k))
                        gi.meta["val"] = t
                        env[id(t)] = gi
            return out

    with torch.no_grad(), Rec():
        res = fn(*inputs)
    g.output((node_of(res),))
    return torch.fx.GraphModule(root, g)


def _const(x):
    if isinstance(x, float):
        return float(f"{x:.9g}")
    if isinstance(x, (torch.dtype, torch.device, torch.layout, torch.memory_format)):
        return str(x)
    if isinstance(x, (list, tuple)):
        return [_const(i) for i in x]
    return x


def canon(ep, decompose=True):
    """Canonical IR: list of nodes (op, args, shape) with args referencing earlier nodes by index.

    - Parameters/buffers become ('param', shape); user inputs ('input', k, shape); lifted tensor
      constants ('const', shape, hash of values). Names never appear.
    - Value-preserving no-ops are dropped; view/reshape/expand collapse into one 'view' per chain,
      consecutive permutes are composed; identity permutes/views vanish.
    - Dead code (including unused inputs) is removed.
    """
    if isinstance(ep, torch.fx.GraphModule):
        # make_fx fallback (real-tensor tracing): placeholders are the flat inputs, weights are get_attr
        gm = ep
        graph = gm.graph
        user_inputs = [n.name for n in graph.nodes if n.op == "placeholder"]
        params, consts = {}, {}
    else:
        if decompose:
            ep = ep.run_decompositions()
        gm, graph = None, ep.graph
        sig = ep.graph_signature
        user_inputs = list(sig.user_inputs)
        params = {**sig.inputs_to_parameters, **sig.inputs_to_buffers}
        consts = getattr(sig, "inputs_to_lifted_tensor_constants", {})
    nodes, env = [], {}

    def shape_of(n):
        v = n.meta.get("val")
        if isinstance(v, torch.Tensor):
            return [int(s) for s in v.shape]
        if isinstance(v, (tuple, list)):
            return [[int(s) for s in t.shape] if isinstance(t, torch.Tensor) else None for t in v]
        return None

    def ref(x):
        if isinstance(x, torch.fx.Node):
            return ("ref", env[x.name])
        if isinstance(x, (list, tuple)):
            return [ref(i) for i in x]
        return _const(x)

    def add(op, args, shape):
        nodes.append({"op": op, "args": args, "shape": shape})
        return len(nodes) - 1

    for n in graph.nodes:
        if n.op == "get_attr":
            t = getattr(gm, n.target)
            env[n.name] = add("param", [], [int(d) for d in t.shape] if isinstance(t, torch.Tensor) else None)
            continue
        if n.op == "placeholder":
            if n.name in params:
                env[n.name] = add("param", [], shape_of(n))
            elif n.name in consts:
                t = ep.constants[consts[n.name]]
                h = hashlib.sha1(t.detach().cpu().numpy().tobytes()).hexdigest()[:8]
                env[n.name] = add("const", [h], shape_of(n))
            else:
                # user input: positional index, or kwarg name for non-tensor placeholders
                k = user_inputs.index(n.name) if n.name in user_inputs else n.name
                env[n.name] = add("input", [k], shape_of(n))
        elif n.op == "call_function":
            op = str(n.target)
            if op in _SKIP_OPS:
                continue
            if op == "<built-in function getitem>":
                env[n.name] = add("getitem", [ref(n.args[0]), n.args[1]], shape_of(n))
                continue
            args = [ref(a) for a in n.args]
            kw = {k: ref(v) for k, v in sorted(n.kwargs.items())}
            if op in _DROP and n.args and isinstance(n.args[0], torch.fx.Node):
                env[n.name] = env[n.args[0].name]
                continue
            shape = shape_of(n)
            src = env[n.args[0].name] if n.args and isinstance(n.args[0], torch.fx.Node) else None
            if op in _VIEW:
                # collapse view chains; drop identity views
                while src is not None and nodes[src]["op"] == "view":
                    src = nodes[src]["args"][0][1]
                if src is not None and nodes[src]["shape"] == shape:
                    env[n.name] = src
                    continue
                env[n.name] = add("view", [("ref", src), shape], shape)
                continue
            if op in ("aten.permute.default", "aten.transpose.int", "aten.t.default"):
                rank = len(nodes[src]["shape"])
                if op == "aten.permute.default":
                    perm = [p % rank for p in n.args[1]]
                elif op == "aten.t.default":
                    perm = [1, 0]
                else:
                    d0, d1 = n.args[1] % rank, n.args[2] % rank
                    perm = list(range(rank))
                    perm[d0], perm[d1] = perm[d1], perm[d0]
                if nodes[src]["op"] == "permute":
                    inner = nodes[src]["args"][1]
                    perm = [inner[p] for p in perm]
                    src = nodes[src]["args"][0][1]
                if perm == list(range(rank)):
                    env[n.name] = src
                    continue
                env[n.name] = add("permute", [("ref", src), perm], shape)
                continue
            env[n.name] = add(op.replace("aten.", "").replace(".default", ""), args + ([kw] if kw else []), shape)
        elif n.op == "output":
            outs = [ref(a) for a in n.args[0]]
            add("output", outs, None)

    return _dce(nodes)


def _refs(x):
    if isinstance(x, tuple) and len(x) == 2 and x[0] == "ref":
        yield x[1]
    elif isinstance(x, (list, tuple)):
        for i in x:
            yield from _refs(i)
    elif isinstance(x, dict):
        for i in x.values():
            yield from _refs(i)


def _dce(nodes):
    live = {len(nodes) - 1}
    for i in range(len(nodes) - 1, -1, -1):
        if i in live:
            live.update(_refs(nodes[i]["args"]))
    # only the first output (the block's hidden states) counts: attn weights etc. are side outputs
    remap, out = {}, []

    def rr(x):
        if isinstance(x, tuple) and len(x) == 2 and x[0] == "ref":
            return ("ref", remap[x[1]])
        if isinstance(x, list):
            return [rr(i) for i in x]
        if isinstance(x, dict):
            return {k: rr(v) for k, v in x.items()}
        return x

    for i, n in enumerate(nodes):
        if i in live:
            remap[i] = len(out)
            out.append({"op": n["op"], "args": rr(n["args"]), "shape": n["shape"]})
    return out


def first_output_only(nodes):
    """Keep only the subgraph feeding the first output (the block's main output)."""
    outn = nodes[-1]
    first = outn["args"][0]
    nodes = nodes[:-1] + [{"op": "output", "args": [first], "shape": None}]
    return _dce(nodes)


def text(nodes):
    def fmt(x):
        if isinstance(x, tuple) and x[0] == "ref":
            return f"%{x[1]}"
        if isinstance(x, list):
            return "[" + ", ".join(fmt(i) for i in x) + "]"
        if isinstance(x, dict):
            return "{" + ", ".join(f"{k}={fmt(v)}" for k, v in x.items()) + "}"
        return repr(x)

    return "\n".join(f"%{i} = {n['op']}({', '.join(fmt(a) for a in n['args'])}) : {n['shape']}" for i, n in enumerate(nodes))


def digest(nodes):
    return hashlib.sha1(text(nodes).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------- normalization

# ops whose value commutes with a permutation of the non-last dims
_POINTWISE = {
    "pow.Tensor_Scalar", "pow.Tensor_Tensor", "add.Tensor", "sub.Tensor", "mul.Tensor", "div.Tensor", "rsqrt",
    "sqrt", "neg", "exp", "tanh", "sigmoid", "silu", "gelu", "relu", "abs", "erf", "reciprocal", "_to_copy",
    "add.Scalar", "mul.Scalar", "sub.Scalar", "div.Scalar", "rsub.Scalar", "log", "sin", "cos", "clamp",
}
_LASTDIM_REDUCE = {"mean.dim", "sum.dim_IntList", "amax", "var.correction"}


def _is_ref(x):
    return isinstance(x, tuple) and len(x) == 2 and x[0] == "ref"


def _map_refs(x, f):
    if _is_ref(x):
        return f(x[1])
    if isinstance(x, list):
        return [_map_refs(i, f) for i in x]
    if isinstance(x, dict):
        return {k: _map_refs(v, f) for k, v in x.items()}
    return x


def sink_permutes(nodes):
    """Move permutes that keep the last dim fixed below pointwise ops and last-dim reductions.

    `norm(x).transpose(1, 2)` and `norm(x.transpose(1, 2))` (RMSNorm over the head dim) then give the
    same graph. Shapes are recomputed for the moved ops.
    """
    out, remap = [], {}

    def emit(n):
        # compose permute chains / drop identity permutes as we go
        if n["op"] == "permute":
            src = n["args"][0][1]
            perm = n["args"][1]
            if out[src]["op"] == "permute":
                inner = out[src]["args"][1]
                perm = [inner[p] for p in perm]
                src = out[src]["args"][0][1]
            if perm == list(range(len(perm))):
                return src
            n = {"op": "permute", "args": [("ref", src), perm], "shape": n["shape"]}
        out.append(n)
        return len(out) - 1

    for i, n in enumerate(nodes):
        args = _map_refs(n["args"], lambda j: ("ref", remap[j]))
        n = {"op": n["op"], "args": args, "shape": n["shape"]}
        refs = list(_refs(args))
        # broadcasting: leading size-1 dims of an operand of a binary pointwise op are irrelevant
        if n["op"] in _POINTWISE and len(refs) >= 2:
            def strip(j):
                v = out[j]
                if v["op"] != "view" or not isinstance(v["shape"], list):
                    return ("ref", j)
                shp = list(v["shape"])
                while len(shp) > 1 and shp[0] == 1:
                    shp.pop(0)
                if shp == v["shape"]:
                    return ("ref", j)
                src = v["args"][0][1]
                if out[src]["shape"] == shp:
                    return ("ref", src)
                return ("ref", emit({"op": "view", "args": [("ref", src), shp], "shape": shp}))

            args = _map_refs(args, strip)
            n = {"op": n["op"], "args": args, "shape": n["shape"]}
            refs = list(_refs(args))
        # unary pointwise op on a pure layout op (view / unsqueeze / any permute): apply it first
        if n["op"] in _POINTWISE and len(refs) == 1 and out[refs[0]]["op"] in ("permute", "view"):
            lay = out[refs[0]]
            src = lay["args"][0][1]
            un_args = _map_refs(args, lambda j: ("ref", src))
            inner = emit({"op": n["op"], "args": un_args, "shape": out[src]["shape"]})
            new_lay = {"op": lay["op"], "args": [("ref", inner)] + lay["args"][1:], "shape": n["shape"]}
            if lay["op"] == "view" and out[inner]["op"] == "view":  # keep view chains collapsed
                new_lay["args"][0] = out[inner]["args"][0]
            remap[i] = emit(new_lay)
            continue
        perm = None
        if (n["op"] in _POINTWISE or n["op"] in _LASTDIM_REDUCE) and refs and isinstance(n["shape"], list) and n["shape"] and not isinstance(n["shape"][0], list):
            rank = len(n["shape"])
            perms = {tuple(out[j]["args"][1]) for j in refs if out[j]["op"] == "permute"}
            others = [j for j in refs if out[j]["op"] != "permute"]
            ok = len(perms) == 1
            if ok:
                perm = list(next(iter(perms)))
                ok = len(perm) == rank and perm[-1] == rank - 1
            if ok:
                # other operands must broadcast along the last dim only
                for j in others:
                    s = out[j]["shape"]
                    if not (isinstance(s, list) and (len(s) <= 1 or all(d == 1 for d in s[:-1]))):
                        ok = False
            if ok and n["op"] in _LASTDIM_REDUCE:
                dims = n["args"][1] if len(n["args"]) > 1 else None
                ok = isinstance(dims, list) and all(d % rank == rank - 1 for d in dims)
            if not ok:
                perm = None
        if perm is None:
            remap[i] = emit(n)
            continue
        inv = [0] * len(perm)
        for k, p in enumerate(perm):
            inv[p] = k
        un_args = _map_refs(args, lambda j: ("ref", out[j]["args"][0][1] if out[j]["op"] == "permute" else j))
        un_shape = [n["shape"][inv[d]] for d in range(len(perm))]
        inner = emit({"op": n["op"], "args": un_args, "shape": un_shape})
        remap[i] = emit({"op": "permute", "args": [("ref", inner), perm], "shape": n["shape"]})
    return _dce(out)


def canonical_order(nodes):
    """CSE + deterministic topological order (ties broken by a Merkle hash of the node's cone)."""
    sha = lambda s: hashlib.sha1(s.encode()).hexdigest()  # noqa: E731
    # Leaves (params, inputs, consts) carry no name, so two same-shape params (k_proj / v_proj) would
    # look alike. Give each leaf the hash of its downstream context (backward Merkle hash), and fall
    # back to export order only for truly symmetric leaves.
    users = {i: [] for i in range(len(nodes))}
    for i, n in enumerate(nodes):
        for pos, j in enumerate(_refs(n["args"])):
            users[j].append((i, pos))
    bh = [None] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1):
        bh[i] = sha(_label(nodes[i]) + "|" + ",".join(sorted(f"{bh[u]}@{p}" for u, p in users[i])))
    h, seen = [], Counter()
    for i, n in enumerate(nodes):
        lab = _label(n)
        if n["op"] in ("param", "input", "const"):
            key = sha(lab + "|" + bh[i])
            seen[key] += 1
            h.append(sha(f"{key}#{seen[key]}"))
            continue
        ins = [h[j] for j in _refs(n["args"])]
        h.append(sha(lab + "|" + ",".join(ins)))
    # CSE: identical cone hash => same value (inputs are distinguished by their index in the label)
    first = {}
    rep = {}
    for i, hh in enumerate(h):
        rep[i] = first.setdefault(hh, i)
    keep = sorted(set(rep.values()))
    users = {i: [] for i in keep}  # rebuilt over the CSE'd graph
    indeg = {i: 0 for i in keep}
    for i in keep:
        for j in set(rep[j] for j in _refs(nodes[i]["args"])):
            users[j].append(i)
            indeg[i] += 1
    import heapq

    ready = [(h[i], i) for i in keep if indeg[i] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        _, i = heapq.heappop(ready)
        order.append(i)
        for u in users[i]:
            indeg[u] -= 1
            if indeg[u] == 0:
                heapq.heappush(ready, (h[u], u))
    pos = {i: k for k, i in enumerate(order)}
    out = []
    for i in order:
        n = nodes[i]
        out.append({"op": n["op"], "args": _map_refs(n["args"], lambda j: ("ref", pos[rep[j]])), "shape": n["shape"]})
    # keep 'output' last
    oi = next(k for k, n in enumerate(out) if n["op"] == "output")
    if oi != len(out) - 1:
        raise RuntimeError("output not last after ordering")
    return out


def normalize(nodes, max_iter=20):
    """sink_permutes to a fixed point, then CSE + canonical order."""
    prev = text(nodes)
    for _ in range(max_iter):
        nodes = sink_permutes(nodes)
        cur = text(nodes)
        if cur == prev:
            break
        prev = cur
    # symmetric leaves are numbered in the order they come in, so iterate the ordering to a fixed point
    prev = None
    for _ in range(5):
        nodes = canonical_order(nodes)
        cur = text(nodes)
        if cur == prev:
            break
        prev = cur
    return nodes


# ---------------------------------------------------------------------------- comparison


def _label(n):
    # node label without references (references become edges)
    def strip(x):
        if isinstance(x, tuple) and x[0] == "ref":
            return "#"
        if isinstance(x, list):
            return [strip(i) for i in x]
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items()}
        return x

    return json.dumps([n["op"], strip(n["args"]), n["shape"]], default=str)


def to_nx(nodes):
    g = nx.DiGraph()
    for i, n in enumerate(nodes):
        g.add_node(i, label=_label(n))
    for i, n in enumerate(nodes):
        for pos, j in enumerate(_refs(n["args"])):
            # edge label = argument position (sub vs rsub matter); parallel edges merged by position list
            if g.has_edge(j, i):
                g[j][i]["pos"] = g[j][i]["pos"] + (pos,)
            else:
                g.add_edge(j, i, pos=(pos,))
    return g


def isomorphic(a, b, timeout_nodes=400):
    if len(a) != len(b):
        return False
    ga, gb = to_nx(a), to_nx(b)
    if nx.weisfeiler_lehman_graph_hash(ga, node_attr="label") != nx.weisfeiler_lehman_graph_hash(gb, node_attr="label"):
        return False
    if len(a) > timeout_nodes:
        return "wl-only"
    m = DiGraphMatcher(ga, gb, node_match=lambda x, y: x["label"] == y["label"], edge_match=lambda x, y: x["pos"] == y["pos"])
    return m.is_isomorphic()


def op_counts(nodes):
    return Counter(n["op"] for n in nodes if n["op"] not in ("input", "output"))


def op_diff(a, b):
    ca, cb = op_counts(a), op_counts(b)
    only_a = ca - cb
    only_b = cb - ca
    l1 = sum(only_a.values()) + sum(only_b.values())
    sim = 1 - l1 / max(1, sum(ca.values()) + sum(cb.values()))
    return {"sim": round(sim, 4), "only_new": dict(only_a), "only_cand": dict(only_b)}


def wl_sim(a, b, iters=3):
    """Jaccard of WL subtree labels (multiset): structure-aware similarity for ranking."""
    ga, gb = to_nx(a), to_nx(b)
    ha = nx.weisfeiler_lehman_subgraph_hashes(ga, node_attr="label", iterations=iters)
    hb = nx.weisfeiler_lehman_subgraph_hashes(gb, node_attr="label", iterations=iters)
    ca = Counter(h for hs in ha.values() for h in hs)
    cb = Counter(h for hs in hb.values() for h in hs)
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    return round(inter / max(1, union), 4)


def compare_graphs(a, b):
    """raw_exact: same canonical sequence straight out of export (+ no-op/view cleanup).
    exact: same sequence after normalize() (permute sinking, CSE, canonical order).
    iso: normalized graphs isomorphic (a check on `exact`; differs only if ordering ties break badly).
    wl_sim / op sim: similarity of normalized graphs, used for ranking."""
    raw_exact = text(a) == text(b)
    na, nb = normalize(a), normalize(b)
    exact = text(na) == text(nb)
    iso = True if exact else isomorphic(na, nb)
    return {"raw_exact": raw_exact, "exact": exact, "iso": iso, "n_new": len(na), "n_cand": len(nb),
            "wl_sim": wl_sim(na, nb), **op_diff(na, nb)}
