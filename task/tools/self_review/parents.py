"""Reuse what exists (rubric: parent_choice, delta_only).

For every class the model's modular file defines (or its modeling file, without one): the existing classes of the
starting tree it could inherit, ranked by methods left to override, and findings:
  reimplements_existing  written from nn.Module (or bypassing its parent) although an existing class has exactly
                         the same methods: inherit it
  better_parent          another existing class needs fewer overrides than the declared parent
  copied_method          an override that is the parent's method with a small (or no) change
  inherits_in_name_only  subclasses a model class but bypasses its __init__ or overrides all its methods

Methods are compared as normalized ASTs (the modular converter's renaming, no docstrings/type hints, locals
renamed), so equal means "the converter would generate the same code". Computation that is equal but written
differently is not detected. The index of the starting tree is built once (~15 s) and cached in
$SELF_REVIEW_CACHE (default: .cache next to this tool, so an index prebuilt in the image survives; the
sandbox's /tmp is not the image's).
"""

import ast
import copy
import difflib
import hashlib
import io
import os
import pickle
import re
import subprocess
import sys
import tarfile
import textwrap
import time
import zlib

from common import Finding

TOOL = "parents"
CACHE_DIR = os.environ.get("SELF_REVIEW_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache"))
INDEX_VERSION = 3
SHARED = ("src/transformers/modeling_layers.py", "src/transformers/modeling_utils.py",
          "src/transformers/generation/utils.py")
SMALL_CHANGE = 10  # changed lines (about half the +/- diff lines) under which an override or a rewrite is a copy...
COPY_RATIO = 0.5  # ...or when the changed lines are at most this fraction of the parent method's length
DEEP = 80  # candidates per class that get full diffs

# ---------------------------------------------------------------------------------------------------------------
# Normalization (ported from the modular-parent-finder prototype, srcnorm.py)

PH = "P__"
NONCOMPUTING_DECORATORS = {
    "auto_docstring", "deprecate_kwarg", "can_return_tuple", "check_model_inputs", "use_kernel_forward_from_hub",
    "use_kernel_func_from_hub", "use_kernelized_func", "add_start_docstrings", "add_start_docstrings_to_model_forward",
    "replace_return_docstrings", "add_code_sample_docstrings", "merge_with_config_defaults", "capture_outputs",
    "use_experts_implementation", "torch_compile_guard", "staticmethod", "classmethod", "no_grad", "torch.no_grad",
    "compile_compatible_method_lru_cache", "lru_cache", "wraps", "property",
}


def deco_name(d):
    if isinstance(d, ast.Call):
        d = d.func
    if isinstance(d, ast.Name):
        return d.id
    if isinstance(d, ast.Attribute):
        base = deco_name(d.value)
        return f"{base}.{d.attr}" if base else d.attr
    return ""


def model_prefix(tree):
    names = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    for n in names:
        if n.endswith("PreTrainedModel") and n != "PreTrainedModel":
            return n[: -len("PreTrainedModel")]
    if len(names) >= 2:
        p = names[0]
        for n in names[1:]:
            while p and not n.startswith(p):
                p = p[:-1]
        if p and len(p) >= 3:
            return p
    return None


class _Renamer(ast.NodeTransformer):
    def __init__(self, prefix):
        self.rx = re.compile(r"^" + re.escape(prefix) + r"(?=[A-Z_]|$)") if prefix else None

    def _r(self, s):
        return self.rx.sub(PH, s) if self.rx else s

    def visit_Name(self, node):
        node.id = self._r(node.id)
        return node

    def visit_Attribute(self, node):
        self.generic_visit(node)
        node.attr = self._r(node.attr)
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            node.value = self._r(node.value)
        return node

    def visit_ClassDef(self, node):
        node.name = self._r(node.name)
        self.generic_visit(node)
        return node


def _strip_doc(body):
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]
    return body or [ast.Pass()]


class _Cleaner(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.body = _strip_doc(node.body)
        node.returns = None
        node.type_comment = None
        node.decorator_list = [d for d in node.decorator_list if deco_name(d).split(".")[-1] not in NONCOMPUTING_DECORATORS
                               and deco_name(d) not in NONCOMPUTING_DECORATORS]
        for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs:
            a.annotation = None
        for a in (node.args.vararg, node.args.kwarg):
            if a is not None:
                a.annotation = None
        return node

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        load = ast.parse(ast.unparse(node.target), mode="eval").body
        return ast.copy_location(ast.Assign(targets=[node.target], value=ast.BinOp(left=load, op=node.op, right=node.value)), node)

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if ast.unparse(node.value) in ("torch.nn.functional", "nn.functional"):
            node.value = ast.Name(id="F", ctx=ast.Load())
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        named = sorted([k for k in node.keywords if k.arg is not None], key=lambda k: k.arg)
        node.keywords = named + [k for k in node.keywords if k.arg is None]
        return node

    def visit_AnnAssign(self, node):
        if node.value is None:
            return None
        self.generic_visit(node)  # normalize the value too (keyword order, F.x, ...)
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)

    def visit_Raise(self, node):
        self.generic_visit(node)
        if isinstance(node.exc, ast.Call):
            node.exc.args = [ast.Constant("<msg>") for _ in node.exc.args]
        return node

    def visit_Expr(self, node):
        v = node.value
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and isinstance(v.func.value, ast.Name) \
                and v.func.value.id in ("logger", "warnings"):
            return None
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            return None
        return self.generic_visit(node)

    def generic_visit(self, node):
        super().generic_visit(node)
        b = getattr(node, "body", None)
        if isinstance(b, list) and not b and not isinstance(node, ast.Module):
            node.body = [ast.Pass()]
        return node


def _inline_returns(body):
    out = []
    for st in body:
        for f in ("body", "orelse", "finalbody"):
            b = getattr(st, f, None)
            if isinstance(b, list) and b:
                setattr(st, f, _inline_returns(b))
        if (isinstance(st, ast.Return) and isinstance(st.value, ast.Name) and out and isinstance(out[-1], ast.Assign)
                and len(out[-1].targets) == 1 and isinstance(out[-1].targets[0], ast.Name)
                and out[-1].targets[0].id == st.value.id):
            prev = out.pop()
            st = ast.copy_location(ast.Return(value=prev.value), st)
        out.append(st)
    return out


def _names_in(node, ctx=None):
    return [n for n in ast.walk(node) if isinstance(n, ast.Name) and (ctx is None or isinstance(n.ctx, ctx))]


class _Subst(ast.NodeTransformer):
    def __init__(self, name, expr):
        self.name, self.expr = name, expr

    def visit_Name(self, node):
        if node.id == self.name and isinstance(node.ctx, ast.Load):
            return copy.deepcopy(self.expr)
        return node


def _inline_single_use(body):
    """Forward-substitute single-use temporaries, so `x = A; x = x.view(s)` and `x = A.view(s)` compare equal."""
    for st in body:
        for f in ("body", "orelse", "finalbody"):
            b = getattr(st, f, None)
            if isinstance(b, list) and b:
                setattr(st, f, _inline_single_use(b))
        for h in getattr(st, "handlers", []) or []:
            h.body = _inline_single_use(h.body)
    changed = True
    while changed:
        changed = False
        for i, st in enumerate(body):
            if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
                continue
            x = st.targets[0].id
            if x == "self":
                continue
            expr_names = {n.id for n in _names_in(st.value)}
            j = next((k for k in range(i + 1, len(body)) if any(n.id == x for n in _names_in(body[k]))), None)
            if j is None:
                continue
            between = {n.id for k in range(i + 1, j) for n in _names_in(body[k], ast.Store)}
            if between & (expr_names | {x}):
                continue
            tgt = body[j]
            if isinstance(tgt, (ast.For, ast.While, ast.If, ast.With, ast.Try, ast.FunctionDef)):
                continue
            if len([n for n in _names_in(tgt, ast.Load) if n.id == x]) != 1:
                continue
            rebinds = any(n.id == x for n in _names_in(tgt, ast.Store))
            later = any(n.id == x for k in range(j + 1, len(body)) for n in _names_in(body[k]))
            if later and not rebinds:
                continue
            body[j] = _Subst(x, st.value).visit(tgt)
            del body[i]
            changed = True
            break
    return body


def _locals(fn):
    args = {a.arg for a in fn.args.args + fn.args.kwonlyargs + fn.args.posonlyargs}
    args |= {a.arg for a in (fn.args.vararg, fn.args.kwarg) if a is not None}
    pos = {}
    for node in ast.walk(fn):
        name = None
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            name = node.id
        elif isinstance(node, ast.ExceptHandler) and node.name:
            name = node.name
        if name and name not in args:
            p = (node.lineno, node.col_offset)
            pos[name] = min(pos.get(name, p), p)
    return sorted(pos, key=pos.get)


class _Alpha(ast.NodeTransformer):
    def __init__(self, mapping):
        self.m = mapping

    def visit_Name(self, node):
        if node.id in self.m:
            node.id = self.m[node.id]
        return node

    def visit_ExceptHandler(self, node):
        self.generic_visit(node)
        if node.name in self.m:
            node.name = self.m[node.name]
        return node


def normalize_function(fn, prefix, inline=True):
    fn = _Cleaner().visit(copy.deepcopy(fn))
    fn.body = _inline_returns(fn.body)
    if inline:
        fn.body = _inline_single_use(fn.body)
    fn = _Renamer(prefix).visit(fn)
    fn = _Alpha({n: f"v{i}" for i, n in enumerate(_locals(fn))}).visit(fn)
    return ast.fix_missing_locations(fn)


def fhash(node):
    return hashlib.sha1(ast.dump(node, annotate_fields=False, include_attributes=False).encode()).hexdigest()[:16]


_TOK = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|\*\*|//|==|!=|<=|>=|->|[^\sA-Za-z_0-9]")


def shingles(src, n=4):
    toks = _TOK.findall(src)
    return {zlib.crc32("\x00".join(toks[i:i + n]).encode()) for i in range(max(1, len(toks) - n + 1))}


def method_rec(fn, prefix, source):
    nf = normalize_function(fn, prefix)
    src = ast.unparse(nf)
    seg = ast.get_source_segment(source, fn) or ast.unparse(fn)
    # the readable form (for diffs) is computed lazily from the original source: see display()
    return {"hash": fhash(nf), "src": src, "shingles": shingles(src),
            "refs": {n.id for n in ast.walk(nf) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)},
            "raw": textwrap.dedent(" " * fn.col_offset + seg) if fn.col_offset else seg, "prefix": prefix,
            "lineno": fn.lineno}


def display(rec):
    """Normalized, statement-preserving form of a method: what diffs are shown on."""
    if "display" not in rec:
        try:
            fn = ast.parse(rec["raw"]).body[0]
            d = ast.unparse(normalize_function(fn, rec["prefix"], inline=False))
        except SyntaxError:
            d = rec["src"]
        rec["display"] = d
    return rec["display"]


# ---------------------------------------------------------------------------------------------------------------
# Index of a tree

def parse_module(source, key, prefix=None):
    tree = ast.parse(source)
    if prefix is None and key.startswith("models."):
        prefix = model_prefix(tree)
    imports = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module
            k = None
            if node.level == 2 and mod.count(".") == 1:  # from ..llama.modeling_llama import X
                k = "models." + mod.split(".")[0]
            for a in node.names:
                imports[a.asname or a.name] = (k, a.name)
    funcs, classes = {}, {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs[node.name] = method_rec(node, prefix, source)
        elif isinstance(node, ast.ClassDef):
            methods, attrs = {}, {}
            for b in node.body:
                if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods[b.name] = method_rec(b, prefix, source)
                elif isinstance(b, (ast.Assign, ast.AnnAssign)):
                    s = _Renamer(prefix).visit(_Cleaner().visit(copy.deepcopy(b)) or ast.Pass())
                    if isinstance(s, ast.Pass):
                        continue
                    tgt = s.targets[0] if isinstance(s, ast.Assign) else s.target
                    if isinstance(tgt, ast.Name):
                        attrs[tgt.id] = {"hash": fhash(s)}
            classes[node.name] = {"bases": [ast.unparse(b) for b in node.bases], "methods": methods, "attrs": attrs,
                                  "lineno": node.lineno}
    return {"key": key, "prefix": prefix, "funcs": funcs, "classes": classes, "imports": imports}


def resolve(modules, keys=None):
    """Effective methods/attrs of each class (own first, then bases depth-first) for the modules in `keys`."""
    shared = {}
    for k, m in modules.items():
        if not k.startswith("models."):
            for cn in m["classes"]:
                shared.setdefault(cn, (k, cn))

    def lookup(mkey, name):
        m = modules[mkey]
        if name in m["classes"]:
            return (mkey, name)
        if name in m["imports"]:
            k, orig = m["imports"][name]
            if k in modules and orig in modules[k]["classes"]:
                return (k, orig)
        return shared.get(name.split(".")[-1])

    cache = {}

    def eff(mkey, cname, depth=0):
        if (mkey, cname) in cache:
            return cache[(mkey, cname)]
        c = modules[mkey]["classes"][cname]
        meths = {k: {**v, "origin": f"{mkey}:{cname}"} for k, v in c["methods"].items()}
        attrs = {k: {**v, "origin": f"{mkey}:{cname}"} for k, v in c["attrs"].items()}
        cache[(mkey, cname)] = (meths, attrs)
        if depth < 12:
            for b in c["bases"]:
                r = lookup(mkey, b)
                if r is None or r == (mkey, cname):
                    continue
                bm, ba = eff(*r, depth=depth + 1)
                for k, v in bm.items():
                    meths.setdefault(k, v)
                for k, v in ba.items():
                    attrs.setdefault(k, v)
        return meths, attrs

    for mkey in keys or list(modules):
        for cname, c in modules[mkey]["classes"].items():
            c["eff_methods"], c["eff_attrs"] = eff(mkey, cname)


def module_key(path):
    m = re.match(r"src/transformers/models/([^/]+)/(modeling_[^/]+)\.py$", path)
    if m:
        mt, fname = m.groups()
        return f"models.{mt}" + ("" if fname == f"modeling_{mt}" else "." + fname)
    if path in SHARED or path.startswith("src/transformers/integrations/"):
        return path[len("src/transformers/"):-3].replace("/", ".")
    return None


def build_index(ctx, exclude):
    """Modules of the starting tree, read in one `git archive` of the base commit (the agent's edits to other
    models don't count: those are what we compare against)."""
    specs = [":(glob)src/transformers/models/*/modeling_*.py", ":(glob)src/transformers/integrations/*.py", *SHARED]
    data = subprocess.run(["git", "-C", ctx.repo, "archive", "--format=tar", ctx.base, "--", *specs],
                          capture_output=True).stdout
    modules = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for mem in tar.getmembers():
            key = module_key(mem.name) if mem.isfile() else None
            if key is None or key == f"models.{exclude}" or key.startswith(f"models.{exclude}."):
                continue
            try:
                modules[key] = parse_module(tar.extractfile(mem).read().decode("utf-8", "replace"), key)
            except (SyntaxError, ValueError):
                continue
    resolve(modules)
    return modules


def load_index(ctx):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"index-v{INDEX_VERSION}-{ctx.base[:16]}-{ctx.model}.pkl")
    if os.path.isfile(path):
        try:
            return pickle.load(open(path, "rb"))
        except Exception:  # noqa: BLE001
            pass
    modules = build_index(ctx, ctx.model)
    tmp = path + f".{os.getpid()}"
    pickle.dump(modules, open(tmp, "wb"))
    os.replace(tmp, path)
    return modules


# ---------------------------------------------------------------------------------------------------------------
# Comparison (ported from suggest_parents.py)

def jacc(a, b):
    return len(a & b) / len(a | b) if a or b else 1.0


_LOCAL = re.compile(r"\bv\d+\b")


def diff_lines(a, b):
    """+/- lines between two normalized methods, ignoring the numbering of locals (one extra local renumbers all
    later ones)."""
    a, b = _LOCAL.sub("v", a), _LOCAL.sub("v", b)
    return sum(1 for line in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0)
               if line[:1] in "+-" and not line.startswith(("+++", "---")))


def udiff(a, b, fa, fb, n=1, limit=40):
    lines = list(difflib.unified_diff(a.splitlines(), b.splitlines(), fromfile=fa, tofile=fb, lineterm="", n=n))
    return "\n".join(lines[:limit] + ([f"... ({len(lines) - limit} more lines)"] if len(lines) > limit else []))


def own_methods(q, qkey, qname):
    return {k: v for k, v in q["eff_methods"].items() if v["origin"] == f"{qkey}:{qname}"}


def parent_methods(ckey, cname, c):
    # C's methods minus those it inherits from other classes of its own module: under modular renaming those
    # become the new model's own classes, not something inherited from C
    return {k: v for k, v in c["eff_methods"].items()
            if v["origin"] == f"{ckey}:{cname}" or not v["origin"].startswith(ckey + ":")}


def compare(qm, ckey, cname, c, detail=False):
    cm = parent_methods(ckey, cname, c)
    overrides, equal, sims = [], [], []
    for name, rec in qm.items():
        cr = cm.get(name)
        if cr is not None and cr["hash"] == rec["hash"]:
            equal.append(name)
            sims.append(1.0)
        else:
            overrides.append(name)
            sims.append(jacc(rec["shingles"], cr["shingles"]) if cr is not None else 0.0)
    res = {"cand": (ckey, cname), "overrides": overrides, "equal": equal,
           "sim": sum(sims) / len(sims) if sims else 0.0}
    if detail:
        res["diff_lines"] = sum(diff_lines(display(cm[n]), display(qm[n])) if n in cm else qm[n]["src"].count("\n") + 1
                                for n in overrides)
        res["extra"] = sorted(n for n, cr in cm.items() if n not in qm and cr["origin"].startswith("models."))
    return res


def rank_key(r):
    return (len(r["overrides"]), r.get("diff_lines", 0), len(r.get("extra", [])), -r["sim"])


def cand_name(cand):
    return cand[1]


_LAST = re.compile(r"[A-Z][a-z0-9]*$")


def same_role(qname, qprefix, cname, cprefix):
    """Whether two classes play the same role: the last CamelCase word of their names, without the model prefix,
    is the same (RMSNorm ~ L2Norm, SparseMoeBlock ~ SparseMoeBlock; GroupedLinear !~ GeLU)."""
    qr = qname[len(qprefix):] if qprefix and qname.startswith(qprefix) else qname
    cr = cname[len(cprefix):] if cprefix and cname.startswith(cprefix) else cname
    a, b = _LAST.search(qr), _LAST.search(cr)
    return bool(a and b and a.group(0) == b.group(0))


def candidates(modules, qkey):
    return [(k, cn, c) for k, m in modules.items() if k.startswith("models.") and k != qkey
            and not k.startswith(qkey + ".") for cn, c in m["classes"].items()]


def is_copy(parent_src, dl):
    changed = dl / 2
    return changed <= SMALL_CHANGE or changed <= COPY_RATIO * (parent_src.count("\n") + 1)


def rank(modules, qm, cands, prefer=()):
    """Candidates by (methods to override, diff lines, extra methods, similarity); ties go to the model families
    the modular file already imports from, then alphabetical."""
    if not qm:
        return []
    rows = [compare(qm, ck, cn, c) for ck, cn, c in cands]
    rows.sort(key=lambda r: (len(r["overrides"]), -r["sim"]))
    by = {(ck, cn): c for ck, cn, c in cands}
    full = [compare(qm, *r["cand"], by[r["cand"]], detail=True) for r in rows[:DEEP]]
    full.sort(key=lambda r: (rank_key(r), r["cand"][0] not in prefer, r["cand"]))
    for r in full:
        r["tie"] = sum(rank_key(o) == rank_key(r) for o in full)
    return full


# ---------------------------------------------------------------------------------------------------------------
# The tool

def declared_parent(modules, mod, cls):
    """(module key, class name) of the first base a modular/modeling class declares, or ("", base) if it's not a
    model class (nn.Module, PreTrainedModel, ...)."""
    if not cls["bases"]:
        return None
    b = cls["bases"][0]
    k, orig = mod["imports"].get(b, (None, b))
    if k and k in modules and orig in modules[k]["classes"]:
        return (k, orig)
    return ("", b)


def bypasses_init(source, cls_lineno):
    """Whether the class's __init__ skips its declared parent's: `nn.Module.__init__(self)`,
    `SomePreTrainedModel.__init__(self, config)`, `super(Parent, self).__init__()`, ..."""
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.lineno == cls_lineno and node.bases:
            parent = ast.unparse(node.bases[0])
            for b in node.body:
                if isinstance(b, ast.FunctionDef) and b.name == "__init__":
                    for call in ast.walk(b):
                        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "__init__":
                            target = ast.unparse(call.func.value)
                            if target == "super()" or target == parent:
                                continue
                            if target.startswith("super(") or (call.args and ast.unparse(call.args[0]) == "self"):
                                return True
    return False


def run(ctx):
    t0 = time.time()
    modeling_path = f"{ctx.model_dir}/modeling_{ctx.model}.py"
    modular_path = f"{ctx.model_dir}/modular_{ctx.model}.py"
    modeling_src = ctx.read(modeling_path)
    if modeling_src is None:
        return [Finding(TOOL, "no_modeling_file", modeling_path, "no modeling file to analyze yet")]
    modules = load_index(ctx)
    qkey = f"models.{ctx.model}"
    try:
        modules[qkey] = parse_module(modeling_src, qkey)
    except SyntaxError as e:
        return [Finding(TOOL, "syntax_error", modeling_path, f"can't parse: {e}")]
    resolve(modules, [qkey])
    qmod = modules[qkey]
    # Which classes the agent wrote, and what they declare: the modular file if there is one.
    modular_src = ctx.read(modular_path)
    if modular_src:
        try:
            mmod = parse_module(modular_src, qkey + "#modular", prefix=qmod["prefix"])
        except SyntaxError as e:
            return [Finding(TOOL, "syntax_error", modular_path, f"can't parse: {e}")]
        src_path, src_text, written = modular_path, modular_src, mmod
    else:
        src_path, src_text, written = modeling_path, modeling_src, qmod
    cands = candidates(modules, qkey)
    findings = []
    for qname, wcls in written["classes"].items():
        q = qmod["classes"].get(qname)
        if q is None:
            continue
        qm = own_methods(q, qkey, qname)
        if not qm:
            continue
        where = f"{src_path}:{wcls['lineno']}"
        prefer = {k for k, _ in written["imports"].values() if k}
        rows = rank(modules, qm, cands, prefer)
        if not rows:
            continue
        best = rows[0]
        ties = [cand_name(r["cand"]) for r in rows if rank_key(r) == rank_key(best)][:5]
        decl = declared_parent(modules, written, wcls)
        n = len(qm)
        is_model_parent = bool(decl and decl[0])
        bypass = bypasses_init(src_text, wcls["lineno"]) if modular_src else False

        def best_text():
            over = ", ".join(best["overrides"]) or "nothing"
            alts = f" (equally good: {', '.join(t for t in ties[1:])})" if len(ties) > 1 else ""
            return f"`class {qname}({cand_name(best['cand'])})`, overriding {over}{alts}"

        bc = modules[best["cand"][0]]["classes"][best["cand"][1]]
        bm = parent_methods(*best["cand"], bc)
        near = same_role(qname, qmod["prefix"], best["cand"][1], modules[best["cand"][0]]["prefix"]) and \
            best["diff_lines"] / 2 <= SMALL_CHANGE  # new methods count as changed lines
        if (not is_model_parent or bypass) and (not best["overrides"] or near):
            what = (f"all {n} methods are equal to {cand_name(best['cand'])}'s after the converter's renaming"
                    if not best["overrides"] else
                    f"it is {cand_name(best['cand'])} with about {(best['diff_lines'] + 1) // 2} changed line(s) in "
                    f"{', '.join(best['overrides'])}")
            findings.append(Finding(
                TOOL, "reimplements_existing", where,
                f"{qname} ({'bypasses ' + decl[1] if bypass and decl else 'written from ' + (decl[1] if decl else 'scratch')}): "
                + what,
                f"inherit it in the modular file: {best_text()}" + ("" if not best["overrides"] else
                                                                    ", and override only the lines that differ"),
                detail="\n".join(udiff(display(bm[m]), display(qm[m]), f"{cand_name(best['cand'])}.{m}", f"{qname}.{m}")
                                 if m in bm else f"+ new method {qname}.{m}" for m in best["overrides"][:3])))
        elif is_model_parent:
            ckey, cname = decl
            c = modules[ckey]["classes"][cname]
            mine = compare(qm, ckey, cname, c, detail=True)
            if len(best["overrides"]) < len(mine["overrides"]):
                findings.append(Finding(
                    TOOL, "better_parent", where,
                    f"{qname} inherits {cname} but overrides {len(mine['overrides'])}/{n} of its methods "
                    f"({', '.join(mine['overrides'])}); {cand_name(best['cand'])} leaves {len(best['overrides'])}",
                    f"consider {best_text()}"))
            # inherits in name only: bypasses the parent's __init__, or overrides every method the parent defines
            parent_own = [m for m, r in parent_methods(ckey, cname, c).items() if r["origin"] == f"{ckey}:{cname}"]
            overridden = [m for m in parent_own if m in wcls["methods"]]
            if bypass or (len(parent_own) >= 3 and len(overridden) == len(parent_own)):
                findings.append(Finding(
                    TOOL, "inherits_in_name_only", where,
                    f"{qname} subclasses {cname} but " + ("bypasses its __init__" if bypass else
                                                         f"overrides all {len(parent_own)} methods it defines"),
                    "inherit only if most of the parent applies; otherwise subclass what actually matches "
                    f"(best match: {best_text()}), and override only what differs, in your own file"))
            # copied methods: overrides that are the parent's method with a small or no change
            cm = parent_methods(ckey, cname, c)
            for mname, mrec in wcls["methods"].items():
                if mname not in cm:
                    continue
                a, b = display(cm[mname]), display(mrec)
                same = cm[mname]["hash"] == mrec["hash"]
                if mname == "__init__" and not same:
                    continue  # overriding __init__ is how a modular file changes submodules/attributes
                dl = 0 if same else diff_lines(a, b)
                if same or is_copy(a, dl):
                    mwhere = f"{src_path}:{mrec['lineno']}"
                    findings.append(Finding(
                        TOOL, "copied_method", mwhere,
                        f"{qname}.{mname} is {cname}.{mname} " + ("unchanged" if same else f"with about {(dl + 1) // 2} changed line(s)"),
                        "delete the override: the parent's method is inherited" if same else
                        "override less: keep the parent's method and move only the difference into a small method of "
                        "your own class (or a config value the parent already reads)",
                        detail="" if same else udiff(a, b, f"{cname}.{mname}", f"{qname}.{mname}")))
        elif best["overrides"] and len(best["equal"]) and len(best["overrides"]) < n:
            findings.append(Finding(
                TOOL, "better_parent", where,
                f"{qname} is written from {decl[1] if decl else 'scratch'}; {cand_name(best['cand'])} already has "
                f"{len(best['equal'])}/{n} of its methods",
                f"consider {best_text()}",
                detail="\n".join(udiff(display(parent_methods(*best["cand"], modules[best['cand'][0]]['classes'][best['cand'][1]])[m]),
                                       display(qm[m]), f"{cand_name(best['cand'])}.{m}", f"{qname}.{m}")
                                 for m in best["overrides"][:2] if m in parent_methods(*best["cand"], modules[best['cand'][0]]['classes'][best['cand'][1]]))))
    print(f"[parents] {len(written['classes'])} classes in {time.time() - t0:.1f}s", file=sys.stderr)
    return findings
