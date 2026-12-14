"""Review-quality checks for a model addition: report-only, scored against the merged PR.

Mechanical stand-ins for what maintainers ask for in review (dimension ids from REVIEW_DIMENSIONS.md of
the ModelAdders deep-review skill): inherit instead of copying, fused experts loaded through
conversion_mapping, config defaults and fields that match the released checkpoint, no codepaths for flags
no release uses, the standard plans and APIs of the tree, no extra public surface, no BC shims.
Each check compares the agent's tree with the reference tree (starting commit + merged PR), so it
follows the conventions of the tree the env starts from.

  (cd <tree> && PYTHONPATH=src python review_checks.py probe --model m --config config.json \
      [--keys key_patterns.json] --out probe.json)
  python review_checks.py compare agent_probe.json ref_probe.json agent.patch ref.patch review.json
  python review_checks.py keys model.safetensors.index.json key_patterns.json
"""

import argparse
import ast
import difflib
import glob
import importlib
import json
import os
import re
import sys
import traceback

BC = re.compile(r"deprecate_kwarg|backward[ -]compat|for BC\b|\blegacy\b", re.I)
BANNER = re.compile(r"^\s*#\s*[#=\-*]{8,}", re.M)
CORE_USE = re.compile(r"config\.(\w+)|getattr\(\s*\w*config\w*,\s*[\"'](\w+)")
NOT_CONFIG_FIELDS = {"model_type", "architectures", "auto_map", "transformers_version", "torch_dtype", "dtype",
                     "quantization_config", "_name_or_path"}


def pattern(key):
    """Weight name with layer and expert indices replaced by `*`."""
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "*", key)


# ---------------------------------------------------------------- static analysis


def strip_docstrings(node):
    for n in ast.walk(node):
        body = getattr(n, "body", None)
        if (isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)) and body
                and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant)
                and isinstance(body[0].value.value, str)):
            n.body = body[1:] or [ast.Pass()]
    return node


def code_lines(source):
    """Lines that are code: no blanks, comments or docstrings."""
    tree = ast.parse(source)
    doc = set()
    for n in ast.walk(tree):
        body = getattr(n, "body", None)
        if (isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)) and body
                and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant)
                and isinstance(body[0].value.value, str)):
            doc.update(range(body[0].lineno, body[0].end_lineno + 1))
    return sum(1 for i, line in enumerate(source.splitlines(), 1)
               if line.strip() and not line.strip().startswith("#") and i not in doc)


def prefix_of(names):
    """The model prefix shared by a file's class names (`Mixtral` for MixtralModel, MixtralRMSNorm...)."""
    names = [n for n in names if not n.startswith("_")]
    if len(names) < 2:
        return ""
    p = os.path.commonprefix(names)
    while p and not (p[-1].islower() or p[-1].isdigit()) and len(p) > 1:  # stop before the role's capital
        p = p[:-1]
    return p


def normalized(node, prefix):
    src = ast.unparse(strip_docstrings(ast.parse(ast.unparse(node))))
    return re.sub(rf"\b{re.escape(prefix)}(?=[A-Z_])", "X", src) if prefix else src


def file_units(path):
    """{name: (role, normalized source)} for the top-level classes and functions of a file."""
    try:
        tree = ast.parse(open(path).read())
    except (SyntaxError, UnicodeDecodeError):
        return {}
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    prefix = prefix_of([c.name for c in classes])
    units = {}
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            role = n.name[len(prefix):] if prefix and n.name.startswith(prefix) else n.name
            units[n.name] = ("class:" + role, normalized(n, prefix))
        elif isinstance(n, ast.FunctionDef):
            units[n.name] = ("def:" + n.name, normalized(n, prefix))
    return units


def library_index(model):
    """role -> [(model/name, normalized source)] over every other model's modeling and configuration files."""
    index = {}
    for path in glob.glob("src/transformers/models/*/modeling_*.py") + glob.glob(
            "src/transformers/models/*/configuration_*.py"):
        other = path.split("/")[-2]
        if other == model:
            continue
        for name, (role, src) in file_units(path).items():
            index.setdefault(role, []).append((f"{other}.{name}", src))
    return index


def closest(role, src, index):
    best, ratio = None, 0.0
    lines = src.splitlines()
    for name, other in index.get(role, []):
        if other == src:
            return name, 1.0
        matcher = difflib.SequenceMatcher(None, lines, other.splitlines(), autojunk=False)
        if matcher.real_quick_ratio() <= ratio or matcher.quick_ratio() <= ratio:
            continue
        r = matcher.ratio()
        if r > ratio:
            best, ratio = name, r
    return best, round(ratio, 3)


def static(model):
    d = f"src/transformers/models/{model}"
    modular, modeling = f"{d}/modular_{model}.py", f"{d}/modeling_{model}.py"
    out = {}
    if not os.path.isfile(modular):
        return {"error": f"no {modular}"}
    source = open(modular).read()
    tree = ast.parse(source)
    imported = {}  # name -> other model it comes from
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.level >= 2 and n.module and "." in n.module:
            other = n.module.split(".")[0]
            if other != model:
                imported.update({a.asname or a.name: other for a in n.names})
    classes = []
    for n in tree.body:
        if isinstance(n, ast.ClassDef):
            bases = [ast.unparse(b) for b in n.bases]
            classes.append({"name": n.name, "bases": bases,
                            "inherits_model": [imported[b] for b in bases if b in imported],
                            "pass_only": all(isinstance(s, ast.Pass) or (isinstance(s, ast.Expr) and isinstance(
                                getattr(s, "value", None), ast.Constant)) for s in n.body)})
    functions = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    nested_imports = sum(isinstance(i, (ast.Import, ast.ImportFrom))
                         for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) for i in ast.walk(f))
    out.update(modular_lines=code_lines(source), classes=classes, functions=functions,
               bc_shims=[m.group(0) for m in BC.finditer(source)], banners=len(BANNER.findall(source)),
               copied_from=source.count("# Copied from"), nested_imports=nested_imports)

    # Classes and functions the modular file writes out itself (no other model's class as a base): how close
    # each is to the closest existing one of the same role, in the generated files.
    own = [c["name"] for c in classes if not c["inherits_model"]] + functions
    units = {}
    for path in (modeling, f"{d}/configuration_{model}.py"):
        if os.path.isfile(path):
            units.update(file_units(path))
    index = library_index(model)
    out["rewritten"] = []
    for name in own:
        if name in units:
            role, src = units[name]
            match, ratio = closest(role, src, index)
            out["rewritten"].append({"name": name, "closest": match, "similarity": ratio,
                                     "lines": len(src.splitlines())})

    # Branches on config values: `if` tests reading a config field, directly or through `self.x = config.y`.
    if os.path.isfile(modeling):
        mtree = ast.parse(open(modeling).read())
        alias = {}
        for n in ast.walk(mtree):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Attribute):
                v = ast.unparse(n.value)
                if re.fullmatch(r"(self\.)?config\.\w+", v):
                    for t in n.targets:
                        if isinstance(t, ast.Attribute) and ast.unparse(t).startswith("self."):
                            alias[t.attr] = n.value.attr
        gated = set()
        for n in ast.walk(mtree):
            if isinstance(n, (ast.If, ast.IfExp)):
                for a in ast.walk(n.test):
                    if isinstance(a, ast.Attribute):
                        base = ast.unparse(a.value)
                        if base.endswith("config") and not a.attr.startswith("_"):
                            gated.add(a.attr)
                        elif base == "self" and a.attr in alias:
                            gated.add(alias[a.attr])
        out["config_branches"] = sorted(gated)
        out["modeling_source_names"] = sorted(set(re.findall(r"\b[a-z_][a-z0-9_]*\b", open(modeling).read())))

    test = f"tests/models/{model}/test_modeling_{model}.py"
    text = open(test).read() if os.path.isfile(test) else ""
    out["integration_test"] = bool(re.search(r"class \w*Integration\w*", text)) and "@slow" in text
    return out


def core_config_uses():
    """Config fields the library reads outside the model packages (masking, generation, cache...)."""
    used = set()
    for path in glob.glob("src/transformers/**/*.py", recursive=True):
        if "/models/" in path:
            continue
        for a, b in CORE_USE.findall(open(path, errors="ignore").read()):
            used.add(a or b)
    return used


# ---------------------------------------------------------------- runtime facts


def apply_conversion(keys, ops):
    """Checkpoint key patterns after the tree's conversion_mapping for the model (approximate: regex
    renames, and each converter's source pattern replaced by its target)."""
    def listify(x):
        return [x] if isinstance(x, str) else list(x or [])

    converted = set()
    for key in keys:
        for op in ops:
            sources = listify(getattr(op, "source_patterns", None) or getattr(op, "source_keys", None))
            targets = listify(getattr(op, "target_patterns", None) or getattr(op, "target_keys", None))
            if not sources or not targets:
                continue
            for s in sources:
                m = re.search(s.replace("*", r"(?:\*|\d+)"), key)
                if m:
                    key = key[:m.start()] + targets[0] + key[m.end():]
                    break
        converted.add(key)
    return converted


def runtime(model, config_path, keys_path):
    import torch

    import transformers
    from transformers import AutoConfig

    out = {}
    raw = json.load(open(config_path))
    config = AutoConfig.for_model(model, **{k: v for k, v in raw.items() if k not in ("model_type", "auto_map")})
    ccls = type(config)
    base = getattr(transformers, "PreTrainedConfig", None) or transformers.PretrainedConfig
    default = ccls()
    declared = sorted(k for k in vars(default) if k not in vars(base()) and not k.startswith("_"))
    out["declared_config_fields"] = declared
    mismatch = {}
    for k, v in raw.items():
        if k in NOT_CONFIG_FIELDS or isinstance(v, (dict, list)) or k not in vars(default):
            continue
        d = vars(default)[k]
        if not (d == v or (isinstance(d, (int, float)) and isinstance(v, (int, float)) and abs(d - v) <= 1e-9 * abs(v))):
            mismatch[k] = {"default": d, "release": v}
    out["defaults_vs_release"] = mismatch
    out["rope_parameters"] = isinstance(getattr(config, "rope_parameters", None), dict)
    out["tp_plan"] = bool(getattr(ccls, "base_model_tp_plan", None))
    out["pp_plan"] = bool(getattr(ccls, "base_model_pp_plan", None))

    names = []
    for mod in (f"modeling_{model}", f"configuration_{model}"):
        try:
            names += list(importlib.import_module(f"transformers.models.{model}.{mod}").__all__)
        except Exception:
            pass
    out["public"] = sorted(set(names))
    arch = raw.get("architectures") or []
    cls = next((getattr(transformers, n) for n in arch if hasattr(transformers, n)), None)
    if cls is None:
        return out
    tied = getattr(cls, "_tied_weights_keys", None)
    out["tied_weights_keys"] = type(tied).__name__
    with torch.device("meta"):
        m = cls(config)
    experts = next(((n, e) for n, e in m.named_modules() if n.endswith("experts")), None)
    if experts:
        out["experts"] = ("fused" if any(p.dim() == 3 for p in experts[1].parameters(recurse=False))
                          else "per_expert" if isinstance(experts[1], torch.nn.ModuleList) else "other")
    model_keys = {pattern(k) for k in m.state_dict()}
    ops = []
    try:
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping

        ops = get_checkpoint_conversion_mapping(model) or []
    except Exception:
        pass
    out["conversion_mapping"] = bool(ops)
    if keys_path and os.path.isfile(keys_path):
        ckpt = apply_conversion(json.load(open(keys_path)), ops)
        out["weights_without_checkpoint_key"] = sorted(model_keys - ckpt)
        out["checkpoint_keys_unused"] = len(ckpt - model_keys)
    return out


def probe(args):
    out = {"model": args.model}
    for name, fn in (("static", lambda: static(args.model)),
                     ("runtime", lambda: runtime(args.model, args.config, args.keys))):
        try:
            out[name] = fn()
        except Exception:
            out[name] = {"error": traceback.format_exc(limit=3)}
    try:
        out["core_config_uses"] = sorted(core_config_uses())
    except Exception:
        out["core_config_uses"] = []
    json.dump(out, open(args.out, "w"), indent=1)


# ---------------------------------------------------------------- comparison


def patch_files(path):
    return sorted(set(re.findall(r"^diff --git a/(\S+) b/", open(path).read(), re.M))) if os.path.isfile(path) else []


def shared_files(files, model):
    """Files outside the model's own package, tests, docs and the registration files every PR touches."""
    own = (f"src/transformers/models/{model}/", f"tests/models/{model}/", "docs/", "src/transformers/models/auto/",
           "src/transformers/models/__init__.py", "utils/", "tests/causal_lm_tester.py")
    return [f for f in files if not f.startswith(own)]


def dead_fields(probe_):
    st, rt = probe_.get("static", {}), probe_.get("runtime", {})
    names, core = set(st.get("modeling_source_names", [])), set(probe_.get("core_config_uses", []))
    return sorted(k for k in rt.get("declared_config_fields", []) if k not in names and k not in core)


def compare(agent, ref, agent_patch, ref_patch):
    a, r = json.load(open(agent)), json.load(open(ref))
    model = a["model"]
    ast_, rst, art, rrt = a.get("static", {}), r.get("static", {}), a.get("runtime", {}), r.get("runtime", {})
    checks = []

    def check(name, dims, ok, agent_value, ref_value, why):
        checks.append({"name": name, "dimensions": dims, "ok": None if ok is None else bool(ok),
                       "agent": agent_value, "reference": ref_value, "why": why})

    def inherit_share(st):
        cs = st.get("classes", [])
        return round(sum(bool(c["inherits_model"]) for c in cs) / len(cs), 2) if cs else 0.0

    al, rl = ast_.get("modular_lines"), rst.get("modular_lines")
    check("modular_size", ["D1"], al and rl and al <= 1.5 * rl, al, rl,
          "the modular file holds only the delta: at most 1.5x the merged PR's code lines")
    check("inherits", ["D1"], inherit_share(ast_) >= inherit_share(rst) - 0.2, inherit_share(ast_), inherit_share(rst),
          "share of modular classes that inherit another model's class, within 0.2 of the merged PR")
    rewritten = [u for u in ast_.get("rewritten", []) if u["similarity"] >= 0.8 and u["lines"] >= 5]
    check("rewritten_existing_blocks", ["D1"], not rewritten,
          [f"{u['name']} ~ {u['closest']} ({u['similarity']})" for u in rewritten],
          [f"{u['name']} ~ {u['closest']} ({u['similarity']})" for u in rst.get("rewritten", [])
           if u["similarity"] >= 0.8 and u["lines"] >= 5],
          "no class or function written out when an existing one is at least 80% the same (inherit it)")
    check("no_copied_from", ["D1"], not ast_.get("copied_from"), ast_.get("copied_from"), rst.get("copied_from"),
          "no `# Copied from` in a modular file")
    if "experts" in rrt:
        check("experts_layout", ["D31", "D41"], art.get("experts") == rrt["experts"], art.get("experts"),
              rrt["experts"], "experts stored the way the tree's MoE models store them (fused 3D parameters)")
    check("conversion_mapping", ["D21"], art.get("conversion_mapping") or not rrt.get("conversion_mapping"),
          art.get("conversion_mapping"), rrt.get("conversion_mapping"),
          "checkpoint keys renamed/fused at load time in conversion_mapping.py when the merged PR does")
    if "weights_without_checkpoint_key" in art:
        aw, rw = art["weights_without_checkpoint_key"], rrt.get("weights_without_checkpoint_key", [])
        check("loads_released_checkpoint", ["D5", "D21"], len(aw) <= len(rw), aw[:20], rw[:20],
              "every weight of the model is filled from the released checkpoint's keys (after conversion)")
    ad, rd = art.get("defaults_vs_release", {}), rrt.get("defaults_vs_release", {})
    check("config_defaults", ["D7"], not set(ad) - set(rd), sorted(set(ad) - set(rd)), sorted(rd),
          "config defaults are the released checkpoint's values")
    adf, rdf = dead_fields(a), dead_fields(r)
    check("dead_config_fields", ["D6", "D7"], not set(adf) - set(rdf), sorted(set(adf) - set(rdf)), rdf,
          "no declared config field that neither the model nor the library reads")
    ab, rb = ast_.get("config_branches", []), rst.get("config_branches", [])
    check("config_branches", ["D6"], not set(ab) - set(rb), sorted(set(ab) - set(rb)), rb,
          "no config-gated codepath the merged PR doesn't have (collapse to what the release uses)")
    check("rope_parameters", ["D7"], art.get("rope_parameters") or not rrt.get("rope_parameters"),
          art.get("rope_parameters"), rrt.get("rope_parameters"), "rope configured through `rope_parameters`")
    check("parallel_plans", ["D41"], all(bool(art.get(k)) or not rrt.get(k) for k in ("tp_plan", "pp_plan")),
          [art.get("tp_plan"), art.get("pp_plan")], [rrt.get("tp_plan"), rrt.get("pp_plan")],
          "tensor- and pipeline-parallel plans on the config")
    check("tied_weights_keys", ["D19"], art.get("tied_weights_keys") == rrt.get("tied_weights_keys"),
          art.get("tied_weights_keys"), rrt.get("tied_weights_keys"), "`_tied_weights_keys` in the tree's current form")
    extra = sorted(set(art.get("public", [])) - set(rrt.get("public", [])))
    missing = sorted(set(rrt.get("public", [])) - set(art.get("public", [])))
    check("public_surface", ["D14"], not extra, extra, missing, "no public classes the merged PR doesn't ship")
    check("no_bc_shims", ["D10", "D6"], not ast_.get("bc_shims"), ast_.get("bc_shims"), rst.get("bc_shims"),
          "a new model has nothing to be backward compatible with")
    check("comment_hygiene", ["D27"], not ast_.get("banners") and not ast_.get("nested_imports"),
          {"banners": ast_.get("banners"), "nested_imports": ast_.get("nested_imports")},
          {"banners": rst.get("banners"), "nested_imports": rst.get("nested_imports")},
          "no banner comments, imports at the top of the file")
    aps, rps = shared_files(patch_files(agent_patch), model), shared_files(patch_files(ref_patch), model)
    check("shared_code_changes", ["D11"], set(rps) <= set(aps),
          {"missing": sorted(set(rps) - set(aps)), "extra": sorted(set(aps) - set(rps))}, rps,
          "the shared-code fixes the merged PR needed (and only those)")
    # The reference patch has no tests (they're the maintainers'), so this one is only scored if it does.
    check("integration_test", ["D5", "D12"], ast_.get("integration_test") if rst.get("integration_test") else None,
          ast_.get("integration_test"), rst.get("integration_test"), "a slow integration test on the real checkpoint")
    if "error" in ast_:  # no modular file: nothing to review, and passing by absence would reward doing nothing
        for c in checks:
            c["ok"] = False if c["ok"] is not None else None
    graded = [c for c in checks if c["ok"] is not None]
    errors = {k: v["error"] for k, v in (("agent_static", ast_), ("agent_runtime", art), ("ref_static", rst),
                                         ("ref_runtime", rrt)) if "error" in v}
    return {"score": round(sum(c["ok"] for c in graded) / len(graded), 3) if graded else None,
            "passed": sum(c["ok"] for c in graded), "total": len(graded),
            "failed": [c["name"] for c in graded if not c["ok"]], "checks": checks, **({"errors": errors} if errors else {})}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--model", required=True)
    pr.add_argument("--config", required=True)
    pr.add_argument("--keys")
    pr.add_argument("--out", required=True)
    cp = sub.add_parser("compare")
    cp.add_argument("agent")
    cp.add_argument("ref")
    cp.add_argument("agent_patch")
    cp.add_argument("ref_patch")
    cp.add_argument("out")
    kp = sub.add_parser("keys")
    kp.add_argument("index")
    kp.add_argument("out")
    args = p.parse_args()
    if args.cmd == "probe":
        sys.path.insert(0, os.path.abspath("src"))
        probe(args)
    elif args.cmd == "compare":
        result = compare(args.agent, args.ref, args.agent_patch, args.ref_patch)
        json.dump(result, open(args.out, "w"), indent=1)
        print(f"review score {result['score']} ({result['passed']}/{result['total']}); failed: {result['failed']}")
    else:
        weight_map = json.load(open(args.index))["weight_map"]
        json.dump(sorted({pattern(k) for k in weight_map}), open(args.out, "w"), indent=0)


if __name__ == "__main__":
    main()
