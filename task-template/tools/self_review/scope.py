"""What the patch touches outside the new model (rubric: scope, shared_code_generic).

Adding a model should change the model's own files plus a few registration points. Everything else is a
shared-code change a maintainer will question: other models (including edits that check_copies or the modular
converter propagate), shared library code, repo tooling, and model-specific branches inside shared code.
"""

import os
import re

from common import Finding

TOOL = "scope"
# Registration points every model addition touches.
REGISTRATION = {
    "src/transformers/models/__init__.py",
    "docs/source/en/_toctree.yml",
    "src/transformers/__init__.py",
    "utils/not_doctested.txt",
    "utils/documentation_tests.txt",
    "src/transformers/conversion_mapping.py",  # per-model weight-rename entries
}


def model_names(ctx):
    """Identifiers that name this model: the directory name, its dashed form, and the class prefix."""
    names = {ctx.model, ctx.model.replace("_", "-")}
    modeling = ctx.read(f"{ctx.model_dir}/modeling_{ctx.model}.py") or ""
    m = re.search(r"class (\w+)PreTrainedModel\b", modeling)
    if m:
        names.add(m.group(1))
    cfg = ctx.released_config() or {}
    if cfg.get("model_type"):
        names.add(cfg["model_type"])
    return {n for n in names if len(n) > 2}


def hunks(ctx, path):
    """(added lines with their new line numbers, removed lines) of `path` against the starting commit."""
    diff = ctx.git("diff", "-U0", ctx.base, "--", path)
    added, removed, line = [], [], 0
    for d in diff.splitlines():
        m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", d)
        if m:
            line = int(m.group(1))
            continue
        if d.startswith("+") and not d.startswith("+++"):
            added.append((line, d[1:]))
            line += 1
        elif d.startswith("-") and not d.startswith("---"):
            removed.append(d[1:])
    return added, removed


def classify(ctx, path):
    own = (path.startswith(ctx.model_dir + "/") or path.startswith(f"tests/models/{ctx.model}/")
           or path == f"docs/source/en/model_doc/{ctx.model}.md")
    if own:
        return "own"
    if path in REGISTRATION or path.startswith("src/transformers/models/auto/"):
        return "registration"
    m = re.match(r"src/transformers/models/([^/]+)/", path)
    if m:
        # A model directory that doesn't exist at the starting commit is one this patch adds (e.g. a sibling).
        return "other_model" if ctx.at_base(f"src/transformers/models/{m.group(1)}/__init__.py") is not None else "new_model"
    if path.startswith("src/transformers/"):
        return "shared"
    if path.startswith("utils/"):
        return "tooling"
    if path.startswith("tests/"):
        return "shared_tests"
    if path.startswith("docs/"):
        return "docs"
    return "other"


def run(ctx):
    findings, names = [], model_names(ctx)
    name_re = re.compile("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)), re.I) if names else None
    others = {}
    stray = [p for p in ctx.changed_files() if "_temp_pattern__" in os.path.basename(p)]
    if stray:
        findings.append(Finding(
            TOOL, "stray_temp_files", ", ".join(stray[:6]) + (" ..." if len(stray) > 6 else ""),
            f"{len(stray)} temporary file(s) left by an interrupted utils/check_modular_conversion.py run",
            "delete them (they count as changes to other models). That script checks every model when run without "
            "--files and takes minutes: give it a long timeout, or pass --files <your modular file>"))
    for path in ctx.changed_files():
        if "_temp_pattern__" in os.path.basename(path):
            continue
        kind = classify(ctx, path)
        if kind in ("own", "new_model", "docs"):
            continue
        added, removed = hunks(ctx, path)
        if kind == "registration":
            if path.startswith("src/transformers/models/auto/"):
                # Entries of other models changed or removed in the auto mappings.
                foreign = [r for r in removed if r.strip() and not (name_re and name_re.search(r))]
                if foreign:
                    findings.append(Finding(
                        TOOL, "other_auto_entry_changed", path,
                        f"{len(foreign)} existing line(s) of other models changed or removed in the auto mappings",
                        "only add your model's entries; revert changes to other models' entries",
                        detail="\n".join("- " + r.strip() for r in foreign[:8])))
            continue
        if kind == "other_model":
            others.setdefault(path.split("/")[3], []).append((path, len(added), len(removed)))
            continue
        label = {"shared": "shared library code", "tooling": "repo tooling (utils/)",
                 "shared_tests": "shared test code", "other": "a file outside the library"}[kind]
        if kind == "tooling" and (path.startswith("utils/check_") or path == "pyproject.toml"):
            suggest = ("revert it: the grader runs the starting commit's check scripts, so editing a check (or adding "
                       "your model to one of its allowlists) never makes it pass. Fix what the check reports in your "
                       "model's files (e.g. remove config fields the model doesn't read); `self_review checks` "
                       "shows what the grader will see")
        else:
            suggest = ("keep it only if your model can't work without it, keep it generic and backward compatible, "
                       "and justify it in your final report; otherwise revert it")
        findings.append(Finding(TOOL, f"{kind}_changed", path, f"{label} changed: +{len(added)} -{len(removed)} lines",
                                suggest))
        if kind == "shared" and name_re:
            for line, text in added:
                if name_re.search(text) and not text.strip().startswith("#"):
                    findings.append(Finding(
                        TOOL, "model_specific_shared_code", f"{path}:{line}",
                        f"shared code names this model: `{text.strip()[:120]}`",
                        "make the shared change generic (a config attribute, a class flag or a hook every model can "
                        "use), or move the special case into your model's files"))
    for model, files in sorted(others.items()):
        lines = sum(a + r for _, a, r in files)
        findings.append(Finding(
            TOOL, "other_model_changed", f"src/transformers/models/{model}/",
            f"another model changed: {len(files)} file(s), {lines} lines "
            f"({', '.join(p.split('/')[-1] for p, _, _ in files)})",
            "don't refactor other models to fit yours. If this came from editing a parent class (check_copies or "
            "the modular converter propagate it), override in your own files instead; every changed model's tests "
            "are run",
            extra={"model": model}))
    return findings
