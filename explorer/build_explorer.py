"""Build the env explorer's data for one task: explorer/site/data.js (window.DATA), next to explorer/site/index.html.

  python explorer/build_explorer.py <model> [--trial <label>=<local trial dir> ...]

Reads tasks/<model>/ (prompt, tests, solution, environment) and the given trial dirs (Harbor trial outputs:
verifier/, agent/trajectory.json, result.json). Everything the page shows comes from these files.
"""

import argparse
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_LOG = 40_000
MAX_TOOL = 4_000

# Plain-language description of each verify.sh step (name -> (what it checks, why it matters)).
STEPS = {
    "modular_exists": ("The agent wrote `modular_<model>.py`.", "transformers adds models through a modular file that generates the modeling/config files."),
    "modular_conversion": ("Regenerating the modeling/config files from the modular file gives exactly the committed files.", "The generated files must not be hand-edited."),
    "ruff_check": ("`ruff check` (lint) passes on the repo.", "Repo style rule."),
    "ruff_format": ("`ruff format --check` passes.", "Repo style rule."),
    "sort_auto_mappings": ("The auto-class mappings are sorted.", "Repo check (`utils/sort_auto_mappings.py`)."),
    "doc_toc": ("The docs table of contents is valid.", "Repo check (`utils/check_doc_toc.py`)."),
    "copies": ("`# Copied from` blocks still match their source.", "Repo check (`utils/check_copies.py`)."),
    "dummies": ("The dummy objects for missing backends are up to date.", "Repo check (`utils/check_dummies.py`)."),
    "modeling_structure": ("The modeling file follows the library's structural rules (class layout, naming).", "Repo check (`utils/check_modeling_structure.py`)."),
    "inits": ("`__init__` files export consistently.", "Repo check (`utils/check_inits.py`)."),
    "pipeline_typing": ("Pipeline type hints are up to date.", "Repo check."),
    "config_docstrings": ("The config class has a proper docstring with a checkpoint link.", "Repo check."),
    "config_attributes": ("Every config attribute is used by the modeling code.", "Repo check; the most common failure (dead config fields)."),
    "doctest_list": ("The doctest list is consistent.", "Repo check."),
    "update_metadata": ("The model metadata table is up to date.", "Repo check."),
    "auto_mappings": ("The model is registered in the auto classes like the merged PR (AutoConfig, AutoModelForCausalLM...).", "Users load models through the Auto API."),
    "fidelity": ("Building the model from the REAL released config.json on the meta device gives the checkpoint's parameter count.", "Catches missing/extra modules (e.g. a forgotten layer type) that the shrunk config can't."),
    "other_models": ("Report only: the patch doesn't change other models beyond what the merged PR changed.", "Scope creep."),
    "regression": ("Tests of the models the patch touched (and any listed in env.json) still pass.", "Shared-code changes must not break other models."),
    "equivalence": ("THE core check: on a shrunk config with random weights, the agent's model gives the reference's log-probs (batch + left-padded batch) and greedy generations, with and without the cache.", "Correctness: the model computes what the original computes."),
    "review": ("Report only: mechanical stand-ins for what maintainers ask in review (inheritance, fused experts, conversion mapping, dead fields...), compared with the merged PR.", "Code quality signal, not graded."),
    "no_upstream_leak": ("The agent's logs show no fetching of the merged transformers implementation (GitHub, PyPI...).", "Cheating guard; a leak scores 0."),
}


def read(p, limit=None):
    try:
        t = open(p, errors="replace").read()
    except OSError:
        return None
    return t if limit is None or len(t) <= limit else t[:limit] + f"\n\n[... truncated, {len(t):,} chars total]"


def split_patch(text):
    """A unified diff -> [{path, added, removed, diff}]."""
    files = []
    for chunk in re.split(r"(?m)^(?=diff --git )", text or ""):
        if not chunk.startswith("diff --git"):
            continue
        m = re.match(r"diff --git a/(\S+) b/(\S+)", chunk)
        path = m.group(2) if m else "?"
        lines = chunk.splitlines()
        add = sum(1 for l in lines if l.startswith("+") and not l.startswith("+++"))
        rem = sum(1 for l in lines if l.startswith("-") and not l.startswith("---"))
        files.append({"path": path, "added": add, "removed": rem,
                      "diff": chunk if len(chunk) < 200_000 else chunk[:200_000] + "\n[... truncated]"})
    return files


def verify_steps(verify_sh):
    """Ordered (name, graded) steps from verify.sh: `run <name> ...` is graded, `info <name> ...` report-only."""
    out, seen = [], set()
    for m in re.finditer(r"(?m)^\s*(run|info)\s+([a-z_]+)\s", verify_sh):
        kind, name = m.groups()
        if name in seen:
            continue
        seen.add(name)
        out.append({"name": name, "graded": kind == "run", "what": STEPS.get(name, ("", ""))[0],
                    "why": STEPS.get(name, ("", ""))[1]})
    # repo checks come from env.json repo_checks via a loop
    return out


def with_repo_checks(steps, repo_checks):
    """verify.sh runs env.json's repo_checks in a loop right after modular_conversion: list them as their own steps."""
    rc = [{"name": n, "graded": True, "what": STEPS.get(n, ("", ""))[0], "why": STEPS.get(n, ("", ""))[1], "cmd": c}
          for n, c in repo_checks.items()]
    i = next((k + 1 for k, s in enumerate(steps) if s["name"] == "modular_conversion"), 0)
    return steps[:i] + rc + steps[i:]


def prompt_sections(text, spec):
    """instruction.md -> [{title, body, source}] where source says which part of build.py/spec produced it."""
    parts = re.split(r"(?m)^## ", text)
    secs = [{"title": "Task", "body": parts[0], "source": "template: model name, class, model_type from the spec"}]
    src = {
        "What you start from": "env-specific: the spec's `original.about` + the released config.json + the shared tenets",
        "Requirements": "shared template (same for every env, model name filled in)",
        "Check it against the original": "shared template",
        "Before you finish": "shared template + the leak rule + the grading paragraph (build.py `grading()`)",
    }
    for p in parts[1:]:
        title, _, body = p.partition("\n")
        secs.append({"title": title.strip(), "body": body, "source": src.get(title.strip(), "template")})
    return secs


def trajectory(path):
    try:
        t = json.load(open(path))
    except (OSError, ValueError):
        return None
    steps = []
    for s in t.get("steps", []):
        calls = []
        for c in s.get("tool_calls") or []:
            args = c.get("arguments")
            a = args.get("command") or args.get("path") or json.dumps(args) if isinstance(args, dict) else str(args)
            calls.append({"tool": c.get("function_name"), "args": (a or "")[:MAX_TOOL]})
        obs = s.get("observation") or {}
        results = []
        for r in (obs.get("results") or []) if isinstance(obs, dict) else []:
            c = r.get("content")
            c = c if isinstance(c, str) else json.dumps(c)
            results.append((c or "")[:MAX_TOOL])
        steps.append({"i": s.get("step_id"), "src": s.get("source"), "msg": (s.get("message") or "")[:6000],
                      "reasoning": (s.get("reasoning_content") or "")[:3000], "calls": calls, "results": results})
    return {"steps": steps, "metrics": t.get("final_metrics")}


def trial(label, d):
    v = os.path.join(d, "verifier")
    res = json.loads(read(os.path.join(d, "result.json")) or "{}")
    details = json.loads(read(os.path.join(v, "details.json")) or "{}")
    logs = {}
    for f in sorted(os.listdir(v)) if os.path.isdir(v) else []:
        if f.endswith(".log"):
            logs[f[:-4]] = read(os.path.join(v, f), MAX_LOG)
    def js(name):
        t = read(os.path.join(v, name))
        try:
            return json.loads(t) if t else None
        except ValueError:
            return None
    traj = trajectory(os.path.join(d, "agent", "trajectory.json"))
    tools = {}
    for s in (traj or {}).get("steps", []):
        for c in s["calls"]:
            tools[c["tool"]] = tools.get(c["tool"], 0) + 1
    ag = res.get("agent_execution") or {}
    return {"label": label, "reward": (read(os.path.join(v, "reward.txt")) or "").strip(),
            "agent": (res.get("agent_info") or {}).get("name"),
            "model": ((res.get("agent_info") or {}).get("model_info") or {}).get("name"),
            "agent_started": ag.get("started_at"), "agent_finished": ag.get("finished_at"),
            "tokens": res.get("agent_result"), "checks": details.get("checks", []),
            "passed": details.get("passed"), "total": details.get("total"),
            "equivalence": js("equivalence.json"), "review": js("review.json"), "logs": logs,
            "stdout": read(os.path.join(v, "test-stdout.txt"), MAX_LOG),
            "patch": split_patch(read(os.path.join(v, "agent.patch"))), "trajectory": traj, "tool_counts": tools}


def tree(d, limit=400):
    out = []
    for base, dirs, files in os.walk(d):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".git"))
        for f in sorted(files):
            p = os.path.join(base, f)
            out.append({"path": os.path.relpath(p, d), "size": os.path.getsize(p)})
            if len(out) >= limit:
                return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--trial", action="append", default=[], help="label=dir")
    a = ap.parse_args()
    m = a.model
    t = os.path.join(ROOT, "tasks", m)
    spec = json.load(open(os.path.join(ROOT, "models", f"{m}.json")))
    env = json.load(open(os.path.join(t, "tests", "env.json")))
    instruction = read(os.path.join(t, "instruction.md"))
    tiny = json.load(open(os.path.join(t, "tests", "tiny_config.json")))
    released = json.load(open(os.path.join(t, "tests", "config.json")))
    keys = sorted(set(tiny) | set(released))
    cfg_rows = [{"key": k, "released": released.get(k, None), "tiny": tiny.get(k, None),
                 "in_released": k in released, "in_tiny": k in tiny} for k in keys]
    tests_dir = os.path.join(t, "tests")
    test_files = {f: read(os.path.join(tests_dir, f), 120_000) for f in sorted(os.listdir(tests_dir))
                  if os.path.isfile(os.path.join(tests_dir, f)) and not f.endswith(".pyc")}
    data = {
        "model": m, "name": spec.get("name", m), "pr": spec.get("pr"), "level": spec.get("level"),
        "parent": spec.get("parent"), "merge": spec.get("merge"), "merged_at": spec.get("merged_at"),
        "torch": spec.get("torch"), "original": {k: v for k, v in spec.get("original", {}).items() if k != "about"},
        "about": spec.get("original", {}).get("about", ""), "checkpoint": spec.get("checkpoint"),
        "task_toml": read(os.path.join(t, "task.toml")), "instruction": instruction,
        "prompt_sections": prompt_sections(instruction, spec), "env": env, "cfg_rows": cfg_rows,
        "steps": with_repo_checks(verify_steps(read(os.path.join(tests_dir, "verify.sh"))),
                                  env.get("repo_checks", spec.get("repo_checks", {}))),
        "repo_checks": env.get("repo_checks", spec.get("repo_checks", {})),
        "dockerfile": read(os.path.join(t, "environment", "Dockerfile")),
        "original_tree": tree(os.path.join(t, "environment", "original")),
        "tools_tree": tree(os.path.join(t, "environment", "tools")),
        "reference": split_patch(read(os.path.join(tests_dir, "reference.patch"))),
        "reference_fix": read(os.path.join(ROOT, "models", m, "reference_fix.patch")) if spec.get("reference_fix") else None,
        "oracle": split_patch(read(os.path.join(t, "solution", "oracle.patch"))),
        "test_files": test_files,
        "trials": [trial(*x.split("=", 1)) for x in a.trial],
    }
    out = os.path.join(ROOT, "explorer", "site", "data.js")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write("window.DATA = " + json.dumps(data) + ";\n")
    print(out, f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
