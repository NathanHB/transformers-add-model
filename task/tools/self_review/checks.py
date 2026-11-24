"""The graded checks, exactly as the grader runs them (rubric: everything that makes the reward 0).

The grader runs the repo checks with the starting commit's check scripts (utils/*.py, pyproject.toml), except
scripts the reference PR itself had to change. Editing a check script, or adding your model to one of its
allowlists, therefore never makes a graded check pass. This tool does the same: it swaps the starting commit's
scripts in, runs the checks, and restores your files. It also runs the auto-mappings check and the checkpoint
fidelity check (the released config.json through the public API must build a model with the checkpoint's
parameter count).

Shipped data (written by build.py into graded/ next to this file): env.json (repo_checks, own_utils, modular,
allowed mapping changes, checkpoint), config.json (the released config), and the grader's own check scripts.
"""

import json
import os
import signal
import subprocess
import sys

from common import Finding

TOOL = "checks"
HERE = os.path.dirname(os.path.abspath(__file__))
GRADED = os.path.join(HERE, "graded")

HINTS = {
    "config_attributes": "remove the listed fields from the config (a field the model never reads is dead), or make "
                         "the model use them if the original does. Don't add them to an allowlist in "
                         "utils/check_config_attributes.py: the grader runs the starting commit's version of it",
    "fidelity": "your model built from the released config.json doesn't have the checkpoint's parameter count: a "
                "module is missing, extra, or the wrong shape (compare your state_dict keys with the checkpoint's "
                "weight names in the original repo's *.safetensors.index.json, after your conversion mapping)",
    "auto_mappings": "an existing model's auto-mapping entry changed; only add your model's entries",
    "modular_conversion": "the generated files don't match what the modular file produces: re-run "
                          "utils/modular_model_converter.py on your modular file and don't hand-edit generated files",
}


def tail(text, n=12):
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return "\n".join(lines[-n:])


def swapped_scripts(ctx, own_utils):
    """{path: current contents or None (untracked)} for every check script that differs from the starting commit."""
    paths = set(ctx.git("ls-tree", "-r", "--name-only", ctx.base, "utils").split())
    paths = {p for p in paths if p.endswith(".py")} | {"pyproject.toml"}
    changed = set(ctx.git("diff", "--name-only", ctx.base, "--", "utils", "pyproject.toml").split())
    return {p: ctx.read(p) for p in sorted(paths & changed) if p not in own_utils}


def run_cmd(cmd, cwd, env=None, timeout=1200):
    try:
        r = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, **(env or {})})
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return 1, f"timed out after {timeout}s"


def run(ctx):
    env_path = os.path.join(GRADED, "env.json")
    if not os.path.isfile(env_path):
        return []
    env = json.load(open(env_path))
    own_utils = set(env.get("own_utils", []))
    findings, results = [], []
    saved = swapped_scripts(ctx, own_utils)
    py_env = {"PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")}

    def restore():
        for path, text in saved.items():  # put the agent's own files back
            full = os.path.join(ctx.repo, path)
            if text is None:
                if os.path.exists(full):
                    os.remove(full)
            else:
                with open(full, "w") as f:
                    f.write(text)

    def on_signal(signum, frame):  # killed by a timeout: restore before exiting
        restore()
        sys.exit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, on_signal)
    try:
        for path in saved:  # the starting commit's versions, as the grader uses
            with open(os.path.join(ctx.repo, path), "w") as f:
                f.write(ctx.at_base(path))
        for name, cmd in env.get("repo_checks", {}).items():
            results.append((name, *run_cmd(cmd, ctx.repo, py_env)))
        modular = env.get("modular") or []
        if modular:
            conv = os.path.join(ctx.repo, "utils/check_modular_conversion.py")
            if "--check_all" in (open(conv).read() if os.path.isfile(conv) else ""):
                cmd = [sys.executable, "utils/check_modular_conversion.py", "--files", *modular, "--check_all",
                       "--num_workers", "1"]
                results.append(("modular_conversion", *run_cmd(cmd, ctx.repo, py_env)))
    finally:
        restore()
    results.append(("auto_mappings", *run_cmd(
        [sys.executable, os.path.join(GRADED, "auto_mappings_check.py"), ctx.repo, ctx.base, env_path], ctx.repo,
        py_env)))
    results.append(("fidelity", *run_cmd(
        [sys.executable, os.path.join(GRADED, "fidelity_check.py"), GRADED], ctx.repo,
        {**py_env, "PYTHONPATH": os.path.join(ctx.repo, "src")})))
    for name, rc, out in results:
        if rc != 0:
            findings.append(Finding(
                TOOL, "will_fail_grading", name, f"the graded check `{name}` fails as the grader runs it",
                HINTS.get(name, "fix what the check reports; the grader runs the starting commit's check scripts"),
                detail=tail(out)))
    if saved:
        findings.append(Finding(
            TOOL, "check_script_edited", ", ".join(saved),
            f"you changed {len(saved)} check script(s); the grader ignores those changes and runs the starting "
            "commit's versions (as this tool did)",
            "revert them, and fix what the checks report in your model's own files instead"))
    return findings
