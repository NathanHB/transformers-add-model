"""Build the v2 explainer Space: one static page that walks through what a v2 env is, file by file, and
what happened in the runs.

  python3 scripts/v2/build_explainer_space.py [out_dir]     -> <out_dir>/{README.md, index.html, data.json}

Reads the built tasks and specs of the transformers-add-model repo ($TASKS_REPO, default ~/repos/transformers-add-model:
tasks/<model>/, models/<model>.json) and data/v2/runs/*.json (run summaries, scripts/v2/build_run_summary.py).
The page is index.html (scripts/v2/explainer_space/index.html) reading data.json. Keep the Space private: it
contains the oracle patch and the hidden grader, and the agents' sandboxes can reach the Hub.
"""

import glob
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
TASKS_REPO = os.environ.get("TASKS_REPO", os.path.expanduser("~/repos/transformers-add-model"))
SKIP = (".png", ".jpg", ".pyc")
BIG = 200_000  # files above this are listed with their size only (tokenizers, weight indexes)

LEVELS = [
    {"level": 0, "model": "cohere2", "name": "Cohere2", "pr": 35224, "phase": 2,
     "source": "Hub repo (config, tokenizer, card). No reference code: the vendor wrote the transformers code.",
     "why": "Day-0 addition the maintainers barely had to review: what a clean PR looks like."},
    {"level": 1, "model": "glm_moe_dsa", "name": "GLM-5", "pr": 43858, "phase": 2,
     "source": "Hub repo (config, card). Built in the private new-model-addition-glm-5 fork (#1).",
     "why": "Day-0, a little more review: still a reference for clean PRs."},
    {"level": 2, "model": "minimax_m2", "name": "MiniMax-M2.5", "pr": 42028, "phase": 1,
     "source": "The whole Hub repo with its trust_remote_code modeling file, already close to transformers.",
     "why": "Remote code close enough: port it, register it, make it the transformers way."},
    {"level": 3, "model": "deepseek_v4", "name": "DeepSeek-V4", "pr": 45643, "phase": 1,
     "source": "The whole DeepSeek-V4-Flash Hub repo: inference/model.py with GPU kernels (tilelang).",
     "why": "Remote inference code far from transformers: kernels, custom caches, 123 review comments."},
    {"level": 4, "model": "blt", "name": "BLT", "pr": 38579, "phase": 1,
     "source": "A full clone of facebookresearch/blt.",
     "why": "A research repo: its own training framework and layout, 197 review comments."},
]

# What each file is for, shown next to it.
NOTES = {
    "instruction.md": "The prompt: everything the agent is told. Shown in full in the Prompt tab.",
    "task.toml": "Harbor config: 4h for the agent, 1h for the grader, 4 CPUs / 8 GB, no GPU.",
    "environment/Dockerfile": "The agent's machine: transformers at the PR's parent commit (editable, history dropped), the original code in /app/original, a separate venv for it in /opt/original/venv, and tools in /opt/tools.",
    "environment/original/": "The original implementation, whole (a Hub repo without its weights), next to our additions if any (e.g. CPU versions of GPU-only kernels). This is the agent's specification, and it can run it.",
    "environment/original/cpu_support/": "Ours, not the original's: CPU versions of DeepSeek's tilelang kernels (written from their source) and run_original.py, which runs DeepSeek's inference/model.py unchanged on CPU.",
    "environment/tools/model_debugging_utils.py": "A standalone copy of transformers' model debugger, which records every module's inputs and outputs in one forward pass.",
    "solution/oracle.patch": "The merged PR minus its tests. Applying it must score 1: that's how the grader is validated.",
    "solution/reference_fix.patch": "Fixes to the merged code where it disagrees with the released model (DeepSeek-V4: #45892, #45928). Part of the reference.",
    "solution/solve.sh": "Runs the oracle: applies oracle.patch (and the fix) in /app/transformers.",
    "tests/": "Hidden from the agent: the grader. It runs after the agent is done.",
    "tests/test.sh": "Harbor's entry point: runs verify.sh.",
    "tests/verify.sh": "The grader: runs every check, writes reward.txt (1 only if all graded checks pass) and details.json.",
    "tests/env.json": "Everything model-specific the grader needs: commits, modular file, repo checks, regression tests, leak patterns, the checkpoint's parameter totals, the auto-mapping changes the merged PR made.",
    "tests/grade.py": "Logprob equivalence: builds the reference and the agent's model with the same random weights, compares log-probabilities (padded too) and generations, and finds the first module that differs.",
    "tests/equivalence.py": "Weight matching: maps the reference's weights onto the agent's model by name and shape (fused/split tensors, per-expert vs fused experts), so its internal naming is free.",
    "tests/tiny_config.json": "The shrunk config both models are built from: same structure as the real one, tiny sizes.",
    "tests/config.json": "The real checkpoint's config.json: the agent's model must build from it with the checkpoint's (or the merged code's) parameter count.",
    "tests/fidelity_check.py": "Builds the real config on the meta device through the top-level transformers names and counts parameters.",
    "tests/auto_mappings_check.py": "Regression check: every model the auto classes resolved before still resolves to the same classes.",
    "tests/key_patterns.json": "The released checkpoint's weight names (indices as *): the review checks test that the model loads them.",
    "tests/reference.patch": "The merged code. The grader applies it to a fresh copy of the starting commit to build the reference.",
    "tests/reference_fix.patch": "Applied on top of the merged code to build the reference (see solution/).",
    "tests/review_checks.py": "Report-only: how much maintainer review the code would need (inheritance, experts layout, config defaults, dead fields...), compared with the merged PR.",
    "tests/leak_check.py": "Scores 0 if the agent fetched the merged implementation (GitHub, PyPI, a newer transformers install...).",
}

GRADING = [
    {"title": "Save the agent's work", "body": "`git diff` against the starting commit → agent.patch."},
    {"title": "Restore the check scripts", "body": "utils/ and pyproject.toml go back to the starting commit's versions, so editing a check doesn't help."},
    {"title": "Repo checks", "body": "The modular file exists and generates the modeling files; then the `make check-repo` checks the merged PR passes (ruff, copies, dummies, inits, config attributes, ...)."},
    {"title": "Fidelity", "body": "In a fresh process: the real config.json, unchanged, through `AutoConfig.for_model` and `from transformers import <Model>`, builds on the meta device with the checkpoint's parameter count."},
    {"title": "Build the reference", "body": "A fresh copy of the starting commit + the merged code. Build the tiny model, give every weight a seeded random value, record logits (plain and left-padded), greedy generation with and without cache, and a debugger trace."},
    {"title": "Run the agent's model", "body": "Same tiny config, the reference's weights mapped onto it by name and shape, same inputs."},
    {"title": "Compare", "body": "Log-probabilities within 1e-4 (padded positions excluded), same generated tokens with and without cache. The debugger traces show the first module that differs."},
    {"title": "Leak check", "body": "The agent's tool calls must not fetch the merged implementation."},
    {"title": "Reward", "body": "1 if every graded check passes, else 0. details.json lists each check."},
]

VALIDATION = {
    "deepseek_v4": [
        {"case": "No-op (agent does nothing)", "result": "reward 0 (15/19 checks), locally and on HF Jobs", "ok": True},
        {"case": "Oracle (the merged PR + reference fix)", "result": "reward 1 (19/19), locally and on HF Jobs", "ok": True},
        {"case": "DeepSeek's own inference code on CPU (cpu_support/) vs the reference", "result": "passes: max logprob diff 1.9e-6 on 2x300 tokens, every layer type", "ok": True},
        {"case": "The merged code without the reference fix", "result": "fails: logprob diff 2.0, argmax agreement 10%", "ok": True},
    ],
    "minimax_m2": [
        {"case": "No-op (agent does nothing)", "result": "reward 0 (14/18 checks), locally and on HF Jobs", "ok": True},
        {"case": "Oracle (the merged PR)", "result": "reward 1 (18/18); logprob diff 0.0, all modules match; locally and on HF Jobs", "ok": True},
        {"case": "The original remote code itself (transformers 4.57.1)", "result": "passes: max logprob diff 4e-6", "ok": True},
        {"case": "Original with attention scaling changed (0.5 → 0.45)", "result": "fails: logprob diff 3.3; first divergence layers.0.self_attn.o_proj", "ok": True},
    ],
}


def tree(env_dir):
    files = []
    for path in sorted(glob.glob(f"{env_dir}/**/*", recursive=True)):
        rel = os.path.relpath(path, env_dir)
        if "__pycache__" in rel or rel.endswith(SKIP) or os.path.isdir(path):
            continue
        files.append({"path": rel, "size": os.path.getsize(path)})
    return files


def content(path):
    if os.path.getsize(path) > BIG:
        return None
    try:
        return open(path, encoding="utf-8").read()
    except UnicodeDecodeError:
        return None


def metadata(m, task_dir):
    """What the env view shows under "Where it comes from": the spec, plus the PR's title/author from v1's metadata."""
    spec = json.load(open(os.path.join(TASKS_REPO, "models", f"{m}.json")))
    v1 = os.path.join(ROOT, "legacy", "envs", m, "metadata.json")
    v1 = json.load(open(v1)) if os.path.isfile(v1) else {}
    o = spec["original"]
    return {"pr": spec["pr"], "pr_url": f"https://github.com/huggingface/transformers/pull/{spec['pr']}",
            "title": v1.get("title", ""), "author": v1.get("author", ""), "merged_at": spec["merged_at"],
            "parent_commit": spec["parent"], "merge_commit": spec["merge"], "original": {"about": o["about"]},
            "hub": {"repo": o["hub"], "revision": o["revision"]} if "hub" in o else None,
            "shared_code_changed": v1.get("shared_code_changed", [])}


def build(out):
    os.makedirs(out, exist_ok=True)
    envs = {}
    for lv in LEVELS:
        m, d = lv["model"], os.path.join(TASKS_REPO, "tasks", lv["model"])
        if not os.path.isdir(d):
            continue
        files = tree(d)
        envs[m] = {"files": files, "contents": {f["path"]: content(os.path.join(d, f["path"])) for f in files},
                   "metadata": metadata(m, d), "validation": VALIDATION.get(m, [])}
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, "data", "v2", "runs", "*.json")))]
    json.dump({"levels": LEVELS, "envs": envs, "notes": NOTES, "grading": GRADING, "runs": runs},
              open(f"{out}/data.json", "w"))
    shutil.copy(os.path.join(HERE, "explainer_space", "index.html"), out)
    shutil.copy(os.path.join(HERE, "explainer_space", "README.md"), out)
    print(f"{out}: {len(envs)} envs, {len(runs)} runs, data.json {os.path.getsize(out + '/data.json') // 1024} KB")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "work", "explainer_space"))
