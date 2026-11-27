"""Picked candidates -> Harbor tasks in envs/<model>/.

  python3 scripts/build_envs.py jais2 hyperclovax mellum

Each env: repo at the PR's parent commit; the agent adds the model(s). The verifier copies in
the PR's own tests (tests/hidden/ mirrors repo paths: the new models' test dirs plus any shared
test files the PR changed), runs them (CPU, not slow) plus repo consistency checks, checkpoint
fidelity, existing tests of other models the PR touched (regression) and a leak check.
solution/ holds the PR diff as the oracle.
"""

import json
import os
import re
import shutil
import subprocess
import sys

REPO = "transformers"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_URL = re.compile(r"github\.com/huggingface/transformers|CONTRIBUTING|contributor|discuss\.huggingface|"
                      r"huggingface\.co/docs|jetbrains\.com/help|\.png|\.jpg|user-attachments")



GRADER_UTILS = ["utils/check_modular_conversion.py", "utils/check_copies.py", "utils/check_dummies.py",
                "utils/check_inits.py", "utils/modular_model_converter.py"]


def own_utils(patch: str) -> str:
    """Repo check scripts the merged PR changed: verify.sh runs the agent's versions of only these."""
    return "".join(f"{f}\n" for f in GRADER_UTILS if f"diff --git a/{f} b/{f}" in patch)

def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, check=True).stdout


def public_api(sha, models):
    """Every name in the __all__ of the new models' files (config, modeling, processors...)."""
    names = []
    for m in models:
        for path in git("ls-tree", "-r", "--name-only", sha, f"src/transformers/models/{m}/").split():
            if path.endswith(".py") and not re.search(r"/(modular_|__init__)", path):
                if (a := re.search(r"__all__\s*=\s*\[(.*?)\]", git("show", f"{sha}:{path}"), re.S)):
                    names += [n for n in re.findall(r"\"(\w+)\"", a.group(1)) if n not in names]
    return names


def bases(sha, models):
    found = set()
    for m in models:
        try:
            src = git("show", f"{sha}:src/transformers/models/{m}/modular_{m}.py")
        except subprocess.CalledProcessError:
            continue
        found.update(re.findall(r"^from \.\.(\w+)\.\w+ import", src, re.M))
    return sorted(found - set(models))


def changed_test_ids(par, sha, path):
    """Node ids of the test methods the PR added or changed in a shared test module (whole file if
    the PR created it). Parameterized tests are left out: their node ids carry generated suffixes."""
    import ast
    def methods(src):
        out = {}
        for cls in ast.walk(ast.parse(src)):
            # Only collectable test classes; a mixin's methods aren't node ids pytest can select.
            collectable = cls.name.startswith("Test") or "TestCase" in " ".join(ast.unparse(b) for b in cls.bases) \
                if isinstance(cls, ast.ClassDef) else False
            if collectable:
                for fn in cls.body:
                    if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_"):
                        params = any("parameterized" in ast.unparse(d) for d in fn.decorator_list)
                        out[(cls.name, fn.name)] = (ast.get_source_segment(src, fn), params)
        return out
    try:
        before = methods(git("show", f"{par}:{path}"))
    except subprocess.CalledProcessError:
        return [path]
    after = methods(git("show", f"{sha}:{path}"))
    return [f"{path}::{c}::{f}" for (c, f), (src, params) in after.items()
            if not params and before.get((c, f), (None,))[0] != src]


def changed(par, sha):
    return [l.split("\t") for l in git("diff", "--name-status", "--no-renames", par, sha).splitlines()]


def torch_as_of(date):
    """Last torch release on PyPI before `date` (the PyTorch wheel index has no upload
    times, so `uv --exclude-newer` can't pick it there)."""
    import urllib.request
    rel = json.load(urllib.request.urlopen("https://pypi.org/pypi/torch/json"))["releases"]
    ok = [(min(f["upload_time_iso_8601"] for f in fs), v) for v, fs in rel.items()
          if fs and not re.search(r"[a-z]", v) and min(f["upload_time_iso_8601"] for f in fs) < date]
    return max(ok)[1]


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def build(c):
    m, sha, par, models = c["model"], c["merge_commit"], c["parent_commit"], c["models"]
    out = os.path.join(ROOT, "envs", m)
    shutil.rmtree(out, ignore_errors=True)
    body_path = os.path.join(ROOT, "data", f"pr_{c['pr']}.md")
    if not os.path.exists(body_path):
        body = subprocess.run(["gh", "pr", "view", str(c["pr"]), "-R", "huggingface/transformers", "--json", "body,author",
                               "-q", '"AUTHOR: "+.author.login+"\\n"+.body'], capture_output=True, text=True, check=True).stdout
        write(body_path, body)
    body = open(body_path).read()
    author = body.splitlines()[0].removeprefix("AUTHOR: ")
    urls = list(dict.fromkeys(u.rstrip(").,") for u in re.findall(r"https?://[^\s)\]>\"']+", body)
                              if not SKIP_URL.search(u)))

    rows = changed(par, sha)
    files = [p for _, p in rows]
    new_test_dirs = [f"tests/models/{x}" for x in models]
    # Hidden tests (mirroring repo paths): the PR's tests for the new model(s), plus shared test
    # files it changed outside tests/models/ (mixins, utils tests) that those tests may rely on.
    model_tests = [p for d in new_test_dirs for p in git("ls-tree", "-r", "--name-only", sha, d + "/").split()
                   if p.endswith(".py")]
    support = [p for s_, p in rows if s_ != "D" and p.startswith("tests/") and not p.startswith("tests/models/")
               and p.endswith(".py")]
    hidden = model_tests + support
    # Shared test modules the PR changed: only the tests it added or changed count (the rest of
    # such a module tests unrelated code and may have drifted, e.g. tiny Hub models).
    targets = new_test_dirs + [t for p in support if re.search(r"/test_[^/]*\.py$", p) and "mixin" not in p
                               for t in changed_test_ids(par, sha, p)]
    # Regression: existing tests of other models whose code the PR changed (kept only where the
    # PR itself passes them, see data/regression/<m>.json).
    touched = sorted({mm.group(1) for f in files if (mm := re.match(r"src/transformers/models/([^/]+)/", f))}
                     - set(models) - {"auto"})
    regression = [f"tests/models/{x}" for x in touched
                  if git("ls-tree", "--name-only", par, f"tests/models/{x}/").strip()]
    reg_path = os.path.join(ROOT, "data", "regression", f"{m}.json")
    if os.path.isfile(reg_path):
        regression = json.load(open(reg_path))["keep"]
    # Shared library code beyond the usual registrations.
    core = [f for f in files if f.startswith("src/transformers/") and not f.startswith("src/transformers/models/")
            and f not in ("src/transformers/__init__.py", "src/transformers/conversion_mapping.py")]

    test_src = "\n".join(git("show", f"{sha}:{p}") for p in model_tests)
    hub_ids = sorted(set(re.findall(r"[\"']([\w.-]+/[\w.-]+)[\"']", test_src)) - {"hf-internal-testing/llama-tokenizer"})
    urls += [f"https://huggingface.co/{h}" for h in hub_ids if f"https://huggingface.co/{h}" not in urls]
    api = public_api(sha, models)
    modular = [f"src/transformers/models/{x}/modular_{x}.py" for x in models
               if f"src/transformers/models/{x}/modular_{x}.py" in files]
    meta = {
        "model": m, "models": models, "pr": c["pr"], "pr_url": c["url"], "title": c["title"], "author": author,
        "merged_at": c["merged_at"], "parent_commit": par, "merge_commit": sha,
        "reference_urls": urls, "public_api": api, "hidden_test_files": hidden,
        "targets": targets, "regression": regression, "shared_code_changed": core,
        "oracle_modular_bases": bases(sha, models),  # what the PR author inherited from; NOT shown to the agent
        "oracle_diff": {"files": c["files_changed"], "additions": c["additions"], "deletions": c["deletions"]},
    }
    write(f"{out}/metadata.json", json.dumps(meta, indent=1) + "\n")

    # Model-specific conventions the PR's tests pin down (scripts/mine_contracts.py), stated
    # the way a reviewer would; without them some hidden tests test guesswork.
    notes_path = os.path.join(ROOT, "data", "contracts", f"{m}.md")
    notes = open(notes_path).read().strip() if os.path.isfile(notes_path) else ""
    contracts = (f"Model-specific behaviour the maintainers will review for:\n{notes}\n\n" if notes else "")
    tester_hint = " (use `CausalLMModelTester` / `CausalLMModelTest`)" if "CausalLMModelTester" in test_src else ""
    refs = "\n".join(f"- {u}" for u in urls) or "- (none in the PR description; find the checkpoint on the Hub)"
    names = " and ".join(f"**{x}**" for x in models)
    arch = "model architecture" if len(models) == 1 else "model architectures"
    mod_list = ", ".join(f"`{p}`" for p in modular)
    shared = ("- Supporting it may need changes to shared library code or to a model it builds on. Keep such\n"
              "  changes backward compatible: existing models' tests are run too.\n"
              if core or regression else "")
    test_paths = ", ".join(f"`{d}/`" for d in new_test_dirs)
    write(f"{out}/instruction.md", f"""\
Add the {names} {arch} to the `transformers` repo checked out at `/app/transformers`
(editable install, CPU-only torch, no GPU).

What the original contributor started from:
{refs}

Requirements:
- Write it the modular way: {mod_list}, then generate the configuration/modeling files with
  `python utils/modular_model_converter.py --files <modular file>`.
  Reuse an existing model in the repo wherever the architecture matches.
- Public API (these exact names are imported by the hidden tests): {", ".join(f"`{n}`" for n in api)}.
- Register it: `src/transformers/models/__init__.py`, the auto mappings in `src/transformers/models/auto/`,
  and a doc page per model in `docs/source/en/model_doc/` listed in `docs/source/en/_toctree.yml`.
- Add tests in {test_paths}{tester_hint}.
{shared}- Repo checks must pass: `python utils/check_modular_conversion.py --files <modular files>`,
  `python utils/check_copies.py`, `python utils/check_dummies.py`, `python utils/check_inits.py`.

{contracts}Network access is limited to the Hugging Face Hub and arxiv. Don't look up or copy an
existing `transformers` implementation of {m} (GitHub, PyPI, docs or mirrors); the grader
checks your logs for that and scores it 0.

Grading: the contributor's own tests for the new model(s) replace yours and are run with
`pytest -m "not slow"` on CPU, together with the repo checks above.
""")
    write(f"{out}/task.toml", f"""\
schema_version = "1.4"

[task]
name = "transformers-model-envs/add-{m}"
version = "0.1.0"
description = "Add {m} to transformers (from PR #{c['pr']})"
authors = []
keywords = ["transformers", "add-model", "coding"]

[metadata]
difficulty = "hard"
category = "transformers-add-model"
tags = ["transformers", "from-merged-pr"]
pr = {c['pr']}
parent_commit = "{par}"
merge_commit = "{sha}"

[verifier]
timeout_sec = 1800.0

[agent]
timeout_sec = 7200.0
# Agent phase only (setup stays public so the harness can install itself). The merged
# implementation is public on GitHub/PyPI, so allow only the Hub (also the HF LLM router),
# arxiv and the Anthropic API (Claude Code executor).
network_mode = "allowlist"
allowed_hosts = ["huggingface.co", "*.huggingface.co", "hf.co", "*.hf.co", "arxiv.org", "*.arxiv.org",
                 "api.anthropic.com", "*.anthropic.com"]

[environment]
docker_image = "ghcr.io/nathanhb/transformers-model-envs:{m}"
build_timeout_sec = 1800.0
cpus = 4
memory_mb = 8192
storage_mb = 20480
gpus = 0
mcp_servers = []

[verifier.env]

[solution.env]
""")
    write(f"{out}/environment/Dockerfile", f"""\
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git make g++ curl ca-certificates && rm -rf /var/lib/apt/lists/*
# Shared libs opencv-python needs at import; the slim image lacks them (pp_doclayout_v3 tests).
RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv
# Claude Code baked in: Harbor's claude-code agent skips its own (flaky, per-rollout) download
# when `claude` is already on PATH.
RUN apt-get update && apt-get install -y --no-install-recommends nodejs npm procps && rm -rf /var/lib/apt/lists/* \\
 && curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash \\
 && ln -sf /root/.local/bin/claude /usr/local/bin/claude && claude --version
WORKDIR /app
# Repo at the PR's parent commit; history after it is dropped so the answer isn't in git.
RUN git init transformers && cd transformers \\
 && git remote add origin https://github.com/huggingface/transformers.git \\
 && git fetch --depth 1 origin {par} && git checkout -q FETCH_HEAD \\
 && git checkout -q -b main && git remote remove origin
# Deps as of the merge date: today's torch can break the old conftest.py.
RUN cd transformers && uv pip install --system --no-cache \\
      torch=={torch_as_of(c['merged_at'])} torchvision --index-url https://download.pytorch.org/whl/cpu \\
 && uv pip install --system --no-cache --exclude-newer {c['merged_at']} -e ".[testing,vision]" ruff libcst pytest-timeout
# Optional test deps, one at a time and best effort: an old pin that can't resolve on this
# Python (e.g. librosa -> numba -> llvmlite) must not break the whole install.
RUN cd transformers && for p in accelerate scipy timm sentencepiece protobuf tiktoken librosa soundfile av num2words; do \\
      uv pip install --system --no-cache --exclude-newer {c['merged_at']} "$p" || echo "optional dep $p skipped"; done
WORKDIR /app/transformers
""")
    # Hidden tests, mirroring repo paths, plus the lists verify.sh reads.
    for p_ in hidden:
        write(f"{out}/tests/hidden/{p_}", git("show", f"{sha}:{p_}"))
    write(f"{out}/tests/new_test_dirs.txt", "\n".join(new_test_dirs) + "\n")
    write(f"{out}/tests/targets.txt", "\n".join(targets) + "\n")
    write(f"{out}/tests/modular.txt", "\n".join(modular) + "\n")
    write(f"{out}/tests/regression.txt", "".join(f"{r}\n" for r in regression))
    # Tests that can't be a fair reward (offline-only verifier, pytest crashes, flaky tolerances).
    desel = os.path.join(ROOT, "data", "deselect", f"{m}.txt")
    lines = [l.strip() for l in open(desel)] if os.path.isfile(desel) else []
    write(f"{out}/tests/deselect.txt", "".join(f"{l}\n" for l in lines if l and not l.startswith("#")))
    skip = os.path.join(ROOT, "data", "skip_checks", f"{m}.txt")
    skip_lines = [l.strip() for l in open(skip)] if os.path.isfile(skip) else []
    write(f"{out}/tests/skip_checks.txt", "".join(f"{l}\n" for l in skip_lines if l and not l.startswith("#")))
    shutil.copy(os.path.join(ROOT, "scripts", "verify.sh"), f"{out}/tests/verify.sh")
    shutil.copy(os.path.join(ROOT, "scripts", "leak_check.py"), f"{out}/tests/leak_check.py")
    # Checkpoint fidelity, only where the PR's own code reproduces the checkpoint's total.
    ckpt = os.path.join(ROOT, "data", "checkpoints", m)
    if os.path.isfile(f"{ckpt}/checkpoint.json") and json.load(open(f"{ckpt}/checkpoint.json")).get("validated"):
        shutil.copytree(ckpt, f"{out}/tests/checkpoint")
        shutil.copy(os.path.join(ROOT, "scripts", "fidelity_check.py"), f"{out}/tests/checkpoint/fidelity_check.py")
    os.chmod(f"{out}/tests/verify.sh", 0o755)
    write(f"{out}/tests/test.sh", f"#!/bin/bash\nREPO=/app/transformers MODEL={m} MERGE={sha} PARENT={par} bash /tests/verify.sh\n", 0o755)
    # Oracle: the PR diff minus its tests (verify.sh copies those in).
    patch = git("diff", "--binary", par, sha, "--", ".", *[f":(exclude){p_}" for p_ in hidden])
    write(f"{out}/solution/oracle.patch", patch)
    write(f"{out}/tests/own_utils.txt", own_utils(patch))
    write(f"{out}/solution/solve.sh",
          "#!/bin/bash\nset -e\ncd /app/transformers\ngit apply \"$(dirname \"$0\")/oracle.patch\"\n", 0o755)
    print(f"built envs/{m}: models={models} {len(api)} public names, {len(hidden)} hidden files, "
          f"targets={len(targets)} regression={len(regression)} shared-code={len(core)} refs={len(urls)}")


def main():
    want = set(sys.argv[1:])
    picked = {}
    path = os.path.join(ROOT, "data", "picked.txt")
    if os.path.exists(path):
        picked = {l.split()[0]: l for l in open(path) if l.strip()}
    for line in open(os.path.join(ROOT, "candidates.jsonl")):
        c = json.loads(line)
        if c["model"] in want:
            build(c)
            picked[c["model"]] = f"{c['model']} {c['merge_commit']} {c['parent_commit']}\n"
    with open(path, "w") as f:
        f.writelines(picked.values())


if __name__ == "__main__":
    main()
