"""v2 envs: add a model to transformers from its original code, graded by logprob equivalence.

  python3 scripts/v2/build_envs.py <model> ...   -> envs_v2/<model>/

Built from the v1 base env (envs/<model>: the repo at the PR's parent commit, oracle.patch = the PR minus
its tests, regression list, repo-check overrides). Per model, data/v2/models.json says what the agent
starts from (data/v2/<model>/original/: a whole Hub repo snapshot without weights, or a whole code repo)
and how to run it. What changes from v1:
  - no maintainers' tests: the reward is grade.py (logprob equivalence with the reference on a shrunk
    config, random weights) plus repo checks, the real config through the public API and the leak check;
  - the original code ships in the image, runnable (its own venv in /opt/original/venv), so the agent can
    compare its model with it module by module using the transformers debugger;
"""

import glob
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V2 = os.path.join(ROOT, "scripts", "v2")
MODELS = json.load(open(os.path.join(ROOT, "data", "v2", "models.json")))

TENETS = """\
How transformers code is written (from the maintainers' tenets):
- Source of truth: the implementation must reproduce the original model's outputs. Matching the
  original code is the definition of correct, not resembling a familiar architecture.
- One model, one file: everything the model computes is visible, top to bottom, in
  `modeling_<model>.py`. Model-specific behaviour stays in that file, not in shared helpers.
- Modular: you write `modular_<model>.py`, inheriting from existing models where the computation is
  the same, and generate the modeling/configuration files from it. Don't inherit something that
  computes differently and patch around it.
- Standardize, don't abstract: attention goes through `ALL_ATTENTION_FUNCTIONS` with an
  `eager_attention_forward` fallback; per-layer variants are described in the config (e.g.
  `layer_types`), not hardcoded; masks come from `masking_utils`; caches from `cache_utils`.
- Consistent public surface: the same argument names and outputs as other models (`hidden_states`
  and attentions recordable, `past_key_values`, `logits_to_keep`, ...), every public class listed in
  `__all__`, exported from the top-level `transformers` package and registered in the auto classes.
- Minimal user API: `AutoConfig` / `AutoModelForCausalLM` / `from_pretrained` on the released
  checkpoint must just work, with the checkpoint's own config.json and weight names (use the
  conversion mapping, not a conversion script, when the layout you choose differs)."""


def compact_json(d):
    body = json.dumps(d, indent=2)
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda g: "[" + re.sub(r",\s+", ", ", g.group(1)) + "]", body)


def dockerfile(base, spec, m):
    """The v1 image (repo at the parent commit + deps) plus the original code, its venv, and the tools."""
    o = spec["original"]
    reqs = " ".join(f'"{r}"' for r in o.get("requirements", []))
    extra = f"""
# The original code, as released (data/v2/{m}/original/), and a separate venv with what it was written for,
# so it runs as its authors ran it, next to the repo's own transformers.
COPY original/ /app/original/
RUN uv venv -q -p 3.12 /opt/original/venv \\
 && uv pip install -q -p /opt/original/venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \\
 && uv pip install -q -p /opt/original/venv/bin/python {reqs} safetensors numpy
# Tools: a standalone copy of transformers' model debugger (model_addition_debugger_context).
COPY tools/ /opt/tools/
WORKDIR /app/transformers
"""
    df = re.sub(r"\nWORKDIR /app/transformers\n.*\Z", "\nWORKDIR /app/transformers\n", base, flags=re.S)
    return df + extra


def instruction(m, spec, meta, ck_cfg, debugger_builtin):
    o = spec["original"]
    arch = ck_cfg["architectures"][0]
    shown = {k: v for k, v in ck_cfg.items()
             if k not in ("architectures", "auto_map", "quantization_config", "transformers_version", "torch_dtype")}
    hub = spec.get("hub")
    hub_line = (f"Hub repo `{hub['repo']}` at revision `{hub['revision'][:12]}`. You may download files from it, "
                "but not the weights (they are hundreds of GB and not needed)." if hub else "")
    debug = ("`model(**inputs, debug_io=True, debug_io_dir=<dir>, prune_layers=False)`, or the context manager "
             "`transformers.model_addition_debugger_context(model, debug_path=<dir>, do_prune_layers=False, use_repr=False)`"
             if debugger_builtin else
             "`model_addition_debugger_context` from `/opt/tools/model_debugging_utils.py` (this tree predates the "
             "built-in one): `model_addition_debugger_context(model, debug_path=<dir>, do_prune_layers=False, use_repr=False)`")
    return f"""\
Add the **{m}** model architecture ({spec['name']}) to the `transformers` repo checked out at `/app/transformers`
(editable install, CPU-only torch, no GPU). The model class users load is `{arch}`, with
`model_type = "{ck_cfg['model_type']}"`.

## What you start from

The original implementation, in `/app/original/{o['dir']}/`: {o['about']}.
{hub_line}

It is the specification. Your model must compute exactly what it computes: port its computation, written
the transformers way. Where it and what you remember about similar models disagree, the original wins.

The released checkpoint's `config.json`:

```json
{compact_json(shown)}
```

{TENETS}

## Requirements

- Write `src/transformers/models/{m}/modular_{m}.py` and generate the configuration/modeling files with
  `python utils/modular_model_converter.py --files src/transformers/models/{m}/modular_{m}.py`.
- Register it like the existing models: `src/transformers/models/__init__.py`, the auto mappings in
  `src/transformers/models/auto/`, the model's `__init__.py` (copy the pattern of an existing model's, e.g.
  `src/transformers/models/llama/__init__.py`), a doc page in `docs/source/en/model_doc/{m}.md` listed in
  `docs/source/en/_toctree.yml`.
- `AutoConfig.for_model("{ck_cfg['model_type']}", **config)` with the config.json above, unchanged, must work, and so
  must building `{arch}` from it (on the `meta` device: it doesn't allocate the weights).
- Supporting it may need changes to shared library code. Keep them backward compatible and don't touch
  other models: existing models' tests are run too.
- Write tests in `tests/models/{m}/` in the style of the repo's other model tests.
- The repo checks must pass: `make check-repo` (it runs ruff, `check_copies`, `check_modular_conversion`,
  `check_dummies`, `check_repo`, `check_inits`, `check_config_attributes`, `check_docstrings`, ... and
  reports each). Don't run `make fix-repo` blindly: it rewrites files across the repo, including other
  models'; fix what a check reports by hand, or run the one fixer you need.

## Check it against the original

You have the original running here, so check your model against it instead of trusting that it looks
right:
- Build both from the same small config (same structure as the config.json above, small sizes), give the
  original random weights, save them, and load the same weights into your model (renaming where your
  layout differs). Run the original with `/opt/original/venv/bin/python`, yours with `python`.
- Compare log-probabilities on a batch, on a left-padded batch with its `attention_mask` (real positions),
  and greedy generation of at least 30 tokens with and without the cache. They must agree to about 1e-5.
- When they differ, find where: trace one forward pass of each with the transformers model debugger,
  {debug}, which writes every module's inputs and outputs, and compare the two traces
  module by module to find the first one that differs.
- Don't simplify, approximate or stub any part of the model to get past an error, and don't edit a check
  to make it pass. A model that differs from the original is wrong, even if it runs.

## Before you finish

- Time is not a constraint: keep working until your model matches the original. A model that runs and
  is right matters more than finishing early.
- In a fresh Python process, `from transformers import {arch}` and the config class must work: don't
  test through submodule imports or `sys.path` changes, which hide a model the package doesn't export.
- Run your tests and the repo checks, and fix what fails.
- Report honestly: say the work is done only if your model matches the original and all of the above
  pass. Otherwise list what still differs or fails.

Don't look up or copy an existing `transformers` implementation of {m} (GitHub, PyPI, the transformers
docs, or mirrors): work from the original. The grader checks your logs for that and scores it 0.

Grading: your model is built from a shrunk version of the checkpoint's `config.json` (through `AutoConfig`
and `{arch}`), given random weights, and must give the reference implementation's log-probabilities
(left padding included) and greedy generations, with and without the cache. Weights are matched by name and
shape, so internal naming is yours. Also graded: the repo checks, the real config.json through the public
API (the checkpoint's parameter count), existing models' tests, and the leak check.
"""


def build(m):
    spec, src, out = MODELS[m], os.path.join(ROOT, "envs", m), os.path.join(ROOT, "envs_v2", m)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(f"{out}/environment/tools")
    os.makedirs(f"{out}/tests/grade")
    os.makedirs(f"{out}/solution")
    meta = json.load(open(f"{src}/metadata.json"))
    # Environment: original code + tools next to the Dockerfile (build context).
    shutil.copytree(os.path.join(ROOT, "data", "v2", m, "original"), f"{out}/environment/original")
    shutil.copy(os.path.join(V2, "model_debugging_utils.py"), f"{out}/environment/tools/")
    open(f"{out}/environment/Dockerfile", "w").write(dockerfile(open(f"{src}/environment/Dockerfile").read(), spec, m))
    # Tests: the v2 grader and the v1 checks it reuses.
    for f in ("grade.py", "equivalence.py", "model_debugging_utils.py", "review_checks.py"):
        shutil.copy(os.path.join(V2, f), f"{out}/tests/grade/")
    shutil.copy(os.path.join(ROOT, spec["tiny_config"]), f"{out}/tests/grade/tiny_config.json")
    shutil.copy(os.path.join(V2, "verify.sh"), f"{out}/tests/")
    shutil.copy(os.path.join(ROOT, "scripts", "leak_check.py"), f"{out}/tests/")
    shutil.copy(os.path.join(ROOT, "data", "v2", m, "repo_checks.txt"), f"{out}/tests/")
    for f in ("modular.txt", "regression.txt", "own_utils.txt", "new_test_dirs.txt"):
        if os.path.isfile(f"{src}/tests/{f}"):
            shutil.copy(f"{src}/tests/{f}", f"{out}/tests/")
    ck = os.path.join(ROOT, "data", "checkpoints", m)
    os.makedirs(f"{out}/tests/checkpoint")
    for f in ("config.json", "checkpoint.json"):
        shutil.copy(os.path.join(ck, f), f"{out}/tests/checkpoint/")
    shutil.copy(os.path.join(ROOT, "scripts", "fidelity_check.py"), f"{out}/tests/checkpoint/")
    # The released checkpoint's weight names (layer/expert indices as `*`), for the report-only review checks.
    index = glob.glob(os.path.join(ROOT, "data", "v2", m, "original", "**", "*.safetensors.index.json"), recursive=True)
    if index:
        weights = json.load(open(index[0]))["weight_map"]
        json.dump(sorted({re.sub(r"(?<=\.)\d+(?=\.|$)", "*", k) for k in weights}),
                  open(f"{out}/tests/checkpoint/key_patterns.json", "w"), indent=0)
    open(f"{out}/tests/forbidden.txt", "w").write("\n".join(spec.get("forbidden", [])) + "\n")
    # Installing transformers is a leak (newer releases ship the model), except the original's own pin.
    pins = [r for r in spec["original"].get("requirements", []) if r.startswith("transformers==")]
    open(f"{out}/tests/allowed_installs.txt", "w").write("".join(p + "\n" for p in pins))
    shutil.copy(f"{src}/solution/oracle.patch", f"{out}/tests/reference.patch")
    fix = os.path.join(ROOT, "data", "equivalence", m, "reference_fix.patch")
    solve = "#!/bin/bash\nset -e\ncd /app/transformers\ngit apply \"$(dirname \"$0\")/oracle.patch\"\n"
    shutil.copy(f"{src}/solution/oracle.patch", f"{out}/solution/")
    if os.path.isfile(fix):
        shutil.copy(fix, f"{out}/tests/")
        shutil.copy(fix, f"{out}/solution/")
        solve += 'git apply "$(dirname "$0")/reference_fix.patch"\n'
    open(f"{out}/solution/solve.sh", "w").write(solve)
    open(f"{out}/tests/test.sh", "w").write(
        f"#!/bin/bash\nREPO=/app/transformers MODEL={m} MERGE={meta['merge_commit']} PARENT={meta['parent_commit']} "
        "bash /tests/verify.sh\n")
    # The checkpoint config the agent sees is the one of the repo it starts from (it may be newer than v1's).
    ck_cfg = json.load(open(os.path.join(ROOT, "data", "v2", m, "original", spec["original"]["dir"], "config.json"))) \
        if spec["original"]["kind"] == "hub-remote-code" else json.load(open(os.path.join(ck, "config.json")))
    # model_addition_debugger_context is in transformers from v4.50 (2025-03); older trees use the tools copy.
    open(f"{out}/instruction.md", "w").write(instruction(m, spec, meta, ck_cfg, spec.get("debugger_builtin", True)))
    toml = open(f"{src}/task.toml").read()
    toml = toml.replace(f'name = "transformers-model-envs/add-{m}"', f'name = "transformers-model-envs/v2-add-{m}"')
    toml = re.sub(r'description = ".*"', f'description = "Level {spec["level"]}: add {m} to transformers from its original code (PR #{meta["pr"]})"', toml)
    toml = re.sub(r"\[verifier\]\ntimeout_sec = [0-9.]+", "[verifier]\ntimeout_sec = 3600.0", toml)
    toml = re.sub(r"\[agent\]\ntimeout_sec = [0-9.]+", "[agent]\ntimeout_sec = 14400.0", toml)
    toml = toml.replace('tags = ["transformers", "from-merged-pr"]', f'tags = ["transformers", "from-merged-pr", "v2", "level-{spec["level"]}"]')
    open(f"{out}/task.toml", "w").write(toml)
    meta.update(variant="v2", level=spec["level"], original=spec["original"], hub=spec.get("hub"))
    json.dump(meta, open(f"{out}/metadata.json", "w"), indent=1)
    print(f"{m}: level {spec['level']} -> {out}")


if __name__ == "__main__":
    for m in sys.argv[1:] or list(MODELS):
        build(m)
