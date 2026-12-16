"""Build the tasks: models/<model>.json -> tasks/<model>/.

  python3 build.py [model ...] [--new-fixtures]       (all models by default)

A task is the transformers repo at the PR's parent commit plus the model's original code. The agent adds the model;
tests/verify.sh grades it: a shrunk checkpoint in the vendor's own format (the fixtures, from fixture-builder/) must
load through the agent's conversion and match the merged code's log-probs and generations, plus repo checks, existing
models' tests and a leak check. The oracle (solution/) is the merged PR.

Needs git and `hf`. The transformers history is a blobless clone in .cache/transformers ($TRANSFORMERS_REPO), the
original code is fetched into .cache/original/, the fixtures into .cache/mic-fx/.
"""

import argparse
import ast
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from string import Template

ROOT = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(ROOT, "task-template")
CACHE = os.path.join(ROOT, ".cache")
REPO = os.environ.get("TRANSFORMERS_REPO", os.path.join(CACHE, "transformers"))
DATASET = "SaylorTwift/transformers-add-model"
BUCKET = "SaylorTwift/transformers-model-envs-jobs"  # where fixture-builder/ writes the fixtures
IMAGE = "cr.hf.co/saylortwift/transformers-add-model-sandbox:{tag}"  # what images.sh pushes
FX = f"{CACHE}/mic-fx"  # the fixtures
WEIGHTS = ["*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf", "*.ckpt", "*.h5", "*.msgpack", "*.onnx"]


def build(m, new_fixtures=False):
    spec = json.load(open(f"{ROOT}/models/{m}.json"))
    out = f"{ROOT}/tasks/{m}"
    shutil.rmtree(out, ignore_errors=True)
    ensure_commits(spec["parent"], spec["merge"])
    original = fetch_original(spec["original"])

    environment(spec, original, out)
    write(f"{out}/instruction.md", instruction(spec))
    write(f"{out}/task.toml", render("task.toml", model=m, level=spec["level"], pr=spec["pr"], parent=spec["parent"],
                                     merge=spec["merge"], image=IMAGE.format(tag=image_tag(spec))))
    tests(spec, original, out, new_fixtures)
    solution(spec, out)
    print(f"{m}: tasks/{m}" + (f" (GPU, {spec['gpu']['cuda']})" if spec.get("gpu") else ""))


def image_tag(spec):
    """deepseek_v3 -> deepseek-v3-gpu"""
    return spec["model"].replace("_", "-") + ("-gpu" if spec.get("gpu") else "")


# ------------------------------------------------------------------------------------------------ environment/
# What the image is built from: the Dockerfile (the repo at the parent commit, the original's own venv), the original
# code in original/, and tools/.

def environment(spec, original, out):
    o, gpu, env = spec["original"], spec.get("gpu"), f"{out}/environment"
    shutil.copytree(original, f"{env}/original/{o['dir']}", ignore=shutil.ignore_patterns(".DS_Store", *o.get("exclude", [])))
    if o.get("extra"):  # our additions next to the original (runners, CPU versions of GPU kernels)
        shutil.copytree(f"{ROOT}/models/{o['extra']}", f"{env}/original", dirs_exist_ok=True)
    if gpu:
        for p in gpu.get("drop_from_original", []):  # the CPU stand-ins: the GPU image runs the real thing
            p = f"{env}/original/{p}"
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
        if gpu.get("hub_files"):  # the release's non-weight files next to the original (cwm's Hub config)
            repo, rev, sub = gpu["hub_files"]
            run("hf", "download", repo, "--revision", rev, "--local-dir", f"{env}/original/{sub}",
                "--exclude", "*.safetensors", "--exclude", ".gitattributes")
            shutil.rmtree(f"{env}/original/{sub}/.cache", ignore_errors=True)
    shutil.copytree(f"{TEMPLATE}/tools", f"{env}/tools",
                    ignore=shutil.ignore_patterns("__pycache__", ".cache", "tests", "self_review", "parity"))
    write(f"{env}/Dockerfile", dockerfile(spec))


def dockerfile(spec):
    gpu = spec.get("gpu")
    d = render("Dockerfile", parent=spec["parent"], torch=spec["torch"], merged_at=spec["merged_at"],
               torch_index=gpu["cuda"] if gpu else "cpu",
               original_requirements=" ".join(f'"{r}"' for r in spec["original"].get("requirements", [])))
    if gpu:
        for a, b in gpu.get("original_torch", []):  # the original's own torch, where it needs another one
            assert a in d, (spec["model"], a)
            d = d.replace(a, b)
        kernels = "".join(f"RUN {c}\n" for c in gpu["kernels"])  # the original's GPU kernels
        d = d.replace("# Tools: a standalone copy", kernels + "# Tools: a standalone copy", 1)
        # fails the build if the original's venv can't import torch (CUDA itself is only checkable at run time)
        d += '\nRUN /opt/original/venv/bin/python -c "import torch; print(torch.__version__, torch.__file__)"\n'
    return d


# ------------------------------------------------------------------------------------------------ instruction.md

def instruction(spec):
    m, o, arch = spec["model"], spec["original"], spec["checkpoint"]["architectures"][0]
    # the paragraph about the original: the spec's "mic_prompt", optionally followed by "## Model specific" rules
    if spec.get("mic_prompt"):
        original, _, specific = spec["mic_prompt"].strip().partition("\n## Model specific")
    else:
        original, specific = f"The original implementation, in `/app/original/{o['dir']}/`: {o['about']}.", ""
    hub_line = (f"Hub repo `{o['hub']}` at revision `{o['revision'][:12]}`. You may download files from it, "
                "but not the weights (they are hundreds of GB and not needed)." if "hub" in o else "")
    if spec.get("debugger_builtin", True):
        debugger = ("`model(**inputs, debug_io=True, debug_io_dir=<dir>, prune_layers=False)`, or the context manager "
                    "`transformers.model_addition_debugger_context(model, debug_path=<dir>, do_prune_layers=False, use_repr=False)`")
    else:
        debugger = ("`model_addition_debugger_context` from `/opt/tools/model_debugging_utils.py` (this tree predates the "
                    "built-in one): `model_addition_debugger_context(model, debug_path=<dir>, do_prune_layers=False, use_repr=False)`")
    s = render("instruction.md", model=m, name=spec["name"], arch=arch, model_type=spec["checkpoint"]["model_type"],
               hardware="the sandbox has one NVIDIA GPU; grading runs on CPU" if spec.get("gpu") else "CPU-only torch, no GPU",
               original=original.strip(), hub_line=hub_line, debugger=debugger,
               model_specific=f"## Model specific\n\n{specific.strip()}\n\n" if specific.strip() else "")
    return older_repo(re.sub(r"\n{3,}", "\n\n", s), spec)


def older_repo(s, spec):
    """The prompt names today's transformers APIs: drop or reword each one the task's starting commit doesn't have
    yet (the attention registry, masking_utils, apply_mask_to_padding_states, LFM2, `make check-repo`)."""
    parent = spec["parent"]
    has_file = lambda path: bool(git("ls-tree", "--name-only", parent, "--", path).strip())
    has_text = lambda text: grep(parent, text)

    def sub(old, new):
        nonlocal s
        s, n = re.subn(r"\s+".join(re.escape(w) for w in old.split()), new, s)  # the prompt is wrapped
        assert n == 1, (spec["model"], old[:50], n)

    if not has_text("ALL_ATTENTION_FUNCTIONS"):
        sub("attention goes through `ALL_ATTENTION_FUNCTIONS` with an `eager_attention_forward` fallback; ", "")
    if not has_file("src/transformers/masking_utils.py"):
        sub("masks come from `masking_utils`; ", "")
        sub("the model turns `attention_mask` into attention masks with `masking_utils` (`create_causal_mask`, "
            "`create_sliding_window_causal_mask`, ...), and those masks only mask attention scores.",
            "the model turns `attention_mask` into a 4-D attention mask the way the library's\n  existing decoders "
            "do, and that mask only masks attention scores.")
    if not has_text("apply_mask_to_padding_states"):
        sub(" (`apply_mask_to_padding_states`)", "")
    if not has_file("src/transformers/models/lfm2/__init__.py"):
        sub("the library's Mamba and LFM2 models", "the library's Mamba models")
    if not re.search(r"(?m)^check-repo:", git("show", f"{parent}:Makefile")):
        sub("`make check-repo`.", "`make repo-consistency` and `make quality`.")
    s = re.sub(r"(?<=\S)  +", " ", s)  # double spaces left by a removed clause
    return re.sub(r" +,", ",", s)


# ------------------------------------------------------------------------------------------------ tests/
# The grader (the template's tests/, unchanged) plus this task's data: env.json, the checkpoint's config, the fixtures.

def tests(spec, original, out, new_fixtures):
    m, t = spec["model"], f"{out}/tests"
    shutil.copytree(f"{TEMPLATE}/tests", t, ignore=shutil.ignore_patterns("__pycache__"))
    reference, _, modular, own_utils = pr_patches(spec)

    # auto-mapping entries the merged PR changed: the regression check allows those, and only those
    sys.path.insert(0, f"{TEMPLATE}/tests")
    sys.dont_write_bytecode = True  # no __pycache__ in the template (it would be copied into the next task)
    from auto_mappings_check import changes, sources_at, tables
    allowed = changes(tables(sources_at(REPO, spec["parent"])), tables(sources_at(REPO, spec["merge"])))

    env = {"model": m, "parent": spec["parent"], "merge": spec["merge"], "modular": modular, "own_utils": own_utils,
           "allowed_mapping_changes": allowed, "repo_checks": spec["repo_checks"],
           "regression": spec.get("regression", []), "forbidden": spec.get("forbidden", []),
           "allowed_installs": [r for r in spec["original"].get("requirements", []) if r.startswith("transformers==")],
           "checkpoint": spec["checkpoint"]}
    if "tolerance" in spec:  # the log-prob tolerance, when not the grader's default
        env["tolerance"] = check_tolerance(spec)
    write(f"{t}/env.json", json.dumps(env, indent=1) + "\n")

    # the checkpoint's config.json: the original's, or (spec "config") the transformers-format one it was released in
    config = json.load(open(f"{ROOT}/models/{spec['config']}" if spec.get("config") else f"{original}/config.json"))
    write(f"{t}/config.json", json.dumps(config, indent=1) + "\n")
    write(f"{t}/tiny_config.json", json.dumps(spec["tiny_config"], indent=1) + "\n")
    write(f"{t}/reference.patch", reference)
    if spec.get("reference_fix"):
        shutil.copy(f"{ROOT}/models/{spec['reference_fix']}", f"{t}/reference_fix.patch")
    index = glob.glob(f"{original}/**/*.safetensors.index.json", recursive=True)
    if index:  # the released weight names (layer indices as `*`), for the report-only review checks
        names = json.load(open(index[0]))["weight_map"]
        write(f"{t}/key_patterns.json", json.dumps(sorted({re.sub(r"(?<=\.)\d+(?=\.|$)", "*", k) for k in names}), indent=0))
    write(f"{t}/test.sh", "#!/bin/bash\nbash /tests/verify.sh\n", 0o755)
    os.chmod(f"{t}/verify.sh", 0o755)

    fx = fixtures(m, rebuild=new_fixtures)
    for d in ("fx", "release"):  # the shrunk checkpoints and the full-size release folder
        shutil.rmtree(f"{t}/mic/{d}", ignore_errors=True)
        shutil.copytree(f"{fx}/{d}", f"{t}/mic/{d}")


def check_tolerance(spec):
    """The spec's log-prob tolerance, refused above the grader's TOL_MAX (it would let real bugs pass)."""
    tree = ast.parse(open(f"{TEMPLATE}/tests/equivalence.py").read())
    most = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == "TOL_MAX" for t in n.targets))
    tol = spec["tolerance"]
    assert isinstance(tol, (int, float)) and 0 < tol <= most, f"{spec['model']}: tolerance {tol!r} not in (0, {most}]"
    return float(tol)


def fixtures(m, rebuild=False):
    """.cache/mic-fx/<m>/{fx,release}: local, else the published task's, else (or with rebuild) built now by
    fixture-builder/build.sh, an HF job on the task's image."""
    d = f"{FX}/{m}"
    have = lambda: os.path.isdir(f"{d}/release") and glob.glob(f"{d}/fx/*/ref.pt")
    if not rebuild and not have():
        tmp = f"{CACHE}/dataset-fx"
        subprocess.run(["hf", "download", DATASET, "--repo-type", "dataset", "--local-dir", tmp,
                        "--include", f"{m}/tests/mic/fx/*", "--include", f"{m}/tests/mic/release/*"], capture_output=True)
        if os.path.isdir(f"{tmp}/{m}/tests/mic/release"):
            shutil.rmtree(d, ignore_errors=True)
            for sub in ("fx", "release"):
                shutil.copytree(f"{tmp}/{m}/tests/mic/{sub}", f"{d}/{sub}")
    if not rebuild and have():
        return d

    job = re.search(r"id=([a-f0-9]+)", run("bash", f"{ROOT}/fixture-builder/build.sh", m, cwd=ROOT)).group(1)
    print(f"{m}: building the fixtures (HF job {job}, a few minutes)", flush=True)
    while (stage := re.search(r"'stage': '(\w+)'", run("hf", "jobs", "inspect", job)).group(1)) not in (
            "COMPLETED", "ERROR", "CANCELED", "DELETED"):
        time.sleep(30)
    if stage != "COMPLETED":
        sys.exit(f"{m}: fixture job {job} {stage}: hf jobs logs {job}")
    shutil.rmtree(d, ignore_errors=True)
    run("hf", "buckets", "sync", f"hf://buckets/{BUCKET}/fixtures/{m}", d)
    assert have(), f"{m}: fixture job {job} wrote no fixtures"
    return d


# ------------------------------------------------------------------------------------------------ solution/
# The oracle: the merged PR (with its own model's tests), plus fixes where the PR disagrees with the original.

def solution(spec, out):
    m, s = spec["model"], f"{out}/solution"
    write(f"{s}/oracle.patch", pr_patches(spec)[1])
    solve = '#!/bin/bash\nset -e\ncd /app/transformers\ngit apply "$(dirname "$0")/oracle.patch"\n'
    if spec.get("reference_fix"):
        shutil.copy(f"{ROOT}/models/{spec['reference_fix']}", f"{s}/reference_fix.patch")
        solve += 'git apply "$(dirname "$0")/reference_fix.patch"\n'
    if os.path.isfile(f"{ROOT}/transformer_models_fixes/{m}.patch"):
        shutil.copy(f"{ROOT}/transformer_models_fixes/{m}.patch", f"{s}/mic_reference_fix.patch")
        solve += 'git apply "$(dirname "$0")/mic_reference_fix.patch"\n'
    write(f"{s}/solve.sh", solve, 0o755)


# ------------------------------------------------------------------------------------------------ git and files

def pr_patches(spec):
    """(reference: the PR minus its tests, oracle: the PR minus other models' tests, the modular file,
    the utils/ check scripts the PR changed: verify.sh runs the agent's version of those)."""
    m, parent, merge = spec["model"], spec["parent"], spec["merge"]
    changed = git("diff", "--name-only", "--no-renames", parent, merge).split()
    own_tests = [p for p in changed if p.startswith(f"tests/models/{m}/")]
    other_tests = [p for p in changed if p.startswith("tests/") and not p.startswith("tests/models/") and p.endswith(".py")]
    reference = git("diff", "--binary", parent, merge, "--", ".", *[f":(exclude){p}" for p in own_tests + other_tests])
    oracle = git("diff", "--binary", parent, merge, "--", ".", *[f":(exclude){p}" for p in other_tests])
    modular = [p for p in [f"src/transformers/models/{m}/modular_{m}.py"] if p in changed]
    own_utils = [p for p in changed if p.startswith("utils/") and p.endswith(".py")]
    return reference, oracle, modular, own_utils


def fetch_original(o):
    """The original code, pinned: a Hub repo without its weights, or a git repo without its history."""
    if "hub" in o:
        dest = f"{CACHE}/original/{o['dir']}@{o['revision'][:12]}"
        if not os.path.isdir(dest):
            run("hf", "download", o["hub"], "--revision", o["revision"], "--local-dir", dest,
                *[a for w in WEIGHTS for a in ("--exclude", w)])
            shutil.rmtree(f"{dest}/.cache", ignore_errors=True)
    else:
        dest = f"{CACHE}/original/{o['dir']}@{o['commit'][:12]}"
        if not os.path.isdir(dest):
            run("git", "clone", "-q", o["git"], dest)
            run("git", "-C", dest, "checkout", "-q", o["commit"])
            shutil.rmtree(f"{dest}/.git")
    return dest


def ensure_commits(*shas):
    if not os.path.isdir(REPO):
        run("git", "clone", "-q", "--filter=blob:none", "--no-checkout", "https://github.com/huggingface/transformers.git", REPO)
    missing = [s for s in shas if subprocess.run(["git", "-C", REPO, "cat-file", "-e", f"{s}^{{commit}}"],
                                                 capture_output=True).returncode]
    if missing:
        git("fetch", "-q", "origin", *missing)


def git(*args):
    """git in the transformers clone. It is blobless: reading a file fetches it from GitHub, which sometimes fails
    ("promisor remote"), so retry."""
    for attempt in range(5):
        r = subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True)
        if r.returncode == 0 or "promisor remote" not in r.stderr:
            break
        time.sleep(10 * (attempt + 1))
    if r.returncode:
        raise subprocess.CalledProcessError(r.returncode, ["git", *args], r.stdout, r.stderr)
    return r.stdout


def grep(commit, text):
    """Whether src/transformers at commit contains text. Fetches the commit's src/ blobs in one batch first (a sparse
    checkout), since git grep on a blobless clone would fetch thousands one by one and GitHub refuses some."""
    mark = f"{REPO}/.git/prefetched-{commit}"
    if not os.path.exists(mark):
        wt = f"{CACHE}/prefetch-{commit[:12]}"
        shutil.rmtree(wt, ignore_errors=True)
        git("worktree", "add", "-q", "--no-checkout", "--detach", wt, commit)
        try:
            for args in (["sparse-checkout", "set", "--no-cone", "src/transformers/"], ["checkout", "-q", commit]):
                retry(["git", "-C", wt, *args], tries=5)
        finally:
            git("worktree", "remove", "--force", wt)
        open(mark, "w").close()
    # anything but found (0) / not found (1) is an error: a failed fetch must not read as "not found"
    r = retry(["git", "-C", REPO, "grep", "-l", text, commit, "--", "src/transformers"], ok=(0, 1), quiet=True, tries=20)
    return r.returncode == 0


def retry(cmd, ok=(0,), quiet=False, tries=5):
    """Run cmd until its exit code is in ok (and, with quiet, it printed no error)."""
    for attempt in range(tries):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode in ok and not (quiet and r.stderr.strip()):
            return r
        time.sleep(min(15 * (attempt + 1), 120))
    raise RuntimeError(f"{' '.join(cmd[:6])} failed: {r.stderr[-300:]}")


def run(*cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout


def render(template, **values):
    return Template(open(f"{TEMPLATE}/{template}").read()).substitute(**values)


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(text)
    os.chmod(path, mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="models/<model>.json -> tasks/<model>/")
    p.add_argument("models", nargs="*", help="default: every model in models/")
    p.add_argument("--new-fixtures", action="store_true", help="rebuild the fixtures (an HF job per model)")
    a = p.parse_args()
    for m in a.models or sorted(f[:-5] for f in os.listdir(f"{ROOT}/models") if f.endswith(".json")):
        build(m, a.new_fixtures)
