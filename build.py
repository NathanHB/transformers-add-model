"""Build Harbor tasks "add <model> to transformers" from models/<model>.json.

  python build.py [model ...] [--image REGISTRY/NAME:{tag}]     models/<m>.json -> tasks/<m>/, the v1 task (all models by default)
                  [--new-fixtures]                               fixtures: local, else the bucket's, else built now
                                                                 (fixture-builder/, an HF job); --new-fixtures rebuilds them
  python build.py new <pr>                                       scaffold models/<m>.json from a merged transformers PR
  python build.py validate <model> --python <venv python>       local check: no-op scores 0, oracle scores 1
  python build.py revise <model> --start <agent.patch> --review <judge answer> [--name N]   tasks/<model>_revise: continue an
                                                                 earlier attempt and address its review

A task is the transformers repo at the PR's parent commit plus the model's original code; the agent adds the
model, and tests/verify.sh grades it the v1 way (MIC): a shrunk checkpoint in the vendor's own release format (the
fixtures, from fixture-builder/build.sh) must load through the agent's conversion and match the merged code's
log-probs and generations; the full-size release config, converted the agent's way, must give the checkpoint's
parameter count; plus repo checks and the leak check. Everything model-specific comes from the spec
and from git: the oracle (PR minus its tests), the modular file, the check scripts the PR changed.

Needs git, and `hf` for Hub originals. The transformers history is a blobless clone in .cache/transformers
(or $TRANSFORMERS_REPO); original code is fetched pinned into .cache/original/.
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
import textwrap
import time
from string import Template

ROOT = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(ROOT, "task-template")
CACHE = os.path.join(ROOT, ".cache")
REPO = os.environ.get("TRANSFORMERS_REPO", os.path.join(CACHE, "transformers"))
# The `make check-repo` commands to start a new spec from; keep those the merged PR passes in its tree.
REPO_CHECKS = {
    "ruff_check": "ruff check examples tests src utils scripts benchmark benchmark_v2 setup.py conftest.py",
    "ruff_format": "ruff format --check examples tests src utils scripts benchmark benchmark_v2 setup.py conftest.py",
    "sort_auto_mappings": "python utils/sort_auto_mappings.py --check_only",
    "doc_toc": "python utils/check_doc_toc.py",
    "copies": "python utils/check_copies.py",
    "dummies": "python utils/check_dummies.py",
    "modeling_structure": "python utils/check_modeling_structure.py",
    "inits": "python utils/check_inits.py",
    "pipeline_typing": "python utils/check_pipeline_typing.py",
    "config_docstrings": "python utils/check_config_docstrings.py",
    "config_attributes": "python utils/check_config_attributes.py",
    "doctest_list": "python utils/check_doctest_list.py",
    "update_metadata": "python utils/update_metadata.py --check-only",
}
# Not graded: utils/add_dates.py --check-only dates model cards from git history (the task's repo has none, so
# any edit to an existing model's card fails it) and from the network.
WEIGHTS = ["*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf", "*.ckpt", "*.h5", "*.msgpack", "*.onnx"]


def run(*cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout


def git(*args):
    """git in the transformers clone. It is blobless (--filter=blob:none): reading a file fetches it from GitHub on the
    spot, and those fetches sometimes fail ("could not fetch ... from promisor remote"), so retry them."""
    for attempt in range(5):
        r = subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True)
        if r.returncode == 0 or "promisor remote" not in r.stderr:
            break
        time.sleep(10 * (attempt + 1))
    if r.returncode:
        raise subprocess.CalledProcessError(r.returncode, ["git", *args], r.stdout, r.stderr)
    return r.stdout


def ensure_commits(*shas):
    if not os.path.isdir(REPO):
        os.makedirs(CACHE, exist_ok=True)
        run("git", "clone", "-q", "--filter=blob:none", "--no-checkout",
            "https://github.com/huggingface/transformers.git", REPO)
    missing = [s for s in shas if subprocess.run(["git", "-C", REPO, "cat-file", "-e", f"{s}^{{commit}}"],
                                                 capture_output=True).returncode]
    if missing:
        git("fetch", "-q", "origin", *missing)


def fetch_original(o):
    """The original code, pinned: a Hub repo without its weights, or a git repo without its history."""
    if "hub" in o:
        dest = os.path.join(CACHE, "original", f"{o['dir']}@{o['revision'][:12]}")
        if not os.path.isdir(dest):
            run("hf", "download", o["hub"], "--revision", o["revision"], "--local-dir", dest,
                *[a for w in WEIGHTS for a in ("--exclude", w)])
            shutil.rmtree(os.path.join(dest, ".cache"), ignore_errors=True)
    else:
        dest = os.path.join(CACHE, "original", f"{o['dir']}@{o['commit'][:12]}")
        if not os.path.isdir(dest):
            run("git", "clone", "-q", o["git"], dest)
            run("git", "-C", dest, "checkout", "-q", o["commit"])
            shutil.rmtree(os.path.join(dest, ".git"))
    return dest


def pr_files(spec):
    """(reference patch: the PR minus its tests, oracle patch: the reference plus the model's own tests (newer trees'
    check_modeling_structure requires them), modular files, check scripts the PR changed)."""
    m, par, sha = spec["model"], spec["parent"], spec["merge"]
    changed = git("diff", "--name-only", "--no-renames", par, sha).split()
    tests = [p for p in changed if p.startswith(f"tests/models/{m}/")
             or (p.startswith("tests/") and not p.startswith("tests/models/") and p.endswith(".py"))]
    patch = git("diff", "--binary", par, sha, "--", ".", *[f":(exclude){p}" for p in tests])
    oracle = git("diff", "--binary", par, sha, "--", ".",
                 *[f":(exclude){p}" for p in tests if not p.startswith(f"tests/models/{m}/")])
    modular = [f"src/transformers/models/{m}/modular_{m}.py"]
    modular = [p for p in modular if p in changed]
    # verify.sh runs the starting commit's check scripts, except those the PR itself changed (e.g. to allow its
    # model's special cases): for those, the agent's version is used.
    own_utils = [f for f in changed if f.startswith("utils/") and f.endswith(".py")]
    return patch, oracle, modular, own_utils


def compact_json(d):
    body = json.dumps(d, indent=2)
    return re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda g: "[" + re.sub(r",\s+", ", ", g.group(1)) + "]", body)


def render(template, **values):
    return Template(open(os.path.join(TASK, template)).read()).substitute(**values)


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(text)
    os.chmod(path, mode)


def grader_tolerances():
    """(TOL, TOL_MAX) from the grader (task-template/tests/equivalence.py): the default log-prob tolerance and the most a spec
    may set. Read from the source, since importing it needs torch."""
    tree = ast.parse(open(os.path.join(TASK, "tests", "equivalence.py")).read())
    found = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
             for t in n.targets if isinstance(t, ast.Name) and t.id in ("TOL", "TOL_MAX")}
    return found["TOL"], found["TOL_MAX"]


def tolerance(spec):
    """The spec's `tolerance` (max abs log-prob difference the equivalence check accepts, for every equivalence kind),
    or None when it keeps the grader's default. Refused when out of (0, TOL_MAX] or set inside `equivalence`."""
    if "tolerance" in (spec.get("equivalence") or {}):
        sys.exit(f"{spec['model']}: `equivalence.tolerance` is not supported: set the top-level `tolerance`, the one "
                 "log-prob tolerance both graders read")
    if "tolerance" not in spec:
        return None
    tol, (default, most) = spec["tolerance"], grader_tolerances()
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not 0 < tol <= most:
        sys.exit(f"{spec['model']}: tolerance {tol!r} refused: it must be a number in (0, {most:g}] (default {default:g}; "
                 "a larger one would let real bugs pass)")
    return float(tol)


def tol_text(tol):
    """3e-4, 2.5e-4: as the prompt writes it."""
    mant, exp = f"{tol:.1e}".split("e")
    return f"{mant.removesuffix('.0')}e{int(exp)}"


def grading(spec, arch):
    """The prompt's grading sentences: what the equivalence check compares (env.json's `equivalence` kind). An env
    whose tolerance differs from the default states it."""
    eq = spec.get("equivalence")
    tol = tolerance(spec)
    tol = None if tol is None or tol == grader_tolerances()[0] else tol_text(tol)
    if not eq or eq.get("kind", "logprobs") == "logprobs":
        lp = ("log-probabilities\n(left padding included) and greedy generations, with and without the cache." if tol is None
              else f"log-probabilities\n(max abs difference below {tol}, left padding included) and greedy generations, with and\n"
                   "without the cache.")
        return ("Grading: your model is built from a shrunk version of the checkpoint's `config.json` (through `AutoConfig`\n"
                f"and `{arch}`), given random weights, and must give the reference implementation's {lp} The shrunk config has the\n"
                "checkpoint config's keys, plus, for some models, fields the original's code derives (such as `head_dim`),\n"
                "with the meaning the original gives them.")
    if eq["kind"] != "generation":
        sys.exit(f"equivalence.kind {eq['kind']!r}: logprobs or generation")
    inp = eq["inputs"]
    token = str(inp["token_id"]).removeprefix("config:")
    media = ", ".join(f"`{n}`" for n in inp["media"])
    tiles = [f"`{n}`" for n in inp["media"] if inp.get("layout", {}).get(n) == "cat"]
    layout = (f" ({', '.join(tiles)}: the tiles of every image in the batch stacked along the first dimension, in the "
              "order of their tokens)" if tiles else "")
    ftol = f"{eq.get('feature_tolerance', 3e-6):.0e}".replace("e-0", "e-")
    return textwrap.fill(
        "Grading: your model is built from a shrunk version of the checkpoint's `config.json` (through `AutoConfig` "
        f"and `{arch}`), given random weights, and called the way transformers calls a vision-language model: "
        f"`input_ids` in which each image is a run of `{token}` tokens, one per feature vector the image becomes, with "
        f"`attention_mask` and {media}{layout}, in `forward` and in `generate`. It must give the reference "
        "implementation's image features (what the language model receives at the image-token positions: its input "
        "embeddings there, read from `hidden_states[0]` with `output_hidden_states=True`, as transformers records them; relative "
        f"difference below {ftol}), its log-probabilities at the text positions ("
        + ("" if tol is None else f"max abs difference below {tol}; ")
        + "the image-token positions are not compared), on a batch and on a batch with one row left-padded, and the same "
        "greedy generations from a prompt that contains the images, with and without the cache.",
        width=110, break_on_hyphens=False)


def kind_text(spec):
    """The prompt's model-kind-specific wording besides the grading sentences: the auto class users load the model
    with ($auto_class) and what to compare against the original ($compare). The text path's is the default."""
    eq = spec.get("equivalence")
    if not eq or eq.get("kind", "logprobs") == "logprobs":
        return {"auto_class": "`AutoModelForCausalLM`", "compare": (
            "- Compare log-probabilities on a batch, on a left-padded batch with its `attention_mask` (real positions),\n"
            "  and greedy generation of at least 30 tokens with and without the cache. They must agree to about 1e-5 (a few 1e-5\n"
            "  for recurrent and linear-attention models, whose float32 noise grows over the sequence).")}
    media = ", ".join(f"`{n}`" for n in eq["inputs"]["media"])
    compare = textwrap.fill(
        f"Compare, on token ids that contain image tokens, with their {media}: the image features that replace the "
        "image tokens (what the language model receives at those positions), the log-probabilities at the text "
        "positions on a batch and on a left-padded batch with its `attention_mask` (real text positions), and greedy "
        "generation of at least 30 tokens from a prompt that contains the images, with and without the cache. They "
        "must agree to about 1e-5 (the image features: relative to their size, to about 1e-6).",
        width=110, initial_indent="- ", subsequent_indent="  ", break_on_hyphens=False)
    return {"auto_class": f"`{eq.get('auto_class', 'AutoModelForImageTextToText')}`", "compare": compare}


# ------------------------------------------------------------------------------------------------ v1 grading (MIC)
# Every task is graded on the vendor's own checkpoint format: a shrunk checkpoint in that format (the fixtures, made by
# fixture-builder/) must load through the agent's conversion and match the reference (task-template/tests/mic).
FX = os.path.join(CACHE, "mic-fx")
BUCKET = os.environ.get("BUCKET", "SaylorTwift/transformers-model-envs-jobs")
DATASET = os.environ.get("DATASET", "SaylorTwift/transformers-add-model")
# the prebuilt task images (images.sh builds them): {tag} is the model with dashes, plus "-gpu" for a GPU task
IMAGE = "cr.hf.co/saylortwift/transformers-add-model-sandbox:{tag}"

API_OLD = re.compile(r"- Minimal user API: `AutoConfig` / `AutoModelForCausalLM` / `from_pretrained` on the released\n"
                     r"  checkpoint must just work, with the checkpoint's own config.json and weight names \(use the\n"
                     r"  conversion mapping, not a conversion script, when the layout you choose differs\)\.\n")
API_NEW = ("- Minimal user API: `AutoConfig` / `AutoModelForCausalLM` / `from_pretrained` must just work on the\n"
           "  checkpoint described above, after your conversion: a script\n"
           "  `src/transformers/models/{m}/convert_*.py --input_dir <checkpoint dir> --output_dir <dir>`, or a\n"
           "  conversion mapping that `from_pretrained` applies. Weight names and layout are yours.\n")
GRADING_OLD = re.compile(r"Grading: your model is built from a shrunk version.*?Weights are matched by name and\nshape, so "
                         r"internal naming is yours\. ", re.S)
GRADING_NEW = ("Grading: a shrunk checkpoint in the format of the checkpoint named above (random and trained weights) is\n"
               "converted with your script, or loaded through your conversion mapping, and loaded with `from_pretrained`; it\n"
               "must give the reference implementation's log-probabilities (left padding included) and greedy generations,\n"
               "with and without the cache. A missing, unexpected or mismatched weight fails. Where the original hard-codes a\n"
               "lower precision than the model's dtype (bfloat16 tables or buffers, say), use float32. Your script must also\n"
               "run on a checkpoint folder that holds only the config files (no weights), writing just your config: the\n"
               "full-size model built from it must have the checkpoint's parameter count.\n")
# The private config (the merged implementation's) is the grader's, never shown: the agent's config is its own.
CONFIG_BLOCK = re.compile(r"The released checkpoint's `config\.json`:\n\n```json\n.*?\n```\n\n", re.S)
FOR_MODEL = re.compile(r"- `AutoConfig\.for_model\(\"\w+\", \*\*config\)` with the config\.json above, unchanged, must work, and so\n"
                       r"  must building `\w+` from it \(on the `meta` device: it doesn't allocate the weights\)\.\n")
SAME_STRUCT = ("same structure as the config.json above, small sizes", "same structure as the released config, small sizes")
ALSO_OLD = ("Also graded: the repo checks, the real config.json through the public\nAPI (the checkpoint's parameter count), "
            "existing models' tests, and the leak check.")
ALSO_NEW = "Also graded: the repo checks, existing models' tests, and the leak check."

# agents keep the original's config fields next to their renamed versions (config_attributes fails: stored, never read)
RENAMED = ("- Don't store config fields you renamed or converted (the original's name next to yours): the config keeps\n"
           "  only what the model uses.\n")


def trim(s, m):
    """The user's trimmed layout: no "## Requirements" heading and no modular / registration how-to bullets (the
    remaining bullets continue the tenets list: shared code, tests, repo checks, then padding), `make check-repo`
    without the list of checks, and "the original in the repo linked above"."""
    s, n1 = re.subn(r"\n\n## Requirements\n\n- Write `src/transformers/models/\w+/modular_\w+\.py`.*?\n- Register it like the "
                    r"existing models:.*?`docs/source/en/_toctree\.yml`\.\n", "\n", s, flags=re.S)
    pad = re.search(r"- Padding works the way it does in every transformers model.*?\n(?=- )", s, re.S)
    s = s[:pad.start()] + s[pad.end():]
    s, n2 = re.subn(r"- The repo checks must pass: `make check-repo` \(it runs ruff.*?or run the one fixer you need\.\n",
                    lambda _: "- The repo checks must pass: `make check-repo`.\n" + RENAMED + pad.group(0), s, flags=re.S)
    s, n3 = re.subn(r"You have the original running here, so", "You have the original in the repo linked above, so", s)
    assert (n1, n2, n3) == (1, 1, 1), (m, n1, n2, n3)
    return re.sub(r"\n{3,}", "\n\n", s)



def era(s, m):
    """The prompt names the APIs of today's transformers; rewrite each clause whose API doesn't exist at the task's
    starting commit (the PR's parent), so the agent isn't sent after code it can't find: the attention registry,
    masking_utils (and its mask builders), apply_mask_to_padding_states, LFM2 as an example, and `make check-repo`
    (older repos: `make repo-consistency` + `make quality`; the grader runs the same utils/ checks either way)."""
    parent = json.load(open(os.path.join(ROOT, "models", f"{m}.json")))["parent"]

    def has_path(path):  # from the tree only (a blobless clone has every tree, not every blob)
        return bool(git("ls-tree", "--name-only", parent, "--", path).strip())

    def prefetch():
        """Fetch src/transformers' blobs at the parent in one batch (a sparse checkout does; they stay in the clone),
        so git grep reads them locally instead of fetching thousands one by one (GitHub refuses some)."""
        mark = os.path.join(REPO, ".git", f"prefetched-{parent}")
        if os.path.exists(mark):
            return
        wt = os.path.join(CACHE, f"prefetch-{parent[:12]}")
        shutil.rmtree(wt, ignore_errors=True)
        git("worktree", "add", "-q", "--no-checkout", "--detach", wt, parent)
        try:
            for args in (["sparse-checkout", "set", "--no-cone", "src/transformers/"], ["checkout", "-q", parent]):
                for attempt in range(5):
                    r = subprocess.run(["git", "-C", wt, *args], capture_output=True, text=True)
                    if r.returncode == 0:
                        break
                    time.sleep(15 * (attempt + 1))
                r.check_returncode()
        finally:
            git("worktree", "remove", "--force", wt)
        open(mark, "w").close()

    def has_text(text):
        prefetch()
        # git grep on a blobless clone fetches the blobs it reads; a failed fetch must not read as "not found" (the
        # clause would be dropped from the instruction), so anything but found (0) / not found (1) is an error
        # (a first grep at a commit reads thousands of blobs one by one; GitHub refuses some, but every retry keeps
        # what was fetched, so it gets through)
        for attempt in range(20):
            r = subprocess.run(["git", "-C", REPO, "grep", "-l", text, parent, "--", "src/transformers"],
                               capture_output=True, text=True)
            if r.returncode in (0, 1) and not r.stderr.strip():
                return r.returncode == 0
            time.sleep(min(15 * (attempt + 1), 120))
        raise RuntimeError(f"{m}: git grep {text!r} at {parent[:12]} failed: {r.stderr[-300:]}")

    def sub(pattern, repl):
        nonlocal s
        rx = r"\s+".join(re.escape(w) for w in pattern.split())  # the prompt is wrapped: any whitespace between words
        s, n = re.subn(rx, repl, s)
        assert n == 1, (m, pattern[:50], n)

    if not has_text("ALL_ATTENTION_FUNCTIONS"):
        sub("attention goes through `ALL_ATTENTION_FUNCTIONS` with an `eager_attention_forward` fallback; ", "")
    if not has_path("src/transformers/masking_utils.py"):
        sub("masks come from `masking_utils`; ", "")
        sub("the model turns `attention_mask` into attention masks with `masking_utils` (`create_causal_mask`, "
            "`create_sliding_window_causal_mask`, ...), and those masks only mask attention scores.",
            "the model turns `attention_mask` into a 4-D attention mask the way the library's\n  existing decoders "
            "do, and that mask only masks attention scores.")
    if not has_text("apply_mask_to_padding_states"):
        sub(" (`apply_mask_to_padding_states`)", "")
    if not has_path("src/transformers/models/lfm2/__init__.py"):
        sub("the library's Mamba and LFM2 models", "the library's Mamba models")
    makefile = git("show", f"{parent}:Makefile")
    if not re.search(r"(?m)^check-repo:", makefile):
        sub("`make check-repo`.", "`make repo-consistency` and `make quality`.")
    s = re.sub(r"(?<=\S)  +", " ", s)  # spaces left by a removed clause (not indentation)
    return re.sub(r" +,", ",", s)

def fixtures(m, rebuild=False):
    """.cache/mic-fx/<m>/{fx/<kind>/, release/}: the model's fixtures, laid out as the task's tests/mic/ holds them.
    Local, else the published task's (the dataset's <m>/tests/mic: the official ones), else (or with rebuild) built now
    by fixture-builder/build.sh (an HF job on the task's image, from this build of tasks/<m>) and waited for."""
    d = os.path.join(FX, m)
    have = lambda: os.path.isdir(os.path.join(d, "release")) and glob.glob(os.path.join(d, "fx", "*", "ref.pt"))
    if not rebuild and not have():
        tmp = os.path.join(CACHE, "dataset-fx")
        subprocess.run(["hf", "download", DATASET, "--repo-type", "dataset", "--include", f"{m}/tests/mic/fx/*",
                        "--include", f"{m}/tests/mic/release/*", "--local-dir", tmp], capture_output=True)
        src = os.path.join(tmp, m, "tests", "mic")
        if os.path.isdir(os.path.join(src, "release")):
            shutil.rmtree(d, ignore_errors=True)
            for sub in ("fx", "release"):
                shutil.copytree(os.path.join(src, sub), os.path.join(d, sub))
    if not rebuild and have():
        return d
    out = subprocess.run(["bash", os.path.join(ROOT, "fixture-builder", "build.sh"), m], capture_output=True, text=True,
                         cwd=ROOT, check=True).stdout
    job = re.search(r"id=([a-f0-9]+)", out).group(1)
    print(f"{m}: building the fixtures (HF job {job}, a few minutes)", flush=True)
    while True:
        stage = re.search(r"'stage': '(\w+)'", subprocess.run(["hf", "jobs", "inspect", job], capture_output=True,
                                                               text=True).stdout)
        if stage and stage.group(1) in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
            break
        time.sleep(30)
    if stage.group(1) != "COMPLETED":
        raise SystemExit(f"{m}: fixture job {job} {stage.group(1)}: hf jobs logs {job}")
    shutil.rmtree(d, ignore_errors=True)
    subprocess.run(["hf", "buckets", "sync", f"hf://buckets/{BUCKET}/fixtures/{m}", d], capture_output=True, check=True)
    assert have(), f"{m}: fixture job {job} wrote no fixtures"
    return d


def mic(m, dst, new_fixtures=False):
    """Make tasks/<m> the v1 task, graded MIC-style on the vendor's checkpoint format (the grader is in
    task-template/tests/mic): the fixtures and the release folder in tests/mic/, the reference fix in solution/, and the
    instruction rewritten for it (the env paragraph from the spec's "mic_prompt", MIC's API and grading paragraphs,
    no private config, the starting commit's API names)."""
    src = fixtures(m, rebuild=new_fixtures)
    # solution/: the oracle is the merged PR; transformer_models_fixes/<m>.patch, when there is one, fixes where the PR
    # disagrees with the original (applied after it, as build.py does for models/<m>.json reference_fix)
    fix = os.path.join(ROOT, "transformer_models_fixes", f"{m}.patch")
    if os.path.isfile(fix):
        shutil.copy(fix, os.path.join(dst, "solution", "mic_reference_fix.patch"))
        with open(os.path.join(dst, "solution", "solve.sh"), "a") as f:
            f.write('git apply "$(dirname "$0")/mic_reference_fix.patch"\n')
    mic = os.path.join(dst, "tests", "mic")
    for sub in ("fx", "release"):  # the fixtures and the full-size release folder (fixture-builder/)
        shutil.rmtree(os.path.join(mic, sub), ignore_errors=True)
        shutil.copytree(os.path.join(src, sub), os.path.join(mic, sub))
    fxs = os.listdir(os.path.join(mic, "fx"))
    # instruction.md (the env paragraph from models/<m>.json "mic_prompt" when there is one)
    s = open(os.path.join(dst, "instruction.md")).read()
    text = json.load(open(os.path.join(ROOT, "models", f"{m}.json"))).get("mic_prompt")
    specific = None
    if text:
        # models/<m>.json "mic_prompt": the env paragraph, then optionally "## Model specific" (the env's own rules),
        # which goes after the general conventions, right before "## Check it against the original"
        text = text.strip()
        para, _, specific = text.partition("\n## Model specific")
        s, n0 = re.subn(r"(?m)^The original implementation, in .*$", lambda _: para.strip(), s, count=1)
        assert n0 == 1, (m, "env paragraph")
    s, n1 = API_OLD.subn(API_NEW.format(m=m), s)
    s, n2 = GRADING_OLD.subn(GRADING_NEW, s)
    assert n1 == 1 and n2 == 1, (m, n1, n2)
    s, n3 = CONFIG_BLOCK.subn("", s)
    s, n4 = FOR_MODEL.subn("", s)
    assert n3 == 1 and n4 == 1 and SAME_STRUCT[0] in s and ALSO_OLD in s, (m, n3, n4)
    s = s.replace(*SAME_STRUCT).replace(ALSO_OLD, ALSO_NEW)
    assert "config.json above" not in s, m
    s = era(trim(s, m), m)
    if specific and specific.strip():
        assert s.count("## Check it against the original") == 1, m
        s = s.replace("## Check it against the original", "## Model specific\n\n" + specific.strip() + "\n\n## Check it against the original")
    open(os.path.join(dst, "instruction.md"), "w").write(s)
    size = sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(mic) for f in fs)
    print(f"{m}: v1 grading (fixtures {sorted(fxs)}, tests/mic {size / 1e6:.1f} MB)")



# ------------------------------------------------------------------------------------------------ GPU tasks
# A model whose original runs real GPU kernels (spec "gpu") gets a GPU sandbox: CUDA torch and the original's kernels
# instead of CPU stand-ins. Grading still runs on CPU (verify.sh hides the GPU), except existing models' tests.
GPU_LINE = "the sandbox has one NVIDIA GPU; grading runs on CPU"
RUN_LINE = "Run the original with `/opt/original/venv/bin/python` (it has its dependencies, GPU kernels included)."


def gpu_dockerfile(cpu, g, m):
    """The GPU image: the task's Dockerfile with CUDA torch builds, the original's GPU kernels and torch overrides."""
    n = cpu.count("download.pytorch.org/whl/cpu")
    assert n >= 2, f"{m}: expected CPU torch installs to swap, found {n}"
    d = cpu.replace("download.pytorch.org/whl/cpu", f"download.pytorch.org/whl/{g['cuda']}")
    anchor = "# Tools: a standalone copy"
    assert anchor in d, m
    d = d.replace(anchor, "".join(f"RUN {c}\n" for c in g["kernels"]) + anchor, 1)
    for a, b in g.get("original_torch", []):
        assert a in d, (m, a)
        d = d.replace(a, b)
    # fails the build if the original venv can't import torch (CUDA availability is only checkable at run time)
    d += '\nRUN /opt/original/venv/bin/python -c "import torch; print(torch.__version__, torch.__file__)"\n'
    return d + 'CMD ["python", "-m", "http.server", "7860"]\n'


def gpu_task(m, out, g):
    env = os.path.join(out, "environment")
    for h in g.get("drop_from_original", []):  # the CPU stand-ins and runners: the GPU image runs the real thing
        q = os.path.join(env, "original", h)
        shutil.rmtree(q) if os.path.isdir(q) else os.remove(q)
    if g.get("hub_files"):  # the release's non-weight files, next to the original (e.g. cwm's Hub checkpoint config)
        repo, rev, sub = g["hub_files"]
        dest = os.path.join(env, "original", sub)
        run("hf", "download", repo, "--revision", rev, "--local-dir", dest, "--exclude", "*.safetensors",
            "--exclude", ".gitattributes")
        shutil.rmtree(os.path.join(dest, ".cache"), ignore_errors=True)
    p = os.path.join(env, "Dockerfile")
    write(p, gpu_dockerfile(open(p).read(), g, m))
    # v1's GPU tasks have no README.md under environment/ (the GPU build copied it without them), the originals' own
    # included; kept that way so a build reproduces the published task exactly (the image has the original either way)
    for p in glob.glob(os.path.join(env, "**", "README.md"), recursive=True):
        os.remove(p)
    # nor any Dockerfile below environment/ (the same copy left out every file named Dockerfile, the originals' own)
    for p in glob.glob(os.path.join(env, "*", "**", "Dockerfile"), recursive=True):
        os.remove(p)
    # existing models' tests see the GPU: the image's torch is a CUDA build, and some tests' setup asks CUDA for the
    # device, which raises with the GPU hidden; everything else in grading stays on CPU (CUDA_VISIBLE_DEVICES="")
    v = os.path.join(out, "tests", "verify.sh")
    vs = open(v).read()
    reg = 'run regression budget "${REGRESSION_BUDGET:-1200}" "$PY" -m pytest $REGRESSION'
    assert vs.count(reg) == 1, m
    write(v, vs.replace(reg, 'run regression budget "${REGRESSION_BUDGET:-1200}" env -u CUDA_VISIBLE_DEVICES "$PY" -m pytest $REGRESSION'), 0o755)
    p = os.path.join(out, "instruction.md")
    s = open(p).read().replace("CPU-only torch, no GPU", GPU_LINE)
    assert GPU_LINE in s, m
    s = re.sub(r" Its GPU kernels have CPU stand-ins in `/app/original/cpu_support/` \(read `nemotron_h_cpu\.py`\);"
               r" run the remote code with `/opt/original/venv/bin/python` \(`trust_remote_code=True`\)\.",
               " Run the remote code with `/opt/original/venv/bin/python` (`trust_remote_code=True`).", s)
    s = re.sub(r" `/app/original/[\w/]*run_original\.py` runs the original on CPU with"
               r" `/opt/original/venv/bin/python`\.", " " + RUN_LINE, s)
    s = s.replace(" `/app/original/mask_conv_padding.py` patches the remote model that way for comparisons.", "")
    for h in ["cpu_support", "stand-in", "run_original", "no_capacity_drop", "mask_conv_padding"]:
        assert h not in s, (m, h)
    write(p, s)
    p = os.path.join(out, "task.toml")  # the sandbox needs a GPU (launch.sh: hf-sandbox gets it from the job's flavor)
    s = open(p).read()
    assert s.count("\ngpus = 0\n") == 1, m
    write(p, s.replace("\ngpus = 0\n", "\ngpus = 1\n"))
    print(f"{m}: GPU sandbox ({g['cuda']}, flavor {g.get('flavor', 'rtx-pro-6000')})")


def image_ref(m, spec, image=None):
    """The task's prebuilt image (IMAGE, or --image), so Harbor pulls it instead of building environment/."""
    tag = m.replace("_", "-") + ("-gpu" if spec.get("gpu") else "")
    return (image or IMAGE).format(model=m, tag=tag)


def build(m, image=None, new_fixtures=False):
    """tasks/<m>/. The self-review tools aren't part of the task: the pi-sr agent adds them (pi_self_review/)."""
    spec = json.load(open(os.path.join(ROOT, "models", f"{m}.json")))
    tolerance(spec)  # refuse a bad one before anything is written
    out = os.path.join(ROOT, "tasks", m)
    shutil.rmtree(out, ignore_errors=True)
    ensure_commits(spec["parent"], spec["merge"])
    patch, oracle, modular, own_utils = pr_files(spec)
    o = spec["original"]
    original = fetch_original(o)
    # The checkpoint's config.json: the original's, or (spec "config", a path under models/) the transformers-format
    # one the released checkpoint was converted to, when the original's own config is in another format.
    config = json.load(open(os.path.join(ROOT, "models", spec["config"]) if spec.get("config")
                            else os.path.join(original, "config.json")))
    ck = spec["checkpoint"]

    # environment/: the image (repo at the parent commit + original code + its venv + tools).
    # the original's code, without macOS .DS_Store and the spec's "original.exclude" patterns (files the task leaves out)
    skip = (".DS_Store", *o.get("exclude", []))
    shutil.copytree(original, f"{out}/environment/original/{o['dir']}", ignore=shutil.ignore_patterns(*skip))
    if o.get("extra"):  # our additions (e.g. CPU versions of GPU kernels), next to the original, never inside it
        shutil.copytree(os.path.join(ROOT, "models", o["extra"]), f"{out}/environment/original", dirs_exist_ok=True)
    shutil.copytree(os.path.join(TASK, "tools"), f"{out}/environment/tools",
                    ignore=shutil.ignore_patterns("__pycache__", ".cache", "tests", "self_review", "parity"))
    write(f"{out}/environment/Dockerfile", render(
        "Dockerfile", parent=spec["parent"], torch=spec["torch"], merged_at=spec["merged_at"],
        original_requirements=" ".join(f'"{r}"' for r in o.get("requirements", []))))

    # instruction.md: the prompt.
    shown = {k: v for k, v in config.items()
             if k not in ("architectures", "auto_map", "quantization_config", "transformers_version", "torch_dtype")}
    hub_line = (f"Hub repo `{o['hub']}` at revision `{o['revision'][:12]}`. You may download files from it, "
                "but not the weights (they are hundreds of GB and not needed)." if "hub" in o else "")
    debugger = ("`model(**inputs, debug_io=True, debug_io_dir=<dir>, prune_layers=False)`, or the context manager "
                "`transformers.model_addition_debugger_context(model, debug_path=<dir>, do_prune_layers=False, use_repr=False)`"
                if spec.get("debugger_builtin", True) else
                "`model_addition_debugger_context` from `/opt/tools/model_debugging_utils.py` (this tree predates the "
                "built-in one): `model_addition_debugger_context(model, debug_path=<dir>, do_prune_layers=False, use_repr=False)`")
    write(f"{out}/instruction.md", render(
        "instruction.md", model=m, name=spec["name"], arch=ck["architectures"][0], model_type=ck["model_type"],
        original_dir=o["dir"], original_about=o["about"], hub_line=hub_line, config=compact_json(shown),
        debugger=debugger, grading=grading(spec, ck["architectures"][0]), **kind_text(spec)))

    # task.toml
    write(f"{out}/task.toml", render(
        "task.toml", model=m, level=spec["level"], pr=spec["pr"], parent=spec["parent"], merge=spec["merge"],
        docker_image=f'docker_image = "{image_ref(m, spec, image)}"'))

    # tests/: the verifier, unchanged, plus this env's data.
    shutil.copytree(os.path.join(TASK, "tests"), f"{out}/tests", ignore=shutil.ignore_patterns("__pycache__"))
    pins = [r for r in o.get("requirements", []) if r.startswith("transformers==")]
    # Auto-mapping entries the merged PR itself changed: the regression check allows those, and only those.
    sys.path.insert(0, os.path.join(TASK, "tests"))
    sys.dont_write_bytecode = True  # no __pycache__ in the template (it would be copied into the next task)
    from auto_mappings_check import changes, sources_at, tables

    allowed = changes(tables(sources_at(REPO, spec["parent"])), tables(sources_at(REPO, spec["merge"])))
    env = {"model": m, "parent": spec["parent"], "merge": spec["merge"], "modular": modular, "own_utils": own_utils,
           "allowed_mapping_changes": allowed,
           "repo_checks": spec["repo_checks"], "regression": spec.get("regression", []),
           "forbidden": spec.get("forbidden", []), "allowed_installs": pins, "checkpoint": ck}
    if spec.get("equivalence"):  # what the equivalence check compares (grade.py; default: the text path)
        env["equivalence"] = spec["equivalence"]
    if (tol := tolerance(spec)) is not None:  # the log-prob tolerance of every equivalence kind (equivalence.TOL)
        env["tolerance"] = tol
    write(f"{out}/tests/env.json", json.dumps(env, indent=1) + "\n")
    write(f"{out}/tests/config.json", json.dumps(config, indent=1) + "\n")
    write(f"{out}/tests/tiny_config.json", json.dumps(spec["tiny_config"], indent=1) + "\n")
    write(f"{out}/tests/reference.patch", patch)
    index = glob.glob(os.path.join(original, "**", "*.safetensors.index.json"), recursive=True)
    if index:  # the released checkpoint's weight names (indices as `*`), for the report-only review checks
        weights = json.load(open(index[0]))["weight_map"]
        write(f"{out}/tests/key_patterns.json",
              json.dumps(sorted({re.sub(r"(?<=\.)\d+(?=\.|$)", "*", k) for k in weights}), indent=0))
    write(f"{out}/tests/test.sh", "#!/bin/bash\nbash /tests/verify.sh\n", 0o755)
    os.chmod(f"{out}/tests/verify.sh", 0o755)

    # solution/: the oracle (the merged PR with only its own model's tests, plus fixes where the released code
    # disagrees).
    solve = '#!/bin/bash\nset -e\ncd /app/transformers\ngit apply "$(dirname "$0")/oracle.patch"\n'
    write(f"{out}/solution/oracle.patch", oracle)
    if spec.get("reference_fix"):
        fix = os.path.join(ROOT, "models", spec["reference_fix"])
        shutil.copy(fix, f"{out}/tests/reference_fix.patch")
        shutil.copy(fix, f"{out}/solution/reference_fix.patch")
        solve += 'git apply "$(dirname "$0")/reference_fix.patch"\n'
    write(f"{out}/solution/solve.sh", solve, 0o755)
    print(f"{m}: tasks/{m} (PR #{spec['pr']}, level {spec['level']}, {len(patch) // 1024} KB reference patch, "
          f"modular={modular}, own_utils={own_utils})")
    mic(m, out, new_fixtures)  # v1 grading: the vendor's checkpoint format
    if spec.get("gpu"):
        gpu_task(m, out, spec["gpu"])


def new(pr):
    """A spec to fill in from a merged PR: commits and the new model come from GitHub, the rest is TODO."""
    info = json.loads(run("gh", "api", f"repos/huggingface/transformers/pulls/{pr}"))
    sha = info["merge_commit_sha"]
    ensure_commits(sha)
    parent = git("rev-parse", f"{sha}^").strip()
    files = git("diff", "--name-only", parent, sha).split()
    new_models = [x.group(1) for x in (re.match(r"src/transformers/models/([^/]+)/modular_\1\.py$", f) for f in files) if x]
    # Prefer the model directory the PR creates (PRs often also edit a parent's modular file).
    added = git("diff", "--name-only", "--diff-filter=A", parent, sha).split()
    new_models.sort(key=lambda x: f"src/transformers/models/{x}/__init__.py" not in added)
    m = new_models[0] if new_models else "TODO"
    path = os.path.join(ROOT, "models", f"{m}.json")
    if os.path.exists(path):
        sys.exit(f"{path} exists")
    spec = {"model": m, "name": "TODO", "level": 0, "pr": pr, "parent": parent, "merge": sha,
            "merged_at": info["merged_at"], "torch": "TODO (last torch release before merged_at)",
            "original": {"hub": "TODO org/repo (or git: url + commit)", "revision": "TODO", "dir": "TODO",
                         "requirements": [], "about": "TODO: what the agent gets and how to run it"},
            "checkpoint": {"model_type": m, "architectures": ["TODO"], "classes": [], "param_total": 0},
            "tiny_config": {}, "repo_checks": REPO_CHECKS, "regression": [], "forbidden": []}
    write(path, json.dumps(spec, indent=1) + "\n")
    print(f"wrote {path}: fill the TODOs, then `python build.py {m}` and `python build.py validate {m}`")


REVISE_INTRO = """\
# This task continues earlier work

`/app/transformers` already contains an implementation of {model}: the last commit, "Starting point: earlier
implementation". {status} A transformers maintainer reviewed it; the review is at the end of this prompt.

Address every blocking and major issue of the review, and the nits where cheap, the way the reviewer suggests or
better. The model must match the original exactly: after each change, re-run your comparison against the
original (log-probabilities, the left-padded batch, generation with and without the cache) and the repo checks, and
fix what you broke before moving on. The rest of this prompt is the original task, which still applies.

Reuse means inheriting what already exists. Changing an existing model or a parent class so that this model can
inherit from it is a shared-code change: keep any such change minimal, never refactor other models to fit this one
(edits that `check_copies` or the modular converter would propagate to other models count as changing them), and
prefer overriding in this model's own files. Every other model your patch changes has its tests run. If the review
names a helper, hook or class that doesn't exist in this repository, don't create it in shared code to satisfy the
review: check the repository, and say in your final report which review points you didn't apply and why.

"""


REVISE_STATUS = {
    False: "It matches the original numerically and passes the grading checks.",
    True: "It does not yet pass everything the task below requires: check it against the original and run the "
          "checks the task asks for, and find and fix what fails.",
}


def revise(m, start_patch, review_path, image=None, name=None, failing=False):
    """tasks/<m>_revise: the task <m>, starting from an earlier attempt (committed in the image) with a review of it
    to address. Same verifier: the result must still pass everything."""
    build(m, image)
    name = name or f"{m}_revise"
    src, out = os.path.join(ROOT, "tasks", m), os.path.join(ROOT, "tasks", name)
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(src, out)
    shutil.copy(start_patch, f"{out}/environment/start.patch")
    with open(f"{out}/environment/Dockerfile", "a") as f:
        f.write("# Starting point: an earlier attempt at this task, committed on top of the parent commit.\n"
                "COPY start.patch /tmp/start.patch\n"
                "RUN git apply /tmp/start.patch && git add -A && git -c user.name=start -c user.email=start@localhost "
                "commit -qm \"Starting point: earlier implementation\" && rm /tmp/start.patch\n")
    review = json.load(open(review_path))
    order = {"blocking": 0, "major": 1, "nit": 2}
    issues = sorted(review.get("issues", []), key=lambda i: order.get(i.get("severity"), 3))
    lines = ["", "## The review of the current implementation", ""]
    for i in issues:
        lines.append(f"- **{i.get('severity')}** ({i.get('item')}) `{i.get('where', '')}`: {i.get('what', '')}")
        if i.get("instead"):
            lines.append(f"  Instead: {i['instead']}")
    instruction = open(f"{src}/instruction.md").read()
    write(f"{out}/instruction.md", REVISE_INTRO.format(model=m, status=REVISE_STATUS[failing]) + instruction + "\n".join(lines) + "\n")
    toml = re.sub(r'(?m)^name = "transformers-add-model/[^"]*"', f'name = "transformers-add-model/{name}"',
                  open(f"{out}/task.toml").read())
    toml = re.sub(r'description = "(.*)"', r'description = "\1, revising an earlier attempt after review"', toml)
    # A revision re-runs the full comparison and test suite after many changes: give it more time than a first attempt.
    toml = re.sub(r"(\[agent\]\ntimeout_sec = )[0-9.]+", r"\g<1>21600.0", toml)
    toml = re.sub(r'(?m)^docker_image = .*\n', "", toml)  # its Dockerfile differs from <m>'s: build it, not <m>'s image
    write(f"{out}/task.toml", toml)
    print(f"{name}: tasks/{name} ({len(issues)} review issues, start patch {os.path.getsize(start_patch) // 1024} KB)")


def validate(m, python):
    """Run the verifier locally on the starting tree (must score 0) and with the oracle (must score 1)."""
    spec = json.load(open(os.path.join(ROOT, "models", f"{m}.json")))
    task = os.path.join(ROOT, "tasks", m)
    results = {}
    for case in ("nop", "oracle"):
        tree = os.path.join(CACHE, "work", f"{m}-{case}")
        if os.path.isdir(tree):
            git("worktree", "remove", "--force", tree)
        git("worktree", "add", "-q", "-f", "--detach", tree, spec["parent"])
        if case == "oracle":  # what solution/solve.sh does in the image
            for p in ("oracle.patch", "reference_fix.patch"):
                if os.path.isfile(os.path.join(task, "solution", p)):
                    run("git", "apply", os.path.join(task, "solution", p), cwd=tree)
        logs = os.path.join(CACHE, "logs", f"{m}-{case}")
        shutil.rmtree(logs, ignore_errors=True)
        env = dict(os.environ, REPO=tree, PYTHON=python, LOGS=logs, PYTHONPATH=os.path.join(tree, "src"),
                   AGENT_LOGS="/nonexistent")
        subprocess.run(["bash", os.path.join(task, "tests", "verify.sh")], env=env)
        results[case] = int(open(os.path.join(logs, "reward.txt")).read())
    ok = results == {"nop": 0, "oracle": 1}
    print(f"{m}: no-op {results['nop']}, oracle {results['oracle']} -> {'OK' if ok else 'FAIL'} (logs in .cache/logs/)")
    return ok


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "new":
        return new(int(sys.argv[2]))
    if len(sys.argv) > 1 and sys.argv[1] == "validate":
        p = argparse.ArgumentParser()
        p.add_argument("model")
        p.add_argument("--python", required=True, help="a Python with this tree's dependencies (torch, ruff, ...)")
        a = p.parse_args(sys.argv[2:])
        return sys.exit(0 if validate(a.model, a.python) else 1)
    if len(sys.argv) > 1 and sys.argv[1] == "revise":
        p = argparse.ArgumentParser()
        p.add_argument("model")
        p.add_argument("--start", required=True, help="the earlier attempt (an agent.patch against the parent commit)")
        p.add_argument("--review", required=True, help="the judge's answer for it (review_judge.py format)")
        p.add_argument("--name", help="task name (default <model>_revise), e.g. for a later round")
        p.add_argument("--failing", action="store_true", help="the earlier attempt doesn't pass the grader")
        a = p.parse_args(sys.argv[2:])
        return revise(a.model, a.start, a.review, name=a.name, failing=a.failing)
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*")
    p.add_argument("--image", help="prebuilt image per task, e.g. 'registry/name:{tag}' ({tag}: model with dashes, "
                   "-gpu for a GPU task; {model} also works). Default: IMAGE, what images.sh pushes")
    p.add_argument("--new-fixtures", action="store_true", help="rebuild the test fixtures (an HF job per model) even if "
                   "they exist")
    a = p.parse_args()
    for m in a.models or sorted(f[:-5] for f in os.listdir(os.path.join(ROOT, "models")) if f.endswith(".json")):
        build(m, a.image, a.new_fixtures)


if __name__ == "__main__":
    main()
