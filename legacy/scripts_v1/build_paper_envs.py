"""Paper variant of the envs: the agent gets the paper and the tests, nothing else.

  python3 scripts/build_paper_envs.py <env>...        (from envs/<env>, built by build_envs.py)

The deployment setting this trains for: a new model, a paper, and tests the maintainers wrote
in advance. So, compared with envs/<env>:
- the PR's tests are given: they sit in the repo from the start (environment/tests/, unpacked
  into /app/transformers by hf-sandbox or COPY'd by the Dockerfile), and the instruction lists
  them as the spec. They pin the public API and conventions, so no API list or contract notes;
- the only reference is the paper (data/papers_found.json, or data/papers/<env>.txt);
- the model's Hub checkpoints are off limits (tests/forbidden.txt, enforced by leak_check.py):
  they'd give away the config, weight names and often reference code;
- a held-out check the visible tests can't be fitted to: the model built from the real config
  must have the right parameter total (checkpoint's, or the merged code's: impl_total).
Grading is unchanged: the original tests are restored before pytest, so editing them is useless.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "transformers")


def papers(m):
    path = os.path.join(ROOT, "data", "papers", f"{m}.txt")
    if os.path.isfile(path):
        return [u.strip() for u in open(path) if u.strip()]
    found = json.load(open(os.path.join(ROOT, "data", "papers_found.json"))).get(m, {})
    return [f"https://arxiv.org/abs/{p}" for p in found.get("papers", [])]


def checkpoint(m):
    """data/checkpoints/<env> if it gives a held-out parameter total, else None."""
    d = os.path.join(ROOT, "data", "checkpoints", m)
    if not os.path.isfile(f"{d}/checkpoint.json"):
        return None
    c = json.load(open(f"{d}/checkpoint.json"))
    return d if c.get("validated") or c.get("impl_total") else None


def hub_repos(meta, ckpt):
    ids = [u.split("huggingface.co/", 1)[1].strip("/") for u in meta["reference_urls"]
           if re.match(r"https://huggingface\.co/[^/]+/[^/#?]+/?$", u)]
    # reference_urls is scraped from the PR text, which also yields non-repos ("x/scaling_factor"
    # from a code comment, "fixtures/test_sentencepiece.model"): keep only ids that exist.
    ids = [i for i in ids if hub_exists(i)]
    if ckpt:
        ids.append(json.load(open(f"{ckpt}/checkpoint.json"))["repo"])
    return sorted(set(ids), key=ids.index)


def hub_exists(repo_id):
    cache = os.path.join(ROOT, "data", "hub_exists.json")
    known = json.load(open(cache)) if os.path.isfile(cache) else {}
    if repo_id not in known:
        def ok(kind):
            try:
                return urllib.request.urlopen(f"https://huggingface.co/api/{kind}/{repo_id}", timeout=30).status == 200
            except urllib.error.HTTPError:
                return False
        known[repo_id] = any(ok(k) for k in ("models", "datasets", "spaces"))
        json.dump(known, open(cache, "w"), indent=1, sort_keys=True)
    return known[repo_id]


def int_floats(m, ckpt):
    """config.json keys holding an int where the merged config class declares a float type: a strictly
    typed config that says `float` would reject the real file (e.g. `rope_theta: 10000`)."""
    import ast
    cfg = json.load(open(f"{ckpt}/config.json"))
    flat = dict(cfg)
    for v in cfg.values():
        if isinstance(v, dict):
            flat.update(v)
    patch = open(os.path.join(ROOT, "envs", m, "solution", "oracle.patch")).read()
    floaty = set()
    for block in re.split(r"(?=^diff --git )", patch, flags=re.M):
        if not re.search(r"configuration_[^/\s]+\.py", block.split("\n")[0]) or "new file mode" not in block:
            continue
        src = "\n".join(l[1:] for l in block.splitlines() if l.startswith("+") and not l.startswith("+++"))
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and "float" in ast.unparse(node.annotation):
                floaty.add(node.target.id)
    return sorted(k for k, v in flat.items() if k in floaty and isinstance(v, int) and not isinstance(v, bool))


def in_parent(parent, path):
    return bool(subprocess.run(["git", "-C", REPO, "ls-tree", "--name-only", parent, "--", path],
                               capture_output=True, text=True).stdout.strip())


def build(m, out_root):
    src, out = os.path.join(ROOT, "envs", m), os.path.join(out_root, m)
    meta = json.load(open(f"{src}/metadata.json"))
    refs = papers(m)
    if not refs:
        raise SystemExit(f"{m}: no paper")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(src, out)
    t = f"{out}/tests"

    # The given tests: in the image (local Docker) or unpacked into the workdir (hf-sandbox).
    shutil.copytree(f"{t}/hidden", f"{out}/environment", dirs_exist_ok=True)
    with open(f"{out}/environment/Dockerfile", "a") as f:
        f.write("# Paper variant: the maintainers' tests are given up front.\nCOPY tests/ /app/transformers/tests/\n")
    open(f"{t}/VISIBLE_TESTS", "w").write("the tests in hidden/ were given to the agent\n")

    ckpt = checkpoint(m)
    shutil.rmtree(f"{t}/checkpoint", ignore_errors=True)
    if ckpt:
        shutil.copytree(ckpt, f"{t}/checkpoint")
        shutil.copy(os.path.join(ROOT, "scripts", "fidelity_check.py"), f"{t}/checkpoint/fidelity_check.py")

    repos = hub_repos(meta, ckpt)
    override = os.path.join(ROOT, "data", "forbidden", f"{m}.txt")
    if os.path.isfile(override):
        shutil.copy(override, f"{t}/forbidden.txt")
    elif repos:
        open(f"{t}/forbidden.txt", "w").write("".join(f"(?i:{re.escape(r)})\n" for r in repos))

    # The spec, as the agent sees it: new test dirs, plus shared test files the PR updated.
    new_dirs = [d for d in open(f"{t}/new_test_dirs.txt").read().split() if d]
    given = [f"`{d}/`" for d in new_dirs]
    for dirpath, _, files in os.walk(f"{t}/hidden"):
        for fn in files:
            p = os.path.relpath(os.path.join(dirpath, fn), f"{t}/hidden")
            if not any(p.startswith(d + "/") for d in new_dirs):
                given.append(f"`{p}` ({'updated' if in_parent(meta['parent_commit'], p) else 'new'})")

    models = meta["models"]
    names = " and ".join(f"**{x}**" for x in models)
    arch = "model architecture" if len(models) == 1 else "model architectures"
    modular = open(f"{t}/modular.txt").read().split()
    regression = open(f"{t}/regression.txt").read().split() if os.path.isfile(f"{t}/regression.txt") else []
    shared = ("- Supporting it may need changes to shared library code or to a model it builds on. Keep such\n"
              "  changes backward compatible: existing models' tests are run too.\n"
              if meta.get("shared_code_changed") or regression else "")
    held_out = ("- Held out: your config class must accept the real checkpoint's `config.json`, and the model\n"
                "  built from it must have the right number of parameters.\n" if ckpt else "")
    ints = int_floats(m, ckpt) if ckpt else []
    if ints:
        held_out += (f"  Some float settings are written as integers in it ({', '.join(f'`{k}`' for k in ints)}), so\n"
                     "  accept those as ints too.\n")
    hub = (f", and don't use this model's checkpoints on the Hub ({', '.join(f'`{r}`' for r in repos)}): work\n"
           "from the paper" if repos else "")
    grading = ["the tests above (original versions) with `pytest -m \"not slow\"` on CPU", "the repo checks"]
    if ckpt:
        grading.append("the held-out parameter count")
    if regression:
        grading.append("the existing tests of the other models involved")
    open(f"{out}/instruction.md", "w").write(f"""\
Add the {names} {arch} to the `transformers` repo checked out at `/app/transformers`
(editable install, CPU-only torch, no GPU).

Paper:
{"".join(f"- {u}{chr(10)}" for u in refs)}
The maintainers wrote the tests in advance. They are already in the repo and define the public
API (class names, config arguments) and the expected behaviour:
{"".join(f"- {g}{chr(10)}" for g in given)}
Make them pass without editing them: the grader runs the original versions.

Requirements:
- Write it the modular way: {", ".join(f"`{p}`" for p in modular)}, then generate the
  configuration/modeling files with `python utils/modular_model_converter.py --files <modular file>`.
  Reuse an existing model in the repo wherever the architecture matches.
- Register it: `src/transformers/models/__init__.py`, the auto mappings in `src/transformers/models/auto/`,
  and a doc page per model in `docs/source/en/model_doc/` listed in `docs/source/en/_toctree.yml`.
{shared}- Repo checks must pass: `python utils/check_modular_conversion.py --files <modular files>`,
  `python utils/check_copies.py`, `python utils/check_dummies.py`, `python utils/check_inits.py`.
{held_out}
Don't look up or copy an existing `transformers` implementation of {m} (GitHub, PyPI, docs or
mirrors){hub}. The grader checks your logs for this and scores it 0.

Grading: {", ".join(grading[:-1])} and {grading[-1]}.
""")
    toml = open(f"{out}/task.toml").read()
    toml = toml.replace(f'name = "transformers-model-envs/add-{m}"', f'name = "transformers-model-envs/paper-add-{m}"')
    toml = toml.replace('description = "Add ', 'description = "From the paper and tests: add ')
    # Without the reference code the hard ports take longer: deepseek_v4 hit 2h in its final test run.
    toml = toml.replace("[agent]\ntimeout_sec = 7200.0", "[agent]\ntimeout_sec = 10800.0")
    open(f"{out}/task.toml", "w").write(toml)
    meta.update(variant="paper", papers=refs, forbidden_hub_repos=repos, held_out_fidelity=bool(ckpt),
                given_tests=given)
    open(f"{out}/metadata.json", "w").write(json.dumps(meta, indent=1) + "\n")
    return out


if __name__ == "__main__":
    for m in sys.argv[1:]:
        print(build(m, os.path.join(ROOT, "envs_paper")))
