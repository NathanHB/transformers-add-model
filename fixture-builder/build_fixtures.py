"""Build one v1 task's MIC fixtures and release folder: every step, in order, with the right Python for each.

Runs inside the model's task image (fixture-builder/build.sh starts it as an HF job), which already has what the
steps need: the original's code at /app/original/<dir> with its venv at /opt/original/venv, and transformers at the
PR's parent commit at /app/transformers (the reference = that tree + the task's solution/oracle.patch +
reference_fix.patch, as the oracle applies them).

  python fixture-builder/build_fixtures.py <model> <repo dir> <out dir>

<repo dir> holds fixture-builder/, task-template/tests/, models/ and tasks/<model>/ (the built task, from the dataset).
Writes <out dir>/fx/{random,overfit}/{native/, config.json, ref.pt} and <out dir>/release/, laid out as the task's
tests/mic/ holds them (build.py copies them in).

Per model (the original decides the release format, see mic/REPORT.md):
  Hub remote-code originals  fixture.py --native (reference), then native_remote.py (original's venv)
  deepseek_v32, deepseek_v4  fixture.py --native, then native_ref.py (reference: the release is the PR's own format)
  nanochat, xlstm, cwm       fixture.py --native writes the release format itself
  olmo_1124                  fixture.py --native, then native.py (original's venv: OLMo's model.pt + config.yaml)
  blt                        native.py first (original's side: the graded weights), then fixture.py --native --weights
  hrm_text                   fixture.py (the vendor's Hub safetensors), then tests/mic/check.py for the reference outputs
and, first, release.py (the full-size release folder, no weights) for every model.
"""
import json
import os
import shutil
import subprocess
import sys

m, R, OUT = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
FB = os.path.join(R, "fixture-builder")
spec = json.load(open(os.path.join(R, "models", f"{m}.json")))
o = spec["original"]
TREE = "/app/transformers"
REF_PY = sys.executable                     # the image's Python, transformers installed from /app/transformers
ORIG_PY = "/opt/original/venv/bin/python"
OVERFIT = 200
# MIC_TESTS: where the grader's own scripts (check.py via common.py) find grade.py / equivalence.py, as in a task
ENV = dict(os.environ, MIC_TESTS=os.path.join(R, "task-template", "tests"), HF_HUB_OFFLINE="1", TRANSFORMERS_VERBOSITY="error", OMP_NUM_THREADS="1",
           CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false", PYTHONWARNINGS="ignore")
REMOTE = ("glm", "lfm2", "youtu", "ernie4_5_moe", "deepseek_v2", "axk1", "hyperclovax", "lfm3", "hunyuan_v1_moe",
          "nemotron_h", "longcat_flash", "solar_open", "kimi_linear", "bailing_hybrid", "minimax", "deepseek_v3",
          "mimo_v2_flash", "minicpm3", "phimoe")


def run(py, *args, ref=True, online=False):
    """One step, from /tmp (no stray imports from the cwd); the reference steps see the patched tree first. Offline,
    except `online` steps (release.py fetches some vendors' release configs from the Hub)."""
    env = dict(ENV, PYTHONPATH=os.path.join(TREE, "src")) if ref else dict(ENV)
    if online:
        env.pop("HF_HUB_OFFLINE")
    cmd = [py, *args]
    print("$", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd="/tmp", env=env, check=True)


def setup():
    """The reference tree and the .cache layout the step scripts expect, pointing at what the image has."""
    sol = os.path.join(R, "tasks", m, "solution")
    for p in ("oracle.patch", "reference_fix.patch"):
        if os.path.isfile(os.path.join(sol, p)):
            subprocess.run(["git", "-C", TREE, "apply", "--whitespace=nowarn", os.path.join(sol, p)], check=True)
            print(f"applied {p}", flush=True)
    c = os.path.join(R, ".cache")
    rev = (o.get("revision") or o.get("commit") or "")[:12]
    links = {os.path.join(c, "original", f"{o['dir']}@{rev}"): f"/app/original/{o['dir']}",
             os.path.join(c, "work", f"{m}-merge"): TREE}
    # the original's venv as a whole (a venv's python only finds its packages when run from inside the venv folder);
    # the reference is the image's own python
    links[os.path.join(c, "venvs", f"{m}-orig")] = os.path.dirname(os.path.dirname(ORIG_PY))
    for name in (f"{m}-ref", "nanochat-ref", "blt-ref"):
        os.makedirs(os.path.join(c, "venvs", name, "bin"), exist_ok=True)
        links[os.path.join(c, "venvs", name, "bin", "python")] = REF_PY
    for link, target in links.items():
        os.makedirs(os.path.dirname(link), exist_ok=True)
        if not os.path.lexists(link):
            os.symlink(target, link)
    os.makedirs(os.path.join(c, "mic-fx"), exist_ok=True)
    os.makedirs(os.path.join(c, "mic-out"), exist_ok=True)
    return os.path.join(c, "mic-fx")


def main():
    fx = setup()
    if m == "olmo_1124":  # OLMo's config classes (release.py writes config.yaml with them) need omegaconf
        subprocess.run(f"uv pip install -q -p {ORIG_PY} omegaconf || ({ORIG_PY} -m ensurepip -q && "
                       f"{ORIG_PY} -m pip install -q omegaconf)", shell=True, check=True)  # the venv is uv-made: no pip
    run(REF_PY, os.path.join(FB, "release.py"), m, online=True)  # first: xlstm's native export reads its release config
    for kind in ("random", "overfit"):
        over = ["--overfit", str(OVERFIT)] if kind == "overfit" else []
        d = os.path.join(fx, f"{m}-native-{kind}")
        if m == "hrm_text":  # the vendor's format is the Hub safetensors: the fixture is fixture.py's export
            h = os.path.join(fx, f"hrm_text-{kind}")
            run(REF_PY, os.path.join(FB, "fixture.py"), m, h, *over)
            ref = os.path.join(R, ".cache", "mic-out", f"hrm_text-{kind}-ref.pt")
            run(REF_PY, os.path.join(R, "task-template", "tests", "mic", "check.py"), h, ref, "--save-sd")
            d = os.path.join(fx, f"hrm_text-vendor-{kind}")
            shutil.rmtree(d, ignore_errors=True)
            for sub in ("native", "native-st"):
                shutil.copytree(h, os.path.join(d, sub), ignore=shutil.ignore_patterns("fixture_info.json"))
            shutil.copy(os.path.join(h, "config.json"), os.path.join(d, "config.json"))
            shutil.copy(ref, os.path.join(d, "ref.pt"))
            continue
        if m == "blt":  # the original writes the graded weights (its names), the reference then takes them
            run(ORIG_PY, os.path.join(FB, "native.py"), m, d, ref=False)
            run(REF_PY, os.path.join(FB, "fixture.py"), m, d, "--native", "--weights", os.path.join(d, "ref_weights.pt"),
                *over)
            continue
        run(REF_PY, os.path.join(FB, "fixture.py"), m, d, "--native", *over)
        if m in ("deepseek_v32", "deepseek_v4"):
            run(REF_PY, os.path.join(FB, "native_ref.py"), m, d)
        elif m in REMOTE:
            run(ORIG_PY, os.path.join(FB, "native_remote.py"), m, d, ref=False)
        elif m == "olmo_1124":
            run(ORIG_PY, os.path.join(FB, "native.py"), m, d, ref=False)
        elif m not in ("nanochat", "xlstm", "cwm"):
            raise SystemExit(f"{m}: no fixture recipe")
    # the task's tests/mic layout: fx/<kind>/{native/, config.json, ref.pt} and release/
    shutil.rmtree(OUT, ignore_errors=True)
    for kind in ("random", "overfit"):
        src = os.path.join(fx, f"hrm_text-vendor-{kind}" if m == "hrm_text" else f"{m}-native-{kind}")
        q = os.path.join(OUT, "fx", kind)
        shutil.copytree(os.path.join(src, "native"), os.path.join(q, "native"))
        for f in ("config.json", "ref.pt"):
            shutil.copy(os.path.join(src, f), q)
    shutil.copytree(os.path.join(fx, f"{m}-release"), os.path.join(OUT, "release"))
    print("wrote", sorted(os.listdir(os.path.join(OUT, "fx"))), "+ release/", flush=True)


if __name__ == "__main__":
    main()
