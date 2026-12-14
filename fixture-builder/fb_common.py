"""Shared paths and per-model facts for the fixture builders (fixture-builder/). The grader has its own common.py
(task-template/tests/mic/common.py, shipped unchanged in every task); this one is for building, never shipped.

Every script here runs inside one transformers tree (PYTHONPATH=<tree>/src); the reference and the model under test
never share a process. grade.py / equivalence.py come from task-template/tests, env.json from tasks/<m>/tests.
"""
import json
import os
import tempfile
import sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
MIC = os.path.join(R, "mic")
IN_TASK = None  # the builders run on the repo, never inside a task (MIC_TESTS is for the grader's common.py)
TESTS = IN_TASK or os.path.join(R, "task-template", "tests")  # grade.py / equivalence.py: inputs, run(), lp_diff (read-only)
sys.path.insert(0, TESTS)
sys.path.insert(0, os.path.join(R, "task-template", "tests", "mic"))  # the grader's check.py (roundtrip, hrm_text)

ENVS = ("hrm_text", "olmo_1124", "cwm", "nanochat", "blt", "xlstm")


def spec(m):
    return json.load(open(os.path.join(R, "models", f"{m}.json")))


def tiny_path(m):
    """The tiny config the MIC fixtures use, as a file: models/<m>.json "mic_tiny_config" when MIC needs its own sizes
    (block-quantized releases: FP8 / FP4 dims in whole 128-blocks, as the real releases have them, so a converter may
    assume it; deepseek_v4/v32 also index_n_heads 16, no top-k ties), else the env's tiny config."""
    own = spec(m).get("mic_tiny_config")
    if own is None:
        return os.path.join(R, "tasks", m, "tests", "tiny_config.json")
    path = os.path.join(tempfile.gettempdir(), f"mic-tiny-{m}.json")
    json.dump(own, open(path, "w"), indent=1)
    return path


def tiny(m):
    return json.load(open(tiny_path(m)))


def tolerance(m):
    path = os.path.join(IN_TASK, "env.json") if IN_TASK else os.path.join(R, "tasks", m, "tests", "env.json")
    return float(json.load(open(path)).get("tolerance", 1e-4))


def manifest(m):
    p = os.path.join(R, "models", m, "release_manifest.json")
    return json.load(open(p)) if os.path.isfile(p) else None


# CWM's release as Meta published it on the Hub before the transformers PR (fixture-builder/fixture.py, fixture-builder/release.py)
CWM_RELEASE = ("facebook/cwm", "35e58094e55ce5e200f8e858bc9209f7ad32bd8a")
