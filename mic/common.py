"""Shared paths and per-env facts for the MIC-style grading prototype (mic/).

Every script here runs inside one transformers tree (PYTHONPATH=<tree>/src); the reference and the model under test
never share a process. In a task image ($MIC_TESTS = the task's tests/ dir) grade.py / equivalence.py and env.json come
from there; locally from task-template/tests and tasks/<m>/tests.
"""
import json
import os
import sys

R = "/Users/nathan_habib/repos/transformers-add-model"
MIC = os.path.join(R, "mic")
IN_TASK = os.environ.get("MIC_TESTS")
TESTS = IN_TASK or os.path.join(R, "task-template", "tests")  # grade.py / equivalence.py: inputs, run(), lp_diff (read-only)
sys.path.insert(0, TESTS)

ENVS = ("hrm_text", "olmo_1124", "cwm", "nanochat", "blt", "xlstm")


def spec(m):
    return json.load(open(os.path.join(R, "models", f"{m}.json")))


def tiny_path(m):
    """mic/tiny/<m>.json when MIC needs its own sizes (block-quantized releases: FP8 / FP4 dims in whole 128-blocks, as
    the real releases have them, so a converter may assume it), else the env's tiny config."""
    own = os.path.join(R, "mic", "tiny", f"{m}.json")
    return own if os.path.isfile(own) else os.path.join(R, "tasks", m, "tests", "tiny_config.json")


def tiny(m):
    return json.load(open(tiny_path(m)))


def tolerance(m):
    path = os.path.join(IN_TASK, "env.json") if IN_TASK else os.path.join(R, "tasks", m, "tests", "env.json")
    return float(json.load(open(path)).get("tolerance", 1e-4))


def manifest(m):
    p = os.path.join(R, "models", m, "release_manifest.json")
    return json.load(open(p)) if os.path.isfile(p) else None


# CWM's release as Meta published it on the Hub before the transformers PR (mic/fixture.py, mic/release.py)
CWM_RELEASE = ("facebook/cwm", "35e58094e55ce5e200f8e858bc9209f7ad32bd8a")
