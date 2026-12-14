"""Exporter round trip: the reference loading the fixture holds exactly grade.py's randomized weights (in the release
dtype). Catches a wrong fuse order or name in the fixture builder.  PYTHONPATH=<merge>/src python fixture-builder/roundtrip.py <env> <fixture>"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "task-template", "tests", "mic"))  # the grader: common, check
from common import R
import torch, grade, check
from equivalence import SEED, randomize
m, fx = sys.argv[1], sys.argv[2]
torch.manual_seed(SEED)
model, config, raw = grade.build(os.path.join(R, "tasks", m, "tests", "tiny_config.json"))
want = randomize(model, config)
dt = {"olmo_1124": torch.float32}.get(m, torch.bfloat16)
got = check.load(fx)[0].state_dict()
bad = [k for k in want if k not in got or not torch.equal(want[k].to(dt).float(), got[k].float())]
print(m, "roundtrip", "OK" if not bad else f"MISMATCH {bad[:5]}", len(want), "tensors")
