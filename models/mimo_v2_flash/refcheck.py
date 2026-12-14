"""Refcheck: the released MiMo-V2-Flash remote code vs the reference transformers implementation (merged PR), same
random weights, on the spec's tiny config, with the task's own grader (log-probs, left-padded batch, generation
with and without the cache).

  cd <merged worktree> && PYTHONPATH=src <tree python> <this file> ref <tiny.json> <out>
  <original python> <this file> check <tiny.json> <out> <report.json> <original model dir>

The original runs through original_extra/cpu_support/run_original.py: its eager attention is called with a
`position_ids` argument it doesn't take (see there); nothing else differs from `grade.py --impl remote:<dir>`.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "task-template", "tests"))
sys.path.insert(0, os.path.join(HERE, "original_extra", "cpu_support"))

import grade  # noqa: E402


def main():
    mode, cfg, out = sys.argv[1:4]
    if mode == "ref":
        return grade.cmd_ref(cfg, out, "transformers")
    import run_original

    build = grade.build

    def patched(cfg_path, impl="transformers"):
        model, config, raw = build(cfg_path, impl)
        return run_original.patch_eager(model), config, raw

    grade.build = patched
    return grade.cmd_check(cfg, out, sys.argv[4], f"remote:{sys.argv[5]}")


if __name__ == "__main__":
    sys.exit(main())
