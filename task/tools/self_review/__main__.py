"""Self-review for a model being added to transformers: concrete, located findings to fix before finishing.

  python /opt/tools/self_review <model> [all|scope|parents|config|standards|tests_docs] [--repo /app/transformers]
      [--config <released config.json>] [--json]

Each finding says what is wrong, where, and what to do. Fix it, or say in your final report why not. These checks
are not the grade: they point at what transformers maintainers ask for most in review. Design: TOOLING.md.
"""

import argparse
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Context, render  # noqa: E402

TOOLS = ["checks", "scope", "parents", "config", "standards", "tests_docs"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="the model's directory name, e.g. minimax_m2")
    p.add_argument("tool", nargs="?", default="all", choices=["all", *TOOLS])
    p.add_argument("--repo", default="/app/transformers")
    p.add_argument("--config", help="the released config.json (default: the one in the task, if any)")
    p.add_argument("--base", help="the starting commit (default: the repository's first commit, as in the task image)")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    config = a.config or next((c for c in ("/app/config.json",) if os.path.isfile(c)), None)
    ctx = Context(repo=a.repo, model=a.model, config=config, base_override=a.base)
    findings = []
    for name in TOOLS if a.tool == "all" else [a.tool]:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError:
            continue  # not built yet
        findings += mod.run(ctx)
    print(render(findings, a.json))


if __name__ == "__main__":
    main()
