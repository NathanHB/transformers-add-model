"""Run Harness² (Propose–Probe–Compose) on envs/ with a Claude Code executor and a Claude
improver (claude CLI), then judge the selected runs and the base runs with verify.sh's result.

  CLAUDE_CODE_OAUTH_TOKEN=... uv run --with-editable vendor/harness2 python scripts/h2/run.py jais2 --k 2
  ... --dry-run   # print the plan, no rollouts

Tasks within a domain run in order, so later tasks reuse the experience library of earlier ones.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness2.cli import _common as C
from harness2.cli.judge import collect_selections, judge_bases
from harness2.core import judge as J
from harness2.core.proposer import Proposer
from harness2.core.schedule import mode_token, run_domain

from h2.adapter import EXEC_MODEL, TmeAdapter

VERTEX_ENV = ("CLAUDE_CODE_USE_VERTEX", "ANTHROPIC_VERTEX_PROJECT_ID", "CLOUD_ML_REGION", "ANTHROPIC_MODEL")


class LocalClaudeProposer(Proposer):
    """harness2's claude_cli channel targets Claude on Vertex; use the local Claude Code login
    and its default model instead."""

    def env(self) -> dict[str, str]:
        return {k: v for k, v in super().env().items() if k not in VERTEX_ENV}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tasks", nargs="+", help="env names (see data/picked.txt)")
    p.add_argument("--k", type=int, default=2, help="task-level recursion budget")
    p.add_argument("--mode", choices=("parallel", "sequential"), default="parallel")
    p.add_argument("--tag", default="", help="separate namespace + library, e.g. per executor model")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    adapter = TmeAdapter()
    unknown = set(args.tasks) - set(adapter.tasks())
    if unknown:
        p.error(f"unknown tasks: {sorted(unknown)}")
    by_domain: dict[str, list[str]] = {}
    for t in args.tasks:
        by_domain.setdefault(adapter.domain_of(t), []).append(t)
    modes = (mode_token(args.mode),)
    runs_root = C.runs_root_for(adapter)
    ns_dir = runs_root / C.summary_namespace(adapter, args.k, seed=None, tag=args.tag)
    print(f"executor: claude-code {EXEC_MODEL} | improver: claude CLI | k={args.k} {args.mode}")
    print(f"domains: {by_domain}\nsummaries: {ns_dir}")
    if args.dry_run:
        return 0

    prop = LocalClaudeProposer(adapter.spec.channels["proposer"], audit_dir=runs_root / "_audit" / ns_dir.name)
    for domain, tasks in by_domain.items():
        res = run_domain(domain, tasks, args.k, adapter=adapter, prop=prop, runs_root=runs_root,
                         library_root=C.library_root_for(adapter, args.k, seed=None, tag=args.tag),
                         modes=modes, tag=args.tag)
        print(json.dumps(res, indent=1, default=str))

    judge_bases(adapter, ns_dir)
    rows = J.judge_selections(adapter, collect_selections(ns_dir, modes))
    J.write(rows, ns_dir / "judged.json")
    for r in rows:
        print(f"selected {r.task_id} {r.label} base={r.chosen_is_base} {r.n_passed}/{r.n_criteria} "
              f"all_pass={r.all_pass} {r.error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
