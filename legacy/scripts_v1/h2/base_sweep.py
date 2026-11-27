"""Base-harness rollouts over several envs, to find where an executor model fails.

  H2_EXEC_MODEL=anthropic/claude-haiku-5-5 CLAUDE_CODE_OAUTH_TOKEN=... \\
    uv run --with-editable vendor/harness2 python scripts/h2/base_sweep.py --tag haiku jais2 mellum ...

Rollouts go through the same adapter as harness2 (run_id base-<tag>-<model>, so reruns reuse
graded trials), three at a time. Prints one line per env with the reward and failing checks.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from h2.adapter import EXEC_MODEL, TmeAdapter


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tasks", nargs="+")
    p.add_argument("--tag", required=True, help="names the run ids, e.g. the executor model")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    adapter = TmeAdapter()

    def one(task: str) -> str:
        try:
            d = adapter.execute(task, None, f"base-{args.tag}-{task}")
            s = adapter.score(d, task) or {}
            failing = [k for k, ok in (s.get("checks") or {}).items() if not ok]
            tests = s.get("tests") or {}
            return (f"{task:<20} {s.get('n_passed')}/{s.get('n_criteria')} all_pass={s.get('all_pass')} "
                    f"tests={tests.get('passed')}p/{tests.get('failures', 0) + tests.get('errors', 0)}f "
                    f"failing={failing}")
        except Exception as exc:
            return f"{task:<20} ERROR {type(exc).__name__}: {exc}"

    print(f"executor: {EXEC_MODEL}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for line in pool.map(one, args.tasks):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
