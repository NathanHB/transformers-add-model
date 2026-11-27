"""work/logs/<m>-{null,oracle}/details.json -> markdown table of env validation results."""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(m, run):
    try:
        return json.load(open(os.path.join(ROOT, "work", "logs", f"{m}-{run}", "details.json")))
    except FileNotFoundError:
        return None


def main():
    print("| env | PR | +lines | tests pass / skip / fail | pytest | verify total | null | oracle | failing oracle checks |")
    print("|---|---|---|---|---|---|---|---|---|")
    ok = 0
    for line in open(os.path.join(ROOT, "data", "picked.txt")):
        m = line.split()[0]
        meta = json.load(open(os.path.join(ROOT, "envs", m, "metadata.json")))
        null, orc = load(m, "null"), load(m, "oracle")
        if not orc:
            print(f"| {m} | #{meta['pr']} | {meta['oracle_diff']['additions']} | — | — | — | — | — | no result |")
            continue
        t = orc["tests"]
        secs = {c["name"]: c["seconds"] for c in orc["checks"]}
        r0 = int(null["passed"] == null["total"]) if null else "—"
        r1 = int(orc["passed"] == orc["total"])
        ok += r0 == 0 and r1 == 1
        bad = ", ".join(c["name"] for c in orc["checks"] if not c["ok"]) or ""
        tests = f"{t.get('passed')} / {t.get('skipped')} / {t.get('failures', 0) + t.get('errors', 0)}" if "passed" in t else "no junit"
        print(f"| {m} | [#{meta['pr']}]({meta['pr_url']}) | {meta['oracle_diff']['additions']} | {tests} | "
              f"{secs.get('pytest')}s | {sum(secs.values())}s | {r0} | **{r1}** | {bad} |")
    print(f"\nvalid (null=0, oracle=1): {ok}")


if __name__ == "__main__":
    main()
