"""Evaluate the `parents` tool on agent rounds (recall vs the judges) and merged PRs (false positives).

  python task-template/tools/self_review/tests/eval_parents.py <scratch dir>

Agent rounds: each round's agent.patch applied to a worktree of the parent commit; recall = fraction of the
judges' parent_choice / delta_only issues whose location or text names a class the tool flags. Merged PRs: the
parent commit plus the env's oracle patch; every finding there is a candidate false positive (listed).
"""

import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CACHE = os.path.join(ROOT, ".cache", "transformers")
K = os.path.expanduser("~/repos/transformers-add-model/data/v2/review_traces/kimi")
B = f"{K}/blind"
ITEMS = {"parent_choice", "delta_only"}

AGENT = [  # (model, label, patch dir, judge answers)
    ("minimax_m2", "MiniMax r0", "minimax_m2", [f"{B}/r00.answer.json"]),
    ("minimax_m2", "MiniMax r1", "minimax_m2_revise", [f"{B}/r03.answer.json"]),
    ("minimax_m2", "MiniMax r2", "minimax_m2_revise2", [f"{B}/r04.answer.json"]),
    ("minimax_m2", "MiniMax r3", "minimax_m2_revise3", [f"{B}/r05.answer.json"]),
    ("minimax_m2", "MiniMax r4", "minimax_m2_revise4", [f"{B}/r07.answer.json"]),
    ("minimax_m2", "MiniMax r5", "minimax_m2_revise5", [f"{B}/r08.answer.json"]),
    ("deepseek_v4", "DeepSeek run2", "deepseek_v4", [f"{B}/r01.answer.json"]),
    ("deepseek_v4", "DeepSeek run3", "deepseek_v4_pi3", [f"{B}/r02.answer.json"]),
    ("deepseek_v4", "DeepSeek rev1", "deepseek_v4_revise", [f"{B}/r06.answer.json", f"{B}/kimi/r06.answer.json"]),
    *[("deepseek_v4", f"DeepSeek rev{n}", f"deepseek_v4_revise{n}", [f"{B}/kimi/deepseek_v4_r{n}.answer.json"])
      for n in range(2, 7)],
]
MERGED = ["minimax_m2", "deepseek_v4", "solar_open", "axk1"]


def sh(*cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def tree(scratch, name, parent, patches):
    path = os.path.join(scratch, name)
    if not os.path.isdir(path):
        sh("git", "-C", CACHE, "worktree", "add", "-q", "-f", "--detach", path, parent)
        for p in patches:
            r = sh("git", "-C", path, "apply", "--binary", p)
            if r.returncode:
                print(f"  ! {name}: {p} doesn't apply: {r.stderr[:200]}")
    return path


def run_tool(model, path, parent):
    t0 = time.time()
    r = sh(sys.executable, os.path.join(ROOT, "task-template", "tools", "self_review"), model, "parents", "--repo", path,
           "--base", parent, "--json")
    try:
        return json.loads(r.stdout), time.time() - t0
    except json.JSONDecodeError:
        print("  ! tool failed:", r.stderr[-500:])
        return [], time.time() - t0


def flagged_classes(findings):
    """Class names the findings are about, plus the method names of copied_method findings (Class.method)."""
    out = set()
    for f in findings:
        m = re.match(r"(\w+)(?:\.(\w+))?", f["what"])
        if m:
            out.add(m.group(1))
            if m.group(2) and not m.group(2).startswith("__"):
                out.add(m.group(2))
    return out


def recall(findings, answers, prefix):
    issues = [i for a in answers if os.path.isfile(a) for i in json.load(open(a)).get("issues", [])
              if i.get("item") in ITEMS]
    cls = flagged_classes(findings)
    # also match the class's role without the model prefix (reviews often say "the MoE block")
    roles = {c[len(prefix):] for c in cls if prefix and c.startswith(prefix)}
    hit = []
    for i in issues:
        text = f"{i.get('where', '')} {i.get('what', '')}"
        hit.append(any(c in text for c in cls) or any(r and r in text for r in roles))
    return issues, hit


def main():
    scratch = sys.argv[1]
    os.makedirs(scratch, exist_ok=True)
    spec = {m: json.load(open(os.path.join(ROOT, "models", f"{m}.json"))) for m in {a[0] for a in AGENT} | set(MERGED)}
    rows = []
    print("== agent rounds")
    for model, label, pdir, answers in AGENT:
        parent = spec[model]["parent"]
        path = tree(scratch, f"ag-{pdir}", parent, [f"{K}/{pdir}/agent.patch"])
        findings, secs = run_tool(model, path, parent)
        prefix = next((re.match(r"(\w+?)PreTrainedModel", f["what"]).group(1) for f in findings
                       if re.match(r"\w+?PreTrainedModel", f["what"])), "")
        prefix = prefix or {"minimax_m2": "MiniMaxM2", "deepseek_v4": "DeepseekV4"}[model]
        issues, hit = recall(findings, answers, prefix)
        kinds = {}
        for f in findings:
            kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
        rows.append({"label": label, "kinds": kinds, "issues": len(issues), "recalled": sum(hit), "seconds": round(secs, 1),
                     "missed": [i["what"][:110] for i, h in zip(issues, hit) if not h]})
        print(f"{label:<15} findings {sum(kinds.values()):>2} {kinds}  judge reuse issues {len(issues)}, "
              f"recalled {sum(hit)}  ({secs:.1f}s)")
        for m in rows[-1]["missed"]:
            print(f"     missed: {m}")
    print("\n== merged PRs (false positives)")
    for model in MERGED:
        parent = spec[model]["parent"]
        task = os.path.join(ROOT, "tasks", model, "solution")
        patches = [os.path.join(task, "oracle.patch")] + \
            ([os.path.join(task, "reference_fix.patch")] if os.path.isfile(os.path.join(task, "reference_fix.patch")) else [])
        path = tree(scratch, f"merged-{model}", parent, patches)
        findings, secs = run_tool(model, path, parent)
        rows.append({"label": f"merged {model}", "findings": findings, "seconds": round(secs, 1)})
        print(f"merged {model:<12} findings {len(findings)}  ({secs:.1f}s)")
        for f in findings:
            print(f"     {f['kind']}: {f['what'][:140]}")
    json.dump(rows, open(os.path.join(scratch, "eval_parents.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
