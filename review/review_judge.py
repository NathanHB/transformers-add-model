"""LLM-judge side of the review score: the prompt for one diff, and the score of the judge's answer.

  python review_judge.py prompt <agent.patch> <model> [--repo <dir>] [--atlas <dir>] [--checks review.json] > prompt.md
  python review_judge.py score <answer.json> [--checks review.json] > judge.json

The judge lists the issues a maintainer would raise, each under a category of review/rubric.json
with a severity; the review load is their weighted count (blocking 4, major 2, nit 0.5). With --repo it gets
a read-only copy of the repository at the PR's starting commit (no git history) to check that what it says
already exists does. It sees the diff and, if given, review_checks.py's mechanical findings, never the
agent's messages. It runs outside the sandbox (offline, after grading); the reward stays the equivalence
grader's.
"""

import argparse
import json
import os
import re

RUBRIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rubric.json")

PROMPT = """You review a pull request that adds the model `{model}` to huggingface/transformers, the way its
maintainers do: standardize, reuse what exists, collapse to what released checkpoints use. The model
already matches its original implementation numerically; judge only how it is written.
{repo}
List every issue a maintainer would raise on this diff, each under one category below, with a severity.
Group repeats of the same ask into one issue. Do not raise anything outside the diff. Files generated from a
modular file (and conversion scripts) were removed from the diff on purpose: don't raise their absence.

## Severities
{severities}

## Categories
{items}
{checks}
## Diff
```diff
{patch}
```

Reply with JSON only:
{output}
"""

REPO = """
The repository at the PR's starting commit (before this PR, no git history) is at `{path}`. Read it
(read-only) to check your claims: before saying a block, class or API already exists, open it there and
cite its path:line in `instead`. Drop any claim you can't confirm in that copy. Do not modify anything,
and do not use git, the network or any other copy of transformers.
"""

ATLAS = """
Below is what the Transformers Block Atlas (blocks grouped by features: rope kind, qk_norm, sinks, router
scoring, ...) and a code-similarity search over the starting commit say about the classes this diff defines.
For each class that overrides its parent, check the listed candidates (closest code first) in the repository
copy: if one already computes what the new class computes with fewer overrides, that is a `parent_choice`
issue; cite it. The lists are leads, not verdicts: a candidate counts only if you confirmed it in the code.

{brief}
"""


def prompt(patch, model, repo=None, checks=None, atlas=None):
    rubric = json.load(open(RUBRIC))
    items = "\n".join(f"- `{i['id']}` ({', '.join(i['dimensions'])}): {i['question']}"
                      + (f" {i['how']}" if i["how"] else "") for i in rubric["items"])
    severities = "\n".join(f"- `{k}` (weight {v['weight']}): {v['means']}" for k, v in rubric["severity"].items())
    found = ""
    if checks:
        failed = [c for c in json.load(open(checks))["checks"] if c["ok"] is False]
        if failed:
            found = "\n## Mechanical findings (verified)\n" + "\n".join(
                f"- {c['name']}: {c['why']}. Agent: {json.dumps(c['agent'])[:300]}" for c in failed) + "\n"
    brief = ""
    if atlas and repo:
        from atlas_brief import brief as atlas_brief

        brief = ATLAS.format(brief=atlas_brief(open(patch).read(), repo, atlas, {model}))
    context = (REPO.format(path=repo) if repo else "") + brief
    return PROMPT.format(model=model, repo=context, severities=severities, items=items,
                         checks=found, patch=open(patch).read(), output=json.dumps(rubric["output"], indent=1))


def load(answer):
    """Weighted issue count of a judge answer, per severity and per category."""
    rubric = json.load(open(RUBRIC))
    weights = {k: v["weight"] for k, v in rubric["severity"].items()}
    got = json.load(open(answer))
    issues = got.get("issues", [])
    by_severity = {k: sum(str(i.get("severity")).lower() == k for i in issues) for k in weights}
    by_item = {}
    for i in issues:
        by_item[i.get("item")] = by_item.get(i.get("item"), 0) + weights.get(str(i.get("severity")).lower(), 0)
    load_ = sum(weights[k] * n for k, n in by_severity.items())
    return {"review_load": load_, "judge_score": round(1 / (1 + load_ / 10), 3), "issues": len(issues),
            "by_severity": by_severity, "by_item": dict(sorted(by_item.items(), key=lambda kv: -kv[1])),
            "rounds_estimate": got.get("rounds_estimate")}


def filter_patch(text):
    """What a reviewer reads: drop generated files (modular banner), conversion scripts and utils/."""
    keep = []
    for chunk in re.split(r"(?m)^(?=diff --git )", text):
        m = re.match(r"diff --git a/(\S+) b/", chunk)
        if not m:
            continue
        path = m.group(1)
        if path.startswith("utils/") or re.search(r"/convert_[^/]*\.py$", path) or "automatically generated from" in chunk[:3000]:
            continue
        keep.append(chunk)
    return "".join(keep)


def score(answer, checks=None):
    out = load(answer)
    if checks:
        mech = json.load(open(checks))
        out["mechanical_score"] = mech["score"]
        if mech["score"] is not None:
            out["review_score"] = round((out["judge_score"] + mech["score"]) / 2, 3)
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prompt")
    pp.add_argument("patch")
    pp.add_argument("model")
    pp.add_argument("--repo")
    pp.add_argument("--atlas", help="a folder with atlas.json (the Block Atlas); with --repo, adds the atlas brief")
    pp.add_argument("--checks")
    sp = sub.add_parser("score")
    sp.add_argument("answer")
    sp.add_argument("--checks")
    a = p.parse_args()
    if a.cmd == "prompt":
        print(prompt(a.patch, a.model, a.repo, a.checks, a.atlas))
    else:
        print(json.dumps(score(a.answer, a.checks), indent=1))


if __name__ == "__main__":
    main()
