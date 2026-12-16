"""Review an agent's model addition the way a transformers maintainer would.

  python3 reviewer-agent/review.py <trial dir> [<trial dir> ...] [--jobs N]

A trial dir is a Harbor trial of a task (<model>__<id>/ with verifier/agent.patch, the agent's whole diff). For each:

1. snapshot: transformers at the task's starting commit with the patch applied, plus, at its root, the PR as
   PATCH.diff (+ PATCH_INDEX.md), the two catalogs (catalogs.py) and the maintainers' rulebook (rulebook/);
2. four review passes in parallel, each Claude Sonnet (`claude -p`, read-only tools) on the snapshot, with its own
   topics (prompts/passes.json): reuse, config, rest (tests, docs, API...), conventions (the rulebook rule by rule);
3. one more call merges their issues (duplicates out).

Writes <trial dir>/review.json ({"issues": [{item, severity, where, what, instead, evidence, pass}], ...}) and prints
the review load (blocking 4, major 2, nit 0.5). About $2 and a few minutes per trial.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import catalogs  # noqa: E402
from build import REPO, ensure_commits  # noqa: E402  (build.py's transformers history)

PASSES = json.load(open(f"{HERE}/prompts/passes.json"))
TEMPLATE = open(f"{HERE}/prompts/review.md").read()
LOAD = {"blocking": 4, "major": 2, "nit": 0.5}

CLAUDE = ["claude", "-p", "--model", "sonnet", "--no-session-persistence", "--strict-mcp-config",
          "--setting-sources", "user", "--disable-slash-commands", "--output-format", "stream-json", "--verbose"]
TOOLS = "Read,Grep,Glob"

PREAMBLE = ("The task below is your full task. Do exactly what it says, using your read-only tools (Read, Grep, Glob) "
            "on the repository snapshot, your working directory. Your final message must be the JSON answer only.\n\n")
READ_RULEBOOK_FIRST = ("Before anything else, after PATCH_INDEX.md and PATCH.diff, open the REVIEW_RULEBOOK/ files your "
                       "task names (section \"The maintainers' rulebook\" or \"Rulebook sweep\") with the Read tool. A "
                       "review that never opened them is rejected.\n\n")
# a pass that answered without reading the PR, or without opening the rulebook, is retried once with one of these
RETRY_READ_PATCH = ("IMPORTANT: your previous attempt answered without reading anything. The pull request is ONLY in "
                    "PATCH.diff: start by reading PATCH_INDEX.md and PATCH.diff with the Read tool, then open the "
                    "repository files that confirm each issue. An answer given without tool calls is rejected.\n\n")
RETRY_READ_RULEBOOK = ("IMPORTANT: your previous attempt never opened REVIEW_RULEBOOK/. Read the rulebook files named in "
                       "the task (all of RULES.md, with offsets if it is long) before you answer, and check the diff "
                       "against each rule.\n\n")
MERGE = """You merge the issue lists of the focused reviewers of the same pull request (adding the model `{model}`)
into one list. Rules:
- One issue per distinct ask and place. Two issues are duplicates only if they ask for the same change at the same
  place (same file and class/function, or the same PR-wide ask); then keep one, with the clearest wording and all
  the evidence. Different asks at the same place, or the same ask at different places, stay separate.
- Never drop a non-duplicate issue; never invent one; keep each issue's `item`, `where`, `pass` and `evidence`.
- Severity: keep the reviewers' severity, except `blocking` without repository evidence becomes `major`.
Reply with the JSON object only, same schema as the input: {{"issues": [...], "rounds_estimate": "..."}}.

Input (all reviewers):
{issues}
"""


def review(trial):
    m = os.path.basename(trial.rstrip("/")).split("__")[0]
    patch = os.path.join(trial, "verifier", "agent.patch")
    snap = snapshot(m, patch)
    try:
        prompts = {name: prompt(name, m, snap) for name in PASSES}
        with ThreadPoolExecutor(len(prompts)) as ex:
            passes = dict(zip(prompts, ex.map(lambda n: review_pass(n, prompts[n], snap), prompts)))
        found = [i for p in passes.values() for i in p["issues"]]
        if not found and all(p["error"] for p in passes.values()):
            return f"{m}: review failed: " + "; ".join(f"{n}: {p['error']}" for n, p in passes.items())[:300]
        merged, cost = merge(found, m, snap) if found else ({}, 0)
    finally:
        shutil.rmtree(snap, ignore_errors=True)

    issues = merged.get("issues") or found
    for i in issues:  # the merge must not upgrade an unverified claim
        if unverified(i) and severity(i) == "blocking":
            i["severity"] = "major"
    cost += sum(p["cost"] for p in passes.values())
    out = os.path.join(trial, "review.json")
    json.dump({"issues": issues,
               "rounds_estimate": merged.get("rounds_estimate") or passes["reuse"]["rounds_estimate"],
               "cost_usd": cost,
               "passes": {n: {"issues": len(p["issues"]), "attempts": p["attempts"], "error": p["error"]}
                          for n, p in passes.items()}},
              open(out, "w"), indent=1)
    load = sum(LOAD.get(severity(i), 0) for i in issues)
    return f"{m}: {len(issues)} issues, review load {load:g}, ${cost:.2f} -> {out}"


# ------------------------------------------------------------------------------------------------ the snapshot

def snapshot(m, patch):
    """A temp folder: transformers at the task's starting commit with the patch applied, and next to it the PR
    (PATCH.diff, PATCH_INDEX.md), the catalogs and the rulebook."""
    parent = json.load(open(os.path.join(os.path.dirname(HERE), "models", f"{m}.json")))["parent"]
    ensure_commits(parent)
    snap = tempfile.mkdtemp(prefix=f"review_{m}_")
    subprocess.run(f"git -C {REPO} archive {parent} | tar -x -C {snap}", shell=True, check=True)
    subprocess.run(["git", "apply", "--whitespace=nowarn", "--reject", patch], cwd=snap, capture_output=True)
    diff = open(patch).read()
    write(snap, "PATCH.diff", diff)
    write(snap, "PATCH_INDEX.md", patch_index(diff))
    write(snap, "CANONICAL_ATLAS.md", catalogs.atlas(snap, m))
    write(snap, "CONFIG_CATALOG.md", catalogs.configs(snap, m))
    shutil.copytree(f"{HERE}/rulebook", f"{snap}/REVIEW_RULEBOOK")
    return snap


def patch_index(diff):
    """Each changed file with its line range in PATCH.diff."""
    out, line = ["# Files changed by the pull request (line ranges in PATCH.diff)", ""], 1
    for chunk in re.split(r"(?m)^(?=diff --git )", diff):
        if not chunk:
            continue
        n = chunk.count("\n")
        if f := re.match(r"diff --git a/(\S+) b/", chunk):
            added = sum(1 for x in chunk.splitlines() if x.startswith("+") and not x.startswith("+++"))
            out.append(f"- `{f.group(1)}`: PATCH.diff lines {line}-{line + n - 1} (+{added} lines)")
        line += n
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ the passes

def prompt(name, m, snap):
    p = PASSES[name]
    changed = re.findall(r"(?m)^diff --git a/\S+ b/(\S+)", open(f"{snap}/PATCH.diff").read())
    generated = [f for f in changed if f.endswith(".py") and os.path.isfile(f"{snap}/{f}")
                 and "automatically generated from" in open(f"{snap}/{f}", errors="replace").read(600)]
    specific = p["specific"]
    if "{atlas}" in specific:  # the reuse pass gets the canonical bases inline
        specific = specific.replace("{atlas}", catalogs.atlas(snap, m, canonical_only=True))
    return TEMPLATE.format(model=m, title=p["title"], generated=", ".join(generated) or "(none)",
                           checklist="\n".join(f"- {c}" for c in p["checklist"]), specific=specific,
                           frequent=p["frequent"])


def review_pass(name, text, snap):
    """One pass: ask, and retry once if the answer came without reading the PR or the rulebook."""
    attempts, answer, error = [], None, ""
    prefix = READ_RULEBOOK_FIRST
    for _ in range(2):
        try:
            answer, stats, error = claude(prefix + PREAMBLE + text, snap)
        except subprocess.TimeoutExpired:
            answer, stats, error = None, {"cost": 0, "tool_calls": 0, "read_patch": False, "read_rulebook": False}, "timeout"
        attempts.append(stats)
        read_patch = stats["tool_calls"] and stats["read_patch"]
        if answer is not None and read_patch and stats["read_rulebook"]:
            break
        prefix = RETRY_READ_RULEBOOK if read_patch else RETRY_READ_PATCH
    issues = []
    for i in (answer or {}).get("issues", []):
        i = dict(i, **{"pass": name})
        if unverified(i) and severity(i) in ("blocking", "major"):  # a claim without evidence is a nit at most
            i["severity_raw"], i["severity"] = i.get("severity"), "nit"
        issues.append(i)
    return {"issues": issues, "rounds_estimate": (answer or {}).get("rounds_estimate"), "attempts": attempts,
            "cost": sum(a["cost"] for a in attempts), "error": error if answer is None else ""}


def merge(issues, m, snap):
    try:
        answer, stats, _ = claude(MERGE.format(model=m, issues=json.dumps({"issues": issues}, indent=1)), snap, tools=False)
        return answer or {}, stats["cost"]
    except subprocess.TimeoutExpired:
        return {}, 0


def claude(text, cwd, tools=True):
    """One `claude -p` call. Returns (the JSON answer or None, stats, error)."""
    cmd = CLAUDE + (["--tools", TOOLS, "--allowedTools", TOOLS] if tools else ["--tools", ""])
    r = subprocess.run(cmd, input=text, capture_output=True, text=True, cwd=cwd, timeout=2400)
    calls, result = [], None
    for line in r.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "assistant":
            calls += [c for c in (event.get("message") or {}).get("content") or [] if c.get("type") == "tool_use"]
        elif event.get("type") == "result":
            result = event
    stats = {"tool_calls": len(calls), "cost": (result or {}).get("total_cost_usd") or 0,
             "read_patch": any("PATCH" in json.dumps(c.get("input") or {}) for c in calls),
             "read_rulebook": any(c.get("name") == "Read" and "REVIEW_RULEBOOK/" in str((c.get("input") or {}).get("file_path"))
                                  for c in calls)}
    if not result or result.get("is_error"):
        return None, stats, (str((result or {}).get("result")) or r.stderr)[-2000:]
    try:
        text = re.sub(r"^```(?:json)?|```$", "", str(result.get("result", "")).strip(), flags=re.M).strip()
        return json.loads(text[text.find("{"):text.rfind("}") + 1]), stats, ""
    except json.JSONDecodeError:
        return None, stats, "unparsable: " + str(result.get("result"))[-1500:]


def unverified(issue):
    evidence = str(issue.get("evidence") or "").strip()
    return not evidence or evidence.lower().startswith("unverified")


def severity(issue):
    return str(issue.get("severity")).lower()


def write(snap, name, text):
    open(os.path.join(snap, name), "w").write(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trials", nargs="+")
    p.add_argument("--jobs", type=int, default=1, help="trials reviewed at once (5 Claude calls each)")
    a = p.parse_args()
    trials = [os.path.abspath(t) for pat in a.trials for t in (glob.glob(pat) or [pat])]
    with ThreadPoolExecutor(a.jobs) as ex:
        for line in ex.map(review, trials):
            print(line, flush=True)
