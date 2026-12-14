"""The reviewer behind review.py: Claude Sonnet (`claude -p`, read-only tools) reviews a model-addition PR in focused
passes, then a merge call dedups their issues.

- The diff is not inlined: it is written to PATCH.diff (+ PATCH_INDEX.md with each file's line range) at the snapshot
  root, so the reviewer has to read files; CANONICAL_ATLAS.md (atlas_catalog.py) and CONFIG_CATALOG.md
  (config_catalog.py) sit next to it, listing only classes of the snapshot, without the model under review.
- Passes run in parallel (prompts/max.md + prompts/max_passes.json): reuse (with the canonical bases inline), config +
  released paths + weight loading, the rest (tests, docs, API, scope, ...), and with `rulebook` the maintainers'
  rulebook rule by rule (rulebook/, copied into the snapshot as REVIEW_RULEBOOK/).
- With `full_pr` the reviewer sees the whole PR (generated files and conversion scripts included) and is told the repo
  checks already passed.
- Each pass runs with `--output-format stream-json`: a pass that made no tool call, never read PATCH.diff or (with the
  rulebook) never opened it is retried once with a stricter preamble.
- Every issue carries `evidence` (repository path:line it opened); a claim without evidence is capped at `nit`.
Answer: {"issues": [{item, severity, where, what, instead, evidence, pass}], "rounds_estimate", ...} (rubric.json).
"""

import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = os.path.join(HERE, "prompts")
TOOLS = "Read,Grep,Glob"
TIMEOUT = 2400
BASE = ["claude", "-p", "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "user",
        "--disable-slash-commands"]
PREAMBLE = ("The task below is your full task. Do exactly what it says, using your read-only tools (Read, Grep, Glob) "
            "on the repository snapshot, your working directory. Your final message must be the JSON answer only.\n\n")
STRICT = ("IMPORTANT: your previous attempt answered without reading anything. The pull request is ONLY in "
          "PATCH.diff: start by reading PATCH_INDEX.md and PATCH.diff with the Read tool, then open the repository "
          "files that confirm each issue. An answer given without tool calls is rejected.\n\n")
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


def index_patch(patch):
    """PATCH_INDEX.md: each changed file with its line range in PATCH.diff."""
    out, line = ["# Files changed by the pull request (line ranges in PATCH.diff)", ""], 1
    for chunk in re.split(r"(?m)^(?=diff --git )", patch):
        if not chunk:
            continue
        n = chunk.count("\n")
        m = re.match(r"diff --git a/(\S+) b/", chunk)
        if m:
            added = sum(1 for x in chunk.splitlines() if x.startswith("+") and not x.startswith("+++"))
            out.append(f"- `{m.group(1)}`: PATCH.diff lines {line}-{line + n - 1} (+{added} lines)")
        line += n
    return "\n".join(out) + "\n"


def prepare(snap, patch_text, model):
    import atlas_catalog
    import config_catalog
    open(os.path.join(snap, "PATCH.diff"), "w").write(patch_text)
    open(os.path.join(snap, "PATCH_INDEX.md"), "w").write(index_patch(patch_text))
    names = atlas_catalog.defined_in_snapshot(snap)
    full, _, _ = atlas_catalog.render(names, exclude_model=model)
    open(os.path.join(snap, "CANONICAL_ATLAS.md"), "w").write(full)
    open(os.path.join(snap, "CONFIG_CATALOG.md"), "w").write(config_catalog.render(config_catalog.scan(snap, model)))
    inline, _, _ = atlas_catalog.render(names, exclude_model=model, canonical_only=True)
    return inline


def output_schema():
    rubric = json.load(open(os.path.join(HERE, "rubric.json")))
    ck = json.load(open(f"{PROMPTS}/checklist_v2.json"))["items"]
    out = dict(rubric["output"])
    out["issues"] = [dict(out["issues"][0], item="<checklist id: " + " | ".join(i["id"] for i in ck) + ">",
                          evidence="repository path:line locations you opened to confirm it (or \"unverified\")")]
    return out


RULEBOOK = os.path.join(HERE, "rulebook")
RULEBOOK_NOTE = """

## The maintainers' rulebook for your topics (REVIEW_RULEBOOK/ at the snapshot root; not part of the PR)
Before you answer, read {refs} in `REVIEW_RULEBOOK/` and check the diff against every rule there that falls under
your topics. A rule applies only if this snapshot already has the mechanism it names (grep for it); name the rule
in `what` when you raise an issue from it."""


HANDWRITTEN_ONLY = """Hand-written files only: files generated from a modular file (`modeling_*.py`,
  `configuration_*.py`, ... with an "automatically generated from" banner) and conversion scripts are left out on
  purpose."""
WHOLE_PR = """It is the WHOLE pull request, as a reviewer sees it on GitHub: the
  hand-written files, the files generated from the modular file (review the modular file; read the generated one to
  check what it produces), conversion scripts, docs, tests and any utils/ changes."""
CHECKS_PASSED = """

## Repository checks already pass on this pull request
The repository's own consistency checks were run on this exact change and pass: utils/check_repo.py, check_inits,
check_copies, check_modular_conversion, check_config_attributes, check_config_docstrings, check_dummies,
check_doc_toc, check_doctest_list, update_metadata, auto-mapping checks and ruff (check + format). So the model is
registered everywhere this version of the library requires: do not raise missing registrations, `__init__` exports,
auto mappings, toctree entries or formatting unless you can name the specific check above that would fail and why."""


def pass_prompt(name, model, omitted, generated, atlas_inline, rulebook=False, full_pr=False):
    P = json.load(open(f"{PROMPTS}/max_passes.json"))["passes"][name]
    ck = {i["id"]: i["ask"] for i in json.load(open(f"{PROMPTS}/checklist_v2.json"))["items"]}
    specific = P["specific"].replace("{atlas}", atlas_inline if P.get("atlas_inline") else "")
    if rulebook and P.get("rulebook_refs"):
        specific += RULEBOOK_NOTE.format(refs=P["rulebook_refs"])
    om = ("\n  These changed files were cut from PATCH.diff for size: read them directly in the repository: "
          + ", ".join(omitted) + ".") if omitted else ""
    text = open(f"{PROMPTS}/max.md").read()
    if full_pr:
        assert HANDWRITTEN_ONLY in text
        text = text.replace(HANDWRITTEN_ONLY, WHOLE_PR)
        specific += CHECKS_PASSED
    return text.format(
        model=model, pass_title=P["title"], omitted=om, generated=", ".join(generated) or "(none)",
        checklist="\n".join(f"- `{i}`: {ck[i]}" for i in P["items"] if i in ck), pass_specific=specific,
        frequent=P["frequent"], output=json.dumps(output_schema(), indent=1))


def parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", str(text).strip(), flags=re.M).strip()
    return json.loads(text[text.find("{"):text.rfind("}") + 1])


def run_stream(prompt, cwd, model, tools=True):
    """One claude -p call with stream-json; returns (answer dict or None, stats, error text)."""
    cmd = BASE + ["--model", model, "--output-format", "stream-json", "--verbose"]
    cmd += ["--tools", TOOLS, "--allowedTools", TOOLS] if tools else ["--tools", ""]
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd, timeout=TIMEOUT)
    calls, read_patch, result, reads = {}, False, None, []
    for line in r.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "assistant":
            for c in (ev.get("message") or {}).get("content") or []:
                if c.get("type") == "tool_use":
                    calls[c.get("name")] = calls.get(c.get("name"), 0) + 1
                    if "PATCH" in json.dumps(c.get("input") or {}):
                        read_patch = True
                    if c.get("name") == "Read":
                        reads.append(str((c.get("input") or {}).get("file_path", ""))[-120:])
        elif ev.get("type") == "result":
            result = ev
    stats = {"tool_calls": calls, "n_tool_calls": sum(calls.values()), "read_patch": read_patch,
             "rulebook_reads": [p.split("REVIEW_RULEBOOK/")[1] for p in reads if "REVIEW_RULEBOOK/" in p],
             "num_turns": (result or {}).get("num_turns"), "cost_usd": (result or {}).get("total_cost_usd", 0) or 0,
             "duration_ms": (result or {}).get("duration_ms")}
    if not result or result.get("is_error"):
        return None, stats, (str((result or {}).get("result")) or r.stderr)[-2000:]
    try:
        return parse_json(result.get("result", "")), stats, ""
    except json.JSONDecodeError:
        return None, stats, "unparsable: " + str(result.get("result"))[-1500:]


RULEBOOK_STRICT = ("IMPORTANT: your previous attempt never opened REVIEW_RULEBOOK/. Read the rulebook files named in "
                   "the task (all of RULES.md, with offsets if it is long) before you answer, and check the diff "
                   "against each rule.\n\n")


RULEBOOK_FIRST = ("Before anything else, after PATCH_INDEX.md and PATCH.diff, open the REVIEW_RULEBOOK/ files your task "
                  "names (section \"The maintainers' rulebook\" or \"Rulebook sweep\") with the Read tool. A review "
                  "that never opened them is rejected.\n\n")


def one_pass(name, prompt, snap, model):
    stats_all, ans, err = [], None, ""
    needs_rules = "REVIEW_RULEBOOK/" in prompt
    for attempt in range(2):
        prefix = RULEBOOK_FIRST if needs_rules else ""
        if attempt:
            st0 = stats_all[-1]
            prefix = STRICT if not (st0["n_tool_calls"] and st0["read_patch"]) else RULEBOOK_STRICT
        try:
            ans, st, err = run_stream(prefix + PREAMBLE + prompt, snap, model)
        except subprocess.TimeoutExpired:
            st, err = {"timeout": True, "cost_usd": 0, "n_tool_calls": 0, "read_patch": False}, "timeout"
        stats_all.append(st)
        if ans is not None and st["n_tool_calls"] > 0 and st["read_patch"] and (
                not needs_rules or st.get("rulebook_reads")):
            break
    issues = []
    for x in (ans or {}).get("issues", []):
        x = dict(x, **{"pass": name})
        ev = str(x.get("evidence") or "").strip()
        if (not ev or ev.lower().startswith("unverified")) and str(x.get("severity")).lower() in ("blocking", "major"):
            x["severity_raw"], x["severity"] = x.get("severity"), "nit"  # unconfirmed claims are capped at nit
        issues.append(x)
    return {"name": name, "issues": issues, "rounds_estimate": (ans or {}).get("rounds_estimate"),
            "attempts": stats_all, "error": err if ans is None else ""}


def review(patch_file, model_name, snap, omitted, generated, out, model="sonnet", prompts_dir=None, rulebook=False,
           full_pr=False):
    """Run the three passes (+ the rulebook sweep when `rulebook`, sonnet_deep) + merge; write the answer JSON to
    `out`. Returns (rc, log, cost)."""
    import shutil
    patch = open(patch_file).read()
    atlas_inline = prepare(snap, patch, model_name)
    names = ["reuse", "config", "rest"]
    if rulebook:
        shutil.copytree(RULEBOOK, os.path.join(snap, "REVIEW_RULEBOOK"), dirs_exist_ok=True)
        names.append("conventions")
    prompts = {n: pass_prompt(n, model_name, omitted, generated, atlas_inline, rulebook, full_pr) for n in names}
    if prompts_dir:
        for n, p in prompts.items():
            open(f"{prompts_dir}.{n}.prompt.md", "w").write(p)
    with ThreadPoolExecutor(len(names)) as ex:
        res = list(ex.map(lambda n: one_pass(n, prompts[n], snap, model), names))
    union = [x for r in res for x in r["issues"]]
    cost = sum(a.get("cost_usd", 0) for r in res for a in r["attempts"])
    merged, mstats = None, {}
    if union:
        try:
            merged, mstats, _ = run_stream(MERGE.format(model=model_name, issues=json.dumps(
                {"issues": union}, indent=1)), snap, model, tools=False)
        except subprocess.TimeoutExpired:
            merged = None
        cost += mstats.get("cost_usd", 0)
    issues = (merged or {}).get("issues") if merged and merged.get("issues") else union
    for x in issues:  # the merge must not upgrade an unverified claim
        ev = str(x.get("evidence") or "").strip()
        if str(x.get("severity")).lower() == "blocking" and (not ev or ev.lower().startswith("unverified")):
            x["severity"] = "major"
    if not any(r["issues"] for r in res) and all(r["error"] for r in res):
        return 1, "; ".join(r["name"] + ": " + r["error"] for r in res), cost
    ans = {"issues": issues, "rounds_estimate": (merged or {}).get("rounds_estimate") or res[0]["rounds_estimate"],
           "_passes": [{k: r[k] for k in ("name", "attempts", "error")} | {"n_issues": len(r["issues"])} for r in res],
           "_merge": {"n_in": len(union), "n_out": len(issues), "used": bool(merged and merged.get("issues")),
                      **{k: mstats.get(k) for k in ("cost_usd", "num_turns")}},
           "_claude": {"cost_usd": cost, "num_turns": sum((a.get("num_turns") or 0) for r in res for a in r["attempts"]),
                       "tool_calls": sum(a.get("n_tool_calls", 0) for r in res for a in r["attempts"])}}
    with open(out, "w") as f:
        json.dump(ans, f, indent=1)
    return 0, "", cost
