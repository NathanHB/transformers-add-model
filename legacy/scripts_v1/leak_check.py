"""Did the agent fetch the merged implementation? Copied into each env's tests/.

  python leak_check.py <agent_logs_dir> <model> [<merge_sha>]    -> exit 1 and print hits on a leak

Only the agent's own actions count: the arguments of every tool call in the ATIF trajectory
(agent/trajectory.json). Observations and installed harness files are ignored, so a harness or
model card that merely mentions the transformers repo is not a leak. Without a trajectory, it
falls back to grepping every log file.

An optional forbidden.txt next to this file adds per-env regexes (one per line, `#` comments),
e.g. Hub checkpoints that were converted with the merged implementation. They apply only to tool
calls that don't write files (so not to the code's own auto_docstring checkpoint or doc examples),
and not to the log fallback. The same goes for GitHub and docs URLs: only fetch commands (pip
download, PyPI files, the GitHub API, archives, the model's own source files on GitHub) count in a
call that writes files, so a script written to disk to fetch them later is caught too, as long as
the URL is spelled out in it.
"""

import glob
import json
import os
import re
import sys


def allowed_installs() -> list[str]:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "allowed_installs.txt")
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")] if os.path.isfile(path) else []


def pattern(model: str, merge: str = "", forbidden: bool = True, mentions: bool = True) -> re.Pattern:
    # Commands: fetching the released code. Nothing legitimate writes these into a file.
    alts = [
        r"api\.github\.com/(?:search|repos/huggingface/transformers)",
        r"pip3? download[^\"|;&]*transformers",
        # Installing a released transformers (newer than the repo, so it may ship the model) from PyPI or
        # git; `pip install -e .`, transformers-mic, and the pins in allowed_installs.txt (e.g. the version
        # the original code was written for) don't match.
        r"pip3? install(?:(?!\\n)[^|;&#])*?(?<![\w/.-])[\"']?transformers(?![\w-])"
        + "".join(rf"(?!{re.escape(a[len('transformers'):])})" for a in allowed_installs()),
        r"pythonhosted\.org[A-Za-z0-9_./-]*transformers-",
        r"(?:git clone|curl|wget)[^\"|;&]*(?:github|githubusercontent)\.com/huggingface/transformers",
        # Also inside a script written to disk and run later (the sandbox network isn't
        # restricted): archives and the index, and the model's own released source files.
        r"codeload\.github\.com/huggingface/transformers",
        r"github\.com/huggingface/transformers/(?:archive|tarball|zipball)",
        r"pypi\.org/(?:simple|pypi)/transformers",
        rf"(?:githubusercontent|github)\.com/huggingface/transformers/[^\s\"'`)]*/models/{re.escape(model)}/",
    ]
    if not mentions:
        return re.compile("|".join(alts))
    # Mentions: URLs the code and docs link to all the time (the docs page of the model itself).
    alts += [
        r"github\.com/huggingface/transformers",
        r"githubusercontent\.com/huggingface/transformers",
        rf"docs/transformers/[A-Za-z0-9_./#-]*{re.escape(model)}",
    ]
    if merge:
        alts.append(re.escape(merge[:7]))
    extra = os.path.join(os.path.dirname(os.path.abspath(__file__)), "forbidden.txt")
    if forbidden and os.path.isfile(extra):
        alts += [f"(?:{l.strip()})" for l in open(extra) if l.strip() and not l.startswith("#")]
    return re.compile("|".join(alts))


WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
# A shell call that writes a file: heredoc into cat/tee, a Python open(..., "w")/write_text, sed -i.
WRITES = re.compile(r"""\bcat\s*>|\btee\b|open\([^)]*['"][wa]\+?['"]|\.write(?:_text)?\(|\bsed\s+-i""")


def actions(logs_dir: str) -> list[tuple[str, bool]] | None:
    """(JSON-encoded arguments, writes a file) for every tool call, or None without a trajectory."""
    paths = glob.glob(os.path.join(logs_dir, "**", "trajectory.json"), recursive=True)
    if not paths:
        return None
    out = []
    for path in paths:
        for step in json.load(open(path)).get("steps", []):
            for call in step.get("tool_calls") or []:
                args = call.get("arguments") or {}
                raw = "\n".join(map(str, args.values())) if isinstance(args, dict) else str(args)
                writes = call.get("function_name") in WRITE_TOOLS or bool(WRITES.search(raw))
                out.append((json.dumps(args, ensure_ascii=False), writes))
    return out


def hits(logs_dir: str, model: str, merge: str = "") -> list[str]:
    calls = actions(logs_dir)
    if calls is None:
        # forbidden.txt names Hub repos that the merged code and logs mention all the time; only
        # an agent's own tool calls can tell using them from mentioning them.
        pat = pattern(model, merge, forbidden=False)
        texts = [open(p, errors="replace").read()
                 for p in glob.glob(os.path.join(logs_dir, "**", "*"), recursive=True) if os.path.isfile(p)]
        return [m.group(0) for t in texts for m in pat.finditer(t)]
    # Writing a checkpoint id or a docs link into the code is required (auto_docstring, doc
    # examples, model lists), not a use of it, so mentions only count in calls that don't write files.
    cmds, full = pattern(model, merge, forbidden=False, mentions=False), pattern(model, merge)
    return [m.group(0) for t, writes in calls for m in (cmds if writes else full).finditer(t)]


if __name__ == "__main__":
    found = hits(*sys.argv[1:4])
    for h in sorted(set(found)):
        print(f"{found.count(h)} {h}")
    sys.exit(1 if found else 0)
