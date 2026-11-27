"""Minimal prompt variant: public API, checkpoint, paper and the standard requirements only.

  python3 scripts/minimal_prompt.py <out-dir> <env>...

Takes envs/<env>/instruction.md, drops the contract notes ("Model-specific behaviour ...") and
the network sentence (hf-sandbox can't enforce it), and lists the checkpoint plus the paper
(data/papers/<env>.txt, one URL per line; papers shared with the contributor before release
count, even if published after the merge) as references. The no-copy rule and the grading note
stay: they're rules, not information about the model.

If data/forbidden/<env>.txt exists (e.g. Hub checkpoints converted with the merged code), the
Hub links are dropped, its `# prompt:` line is added to the rules, and it's copied next to the
prompt so the job can install it as tests/forbidden.txt for the leak check.
Writes <out-dir>/<env>.md; the agent HF job swaps it in when PROMPTS=<dir in the bucket> is set.
"""

import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def minimal(m):
    s = open(os.path.join(ROOT, "envs", m, "instruction.md")).read()
    s = re.sub(r"Model-specific behaviour the maintainers will review for:\n.*?\n\n", "", s, flags=re.S)
    s = re.sub(r"Network access is limited to the Hugging Face Hub and arxiv\. Don't look up or copy an\n"
               r"existing `transformers` implementation of (\S+) \(GitHub, PyPI, docs or mirrors\); the grader\n"
               r"checks your logs for that and scores it 0\.",
               r"Don't look up or copy an existing `transformers` implementation of \1 (GitHub, PyPI, docs\n"
               r"or mirrors); the grader checks your logs for that and scores it 0.", s)
    papers = os.path.join(ROOT, "data", "papers", f"{m}.txt")
    extra = [u.strip() for u in open(papers) if u.strip()] if os.path.isfile(papers) else []
    refs = re.search(r"What the original contributor started from:\n((?:- .*\n)+)", s)
    urls = [l[2:] for l in refs.group(1).splitlines()] + [u for u in extra if u not in refs.group(1)]
    forbidden = forbidden_rule(m)
    if forbidden:
        # The contributor had no checkpoint: the Hub ones were converted with the merged code.
        urls = [u for u in urls if "huggingface.co/" not in u]
        s = s.replace("checks your logs for that and scores it 0.",
                      f"checks your logs for that and scores it 0.\n{forbidden}")
    block = "".join(f"- {u}\n" for u in urls)
    return s.replace(refs.group(0), f"What the original contributor started from:\n{block}")


def forbidden_path(m):
    return os.path.join(ROOT, "data", "forbidden", f"{m}.txt")


def forbidden_rule(m):
    """The `# prompt:` line of data/forbidden/<env>.txt: the rule as stated to the agent."""
    if not os.path.isfile(forbidden_path(m)):
        return ""
    return " ".join(l[len("# prompt:"):].strip() for l in open(forbidden_path(m)) if l.startswith("# prompt:"))


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for m in sys.argv[2:]:
        open(os.path.join(out, f"{m}.md"), "w").write(minimal(m))
        print(f"{out}/{m}.md")
        if os.path.isfile(forbidden_path(m)):  # the job copies it to tests/ for leak_check.py
            shutil.copy(forbidden_path(m), os.path.join(out, f"{m}.forbidden.txt"))
            print(f"{out}/{m}.forbidden.txt")
