"""Hidden tests -> the model-specific contracts they encode -> reviewer notes in the task prompt.

  python3 scripts/mine_contracts.py [model ...]    # writes data/contracts/<m>.tests.py and <m>.md

A PR's tests pin conventions the prompt and checkpoint don't determine (hrm_text: config rewrites
num_hidden_layers in __post_init__; prefix-LM + FlashAttention must raise "PrefixLM"). They live
in test methods that override a shared mixin test, or are custom tests. Those are extracted,
then `claude -p` restates them as behaviour a reviewer would ask for, without test or
implementation code. build_envs.py adds the notes to instruction.md.
"""

import ast
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "transformers")
OUT = os.path.join(ROOT, "data", "contracts")

PROMPT = """\
Below are test methods that the maintainers of huggingface/transformers wrote for a new model,
`{model}`. They override the library's shared model tests or add model-specific ones, so they
encode conventions that a contributor implementing the model from its checkpoint and paper could
not guess.

Write the requirements a reviewer would give that contributor so their implementation satisfies
these tests. Rules:
- State observable behaviour: attribute values and how they are derived, exceptions and the text
  their message must contain, how many outputs/cache entries/hidden states/attentions are
  returned, accepted arguments, dtype/device rules.
- Do not quote or paraphrase test code, and do not write implementation code or name internal
  helper functions the contributor would have to invent.
- Skip anything every standard transformers model already does, and anything that is only a
  skipped test or a numerical tolerance.
- At most 8 bullets, one sentence each, most important first. If nothing qualifies, reply exactly NONE.

Reply with the bullets only.

```python
{tests}
```
"""


def git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True, check=True).stdout


def mixin_tests(parent: str) -> set[str]:
    """Every test method name defined in the shared test files at the parent commit."""
    out = git("grep", "-hoE", r"def test_[A-Za-z0-9_]+", parent, "--", ":(glob)tests/*.py", ":(glob)tests/generation/*.py")
    return {line.split()[-1] for line in out.splitlines()}


def is_skip_only(fn: ast.FunctionDef) -> bool:
    deco = " ".join(ast.unparse(d) for d in fn.decorator_list)
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    return "skip" in deco or all(isinstance(s, ast.Pass) for s in body) or not body


def methods(src: str) -> dict[tuple[str, str], str]:
    out = {}
    for cls in ast.walk(ast.parse(src)):
        if isinstance(cls, ast.ClassDef):
            for fn in cls.body:
                if isinstance(fn, ast.FunctionDef):
                    out[(cls.name, fn.name)] = ast.get_source_segment(src, fn)
    return out


def contract_tests(src: str, shared: set[str], parent_src: str = "") -> list[str]:
    """Test methods the PR wrote or changed (vs the parent version of the same file)."""
    before = methods(parent_src) if parent_src else {}
    found = []
    for cls in ast.walk(ast.parse(src)):
        if not isinstance(cls, ast.ClassDef) or "Integration" in cls.name:
            continue
        if any("slow" in ast.unparse(d) for d in cls.decorator_list):
            continue
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_") and not is_skip_only(fn):
                if before.get((cls.name, fn.name)) == ast.get_source_segment(src, fn):
                    continue
                if any("slow" in ast.unparse(d) for d in fn.decorator_list):
                    continue
                kind = "overrides shared test" if fn.name in shared else "model-specific test"
                found.append(f"# {cls.name}.{fn.name} ({kind})\n{ast.get_source_segment(src, fn)}")
    return found


def main():
    os.makedirs(OUT, exist_ok=True)
    models = sys.argv[1:] or [l.split()[0] for l in open(os.path.join(ROOT, "data", "picked.txt")) if l.strip()]
    workers = int(os.environ.get("CONTRACT_WORKERS", "6"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(mine_one, models):
            print(line, flush=True)


def mine_one(m: str) -> str:
    try:
        meta = json.load(open(os.path.join(ROOT, "envs", m, "metadata.json")))
        shared = mixin_tests(meta["parent_commit"])
        tests = []
        for path in meta["hidden_test_files"]:
            if path.endswith(".py") and not path.endswith("__init__.py") and "/test_" in path:
                try:
                    parent_src = git("show", f"{meta['parent_commit']}:{path}")
                except subprocess.CalledProcessError:
                    parent_src = ""
                tests += contract_tests(git("show", f"{meta['merge_commit']}:{path}"), shared, parent_src)
        md = os.path.join(OUT, f"{m}.md")
        if not tests:
            open(md, "w").write("")
            return f"{m}: no contract tests"
        code = "\n\n".join(tests)
        open(os.path.join(OUT, f"{m}.tests.py"), "w").write(code)
        reply = subprocess.run(["claude", "-p", PROMPT.format(model=m, tests=code[:60000])],
                               capture_output=True, text=True, timeout=600).stdout.strip()
        notes = "" if reply == "NONE" else reply
        open(md, "w").write(notes + ("\n" if notes else ""))
        return f"{m}: {len(tests)} contract tests -> {len(re.findall(r'^[-*] ', notes, re.M))} notes"
    except Exception as exc:  # one env failing must not stop the batch; rerun it alone
        return f"{m}: ERROR {type(exc).__name__}: {str(exc)[:200]}"


if __name__ == "__main__":
    main()
