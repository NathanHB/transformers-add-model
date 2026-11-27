"""Minimal runner for model integration contracts (MIC format, https://github.com/huggingface/transformers-mic),
independent of the transformers version: it only runs the contract's code with the repo's own transformers.

  python mic.py record <mic_dir>   # run every variant on every fixture, write expectations/<platform>/*.json
  python mic.py check  <mic_dir>   # run them again and compare with the recorded expectations

<mic_dir> layout (as tmic's):
  integration.json                              fixtures, integrations.transformers.{entry_point, variants, tolerances}
  integrations/transformers/usage.md            ```py runnable...``` blocks, run in order in one fresh process
  integrations/transformers/expectations/<platform>/<fixture>.<variant>.json

The blocks read MIC_MODEL (the fixture's local path), MIC_MODEL_KWARGS (the variant's from_pretrained kwargs,
JSON) and MIC_RUNNER=1, and print one JSON record as their last stdout line. Fixtures are directories next to
integration.json (or absolute paths) named in `fixtures`. Ints, strings and booleans must match exactly; floats
within integrations.transformers.tolerances (default {"rtol": 1e-4, "atol": 1e-5}; per-variant overrides under
tolerances.<variant>).
"""

import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile


def blocks(md):
    return re.findall(r"^```py runnable[^\n]*\n(.*?)^```", open(md).read(), re.S | re.M)


def plat(variant_kwargs):
    base = f"cpu-{platform.machine().lower().replace('arm64', 'aarch64')}"
    return base + ("-bf16" if "bfloat16" in json.dumps(variant_kwargs) else "")


def run_case(mic, fixture, kwargs):
    integ = json.load(open(os.path.join(mic, "integration.json")))["integrations"]["transformers"]
    code = "\n\n".join(blocks(os.path.join(mic, integ["entry_point"])))
    path = fixture if os.path.isabs(fixture) else os.path.join(mic, fixture)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    env = dict(os.environ, MIC_MODEL=path, MIC_MODEL_KWARGS=json.dumps(kwargs), MIC_RUNNER="1")
    p = subprocess.run([sys.executable, f.name], capture_output=True, text=True, env=env, timeout=1800)
    os.unlink(f.name)
    lines = [l for l in p.stdout.strip().splitlines() if l.startswith("{")]
    if p.returncode or not lines:
        return {"error": (p.stderr or p.stdout)[-4000:], "returncode": p.returncode}
    return json.loads(lines[-1])


def compare(exp, got, tol, path=""):
    """Differences between two records, as 'path: expected vs got' strings."""
    if isinstance(exp, dict) and isinstance(got, dict):
        return [d for k in sorted(set(exp) | set(got))
                for d in (compare(exp[k], got[k], tol, f"{path}.{k}") if k in exp and k in got
                          else [f"{path}.{k}: missing on one side"])]
    if isinstance(exp, list) and isinstance(got, list):
        if len(exp) != len(got):
            return [f"{path}: length {len(exp)} vs {len(got)}"]
        return [d for i, (a, b) in enumerate(zip(exp, got)) for d in compare(a, b, tol, f"{path}[{i}]")]
    if isinstance(exp, float) or isinstance(got, float):
        if isinstance(exp, bool) or isinstance(got, bool) or not isinstance(got, (int, float)):
            return [f"{path}: {exp!r} vs {got!r}"]
        ok = math.isclose(exp, got, rel_tol=tol["rtol"], abs_tol=tol["atol"]) or (math.isnan(exp) and math.isnan(got))
        return [] if ok else [f"{path}: {exp} vs {got}"]
    return [] if exp == got else [f"{path}: {exp!r} vs {got!r}"]


def cases(mic):
    m = json.load(open(os.path.join(mic, "integration.json")))
    integ = m["integrations"]["transformers"]
    for fixture in m["fixtures"]:
        for name, kwargs in integ.get("variants", {"default": {}}).items():
            yield fixture, name, kwargs, integ


def main(cmd, mic):
    failures = 0
    for fixture, variant, kwargs, integ in cases(mic):
        tol = {"rtol": 1e-4, "atol": 1e-5, **{k: v for k, v in integ.get("tolerances", {}).items() if k in ("rtol", "atol")},
               **integ.get("tolerances", {}).get(variant, {})}
        out = os.path.join(mic, os.path.dirname(integ["entry_point"]), "expectations", plat(kwargs),
                           f"{os.path.basename(fixture.rstrip('/'))}.{variant}.json")
        got = run_case(mic, fixture, kwargs)
        if "error" in got:
            print(f"[ERROR] {fixture} {variant}\n{got['error']}")
            failures += 1
            continue
        if cmd == "record":
            os.makedirs(os.path.dirname(out), exist_ok=True)
            json.dump(got, open(out, "w"), indent=1)
            print(f"[RECORDED] {fixture} {variant} -> {out}")
        else:
            if not os.path.exists(out):
                print(f"[MISSING] {out}")
                failures += 1
                continue
            diffs = compare(json.load(open(out)), got, tol)
            print(f"[{'FAIL' if diffs else 'PASS'}] {fixture} {variant}" + "".join(f"\n  {d}" for d in diffs[:20]))
            failures += bool(diffs)
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("record", "check"):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
