"""Validate many envs: null must score 0, oracle 1. Tests that fail on the oracle itself can't
be a fair reward, so up to MAX_AUTO of them are deselected automatically and the env is
re-validated once. Results go to data/validation/<model>.json.

  python3 scripts/validate_all.py [--workers 4] [model ...]     (default: data/todo_models.txt)
"""

import argparse
import json
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "work", "logs")
MAX_AUTO = 5
# Repo checks that may be disabled per env when the merged PR itself fails them.
SKIPPABLE = ("modular_conversion", "copies", "dummies", "inits", "fidelity")


def run_validation(m: str) -> dict:
    log = os.path.join(LOGS, f"{m}.validate.txt")
    with open(log, "w") as f:
        subprocess.run(["scripts/validate_local.sh", m], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                       env={**os.environ, "CLEAN": "1"}, timeout=3 * 3600)
    out = {}
    for run in ("null", "oracle"):
        try:
            out[run] = json.load(open(os.path.join(LOGS, f"{m}-{run}", "details.json")))
        except (FileNotFoundError, json.JSONDecodeError):
            out[run] = None
    return out


def reward(d) -> int | None:
    return None if d is None else int(d["passed"] == d["total"])


def oracle_failures(m: str) -> list[str] | None:
    """Node ids failing on the oracle, or None if something can't be fixed by deselecting."""
    failing = []
    try:
        for case in ET.parse(os.path.join(LOGS, f"{m}-oracle", "junit.xml")).getroot().iter("testcase"):
            if case.find("failure") is not None or case.find("error") is not None:
                path = case.get("classname", "").rsplit(".", 1)
                if len(path) != 2:
                    return None
                failing.append(f"{path[0].replace('.', '/')}.py::{path[1]}::{case.get('name')}")
    except (FileNotFoundError, ET.ParseError):
        return None
    reg = os.path.join(LOGS, f"{m}-oracle", "regression.log")
    if os.path.exists(reg):
        text = open(reg, errors="replace").read()
        if "ERROR collecting" in text or "INTERNALERROR" in text:
            return None
        failing += re.findall(r"^FAILED (\S+::\S+)", text, re.M)
    return sorted(set(failing))


def validate(m: str) -> str:
    os.makedirs(os.path.join(ROOT, "data", "validation"), exist_ok=True)
    res = run_validation(m)
    auto, skipped = [], []
    if reward(res["oracle"]) == 0:
        bad = [c["name"] for c in res["oracle"]["checks"] if not c["ok"]]
        failing = oracle_failures(m) if {"pytest", "regression"} & set(bad) else []
        skipped = [c for c in bad if c in SKIPPABLE]
        rest = [c for c in bad if c not in SKIPPABLE and c not in ("pytest", "regression")]
        fixable = (failing is not None and len(failing) <= MAX_AUTO
                   and (failing or not {"pytest", "regression"} & set(bad)) and not rest)
        if fixable:
            auto = failing or []
            if auto:
                path = os.path.join(ROOT, "data", "deselect", f"{m}.txt")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a") as f:
                    f.write("# auto: fails on the oracle (merged PR) itself\n" + "".join(t + "\n" for t in auto))
            if skipped:
                path = os.path.join(ROOT, "data", "skip_checks", f"{m}.txt")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a") as f:
                    f.write("# auto: the merged PR itself fails these\n" + "".join(c + "\n" for c in skipped))
            subprocess.run(["python3", "scripts/build_envs.py", m], cwd=ROOT, capture_output=True, check=True)
            res = run_validation(m)
        else:
            skipped = []
    status = "valid" if reward(res["null"]) == 0 and reward(res["oracle"]) == 1 else "invalid"
    o = res["oracle"] or {}
    info = {"model": m, "status": status, "null": reward(res["null"]), "oracle": reward(res["oracle"]),
            "auto_deselected": auto, "auto_skipped_checks": skipped, "oracle_tests": o.get("tests"),
            "oracle_failing_checks": [c["name"] for c in o.get("checks", []) if not c["ok"]],
            "verify_seconds": sum(c["seconds"] for c in o.get("checks", []))}
    json.dump(info, open(os.path.join(ROOT, "data", "validation", f"{m}.json"), "w"), indent=1)
    return (f"{m:<28} {status:<8} null={info['null']} oracle={info['oracle']} auto_deselected={len(auto)} "
            f"skipped_checks={skipped} "
            f"failing={info['oracle_failing_checks']}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    models = args.models or [l.strip() for l in open(os.path.join(ROOT, "data", "todo_models.txt")) if l.strip()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for line in pool.map(validate, models):
            print(line, flush=True)


if __name__ == "__main__":
    main()
