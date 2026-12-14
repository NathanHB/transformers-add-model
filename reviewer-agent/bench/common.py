"""Shared paths and helpers for the judge benchmark (read-only GitHub via `gh api`, private git clone)."""

import json
import os
import re
import subprocess

JUDGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(JUDGE)
DATA = os.path.join(JUDGE, "data")                       # the local dataset (not published)
GH_CACHE = os.path.join(ROOT, ".cache", "judge-gh")      # raw gh api responses
GIT = os.environ.get("TRANSFORMERS_REPO", os.path.join(ROOT, ".cache", "transformers"))  # `git clone --shared` of .cache/transformers; fetches land here
CENSUS = os.path.join(ROOT, "candidates", "remote_code_census.json")
REPO = "huggingface/transformers"

# Which PR set the benchmark files describe: "" = the judge benchmark (32 PRs, dev/test), "mic" = the 27 MIC v1
# PRs (split "mic"). Each set has its own prs/units/plan/stats/eval files; runs/<judge>/<pr>/ is shared (by PR).
SET = os.environ.get("JUDGE_SET", "")


def setfile(name):
    """data/<name>.json for the current set (data/<name>_<set>.json for a non-default set)."""
    return f"{DATA}/{name}{'_' + SET if SET else ''}.json"

# Hugging Face staff who review model additions (current core first, then earlier eras). The PR author is
# always excluded from the reviewers of their own PR.
MAINTAINERS = {
    "ArthurZucker", "Cyrilvallez", "vasqu", "molbap", "zucchini-nlp", "qubvel", "yonigozlan", "eustlb", "ebezzam",
    "Rocketknight1", "stevhliu", "ydshieh", "LysandreJik", "gante", "itazap", "SunMarc", "MekkCyber", "remi-or",
    "3outeille", "IlyasMoutawwakil", "manueldeprada", "hmellor", "McPatate", "tarekziade", "xenova", "pcuenca",
    "tomaarsen", "fxmarty", "younesbelkada", "NielsRogge", "amyeroberts", "asartran", "sanchit-gandhi", "ylacombe",
    "sgugger", "patrickvonplaten", "Narsil", "ariG23498", "merveenoyan", "guarin",
}


def gh(path, paginate=True):
    cmd = ["gh", "api", *(["--paginate"] if paginate else []), f"repos/{REPO}/{path}"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(re.sub(r"\]\s*\[", ",", out.stdout))  # --paginate concatenates JSON arrays


def git(*args, check=True):
    return subprocess.run(["git", "-C", GIT, *args], capture_output=True, text=True, check=check).stdout


def has_commit(sha):
    return subprocess.run(["git", "-C", GIT, "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True).returncode == 0


def load(path):
    return json.load(open(path))


def dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1)
