"""Reference checkpoint per env -> data/checkpoints/<model>/{config.json,checkpoint.json}.

  uv run --no-project --with huggingface_hub python scripts/fetch_checkpoints.py [model ...]

Picks the first Hub repo from the env's reference URLs whose config.model_type is the env's
model_type (skipping tiny/test repos), and records its config.json and safetensors parameter
total. The verifier's fidelity check builds the agent's model from that config and compares.
Runs on the host with your HF token (gated repos), so the verifier itself stays offline.
"""

import json
import os
import re
import subprocess
import sys

from huggingface_hub import HfApi, hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = re.compile(r"hf-internal-testing|tiny|dummy|/discussions|^x/")


def model_type(meta: dict) -> str:
    """The model_type the merged config class declares."""
    m = meta["model"]
    src = subprocess.run(["git", "-C", os.path.join(ROOT, "transformers"), "show",
                          f"{meta['merge_commit']}:src/transformers/models/{m}/configuration_{m}.py"],
                         capture_output=True, text=True, check=True).stdout
    found = re.findall(r'^\s*model_type\s*=\s*"([^"]+)"', src, re.M)
    return found[-1] if found else m


def fetch(m: str, api: HfApi) -> str:
    meta = json.load(open(os.path.join(ROOT, "envs", m, "metadata.json")))
    want = model_type(meta)
    repos = [u.split("huggingface.co/", 1)[1].strip("/") for u in meta["reference_urls"] if "huggingface.co/" in u]
    repos = [r for r in repos if r.count("/") == 1 and not SKIP.search(r) and not r.startswith(("docs/", "papers/"))]
    for repo in repos:
        try:
            info = api.model_info(repo, expand=["config", "safetensors", "gated", "sha"])
        except Exception as e:
            print(f"  {m}: {repo}: {type(e).__name__}")
            continue
        got = (info.config or {}).get("model_type")
        total = info.safetensors.total if info.safetensors else None
        if got != want or not total:
            print(f"  {m}: {repo}: model_type={got} total={total} (want {want})")
            continue
        try:
            path = hf_hub_download(repo, "config.json", revision=info.sha)
        except Exception as e:
            print(f"  {m}: {repo}: config.json {type(e).__name__} (gated={info.gated})")
            continue
        out = os.path.join(ROOT, "data", "checkpoints", m)
        os.makedirs(out, exist_ok=True)
        config = json.load(open(path))
        json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=1)
        json.dump({"repo": repo, "revision": info.sha, "model_type": want, "param_total": total,
                   "architectures": config.get("architectures")},
                  open(os.path.join(out, "checkpoint.json"), "w"), indent=1)
        return f"{repo} total={total:,} arch={config.get('architectures')}"
    return "NO CHECKPOINT"


def main():
    api = HfApi()
    models = sys.argv[1:] or [l.split()[0] for l in open(os.path.join(ROOT, "data", "picked.txt")) if l.strip()]
    for m in models:
        print(f"{m}: {fetch(m, api)}", flush=True)


if __name__ == "__main__":
    main()
