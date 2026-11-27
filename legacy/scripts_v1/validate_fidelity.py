"""Mark which reference checkpoints the merged code reproduces (fidelity check enabled only there).

  python3 scripts/validate_fidelity.py [--impl] [model ...]   (needs work/main: a transformers
                                                               main checkout with a venv, see README)

Runs fidelity_check.py against transformers main, which has every merged model, and sets
"validated" in data/checkpoints/<model>/checkpoint.json. With --impl, a checkpoint the merged
code doesn't reproduce gets impl_total: the merged code's own parameter total for its config.
"""

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN = os.path.join(ROOT, "work", "main")


def main():
    base = os.path.join(ROOT, "data", "checkpoints")
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    models = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(os.listdir(base))
    for m in models:
        path = os.path.join(base, m, "checkpoint.json")
        if not os.path.isfile(path):
            continue
        ckpt = json.load(open(path))
        ckpt["classes"] = json.load(open(os.path.join(ROOT, "envs", m, "metadata.json")))["public_api"]
        if ckpt.get("impl_source"):  # taken from the merge-commit oracle's own run: main may differ
            print(f"{m:<28} impl {ckpt.get('impl_total', 'unusable')} from {ckpt['impl_source']} (kept)")
            continue
        ckpt.pop("impl_total", None)  # validation compares against the checkpoint itself
        json.dump(ckpt, open(path, "w"), indent=1)
        try:
            p = subprocess.run([os.path.join(MAIN, ".venv", "bin", "python"), os.path.join(ROOT, "scripts", "fidelity_check.py"),
                                os.path.join(base, m)], cwd=MAIN, capture_output=True, text=True, timeout=900)
            ok, line = p.returncode == 0, (p.stdout.strip().splitlines() or [p.stderr.strip()[-200:]])[-1]
        except subprocess.TimeoutExpired:
            ok, line = False, "timeout"
        ckpt["validated"] = ok
        if not ok and "--impl" in flags:
            # The safetensors total doesn't match (quantization scales, extra heads...), but the
            # merged code's own total for the real config is still a held-out target.
            p = subprocess.run([os.path.join(MAIN, ".venv", "bin", "python"), os.path.join(ROOT, "scripts", "fidelity_check.py"),
                                "--totals", os.path.join(base, m)], cwd=MAIN, capture_output=True, text=True, timeout=900)
            ckpt.pop("impl_total", None)
            if p.returncode == 0:
                impl = json.loads(p.stdout.strip().splitlines()[-1])["params"]
                line = f"impl_total {impl:,} (checkpoint {ckpt['param_total']:,})"
                # Far off the checkpoint means main doesn't read this config as intended (sub-configs
                # falling back to defaults); a target built on defaults would grade conventions.
                if 0.8 <= impl / ckpt["param_total"] <= 1.25:
                    ckpt["impl_total"] = impl
                else:
                    line += " -> too far from the checkpoint, not used"
        json.dump(ckpt, open(path, "w"), indent=1)
        print(f"{m:<28} {'ok ' if ok else 'impl' if ckpt.get('impl_total') else 'off'} {line[:150]}", flush=True)


if __name__ == "__main__":
    main()
