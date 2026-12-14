"""Checkpoint fidelity, MIC-style: the full-size release config, through the agent's own conversion, must build the
checkpoint's parameter total. Shipped as tests/mic/fidelity_mic.py; replaces tests/fidelity_check.py in verify.sh.

  python tests/mic/fidelity_mic.py <tests dir>         (run from the agent's repo root, its transformers importable)
  python tests/mic/fidelity_mic.py --totals <dir> <tests dir>   -> JSON {class, params, buffers} of the model built
                                                                  from <dir>/config.json (fresh process)

tests/mic/release/ is the release as the vendor shipped it, without weight data (fixture-builder/release.py: where a converter
reads the weights, a stub with the vendor's keys and shapes on the meta device). Routes, as for the
outputs (mic_verify.sh), with the agent's config, never the grader's private one:
  A  each src/transformers/models/<model>/convert_*.py --input_dir release/ --output_dir <tmp>: the config.json it
     writes (it gets no weight data, so it writes the config only; <tmp>/config.json, else the first one it wrote
     under <tmp>, for converters that write their config to a working folder before loading the weights)
  B  release/ itself, when it is in Hub format (a config.json with a model_type): AutoConfig.from_pretrained(release/)
The model (the env's model class, on the meta device) must have the checkpoint's parameter total (or the merged
implementation's, impl_total, where the checkpoint ships extra tensors), counting persistent buffers or not.
"""
import glob
import json
import os
import subprocess
import sys
import tempfile


def totals(d, tests):
    import torch

    import transformers
    from transformers import AutoConfig

    meta = json.load(open(os.path.join(tests, "env.json")))["checkpoint"]
    config = AutoConfig.from_pretrained(d)
    names = [*(meta.get("architectures") or []), *meta.get("classes", [])]
    cls = next((getattr(transformers, n) for n in names
                if hasattr(transformers, n) and isinstance(getattr(transformers, n), type)
                and issubclass(getattr(transformers, n), transformers.PreTrainedModel)
                and not n.endswith("PreTrainedModel")), None)
    if cls is None:
        raise SystemExit(f"no model class among {names}")
    with torch.device("meta"):
        model = cls(config)
    param_names = {n for n, _ in model.named_parameters(remove_duplicate=False)}
    buffers = sum(t.numel() for n, t in model.state_dict().items()
                  if n not in param_names and not n.endswith("num_batches_tracked"))
    return {"class": cls.__name__, "params": sum(p.numel() for p in model.parameters()), "buffers": buffers}


def count(d, tests):
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--totals", d, tests], capture_output=True, text=True,
                       timeout=900)
    if r.returncode:
        return None, (r.stderr or r.stdout).strip().splitlines()[-1:] or ["failed"]
    return json.loads(r.stdout.strip().splitlines()[-1]), None


def main(tests):
    env = json.load(open(os.path.join(tests, "env.json")))
    meta, m = env["checkpoint"], env["model"]
    wants = {k: meta[k] for k in ("impl_total", "param_total") if meta.get(k)}

    def ok(t):
        return any(w in (t["params"], t["params"] + t["buffers"]) for w in wants.values())

    tried = []
    tests = os.path.abspath(tests)
    release = os.path.join(tests, "mic", "release")
    # Where release/ holds meta-tensor stubs of the weights (fixture-builder/release.py), a converter that loads the weights
    # before writing its config stops on them ("Cannot copy out of meta tensor"); one that writes the config first
    # stops after it. So each converter also gets the release without the stub weight files, as it was before
    # the stubs: either way writing the config is enough.
    stubs = [f for f in os.listdir(release) if f.endswith((".pt", ".pth", ".bin", ".safetensors"))] \
        if os.path.isdir(release) else []
    bare = None
    if stubs:
        bare = tempfile.mkdtemp()
        for f in os.listdir(release):
            if f not in stubs:
                os.symlink(os.path.join(release, f), os.path.join(bare, f))

    def convert(conv, src):
        out = tempfile.mkdtemp()
        try:
            r = subprocess.run([sys.executable, conv, "--input_dir", src, "--output_dir", out], capture_output=True,
                               text=True, timeout=900, cwd="/tmp")
        except subprocess.TimeoutExpired:
            return None, "timed out"
        if os.path.isfile(os.path.join(out, "config.json")):
            return out, None
        # a converter that writes its config before the weights (to a working folder: the PR's olmo_1124 writes
        # <out>/tmp/config.json, then loads and re-saves the whole model) stops on the stub weights after it
        found = sorted(glob.glob(os.path.join(out, "**", "config.json"), recursive=True))
        if found:
            return os.path.dirname(found[0]), None
        last = ((r.stderr or r.stdout).strip().splitlines() or ["no output"])[-1][:300]
        return None, f"wrote no config.json (rc {r.returncode}: {last})"

    for conv in sorted(glob.glob(os.path.abspath(os.path.join("src", "transformers", "models", m, "convert_*.py")))):
        cfg_dir, err = convert(conv, release)
        if cfg_dir is None and bare:
            cfg_dir, err2 = convert(conv, bare)
            err = None if cfg_dir else f"{err}; without the stub weights: {err2}"
        if cfg_dir is None:
            tried.append(f"A {os.path.basename(conv)}: {err}")
            continue
        t, err = count(cfg_dir, tests)
        tried.append(f"A {os.path.basename(conv)}: " + (f"{t['class']} {t['params']:,} (+{t['buffers']:,} buffers)" if t
                                                         else f"model failed to build: {err[0][:300]}"))
        if t and ok(t):
            print("\n".join(tried) + f"\nmatch ({', '.join(f'{k} {w:,}' for k, w in wants.items())})")
            return 0
    rc = os.path.join(release, "config.json")
    if os.path.isfile(rc) and "model_type" in json.load(open(rc)):
        t, err = count(release, tests)
        tried.append("B release config: " + (f"{t['class']} {t['params']:,} (+{t['buffers']:,} buffers)" if t
                                              else f"failed: {err[0][:300]}"))
        if t and ok(t):
            print("\n".join(tried) + f"\nmatch ({', '.join(f'{k} {w:,}' for k, w in wants.items())})")
            return 0
    print("\n".join(tried or ["no converter and no Hub-format release config"])
          + f"\nMISMATCH: want {', '.join(f'{k} {w:,}' for k, w in wants.items())}")
    return 1


if __name__ == "__main__":
    if sys.argv[1] == "--totals":
        print(json.dumps(totals(sys.argv[2], sys.argv[3])))
        sys.exit(0)
    sys.exit(main(sys.argv[1]))
