"""Checkpoint fidelity: build the model from the real checkpoint's config.json on the meta device
and require the checkpoint's parameter total. Copied into each env's tests/checkpoint/.

  python fidelity_check.py <dir with config.json + checkpoint.json>     (run from the repo root)
  python fidelity_check.py --totals <dir>     -> JSON {class, params, buffers} of this repo's model

The hidden tests use tiny random configs, so they can't tell a LayerNorm from an RMSNorm, a
biased projection from an unbiased one, or a wrong MLP shape. The parameter total can, and
unlike weight names it survives load-time renaming and expert fusing.

The expected total is the checkpoint's (param_total), or, where the checkpoint's safetensors
don't match the merged code (quantization scales, extra heads...), the merged implementation's
own total for that config (impl_total, from validate_fidelity.py).
"""

import json
import sys

import torch

import transformers
from transformers import AutoConfig


def totals(d: str):
    """(model class name, parameters, persistent buffers) of this repo's model for the config."""
    meta = json.load(open(f"{d}/checkpoint.json"))
    raw = json.load(open(f"{d}/config.json"))
    kwargs = {k: v for k, v in raw.items() if k not in ("model_type", "auto_map")}
    config = AutoConfig.for_model(meta["model_type"], **kwargs)
    names = [*(meta.get("architectures") or []), *meta.get("classes", [])]
    cls = next((getattr(transformers, n) for n in names
                if hasattr(transformers, n) and isinstance(getattr(transformers, n), type)
                and issubclass(getattr(transformers, n), transformers.PreTrainedModel)
                and not n.endswith("PreTrainedModel")), None)
    if cls is None:
        raise SystemExit(f"no model class among {names}")
    with torch.device("meta"):
        model = cls(config)
    # Parameters (tied ones once) plus persistent buffers, which checkpoints also store
    # (e.g. MoE routing biases, norm running statistics).
    param_names = {n for n, _ in model.named_parameters(remove_duplicate=False)}
    buffers = sum(t.numel() for n, t in model.state_dict().items()
                  if n not in param_names and not n.endswith("num_batches_tracked"))
    return cls.__name__, sum(p.numel() for p in model.parameters()), buffers


def main(d: str) -> int:
    meta = json.load(open(f"{d}/checkpoint.json"))
    name, params, buffers = totals(d)
    want = meta.get("impl_total") or meta["param_total"]
    source = "merged implementation" if meta.get("impl_total") else "checkpoint"
    # Checkpoints differ on whether they store buffers, so either total may be the right one.
    ok = want in (params, params + buffers)
    print(f"{name} from {meta['repo']}: {params:,} parameters (+{buffers:,} in buffers), "
          f"{source} has {want:,} -> {'match' if ok else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "--totals":
        name, params, buffers = totals(sys.argv[2])
        print(json.dumps({"class": name, "params": params, "buffers": buffers}))
        sys.exit(0)
    sys.exit(main(sys.argv[1]))
