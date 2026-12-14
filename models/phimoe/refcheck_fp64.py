"""float64 refcheck: the grader's random weights and inputs, both models in float64 (ENV_BUILDING.md step 7).

  PYTHONPATH=<merged tree>/src <ref python> refcheck_fp64.py ref <tiny_config.json> <work dir>
  PYTHONPATH=<original_extra>/cpu_support <original python> refcheck_fp64.py check <tiny_config.json> <work dir> <original dir>

`ref` builds the reference exactly like grade.py (grade.build: eager attention, + randomize, same seed), casts it to float64 and
saves its weights and log-probabilities (full batch, and the left-padded batch with its attention_mask). `check`
builds the remote code like grade.py's `remote:` path, casts it to float64, loads the same weights (the state-dict
names are identical) and reports the max |log-prob difference|. Float-ordering noise drops to ~1e-15 in float64; a
semantic difference doesn't.
"""

import os
import sys

import torch

TESTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "task-template", "tests")
sys.path.insert(0, TESTS)

# Both eager attentions upcast their scores to float32 for the softmax (`softmax(..., dtype=torch.float32)`), which
# would leave float32 noise in a float64 run: keep float64 inputs in float64 there, on both sides.
_softmax = torch.nn.functional.softmax


def _softmax64(input, dim=None, _stacklevel=3, dtype=None):
    if dtype == torch.float32 and input.dtype == torch.float64:
        dtype = None
    return _softmax(input, dim=dim, _stacklevel=_stacklevel, dtype=dtype)


torch.nn.functional.softmax = _softmax64


def logprobs(model, x):
    with torch.no_grad():
        full = torch.log_softmax(model(input_ids=x["ids"]).logits.double(), -1)
        padded = torch.log_softmax(model(input_ids=x["ids"], attention_mask=x["mask"]).logits.double(), -1)
    return full, padded


def ref(cfg, work):
    import equivalence as eq
    import grade

    torch.manual_seed(eq.SEED)
    model, config, _ = grade.build(cfg)  # eager, as grade.py builds it
    eq.randomize(model, config)
    model = model.double().eval()
    x = eq.inputs(config.vocab_size)
    full, padded = logprobs(model, x)
    os.makedirs(work, exist_ok=True)
    torch.save({"sd": model.state_dict(), "x": x, "full": full, "padded": padded}, os.path.join(work, "ref64.pt"))
    print("reference saved")


def check(cfg, work, original):
    import grade

    model, _, _ = grade.build(cfg, f"remote:{original}")
    model = model.double().eval()
    # transformers 4.43's eager causal mask fills torch.finfo(float64).min into a default-dtype tensor
    torch.set_default_dtype(torch.float64)
    r = torch.load(os.path.join(work, "ref64.pt"), weights_only=False)
    missing, unexpected = model.load_state_dict(r["sd"], strict=False)
    print("missing", missing, "unexpected", unexpected)
    full, padded = logprobs(model, r["x"])
    print("fp64 max |dlogprob| full batch:", (full - r["full"]).abs().max().item())
    print("fp64 max |dlogprob| padded row 0:", (padded[0] - r["padded"][0]).abs().max().item())
    print("fp64 max |dlogprob| padded row 1 (real positions):",
          (padded[1, 37:] - r["padded"][1, 37:]).abs().max().item())


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "ref":
        ref(sys.argv[2], sys.argv[3])
    else:
        check(sys.argv[2], sys.argv[3], sys.argv[4])
