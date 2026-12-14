"""Strict float64 version of the refgrade comparison (noise vs semantics), with the grader's own weights and inputs.

  FP64_STRICT=1 FP64_CONST_SCOPE=transformers,transformers_modules,fla PYTHONPATH=<fp64tools/site>:<merged src> \
      <ref python> refcheck_fp64.py ref <grade dir>
  FP64_STRICT=1 FP64_CONST_SCOPE=transformers,transformers_modules,fla \
      PYTHONPATH=<fp64tools/site>:<cpu_support> <orig python> refcheck_fp64.py orig <grade dir> <original dir>

`ref` loads out/ref.pt (refgrade.sh) into the merged model in float64 and saves its log-probs (unpadded batch,
left-padded batch) to <grade dir>/fp64_ref.pt; it also prints the reference's own float32-vs-float64 gap.
`orig` does the same with the remote code (eager from construction, fla CPU stand-in, kda_padding, the explicit
weight table of refcheck.py) and prints max |Δ logprob| against the float64 reference.
"""

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(HERE, "original_extra", "cpu_support"), os.path.join(ROOT, "task-template", "tests")]


def logprobs(model, x):
    with torch.no_grad():
        full = model(input_ids=x["ids"]).logits.double().log_softmax(-1)
        padded = model(input_ids=x["ids"], attention_mask=x["mask"]).logits.double().log_softmax(-1)
    return full, padded


def gaps(a, b):
    (fa, pa), (fb, pb) = a, b
    d = lambda u, v: (u - v).abs().max().item()
    return {"full": d(fa, fb), "padded_row0": d(pa[0], pb[0]), "padded_row1_real": d(pa[1, 37:], pb[1, 37:])}


def main():
    torch.set_default_dtype(torch.float64)
    mode, grade_dir = sys.argv[1:3]
    ref = torch.load(os.path.join(grade_dir, "out", "ref.pt"), weights_only=False)
    x = ref["inputs"]
    import grade

    if mode == "ref":
        model, _, _ = grade.build(os.path.join(grade_dir, "tiny.json"))
        model = model.double()
        missing, unexpected = model.load_state_dict({k: v.double() if v.is_floating_point() else v
                                                     for k, v in ref["state_dict"].items()}, strict=False)
        assert not unexpected and not [m for m in missing if m in dict(model.named_parameters())], (missing, unexpected)
        out = logprobs(model, x)
        torch.save(out, os.path.join(grade_dir, "fp64_ref.pt"))
        fp32 = (ref["outputs"]["logits"].double().log_softmax(-1), ref["outputs"]["logits_padded"].double().log_softmax(-1))
        print("reference float32 vs float64:", gaps(fp32, out))
    else:
        original_dir = sys.argv[3]
        import kda_padding
        import transformers

        import refcheck

        kda_padding.install()
        config = transformers.AutoConfig.from_pretrained(
            original_dir, trust_remote_code=True,
            **{k: v for k, v in __import__("json").load(open(os.path.join(grade_dir, "tiny.json"))).items()
               if k not in grade.SKIP_KEYS})
        model = transformers.AutoModelForCausalLM.from_config(config, trust_remote_code=True,
                                                              attn_implementation="eager").double().eval()
        # The remote decoder layer turns the 4D float mask into the KDA layers' 2D mask with `.to(torch.int32)` before
        # comparing to -1e4; float32's min converts to INT_MIN, float64's to 0 (every pad then looks real). Do the
        # comparison in float first, float64 only (the float32 path is unchanged).
        layer_cls = type(model.model.layers[0])
        layer_forward = layer_cls.forward

        def forward(self, hidden_states, attention_mask=None, *a, **k):
            if self.attention_layer_type != "attention" and attention_mask is not None and attention_mask.dim() == 4:
                attention_mask = (attention_mask[:, 0, -1, :] > -1e4).to(torch.int32)
            return layer_forward(self, hidden_states, attention_mask, *a, **k)

        layer_cls.forward = forward
        sd = {k: v.double() if v.is_floating_point() else v for k, v in ref["state_dict"].items()}
        m = refcheck.ExplicitMatching(grade.adapt_experts(sd, model.state_dict()), model.state_dict())
        state, unused, unfilled = m.state_dict()
        assert not unused and not unfilled, (unused, unfilled)
        model.load_state_dict(state, strict=False)
        out = logprobs(model, x)
        print("remote code vs reference, both float64:", gaps(out, torch.load(os.path.join(grade_dir, "fp64_ref.pt"))))


if __name__ == "__main__":
    main()
