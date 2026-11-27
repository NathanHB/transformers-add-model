"""Candidate discovery for decoder self-attention blocks: every `<X>Attention(config, layer_idx)` class in the tree.

Each candidate is built from its own config class (default config, then the shared tiny hyperparameters
set as attributes), called as its decoder layer would call it in the common case:
    block(hidden_states, position_embeddings=(cos, sin), attention_mask=mask)
Classes whose model calls them differently (extra args, other rope formats) usually fail to build or
export and are listed as skipped.
"""

import importlib
import inspect
import pkgutil
import re
import traceback

import torch
from torch import nn

TINY = dict(
    hidden_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    num_hidden_layers=2,
    layer_types=["sliding_attention", "full_attention"],
    sliding_window=4,
    use_sliding_window=True,
    max_window_layers=0,
    rms_norm_eps=1e-6,
    layer_norm_eps=1e-6,
    attention_bias=False,
    attention_dropout=0.0,
    intermediate_size=128,
    vocab_size=128,
    partial_rotary_factor=1.0,
    qk_layernorm=True,
    query_pre_attn_scalar=16,  # = head_dim: standard 1/sqrt(head_dim) scaling for models that expose it
)

# flags that a reviewer would set to make the candidate express "rope on sliding layers only, QK-norm"
PER_MODEL = {
    "smollm3": dict(no_rope_layers=[1, 0], use_sliding_window=True),
    "gemma3": dict(query_pre_attn_scalar=16, attn_logit_softcapping=None),
    "gemma2": dict(query_pre_attn_scalar=16, attn_logit_softcapping=None),
    "exaone4": dict(sliding_window_pattern=2),
}

B, S = 2, 6


def inputs(seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(B, S, TINY["hidden_size"], generator=g).to(dtype)
    pos = torch.arange(S, dtype=torch.float32)
    inv = 1.0 / (10000 ** (torch.arange(0, TINY["head_dim"], 2, dtype=torch.float32) / TINY["head_dim"]))
    f = torch.outer(pos, inv)
    emb = torch.cat([f, f], dim=-1)
    cos, sin = (t[None].expand(B, -1, -1).contiguous().to(dtype) for t in (emb.cos(), emb.sin()))
    i = torch.arange(S)
    causal = i[None, :] <= i[:, None]
    sliding = causal & (i[:, None] - i[None, :] < TINY["sliding_window"])
    neg = torch.finfo(dtype).min

    def m(keep):
        return torch.where(keep, 0.0, neg)[None, None].expand(B, 1, S, S).contiguous().to(dtype)

    return {"sliding_attention": (h, cos, sin, m(sliding)), "full_attention": (h, cos, sin, m(causal))}


def tiny_config(cfg_cls, model_type, extra=None):
    cfg = cfg_cls()
    for k, v in {**TINY, **PER_MODEL.get(model_type, {}), **(extra or {})}.items():
        try:
            setattr(cfg, k, v)
        except Exception:
            pass
    if hasattr(cfg, "rope_parameters") and isinstance(cfg.rope_parameters, dict):
        cfg.rope_parameters = {**cfg.rope_parameters, "partial_rotary_factor": 1.0}
    cfg._attn_implementation = "eager"
    return cfg


class Call(nn.Module):
    """Common positional signature (h, cos, sin, mask) -> block output."""

    def __init__(self, block, rope=True):
        super().__init__()
        self.block, self.rope = block, rope

    def forward(self, h, cos, sin, mask):
        out = self.block(h, position_embeddings=(cos, sin) if self.rope else None, attention_mask=mask)
        return out[0] if isinstance(out, tuple) else out


def config_class_for(cls, mod):
    ann = inspect.signature(cls.__init__).parameters.get("config")
    a = ann.annotation if ann is not None else inspect._empty
    if isinstance(a, type):
        return a
    if isinstance(a, str) and hasattr(mod, a):
        return getattr(mod, a)
    for name in dir(mod):
        obj = getattr(mod, name)
        if isinstance(obj, type) and name.endswith("PreTrainedModel") and getattr(obj, "config_class", None):
            return obj.config_class
    return None


def discover(name_re=r"^[A-Za-z0-9_]+Attention$", exclude=r"(Vision|Audio|Cross|Encoder|Sparse|Linear|Gated|Pool|Patch|Image|Video|Mamba|Mla|MLA)"):
    import transformers.models as tm

    out = []
    for info in pkgutil.iter_modules(tm.__path__):
        mt = info.name
        try:
            mod = importlib.import_module(f"transformers.models.{mt}.modeling_{mt}")
        except Exception:
            continue
        for name, cls in vars(mod).items():
            if not (isinstance(cls, type) and issubclass(cls, nn.Module) and cls.__module__ == mod.__name__):
                continue
            if not re.match(name_re, name) or re.search(exclude, name):
                continue
            params = list(inspect.signature(cls.__init__).parameters)
            if params[1:3] != ["config", "layer_idx"]:
                continue
            out.append((mt, name, cls, config_class_for(cls, mod)))
    return out


SHARED_FUNCS = ("apply_rotary_pos_emb", "rotate_half", "eager_attention_forward", "repeat_kv")


def model_prefix(mod):
    for name in dir(mod):
        if name.endswith("PreTrainedModel") and name != "PreTrainedModel":
            return name[: -len("PreTrainedModel")]
    return None


class modular_patch:
    """Emulate `class New<X>(Cand<X>): pass` in a modular file.

    The modular converter renames every `<CandPrefix><Suffix>` the parent's code refers to into
    `<NewPrefix><Suffix>` when the new model defines it (e.g. Step3p7RMSNorm -> Lfm3RMSNorm), and the
    module-level helpers (rope, eager attention) resolve to the new model's file. Patch the candidate
    module's globals accordingly for the duration of build + export + numeric.
    """

    def __init__(self, cand_mod, new_mod):
        self.cand, self.new = cand_mod, new_mod
        self.saved = {}

    def substitutions(self):
        cp, np_ = model_prefix(self.cand), model_prefix(self.new)
        subs = {}
        for name, obj in vars(self.cand).items():
            if cp and np_ and name.startswith(cp) and isinstance(obj, type):
                tgt = np_ + name[len(cp):]
                # only leaf helpers (norms, rope modules, MLPs...), not the attention class itself
                if hasattr(self.new, tgt) and not tgt.endswith("Attention"):
                    subs[name] = getattr(self.new, tgt)
            elif name in SHARED_FUNCS and hasattr(self.new, name):
                subs[name] = getattr(self.new, name)
        return subs

    def __enter__(self):
        for k, v in self.substitutions().items():
            self.saved[k] = getattr(self.cand, k)
            setattr(self.cand, k, v)
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(self.cand, k, v)
        self.saved = {}


def build(cls, cfg_cls, mt, layer_idx, extra=None):
    cfg = tiny_config(cfg_cls, mt, extra)
    return cls(cfg, layer_idx).eval()


def safe(f, *a, **k):
    try:
        return f(*a, **k), None
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}" + (
            "" if str(e) else traceback.format_exc(limit=1)
        )
