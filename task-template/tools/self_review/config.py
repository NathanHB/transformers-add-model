"""The config holds what the released checkpoints need, in the library's standard form, and the model only has
the code paths the release uses (rubric: config_canonical, released_paths_only).

Findings:
- dead_config_field: a field the config declares that neither the model's code nor the library reads.
- legacy_or_alias_field: original-repo names or legacy fields next to their standard form, kwargs popped or
  converted by hand, "for backward compatibility" code in a brand-new config.
- unreleased_branch: an `if` on a config value that the released config.json decides once and for all, so one side
  of it never runs for the released model.
- unused_module / unused_parameter: built and loaded, but never called or read in a forward pass and a short
  generation of a narrowed-down version of the released config (e.g. multi-token-prediction layers).
"""

import ast
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

from common import Finding

TOOL = "config"
# Fields that are read by the library through other paths, or that every config carries.
ALWAYS_USED = {"model_type", "architectures", "auto_map", "transformers_version", "torch_dtype", "dtype",
               "quantization_config", "_name_or_path", "attribute_map", "base_model_tp_plan", "base_model_pp_plan",
               "base_model_ep_plan", "keys_to_ignore_at_inference", "sub_configs", "default_theta"}
CONFIG_USE = re.compile(r"config\w*\.(\w+)|getattr\(\s*[\w.]*config\w*,\s*[\"'](\w+)|"
                        r"(?:hasattr|setattr)\(\s*[\w.]*config\w*,\s*[\"'](\w+)")
BC = re.compile(r"for BC\b|backward[ -]?compat|for compatibility|kept for compat|accepted for compat|"
                r"\blegacy\b|deprecated", re.I)
# Original-repo spellings of standard fields (DeepSeek/Llama reference code, Megatron, ...).
ORIGINAL_NAMES = {"dim": "hidden_size", "n_layers": "num_hidden_layers", "n_heads": "num_attention_heads",
                  "n_kv_heads": "num_key_value_heads", "norm_eps": "rms_norm_eps", "inter_dim": "intermediate_size",
                  "moe_inter_dim": "moe_intermediate_size", "max_seq_len": "max_position_embeddings",
                  "n_embd": "hidden_size", "n_head": "num_attention_heads", "n_layer": "num_hidden_layers",
                  "layer_norm_epsilon": "rms_norm_eps", "multiple_of": "intermediate_size",
                  "ffn_dim_multiplier": "intermediate_size", "score_func": "a fixed scoring function",
                  "route_scale": "routed_scaling_factor"}
# RoPE settings that belong in rope_parameters once the tree has it.
ROPE_FIELDS = {"rope_theta", "rope_scaling", "rope_factor", "original_seq_len", "beta_fast", "beta_slow", "mscale",
               "mscale_all_dim", "rotary_dim", "rope_type", "partial_rotary_factor", "rotary_emb_base"}
LIBRARY = ["configuration_utils.py", "modeling_utils.py", "modeling_rope_utils.py", "masking_utils.py",
           "cache_utils.py", "modeling_layers.py", "modeling_flash_attention_utils.py", "pytorch_utils.py",
           "generation/*.py", "integrations/*.py", "utils/generic.py", "utils/output_capturing.py",
           "core_model_loading.py", "conversion_mapping.py"]


def find_config(ctx):
    """The released config.json: --config, or the original repo's config.json in the task image."""
    if ctx.config and os.path.isfile(ctx.config):
        return os.path.abspath(ctx.config)
    for path in sorted(glob.glob("/app/original/*/config.json")):
        return path
    return None


def config_uses(text):
    return {a or b or c for a, b, c in CONFIG_USE.findall(text)}


def declared_fields(cfg_src, base_fields):
    """Fields the config classes declare themselves: annotated class attributes, __init__ arguments, and
    `self.x = ...` in __init__ / __post_init__ (not the checkpoint's extra keys the base class stores)."""
    out = set()
    try:
        tree = ast.parse(cfg_src)
    except SyntaxError:
        return out
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        for n in cls.body:
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                out.add(n.target.id)
            elif isinstance(n, ast.FunctionDef) and n.name in ("__init__", "__post_init__"):
                out |= {a.arg for a in n.args.args + n.args.kwonlyargs if a.arg != "self"}
                for m in ast.walk(n):
                    if isinstance(m, ast.Attribute) and isinstance(m.ctx, ast.Store) and ast.unparse(m.value) == "self":
                        out.add(m.attr)
    return {k for k in out if not k.startswith("_") and k not in base_fields and k not in ALWAYS_USED}


def config_class_source(ctx):
    path = f"{ctx.model_dir}/configuration_{ctx.model}.py"
    return path, ctx.read(path) or ""


# ---------------------------------------------------------------- runtime probe (subprocess, agent's tree)

PROBE = r'''
import json, os, re, sys, time
args = json.load(open(sys.argv[1]))
out = {}
try:
    import torch
    import transformers
    from transformers import AutoConfig
    raw = json.load(open(args["config"])) if args["config"] else {}
    drop = ("model_type", "auto_map", "quantization_config", "transformers_version", "_name_or_path")
    kwargs = {k: v for k, v in raw.items() if k not in drop}
    cfg = AutoConfig.for_model(args["model"], **kwargs)
    base = getattr(transformers, "PreTrainedConfig", None) or transformers.PretrainedConfig
    out["base_fields"] = sorted(vars(base()).keys())
    out["declared"] = sorted(k for k in vars(cfg) if k not in vars(base()) and not k.startswith("_"))
    def plain(v):
        try:
            json.dumps(v); return v
        except TypeError:
            return repr(v)
    out["values"] = {k: plain(v) for k, v in vars(cfg).items() if not k.startswith("_")}
    try:
        out["defaults"] = {k: plain(v) for k, v in vars(AutoConfig.for_model(args["model"])).items()
                           if not k.startswith("_")}
    except Exception:
        out["defaults"] = {}
    out["raw"] = {k: plain(v) for k, v in raw.items()}
except Exception as e:
    out["config_error"] = f"{type(e).__name__}: {e}"[:400]
    print(json.dumps(out)); sys.exit(0)

if not args.get("runtime"):
    print(json.dumps(out)); sys.exit(0)
t0 = time.time()
try:
    # A narrowed-down copy of the released config: widths shrink, counts (layers, experts, heads) and per-layer
    # lists stay, so every kind of layer the release has is built.
    def build(H):
        small = dict(kwargs)
        rope = small.get("rope_parameters") or small.get("rope_scaling") or {}
        rope_lists = isinstance(rope, dict) and any(isinstance(v, list) for v in rope.values())
        heads = small.get("num_attention_heads")
        def shrink(k, v):
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                return v
            if k in ("hidden_size", "d_model", "dim", "n_embd") or k.endswith("_hidden_size"):
                return 64
            if "intermediate" in k or k in ("inter_dim", "moe_inter_dim", "ffn_dim") or k.endswith("_ffn_dim"):
                return min(v, 64)
            if k.endswith("lora_rank"):
                return min(v, 32)
            if rope_lists and ("head_dim" in k or k == "rotary_dim"):
                return v  # per-dimension RoPE factors fix these sizes
            if k in ("qk_rope_head_dim", "rotary_dim"):
                return min(v, 8)
            if k.endswith("head_dim"):
                return min(v, 16)
            if k.endswith("_heads") and k not in ("num_attention_heads", "num_key_value_heads"):
                return min(v, 4)
            return v
        small = {k: shrink(k, v) for k, v in small.items()}
        # Heads: 4, with the original query/key-value ratio (1, 2 or 4 key-value heads).
        if isinstance(heads, int) and heads > H:
            kv = small.get("num_key_value_heads") or heads
            small["num_attention_heads"] = H
            if "num_key_value_heads" in small and isinstance(kv, int):
                small["num_key_value_heads"] = max(d for d in (1, 2, 4, 8, 16) if d <= H and d <= max(1, round(H * kv / heads)))
        # Experts: about twice the top-k, a multiple of the number of groups.
        topk = small.get("num_experts_per_tok") or small.get("moe_topk") or 2
        groups = small.get("n_group") or 1
        for k in ("n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts"):
            if isinstance(small.get(k), int) and small[k] > 2 * topk:
                n = max(2 * topk, 8)
                small[k] = -(-n // groups) * groups
        if isinstance(small.get("vocab_size"), int) and small["vocab_size"] > 4096:
            small["vocab_size"] = 4096
            for k in list(small):
                if k.endswith("_token_id") and isinstance(small[k], int) and small[k] >= 4096:
                    small[k] = None
        small_cfg = AutoConfig.for_model(args["model"], **small)
        small_cfg._attn_implementation = "eager"
        arch = (raw.get("architectures") or [None])[0]
        cls = getattr(transformers, arch, None) if arch else None
        torch.manual_seed(0)
        if cls is None:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_config(small_cfg)
        else:
            model = cls(small_cfg)
        return model, small_cfg
    last = None
    for H in (4, 8, 16):
        try:
            model, small_cfg = build(H)
            break
        except Exception as e:
            last = e
    else:
        raise last
    model = model.float().eval()
    nparams = sum(p.numel() for p in model.parameters())
    if nparams > 400_000_000:
        raise RuntimeError(f"narrowed model still has {nparams/1e6:.0f}M parameters")
    # Record every module called and every parameter/buffer read during forward and generate.
    called, read = set(), set()
    owner = {id(m): n for n, m in model.named_modules()}
    hooks = [m.register_forward_pre_hook(lambda mod, inp, n=n: called.add(n)) for n, m in model.named_modules()]
    orig_getattr = torch.nn.Module.__getattr__
    def logging_getattr(self, name):
        d = self.__dict__
        if name in d.get("_parameters", {}) or name in d.get("_buffers", {}):
            read.add((owner.get(id(self), "?"), name))
        return orig_getattr(self, name)
    vocab = getattr(small_cfg, "vocab_size", None) or 512
    ids = torch.randint(0, min(int(vocab), 1000), (2, 12))
    mask = torch.ones_like(ids); mask[1, :3] = 0
    torch.nn.Module.__getattr__ = logging_getattr
    try:
        with torch.no_grad():
            model(input_ids=ids, attention_mask=mask)
            try:
                model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=3, do_sample=False)
            except Exception as e:
                out["generate_error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        torch.nn.Module.__getattr__ = orig_getattr
        for h in hooks:
            h.remove()
    pat = lambda s: re.sub(r"\.\d+(?=\.|$)", ".*", s)
    called_pat = {pat(n) for n in called}
    modules = {}
    for n, m in model.named_modules():
        if n and (sum(p.numel() for p in m.parameters()) or list(m.buffers())):
            modules.setdefault(pat(n), []).append(n)
    read_pat = {pat(f"{o}.{n}" if o else n) for o, n in read}
    used_mod = lambda p: any(c == p or c.startswith(p + ".") for c in called_pat)
    weights_read = lambda p: any(r.startswith(p + ".") for r in read_pat)
    # Never called, but its weights are read directly (F.linear(x, self.proj.weight), ...).
    bypassed = sorted(p for p in modules if not used_mod(p) and weights_read(p))
    out["bypassed_modules"] = [p for p in bypassed if not any(p != q and p.startswith(q + ".") for q in bypassed)]
    unused_mod = sorted(p for p in modules if not used_mod(p) and not weights_read(p))
    # Keep only the top-most unused modules.
    unused_mod = [p for p in unused_mod if not any(p != q and p.startswith(q + ".") for q in unused_mod)]
    params = {}
    for n in model.state_dict():  # parameters and persistent buffers: what the checkpoint holds
        params.setdefault(pat(n), n)
    in_unused = lambda p: any(p == q or p.startswith(q + ".") for q in unused_mod)
    unused_par = sorted(p for p in params if p not in read_pat and not in_unused(p))
    out["unused_modules"] = unused_mod
    out["unused_parameters"] = unused_par
    out["runtime_seconds"] = round(time.time() - t0, 1)
    out["narrowed_params"] = nparams
except Exception as e:
    out["runtime_error"] = f"{type(e).__name__}: {e}"[:400]
print(json.dumps(out))
'''


def probe(ctx, config_path, runtime=True, timeout=180):
    with tempfile.TemporaryDirectory() as d:
        script, argfile = os.path.join(d, "probe.py"), os.path.join(d, "args.json")
        open(script, "w").write(PROBE)
        json.dump({"model": ctx.model, "config": config_path, "runtime": runtime}, open(argfile, "w"))
        env = dict(os.environ, PYTHONPATH=os.path.join(ctx.repo, "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   TRANSFORMERS_VERBOSITY="error", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
        try:
            r = subprocess.run([sys.executable, script, argfile], capture_output=True, text=True, timeout=timeout,
                               env=env, cwd=d)
        except subprocess.TimeoutExpired:
            return {"runtime_error": f"timed out after {timeout}s"}
        lines = [x for x in r.stdout.splitlines() if x.startswith("{")]
        return json.loads(lines[-1]) if lines else {"config_error": (r.stderr or r.stdout)[-400:]}


# ---------------------------------------------------------------- static checks


def library_uses(ctx):
    used = set()
    for pattern in LIBRARY:
        for path in glob.glob(os.path.join(ctx.repo, "src/transformers", pattern)):
            used |= config_uses(open(path, errors="ignore").read())
    return used


def model_uses(ctx):
    """Config fields the model's own code reads (everything in its directory but the config file)."""
    used = set()
    for path in glob.glob(os.path.join(ctx.repo, ctx.model_dir, "*.py")):
        name = os.path.basename(path)
        if name.startswith(("configuration_", "modular_", "convert_")):
            continue
        used |= config_uses(open(path, errors="ignore").read())
    return used


def line_of(source, pattern):
    for i, line in enumerate(source.splitlines(), 1):
        if re.search(pattern, line):
            return i
    return None


def field_line(source, name):
    return line_of(source, r"\b" + re.escape(name) + r"\b") or 1


def config_method_uses(cfg_src):
    """Fields read by the config's own properties/methods (other than __init__/__post_init__): the model reads
    them through those."""
    used = set()
    try:
        tree = ast.parse(cfg_src)
    except SyntaxError:
        return used
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        for f in cls.body:
            if isinstance(f, ast.FunctionDef) and f.name not in ("__init__", "__post_init__") \
                    and not f.name.startswith("validate"):
                used |= {m.attr for m in ast.walk(f) if isinstance(m, ast.Attribute) and ast.unparse(m.value) == "self"}
    return used


def dead_fields(ctx, info, cfg_path, cfg_src):
    declared = info["declared_src"]
    if not declared:
        return []
    uses = model_uses(ctx) | library_uses(ctx) | config_method_uses(cfg_src)
    # Fields the config itself maps from (attribute_map values) or uses to build standard fields are covered by
    # legacy_or_alias_field; here: declared, and read by nobody outside the config file.
    own = config_uses(cfg_src) | set(re.findall(r"self\.(\w+)", cfg_src))
    findings = []
    for k in sorted(declared - uses - ALWAYS_USED):
        if k.endswith(("_token_id", "_token_ids")) or k in ("initializer_range", "use_cache", "tie_word_embeddings"):
            continue  # read by tokenizers/generation/init through the base class
        line = line_of(cfg_src, rf"\b{re.escape(k)}\b")
        note = " (only the config itself uses it)" if k in own else ""
        findings.append(Finding(
            TOOL, "dead_config_field", f"{cfg_path}:{line or 1}",
            f"config field `{k}` is never read by the model or the library{note}",
            "remove it from the config (and its docstring) if no released checkpoint needs it; if the checkpoint's "
            "config.json has it, drop it on load instead of keeping a dead attribute"))
    return findings


def legacy_fields(ctx, info, cfg_path, cfg_src):
    findings, declared = [], info["declared_src"]
    has_rope_parameters = "rope_parameters" in declared or "rope_parameters" in (info.get("values") or {})
    for k, std in ORIGINAL_NAMES.items():
        if k in declared:
            findings.append(Finding(
                TOOL, "legacy_or_alias_field", f"{cfg_path}:{field_line(cfg_src, k)}",
                f"`{k}` is the original repository's name for `{std}`",
                f"use the standard transformers field (`{std}`); map the checkpoint's key with `attribute_map` "
                "or on load, not as a second field"))
    if has_rope_parameters:
        rope_like = {k for k in declared if re.search(r"(rope|rotary)\w*(theta|base|scal|factor|type)", k)}
        for k in sorted((ROPE_FIELDS & declared) | rope_like):
            findings.append(Finding(
                TOOL, "legacy_or_alias_field", f"{cfg_path}:{field_line(cfg_src, k)}",
                f"RoPE setting `{k}` is a separate config field although the config has `rope_parameters`",
                "keep RoPE settings in `rope_parameters` only (the base config converts `rope_theta`/`rope_scaling` "
                "from checkpoints itself); don't re-build or mirror them by hand"))
    # kwargs popped/read by hand: keys the checkpoint has that the config converts or drops itself.
    for m in re.finditer(r"kwargs\.(?:pop|get)\(\s*[\"'](\w+)[\"']", cfg_src):
        findings.append(Finding(
            TOOL, "legacy_or_alias_field", f"{cfg_path}:{cfg_src[:m.start()].count(chr(10)) + 1}",
            f"the config handles checkpoint key `{m.group(1)}` by hand (`{m.group(0)}`)",
            "a new model has no older configs to support: declare the field the model uses, or let the base "
            "config's standard handling (rope, attribute_map) deal with it; don't convert or silently drop keys"))
    for m in re.finditer(r"kwargs\.pop\(\s*([A-Za-z_]\w*)\s*[,)]", cfg_src):
        findings.append(Finding(
            TOOL, "legacy_or_alias_field", f"{cfg_path}:{cfg_src[:m.start()].count(chr(10)) + 1}",
            f"the config drops or renames checkpoint keys in bulk (`{m.group(0)}...`)",
            "don't silently discard the checkpoint's keys in a new config: declare what the model uses, and let "
            "the rest be (unknown keys are stored as attributes) or map them with `attribute_map`"))
    for i, line in enumerate(cfg_src.splitlines(), 1):
        if BC.search(line) and not re.search(r"^\s*(from|import)\b", line):
            findings.append(Finding(
                TOOL, "legacy_or_alias_field", f"{cfg_path}:{i}",
                f"backward-compatibility code in a new config: `{line.strip()[:110]}`",
                "a brand-new model has nothing to be backward compatible with: remove the shim, or the comment if "
                "it was copied from a parent"))
    return findings


def gated_branches(ctx, info):
    """`if`s in the modeling file whose test the released config decides."""
    path = f"{ctx.model_dir}/modeling_{ctx.model}.py"
    src = ctx.read(path)
    values = info.get("values") or {}
    declared = info["declared_src"]
    if not src or not values:
        return []
    tree = ast.parse(src)
    alias = {}  # self.x = config.y  ->  x: y
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Attribute):
            if re.fullmatch(r"(self\.)?config\.\w+", ast.unparse(n.value)):
                for t in n.targets:
                    if isinstance(t, ast.Attribute) and ast.unparse(t).startswith("self."):
                        alias[t.attr] = n.value.attr

    class Cfg:
        def __getattr__(self, k):
            if k in values:
                return values[k]
            raise NameError(k)

    class Self:
        config = Cfg()

        def __getattr__(self, k):
            if k in alias and alias[k] in values:
                return values[alias[k]]
            raise NameError(k)

    findings, seen = [], set()
    for n in ast.walk(tree):
        if not isinstance(n, (ast.If, ast.IfExp)):
            continue
        test = ast.unparse(n.test)
        fields = set(re.findall(r"config\.(\w+)", test)) | {alias[a] for a in re.findall(r"self\.(\w+)", test)
                                                            if a in alias}
        # Only the model's own fields: base-config flags (use_cache, output_attentions, ...) are runtime choices.
        if not fields or not fields <= declared:
            continue
        try:
            value = bool(eval(compile(ast.Expression(n.test), "<test>", "eval"),
                              {"__builtins__": {"len": len, "isinstance": isinstance, "int": int, "float": float,
                                                "str": str, "list": list, "dict": dict, "any": any, "all": all,
                                                "min": min, "max": max}},
                              {"config": Cfg(), "self": Self()}))
        except Exception:
            continue  # depends on something else (layer index, inputs, training): not decided by the config
        dead = "body" if not value else ("else" if n.orelse else "option")
        if (n.lineno, dead) in seen:
            continue
        seen.add((n.lineno, dead))
        vals = ", ".join(f"{f}={json.dumps(values.get(f))}" for f in sorted(fields))
        what = (f"`{test[:100]}` is always {value} for the released config ({vals}): "
                + (f"its {dead} branch never runs" if dead != "option"
                   else "the code under it always runs, so the option it reads is not a real choice"))
        findings.append(Finding(
            TOOL, "unreleased_branch", f"{path}:{n.lineno}", what,
            "collapse to what the released checkpoints use: make the code unconditional / remove the dead branch, "
            "and drop the config option, unless another released checkpoint of this model needs it"))
    return findings


def default_mismatch(info, cfg_path, cfg_src):
    """Declared fields whose default isn't the released value: `Config()` should describe the released model."""
    defaults, raw = info.get("defaults") or {}, info.get("raw") or {}
    diff = []
    for k in sorted(info["declared_src"]):
        if k.endswith(("_token_id", "_token_ids")):
            continue  # set from the tokenizer / generation config
        if k in raw and k in defaults and not isinstance(raw[k], (dict, list)):
            d, v = defaults[k], raw[k]
            same = d == v or (isinstance(d, (int, float)) and isinstance(v, (int, float))
                              and abs(d - v) <= 1e-9 * max(abs(v), 1))
            if not same:
                diff.append(f"{k}: default {json.dumps(d)}, released {json.dumps(v)}")
    if not diff:
        return []
    return [Finding(TOOL, "default_not_released", cfg_path,
                    f"{len(diff)} config default(s) differ from the released config.json",
                    "make the defaults the released model's values (the config docstring's defaults describe a model "
                    "users can actually load)", detail="\n".join(diff))]


def run(ctx):
    cfg_json = find_config(ctx)
    cfg_path, cfg_src = config_class_source(ctx)
    if not cfg_src:
        return [Finding(TOOL, "no_config_file", cfg_path, "no generated configuration file yet",
                        "generate it from the modular file, then rerun")]
    info = probe(ctx, cfg_json, runtime=bool(cfg_json))  # the runtime check narrows the released config
    findings = []
    if "config_error" in info:
        findings.append(Finding(TOOL, "config_not_buildable", cfg_path,
                                f"the config doesn't build from the released config.json: {info['config_error']}",
                                "AutoConfig.for_model with the released config.json must work; fix that first"))
        return findings
    info["declared_src"] = declared_fields(cfg_src, set(info.get("base_fields", [])))
    findings += dead_fields(ctx, info, cfg_path, cfg_src)
    findings += legacy_fields(ctx, info, cfg_path, cfg_src)
    if cfg_json:
        findings += default_mismatch(info, cfg_path, cfg_src)
        findings += gated_branches(ctx, info)
    else:
        findings.append(Finding(
            TOOL, "no_released_config", cfg_path,
            "no released config.json found (pass --config): skipped the checks that compare with the release",
            "rerun with --config <the checkpoint's config.json>"))
    for p in info.get("unused_modules", []):
        findings.append(Finding(
            TOOL, "unused_module", p,
            f"module `{p}` is built (and loaded from the checkpoint) but never runs in forward or generate",
            "if no released inference path uses it (e.g. multi-token prediction layers), don't build it: ignore "
            "those checkpoint keys on load (`_keys_to_ignore_on_load_unexpected`) instead"))
    for p in info.get("bypassed_modules", []):
        findings.append(Finding(
            TOOL, "module_not_called", p,
            f"module `{p}` is never called: its weights are read directly instead (e.g. `F.linear(x, "
            f"{p.split('.')[-1]}.weight)`)",
            "call the module (`self.proj(x)`), so hooks, quantization and tensor parallelism apply; if it can't be "
            "a module call, make it a plain parameter"))
    for p in info.get("unused_parameters", []):
        findings.append(Finding(
            TOOL, "unused_parameter", p,
            f"parameter/buffer `{p}` is never read in forward or generate",
            "remove it if nothing uses it; if the checkpoint has it, ignore the key on load"))
    if "runtime_error" in info:
        findings.append(Finding(TOOL, "runtime_check_skipped", cfg_path,
                                f"couldn't run the narrowed-down model to find unused modules: {info['runtime_error']}",
                                "not a defect by itself; the static checks above still apply"))
    return findings
