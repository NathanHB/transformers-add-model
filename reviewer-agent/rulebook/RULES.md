# Review rules

Ordered by authority: tenets (why) → linter-backed invariants (what CI enforces) → corpus rules
(what Arthur and the maintainers keep asking, recency-weighted). A comment should name the rule it
applies when that helps the author: a tenet name, a `TRFxxx` id, or the existing class to reuse.

## 1. Tenets — the reasons behind every comment

| Tenet | What it means in a review |
| --- | --- |
| Source of truth | Implementation must reproduce the original checkpoint. Numerics changes on an existing checkpoint are breaking, even with no API change. Ask for an integration test against real logits. |
| One model, one file | All inference/training logic of a model is readable top-to-bottom in its `modeling_*.py`. Model behaviour never hides in a shared helper. |
| Code is the product | Optimise for reading and diffing: explicit full-word names, no clever indirection, no dead branches. |
| Standardize, don't abstract | Model behaviour stays in the model file; only generic infra is abstracted (attention interface, cache, masks, rope utils, kernels, weight converter). Converge on the standard primitive instead of inventing a local one. |
| DRY\* (do repeat yourself) | Generated files repeat code on purpose; **modular files never repeat**. Inherit everything that already exists, override only the delta. |
| Minimal user API | Config, model, processor; `from_pretrained`/`save_pretrained`. The fewest codepaths: a config flag no released checkpoint uses is a codepath to delete. |
| Backwards compatibility | Anything that worked from the Hub keeps working with the same interface. Evolve by addition, deprecate on the standard cycle, never break public methods. |
| Consistent public surface | Same arg names, same outputs, hidden states/attentions exposed via the standard machinery, enforced by common tests. |

## 2. Linter-backed invariants (mlinter, TRF ids)

CI runs mlinter and its bot posts findings. Don't re-post a finding the bot already posted. Use
these rules to explain *why* when the author pushes back, or to catch what the diff hides (generated
files, config fields).

| Principle | Rules |
| --- | --- |
| Model classes are wired the standard way | `config: XConfig` annotation and config_class naming (001, 055); non-empty `base_model_prefix` (002); `post_init()` called and last (007, 013); `_no_split_modules` lists real classes (005, 022); decoder layers subclass `GradientCheckpointingLayer` (034) |
| forward is stateless and framework-owned | no `output_attentions`/`output_hidden_states`/`return_dict` args, decorators own them (003, 045); `@can_return_tuple` xor `@capture_outputs` (040); no `cache_position` (044); attention forward takes no `position_ids` (043); no writes to `self` (046); no `.item()`/`.tolist()` (056); no reading non-Module attrs off submodules (011); cache args declared ⇒ used (006) |
| Attention goes through the interface | no branching on `_attn_implementation` (051); no `*_ATTENTION_CLASSES` dicts (052); mask built once in the model, never in a layer (025); masked fill = `finfo(dtype).min` (032); one rotary module per model (050); MLA keeps `kv_b_proj` expansion in its own method (020) |
| Weights, init, tying | init only in `_init_weights` with init primitives, calling super (012, 018, 049); `nn.Buffer` not `register_buffer` (058); `_tied_weights_keys` is a target→source dict (048); never override `tie_weights` (004); tied keys ⇒ `tie_word_embeddings` on config (015) |
| Config is the single source of hyperparameters | `@strict(accept_kwargs=True)` (010); canonical names `hidden_size`, `num_attention_heads`, … (023); dims from config, not literals (024); modules taking `config` don't also take config values (029); no > 2-level config reach (030); no `set_*` mutators (033); every config-gated branch carries `# CODEPATH:` naming the checkpoints that diverge (041) |
| Model packages are self-contained | no implementation imports across model packages (009); no `trust_remote_code` in native integrations (014); no stale `is_*_available` guards (039) |
| Readable code | no `nn.Sequential` (036); no delegate-only wrapper modules (026); no bare `assert` (027); no `# noqa` (035); explicit matmul over einsum (037, off by default) |
| Outputs, losses, docs | outputs inherit `ModelOutput` (031) with `@auto_docstring` above `@dataclass` (017); public classes/methods carry `@auto_docstring` (057); no manual label shifting, `self.loss_function` owns it (053); license header (028) |
| Processors are stateless and Hub-configured | `do_*` flags are used (016); no `_defaults` in kwargs TypedDicts, ship them in `processor_config.json` (019); no `self` writes in preprocess/post-process (047) |
| MoE experts follow the TP contract | `moe_tp_experts` modules take `(hidden_states, top_k_index, top_k_weights)` (059) |
| Tests exist and use shared suites | every model-family source file has a test file (038); tokenizer tests use `TokenizerTesterMixin` (042) |

Repo overrides live in `utils/rules.toml`. `mlinter --list-rules` is canonical when ids change.

## 3. Corpus rules

<!-- CORPUS:START -->
`S` = recency-weighted support (sum of 0.5^(age/365y) over matching comments). Rules are sorted by S within a theme; apply high-S first.

### 3a. Arthur — modeling, modular, config

**Modular inheritance & reuse**
- ` 45.3` Align structure and argument names with Llama (`LlamaAttention`, `LlamaDecoderLayer`, `hidden_states`, `q/k/v_proj`, `o_proj`) rather than the original repo layout. *a consistent layout makes every model readable from any other.* (Consistent Public Surface · TRF043 (partial)) [↗](https://github.com/huggingface/transformers/pull/46031#discussion_r4314517469)
- ` 45.0` Inherit every block that matches an existing one in modular (`class XAttention(Qwen3MoeAttention): pass`), from the original source family, not an intermediate copy. *modular files must not repeat logic; the generated file stays one-model-one-file.* (DRY* · TRF009 (partial)) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087527)
- ` 32.9` Before accepting a new block, name the existing class it equals ("this IS `Qwen3MoeAttention`", "exactly `LlamaMLP`") and replace it with that class. *duplicated implementations drift and hide the real diff.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087527)
- ` 18.3` Make the modular file contain only the delta; ask "what is the main diff?" and add a one-line comment on what makes the overridden class different. *reviewers and users read the delta, not the boilerplate.* (DRY*) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087519)
- ` 14.6` Require a `modular_<name>.py` for every new model; refuse hand-written duplicated modeling files. *modular is the only sanctioned reuse mechanism.* (DRY* · TRF009) [↗](https://github.com/huggingface/transformers/pull/48194#pullrequestreview-5005841675)
- `  8.9` In modular, import/inherit instead of `# Copied from` (functions like `rotate_half`, `repeat_kv`, `eager_attention_forward` come from llama). *`Copied from` in a modular file means modular was not used.* (DRY* · TRF009 (partial)) [↗](https://github.com/huggingface/transformers/pull/46031#discussion_r4314517469)
- `  7.0` Edit the modular (or the `Copied from` source), then regenerate with `make fix-repo`; never patch the generated modeling file. *manual edits are overwritten and leave consistency CI red.* (DRY*) [↗](https://github.com/huggingface/transformers/pull/47093#discussion_r4314433097)
- `  1.2` Outside modular, never import implementation code from another model package. *models must be independent.* (One Model, One File · TRF009) [↗](https://github.com/huggingface/transformers/pull/40962#discussion_r2627484172)

**Dead codepaths & config flags**
- ` 56.5` For every config-gated branch ask "is this True or False for the released checkpoint?"; if all released configs agree, hardcode that path and delete the flag. *code only exists to run released weights; every branch is a new model to maintain.* (Source of Truth · TRF041) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4374599824)
- ` 43.9` Collapse if/else codepaths and optional submodules (`if self.shared_experts is not None`, `if self.use_qk_norm`) to the single path released models use. *fewer codepaths = inheritable, standard code.* (Minimal User API · TRF041) [↗](https://github.com/huggingface/transformers/pull/46395#discussion_r3842041823)
- ` 39.1` Delete unused attributes, config fields, returns and helpers ("`global_image_token_id` is never read"); add stale keys to the conversion script's ignore list. *dead flexibility costs readers and reviewers.* (Code is the Product · TRF039 (imports only)) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087548)
- ` 15.0` Drop training/experiment-only code not in the reference inference path (LayerDrop, head_mask, unused dropouts, internal benchmarks, deferred "experimental" variants). *"we usually never want to keep extra experiment code".* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/42210#discussion_r4314434637)
- ` 14.8` Do not add new features or flags to an already-released model; a new behaviour is a new model (`modular_new_model.py`). *old models must keep their exact code and behaviour.* (Backwards Compatibility) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087531)
- ` 11.8` A new model ships zero BC shims: no `deprecate_kwarg`, legacy aliases, "for BC" comments or old-API paths. *there is nothing to be backward compatible with.* (Minimal User API) [↗](https://github.com/huggingface/transformers/pull/46509#discussion_r3802749624)
- `  9.2` Fix checkpoint-side problems on the Hub (config.json `model_type`, tokenizer.json, weight format) instead of adding sniffing/workaround code. *code should not carry per-checkpoint hacks.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/47736#discussion_r4314435836)
- `  1.4` Add extra task heads (ForSequenceClassification etc.) only when requested, or use `Generic*For*` classes. *unrequested heads are untested surface.* (Minimal User API) [↗](https://github.com/huggingface/transformers/pull/40294#discussion_r2613668145)

**Config**
- ` 33.5` All dims/hyperparameters come from the config, precomputed there; modules take `config` (+ `layer_idx`), not loose args or `getattr(config, ..., default)`. *the config is the single explicit source of the architecture.* (Minimal User API · TRF024, TRF029, TRF030) [↗](https://github.com/huggingface/transformers/pull/47756#discussion_r4314437142)
- ` 24.1` Express per-layer heterogeneity as explicit lists (`layer_types`, `mlp_layer_types`, per-layer config) instead of `every_n`/`interval`/`first_k_dense_replace`/freq+pattern. *explicit lists are readable and controlled by one field.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/42210#discussion_r4314434428)
- `  8.8` Use canonical config names (`hidden_size`, `intermediate_size`, `num_attention_heads`) and `attribute_map` for original names, not properties or renames in `__post_init__`. *consistent names across all configs.* (Consistent Public Surface · TRF023) [↗](https://github.com/huggingface/transformers/pull/47756#discussion_r4314436854)
- `  8.3` Compose sub-models with subconfigs + `AutoModel.from_config`/`AutoConfig`, not hand-built wrappers or nested kwargs. *standard composition is loadable and swappable.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/49577#discussion_r4323384612)
- `  5.3` Do not re-validate in modeling what typing or config validation already guarantees (no `raise` for None on a typed-required arg, no layer-type checks the config does). *redundant checks are noise.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/47992#discussion_r3892762081)
- `  2.5` No mutable list/dict defaults in configs; default to None and fill in `__post_init__`. *python mutable-default bug.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/40294#discussion_r2613637375)

**Attention, masks & cache**
- ` 20.0` Use the attention interface (`eager_attention_forward` + `ALL_ATTENTION_FUNCTIONS`); no per-backend classes, no branching on `_attn_implementation`, no hand-rolled softmax attention. *one dispatch point gives sdpa/flash/flex/vLLM for free.* (Standardize, Don't Abstract · TRF051, TRF052) [↗](https://github.com/huggingface/transformers/pull/46031#discussion_r4314517469)
- ` 15.8` Use the `Cache` API (`DynamicCache(config)`, `past_key_values.update`, registered layer types); no legacy tuples, custom cache classes or `from_legacy_cache` in new code. *standard cache works with generate/compile/static cache.* (Consistent Public Surface · TRF006, TRF044) [↗](https://github.com/huggingface/transformers/pull/42210#discussion_r4314434671)
- ` 11.8` Split self vs cross attention and encoder vs decoder into separate classes; no `is_cross_attention` flags or `Stack` classes. *two classes beat a flag-driven codepath.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4374576045)
- `  9.5` Build masks once in the model with `masking_utils` (`create_causal_mask`, sliding, bidirectional, `or_mask`/mask functions); never inside layers; fill with `torch.finfo(dtype).min`. *per-layer mask building is slow and backend-incompatible.* (Standardize, Don't Abstract · TRF025, TRF032) [↗](https://github.com/huggingface/transformers/pull/42210#discussion_r4314434671)
- `  6.8` Keep packing metadata (`cu_seqlens`, `max_seqlen`) and flash-specific args in `**kwargs`; do not compute or pass them explicitly in modeling. *they are backend details owned by the flash integration.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/47780#discussion_r4314199369)
- `  5.9` Replace `torch.einsum` with explicit matmul/transpose. *"no einsums please, performances are not guaranteed"; harder to read.* (Code is the Product · TRF037 (disabled)) [↗](https://github.com/huggingface/transformers/pull/46419#discussion_r3803103946)
- `  4.6` Type extra kwargs with `**kwargs: Unpack[TransformersKwargs]` and let them flow to the attention function. *typed kwargs keep the forward signature small and the transformers backend working.* (Consistent Public Surface · TRF043, TRF045) [↗](https://github.com/huggingface/transformers/pull/45034#discussion_r3122017399)
- `  2.5` Eager attention/router softmax in float32 then cast back. *precision regressions when refactoring eager.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/46265#discussion_r3334761438)

**RoPE**
- ` 11.6` Use the standard rotary (`LlamaRotaryEmbedding`, `OlmoRotaryEmbedding` for fp32, existing `rope_type`s like linear/longrope/yarn) instead of custom sin/cos or PE tables. *rope variants are already parametrized; custom ones break rope scaling.* (Standardize, Don't Abstract · TRF050 (partial)) [↗](https://github.com/huggingface/transformers/pull/47756#discussion_r4314437101)
- `  5.2` Don't add partial-rotary / `layer_type` / multi-theta support to models that never had it. *features not in the original model are not ours to add.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/47093#discussion_r4314433241)
- `  4.4` No cached `cos_cached`/sliced PE buffers; compute on the fly. *slicing cached tables is data-dependent and breaks cudagraphs/compile.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/48363#discussion_r3880947695)
- `  2.4` Compute position embeddings once in the Model and pass `(cos, sin)` to layers; rope scaling (mscale etc.) lives in the rotary class. *per-layer recomputation is waste and hides the scheme.* (One Model, One File · TRF050) [↗](https://github.com/huggingface/transformers/pull/43100#discussion_r2672280806)

**MoE, experts, kernels & parallelism**
- ` 28.6` Route with an existing router (Mixtral/Qwen MoE, `DeepseekV3TopkRouter`), return logits/indices from the router module, keep only the gating variant the release uses, no aux loss in the module. *standard routers keep EP/vLLM and expert kernels working.* (Standardize, Don't Abstract · TRF059 (partial)) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087533)
- ` 20.2` Provide `base_model_tp_plan`/`_pp_plan` for large models and confirm TP actually runs; plans live in config, not modeling. *big models are unusable without TP.* (Minimal User API) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087535)
- ` 12.4` Kernels come via hub decorators (`use_kernel_forward_from_hub`, `use_kernelized_func`) or `attn_implementation`, with zero modeling changes and a torch slow path. *keeps a portable reference path.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/47756#discussion_r4314437225)
- ` 10.9` Experts are fused 3D parameters (`gate_up_proj`, `down_proj`) in an Experts module, not an `nn.ModuleList` of MLPs; fuse via conversion mapping. *enables grouped_mm/expert_implementation and TP/EP.* (Standardize, Don't Abstract · TRF059 (partial)) [↗](https://github.com/huggingface/transformers/pull/49132#discussion_r4313944337)
- ` 10.8` No hooks, `torch.distributed`, world-size normalisation, EP-rank or offloading logic in modeling; fix it in the TP/EP layer. *"we should never ever ever have this kind of code here!".* (Standardize, Don't Abstract · TRF011 (partial)) [↗](https://github.com/huggingface/transformers/pull/47780#discussion_r4314199298)
- `  5.6` Keep the model compatible with the vLLM transformers backend (attention interface, kwargs passthrough, standard router outputs). *transformers is the model definition for other engines.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/45326#pullrequestreview-4138690701)
- `  5.2` Nothing quantization-related in modeling (`_quantizable_embeddings`, fp8 flags); extend the quantizer instead. *quant is an integration concern.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/49132#discussion_r4313944337)

**Weights, init & conversion**
- ` 22.7` Rename/fuse/split checkpoint keys with `conversion_mapping`/WeightRenaming, not model-side reshaping or ad-hoc `_checkpoint_conversion_mapping`; rename to standard module names when converting. *module layout stays standard regardless of checkpoint format.* (Backwards Compatibility) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087527)
- ` 12.4` Use `_keep_in_fp32_modules(_strict)` instead of scattered `.float()`/`.to(device)` casts; cut device moves in forward. *casts and moves hide precision intent and cost perf.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/47736#discussion_r4314435807)
- ` 11.3` Init lives in `_init_weights` with `init.*` primitives calling `super()._init_weights`; no `.data`, `normal_`, `fill_` or init in `__init__`. *meta-device loading discards in-place/`__init__` init.* (Code is the Product · TRF012, TRF018, TRF049) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087564)
- `  7.3` Declare buffers as `nn.Buffer` (non-persistent only when derivable); store constant tensors as buffers rather than reallocating each forward. *avoids allocations and loader surprises.* (Code is the Product · TRF058) [↗](https://github.com/huggingface/transformers/pull/47756#discussion_r4314437011)
- `  6.9` Tie with `_tied_weights_keys` dict + `tie_word_embeddings`, never by hand or by re-applying a layer. *tied-weight machinery handles saving/loading/sharding.* (Consistent Public Surface · TRF004, TRF015, TRF048) [↗](https://github.com/huggingface/transformers/pull/42210#discussion_r4314434691)
- `  4.9` No `nn.Sequential`; declare named submodules (and rename keys in conversion). *Sequential hides the forward and gives index-named weights.* (Code is the Product · TRF036) [↗](https://github.com/huggingface/transformers/pull/47756#discussion_r4314436969)

**Outputs & public surface**
- ` 23.8` Let `@can_return_tuple`/`@capture_outputs`/`@merge_with_config_defaults` handle `return_dict`/`output_*`; internally outputs are always ModelOutput objects accessed by attribute. *decorators own output plumbing so modeling stays core.* (Consistent Public Surface · TRF003, TRF040, TRF045) [↗](https://github.com/huggingface/transformers/pull/42210#discussion_r4314434671)
- ` 20.2` Flag any change to a released model's outputs/weights/args with 🔴/🚨 in the PR title, or avoid it. *breaking changes must be visible at release.* (Backwards Compatibility) [↗](https://github.com/huggingface/transformers/pull/49577#discussion_r4323404370)
- ` 10.6` Collect hidden states/attentions/router logits with `_can_record_outputs`/`OutputRecorder`, not manual tuples or layer returns. *layers should return only what the next layer needs.* (Consistent Public Surface · TRF045 (partial)) [↗](https://github.com/huggingface/transformers/pull/42210#discussion_r4314434658)
- `  7.9` Reuse existing output classes (`BaseModelOutputWithPast`, `CausalLMOutput`) and subclass only for new fields. *consistent outputs across models.* (Consistent Public Surface · TRF031) [↗](https://github.com/huggingface/transformers/pull/46031#discussion_r4314517480)
- `  6.6` Layers in ModuleLists subclass `GradientCheckpointingLayer`; no manual `_gradient_checkpointing_func` or `supports_gradient_checkpointing=False`. *checkpointing otherwise silently no-ops.* (Consistent Public Surface · TRF034) [↗](https://github.com/huggingface/transformers/pull/46658#discussion_r3709879261)
- `  4.3` Compute loss through `self.loss_function` (or a `loss_<model>.py`), never inline in heads. *standard loss handling and label shifting.* (Consistent Public Surface · TRF053) [↗](https://github.com/huggingface/transformers/pull/42210#discussion_r4314434691)
- `  4.2` Use `@auto_docstring` (also on output dataclasses); no hand-written `*_INPUTS_DOCSTRING`. *docs generated from one place.* (Consistent Public Surface · TRF057, TRF008, TRF017) [↗](https://github.com/huggingface/transformers/pull/47756#discussion_r4314436768)
- `  3.6` Use the standard VLM helpers (`get_image_features`, `get_placeholder_mask` with `torch_compilable_check`) rather than custom merges. *consistent multimodal API, compile-safe checks.* (Consistent Public Surface) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087530)
- `  1.5` Replace legacy `input_ids`/`inputs_embeds` double checks with the one-line `^` check; embed first, then take shapes from `inputs_embeds`. *less boilerplate.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/43590#discussion_r2873494890)

**Modeling scope (what belongs in modeling)**
- ` 25.7` Move preprocessing/postprocessing, numpy, tiling, token counting and anything without weights to the processor/tokenizer/post_process. *modeling holds weights and forward only.* (One Model, One File) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4374678639)
- ` 11.2` No `.item()`/`.tolist()`/numpy/data-dependent Python control flow in forward; keep tensors on device. *host syncs and graph breaks kill compile/cudagraphs.* (Code is the Product · TRF056, TRF021) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087525)
- `  9.3` Put generation loops, sampling and stateful decoding in `generate`/a `generation_<model>.py`/generation config, not the model forward. *generate is the abstraction to extend.* (Minimal User API · TRF046 (statefulness)) [↗](https://github.com/huggingface/transformers/pull/46419#discussion_r3803158319)
- `  5.5` A model with/without an extra modality or projector is two classes, not an optional submodule set to None. *optional modules are hidden codepaths.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/46509#discussion_r3748425051)
- `  3.4` Native integrations never use `trust_remote_code`. A model that is an existing one with a different config is not a new model: fix the Hub `config.json` to the existing `model_type` (rename keys, drop `auto_map`), the whole review is that one comment (MobileLLM → "that's just a llama"). *core library takes standard architectures; no new class for a config.* (Source of Truth · TRF014) [↗](https://github.com/huggingface/transformers/pull/49041#pullrequestreview-5541600034)
- `  3.3` Frozen VQ/audio codecs used as inputs act as tokenizer/feature-extractor components, not modeling submodules. *decouples weights and avoids inference cost.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/43100#discussion_r2672289799)

**Naming & readability**
- ` 37.2` Document non-standard code: why it differs, a paper/reference link, what the function achieves. *unusual code without rationale cannot be maintained.* (Code is the Product · TRF041 (codepath note)) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4374678651)
- ` 32.7` No single-letter or cryptic names (`x_`, `T`, `c_z`, `gen`); use explicit full-word names. *"Code is the product"; readers are power users.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087517)
- ` 21.7` Keep comments short and human; remove AI-style banners, giant comments and bloated helpers. *"let's make this human readable / human made".* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/49589#discussion_r4323599023)
- ` 14.9` No warnings/logging or try/except for paths that cannot happen; code should be predictable. *noise and hidden failure modes.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/47736#discussion_r4314435682)
- ` 13.0` Split chained one-liners into named intermediate steps; keep layernorm calls and returns on their own lines. *easier to debug and diff.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/46658#discussion_r3709840051)
- ` 12.9` Use standard module/attribute names (`o_proj`, `gate_up_proj`, `down_proj`, `*MLP`, `*DecoderLayer`, `intermediate_size`). *names map across models and TP plans.* (Consistent Public Surface · TRF023 (config only)) [↗](https://github.com/huggingface/transformers/pull/42210#discussion_r4314434578)
- ` 12.1` Class names are CamelCase of `model_type` with model prefix (`Glm4Moe`, `Aimv2`, `Radio`); no `XForY` in the base name. *consistent naming and modular prefix detection.* (Consistent Public Surface · TRF001 (partial)) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087517)
- `  7.0` Inline functions/classes used once and drop nested helpers/lambdas; no wrapper modules that just delegate. *indirection without reuse.* (Code is the Product · TRF026) [↗](https://github.com/huggingface/transformers/pull/46658#discussion_r3709879261)
- `  5.2` Raise explicit errors instead of `assert`. *asserts vanish under -O and give bad messages.* (Code is the Product · TRF027) [↗](https://github.com/huggingface/transformers/pull/38332#discussion_r2157819017)
- `  4.5` Every new file carries the full Apache-2.0 header; no non-MIT/Apache license text in code. *license scope of the library.* (Source of Truth · TRF028) [↗](https://github.com/huggingface/transformers/pull/40962#discussion_r2603205542)
- `  3.9` Define classes/functions above their first use; module-level, not nested. *top-to-bottom readability.* (One Model, One File) [↗](https://github.com/huggingface/transformers/pull/44160#discussion_r2910661344)
- `  3.7` Import once at module top (guarded by `is_*_available`), never inside functions. *hidden imports and repeated cost.* (Code is the Product · TRF039 (partial)) [↗](https://github.com/huggingface/transformers/pull/41664#discussion_r2461428215)

**Tests & PR scope**
- ` 26.9` Ask for tests: model tests via the common mixins, a fast test for the fixed bug, integration tests against original outputs. *untested models regress silently.* (Source of Truth · TRF038) [↗](https://github.com/huggingface/transformers/pull/47386#pullrequestreview-5345909640)
- ` 23.3` Keep unrelated changes out; separate PR for drive-by fixes and refactors. *diffs must be reviewable.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/47780#discussion_r4314199272)
- ` 13.2` Ask for benchmarks/perf numbers for any change justified by speed or memory; reject costly or wasteful ops. *"let's link perf checks to make sure we are not shooting in the dark".* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/48131#pullrequestreview-5005696087)

**Quoted phrasings**
- "is this true or false for the released checkpoint?"
- "let's remove code paths as much as possible"
- "we need to remove code paths and collapse to only parameters used in models that are released!"
- "this can be entirely inherited!"
- "this IS class Qwen3MoeAttention!"
- "pretty sure another one exists with this in our codebase!"
- "comment what makes it different"
- "this is a per-layer config!"
- "we don't use sequential, you can create a mulitmodal projector class! See Llava!"
- "no einsums please, performances are not guaranteed,"
- "let's avoid module lists!"
- "there should be 0 BC comments, or code because the mode is new. Please remove this"

### 3b. Arthur — library-wide

**Simplicity: reuse library primitives, no new abstractions**
- ` 44.2` Cut bloat. The fix should be as small as the problem; when a reviewer can tell at a glance that it is "bloated", rewrite it. *core infra is read by everyone and every line has to be maintained.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/42210#pullrequestreview-5572324253)
- ` 30.0` Question every new wrapper, flag, class, or parameter ("do we even need this?"). Delete any that has a single caller or a single use. *speculative abstraction adds code paths that are never exercised.* (Standardize, Don't Abstract · TRF026 (modeling only)) [↗](https://github.com/huggingface/transformers/pull/49589#discussion_r4323695866)
- ` 12.8` Inline any private helper or one-liner function that is called exactly once ("used only once, not super needed"). *indirection without reuse hurts top-to-bottom reading.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/49589#discussion_r4323695866)
- ` 11.9` Before writing a helper, grep for an existing one: import utils, `is_*_available`, `torch.accelerator`, the glob/regex engine in core_model_loading, `MODULE_TO_FP8MODULE`, TP utils. Reuse it rather than re-implementing next to it. *duplicated infra drifts.* (DRY*) [↗](https://github.com/huggingface/transformers/pull/48984#discussion_r4069535086)
- `  6.1` Credit vendored code: add the source link and license, and prefer vendoring a known library over writing a large module from scratch. *provenance, and it lowers the review burden.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/49624#discussion_r4281998802)
- `  5.7` Remove code paths that never run (`is never not None`, constant flags, `norm_topk_prob` that is always True). Where behaviour genuinely forks, prefer two small classes over an if/else inside one. *dead branches make the reader guess.* (Code is the Product · TRF041 (modeling)) [↗](https://github.com/huggingface/transformers/pull/43722#discussion_r2821584229)
- `  3.1` No nested function definitions. Move them to module level or inline them. *they are hidden from readers, tests, and caching.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/47386#discussion_r4180891686)

**Core infra boundaries (loading, distributed, quantization, kernels)**
- ` 24.8` Express checkpoint transforms as `WeightConverter`/`WeightRenaming` ops in `conversion_mapping.py`, each with a `reverse_op` so they round-trip on save. Do not post-process in `modeling_utils`, in quantizers, or in conversion scripts. *v5 loads "perfect" weights through one engine.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/48529#discussion_r4002499441)
- ` 12.5` Keep TP/EP/FSDP/DCP code inside `distributed/` or `integrations/`. `modeling_utils.py`, `core_model_loading.py`, generation, and `candidate_generator.py` should make a single isolated call (for example `distribute_model(...)`). *modeling_utils is "already bloated", and parallelism belongs in plans.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/48802#discussion_r4283223942)
- ` 10.2` Respect the loading contract: module replacement (quantized, fused, kernel) happens on the meta model before weights load, and `_process_model_after_weight_loading` is not used for structural hacks. *replacement after loading skips init/context managers and breaks key matching.* (Standardize, Don't Abstract · TRF049) [↗](https://github.com/huggingface/transformers/pull/48529#discussion_r4002509572)
- `  9.3` No model-specific branches (gemma4, deepseekv4, GptOss names, `_hf_quantized_needs_local_tp`) in shared core files. Fix the model, or add a plan/attribute it declares. *one special case sets a precedent the next ten models copy.* (Standardize, Don't Abstract · TRF051 (analog)) [↗](https://github.com/huggingface/transformers/pull/49462#discussion_r4254219625)
- `  5.9` Standardize quantization config surface: use `modules_to_not_convert` (not `exclude_layers`), route through `update_weight_conversions`, and reuse one fp8/quant module map. *one API across quantizers means zero changes to other configs.* (Consistent Public Surface) [↗](https://github.com/huggingface/transformers/pull/49548#discussion_r4254684871)
- `  4.7` Kernels live on the Hub (`kernels` lib, `kernels-community`), not as `.cu` files in the repo. Guard `from kernels import` with `is_kernels_available`. *the library ships Python only, and kernels version independently.* (Minimal User API) [↗](https://github.com/huggingface/transformers/pull/45433#discussion_r3109490314)
- `  4.7` Pin a `revision`/`version` for every Hub kernel and every `trust_remote_code` test checkpoint, and enforce the minimum kernel version so a mismatch errors out clearly. *security and reproducibility.* (Source of Truth · TRF014 (modeling)) [↗](https://github.com/huggingface/transformers/pull/46818#discussion_r3467287697)
- `  4.1` Configure features (fusion, kernels, TP/EP) through explicit path-keyed plans like `{"layers.*.self_attn.q_proj": ...}`, resolved once. Do not walk every module or re-instantiate a meta model per entry. *explicit beats discovery, and it is cheap.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/49501#discussion_r4244019717)

**Performance**
- ` 32.0` Compute once, store it, and reuse it: no re-computing `named_modules()`/plans/sets inside loops, no iterating the same dict 2-3 times, and build lookup sets for O(1) membership. *loading and generation paths run per layer and per token.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/47017#pullrequestreview-5608650415)
- ` 19.1` Back every performance claim, or every risky hot-path change, with benchmarks in the PR description (and with compile/cudagraph on). *"28% faster" without benches is rejected.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/47975#pullrequestreview-5005713559)
- ` 18.4` Keep cache/generation/distributed changes `torch.compile`- and cudagraph-compatible (no CPU syncs, static addresses), and add a compile test when claiming a fix. *compile is the default fast path for inference.* (Consistent Public Surface · TRF056 (modeling)) [↗](https://github.com/huggingface/transformers/pull/49975#pullrequestreview-5647977516)
- ` 15.3` Move tensors with `non_blocking=True`/bulk copies (`index_copy_`, a single staging buffer) and avoid per-item `copy_` loops. Never do a blocking `.to(device)` of full tensors during loading. *Python and the GIL dominate, so batch the device work.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/49663#discussion_r4343469870)
- ` 12.7` Compile a regex once outside the loop, and join many patterns into one alternation instead of looping `re.search`/`fnmatch` per pattern. *regex compilation dominates processor and loader time.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/48859#discussion_r4032409587)
- `  8.2` Stay in torch ops on device: no `torch.tensor(list)` in hot paths, prefer `masked_fill`/indexing over `cat`+`where`, and avoid allocating new memory per step. *allocations and CPU-GPU syncs break cudagraphs.* (Code is the Product · TRF021) [↗](https://github.com/huggingface/transformers/pull/46376#discussion_r3636108847)
- `  7.8` Be device-agnostic: use `torch.accelerator` / `torch._C._get_accelerator()` and not `torch.cuda.*` or a hardcoded `"cuda"`, and consider MPS, XPU, and AMD. *`torch.cuda.stream` errors on MPS.* (Consistent Public Surface) [↗](https://github.com/huggingface/transformers/pull/49543#discussion_r4268485930)

**Backward compatibility & deprecation**
- ` 30.2` Do not break public behaviour. Keep import aliases and old names mapped to new ones, and make renames BC for a few releases. *anything once on the Hub must keep working.* (Backwards Compatibility) [↗](https://github.com/huggingface/transformers/pull/49920#discussion_r4366593602)
- ` 10.6` If a change is breaking, mark it explicitly: a 🔴/🚨 in the PR title and a release-notes or migration-guide entry, and ping downstream (vLLM). *silent breaks are the worst outcome.* (Backwards Compatibility) [↗](https://github.com/huggingface/transformers/pull/48863#pullrequestreview-5567139138)
- `  8.3` Deprecate before removing: one deprecation cycle with the removal version named in the message ("will drop in vX.Y"), and a `# TODO: remove once deprecation cycle is over`. Do not add deprecations to APIs that were never released. *users need a date and a replacement.* (Backwards Compatibility) [↗](https://github.com/huggingface/transformers/pull/49633#discussion_r4281923415)
- `  1.9` Append new parameters at the end of public signatures, never in the middle. *positional callers break.* (Backwards Compatibility) [↗](https://github.com/huggingface/transformers/pull/49920#discussion_r4366593602)

**Public API, kwargs & errors**
- ` 19.9` Fail loudly and explicitly. Raise a `ValueError` that collects all problems at once, rather than silently skipping, falling back, or `assert`-ing. "No default == crash is a no-no", but neither is a silent wrong default. *silent fallbacks hide misconfiguration.* (Minimal User API · TRF027 (modeling)) [↗](https://github.com/huggingface/transformers/pull/48300#discussion_r3860591685)
- ` 13.4` Pick good defaults so the common case needs zero extra arguments: auto-infer tp_size from torchrun, default to the fastest dispatch, and do not force users to compute world size. *least amount of args, least friction for inference.* (Minimal User API) [↗](https://github.com/huggingface/transformers/pull/48792#discussion_r4010856014)
- ` 12.8` Expose public attributes as property getter/setter pairs, and set config values through setters (`config.set_...`, `experts_implementation` public, `_internal` only for from_pretrained). *one place to validate and propagate to sub-configs.* (Consistent Public Surface · TRF033) [↗](https://github.com/huggingface/transformers/pull/45534#discussion_r3256949063)
- ` 11.4` Use `logger.warning_once` (transformers logging, rank 0 only) and drop warnings that are always triggered or not actionable ("just noise"). *log spam trains users to ignore warnings.* (Minimal User API) [↗](https://github.com/huggingface/transformers/pull/49844#discussion_r4348422620)
- `  6.6` Make error and test-failure messages actionable: say what to set or try, or link the migration guide. *the next contributor has no context.* (Minimal User API) [↗](https://github.com/huggingface/transformers/pull/49308#discussion_r4180878288)
- `  6.0` Type kwargs with a `TypedDict` + `Unpack[...]` that lists the accepted keys instead of `dict[str, int]` or ignored-kwargs tuples. *explicit, self-documenting API.* (Consistent Public Surface) [↗](https://github.com/huggingface/transformers/pull/45653#discussion_r3160460630)
- `  5.7` Read dimensions and flags from the config through standardized attribute names (attribute_map), not from the model instance or ad-hoc `_rope_dim`. Pass `config`, not `model`. *config is the source of truth (DSv3 `qk_rope_head_dim` breaks naive `head_dim`).* (Source of Truth · TRF023, TRF029) [↗](https://github.com/huggingface/transformers/pull/48368#discussion_r3880850016)

**Tokenizers & chat templates**
- ` 14.2` Build tokenizers from `tokenizers` primitives: `normalizers.Lowercase`/`Replace(Regex)`/precompiled charsmap, `Metaspace`, `ByteLevel`, and post_processor. Do not override Python methods or `_tokenize`. *the Rust pipeline is faster and serializes.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/45822#discussion_r4289525973)
- ` 10.6` Do not add a tokenizer class that only renames an existing one. Map the model to `TokenizersBackend`/an existing class in `tokenization_auto` (and do not map it to GPT2/Llama when its tokenizer.json differs). *v5 class = exact normalizer/pre-tokenizer/decoder definition.* (DRY* · TRF042) [↗](https://github.com/huggingface/transformers/pull/47017#pullrequestreview-5608650415)
- `  9.4` Declare special tokens via `extra_special_tokens`/init defaults and let the backend add them. Never `add_special_tokens` manually in `__init__` or store them in the vocab encoder (`self.xxx_token` already gets `xxx_token_id`). *adding twice is slow and diverges from the serialized state.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/47386#discussion_r4180864133)
- `  7.9` Push generic tokenizer behaviour into the `tokenizers` library (open a feature request) rather than working around it in transformers. Check first whether it "can't be done with native tokenizers". *one implementation, Rust speed.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/49589#discussion_r4323723076)
- `  4.9` Drop the slow/fast and `legacy` concepts in new code: no `use_fast`, no `legacy=` knobs, and no "transitioning to fast" warnings. *v5 has backends, not slow/fast.* (Minimal User API) [↗](https://github.com/huggingface/transformers/pull/45822#discussion_r4289525973)
- `  4.0` Transformers does not parse or rewrite `tokenizer.json` content. The class defines the pipeline, and a hub file that disagrees is the bug. *v5 contract.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/47017#pullrequestreview-5608650415)
- `  3.5` For streaming or incremental decoding (streamers, stopping criteria, ASR timestamps), use `tokenizers.decoders.DecodeStream`, not repeated `decode()` on growing prefixes. *correctness on byte-fallback/multi-token chars, and speed.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/46565#discussion_r3479957929)
- `  3.3` Put chat-template logic (control-token marking, sanitization, message encoding) in `chat_template_utils` as documented functions or `apply_chat_template` flags, not in `tokenization_utils_base`. *keep the base tokenizer lean.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/47386#discussion_r4180757236)

**Processors**
- ` 17.5` Guard optional-backend imports (`if is_torch_available(): import torch`, `@requires(backends=...)`, `requires_backends`). Configs and PIL backends must import without torch/torchvision. *torch-free users must be able to import.* (Minimal User API · TRF039) [↗](https://github.com/huggingface/transformers/pull/47289#discussion_r3795529401)
- ` 15.5` Put defaults and domain constants on the Hub (`processor_config.json`, converter output) rather than hardcoding tables/constants in Python. Do not add class attributes that only mirror config values. *hardcoded knowledge is not maintained code.* (Source of Truth · TRF019) [↗](https://github.com/huggingface/transformers/pull/47017#pullrequestreview-5608650415)
- `  3.6` Keep defaults identical across the PIL and torchvision backends of one processor, and audit every default changed by a refactor (AST script). *backends must produce the same outputs.* (Consistent Public Surface · TRF016) [↗](https://github.com/huggingface/transformers/pull/49089#discussion_r4309845574)
- `  2.9` The processor prepares model inputs (cu_seqlens, prompt formatting, image tokens). Docs must not show users doing manual prep that `processor(...)`/`apply_chat_template` should do. *minimal user API.* (Minimal User API) [↗](https://github.com/huggingface/transformers/pull/45396#pullrequestreview-4104374163)

**Generation & cache**
- ` 12.7` Generation must stay model-agnostic: no assistant/device/TP-specific code in `candidate_generator`/`generate`. Reuse existing logits processors (e.g. `SuppressTokensLogitsProcessor`) before adding one, and define model-only processors in the model's generation file. *generate is shared by all models.* (Standardize, Don't Abstract) [↗](https://github.com/huggingface/transformers/pull/48081#discussion_r3841745862)

**Tests**
- ` 41.7` Every fix or feature ships with a test. A PR that says "this was a bug" without a test is not done. *green CI that missed the bug means a test is missing.* (Source of Truth · TRF038) [↗](https://github.com/huggingface/transformers/pull/49731#pullrequestreview-5570755983)
- ` 21.8` Write integration tests on real checkpoints with exact expected outputs (`skip_special_tokens=False`, batched inputs that actually differ). Assertions like "output is longer than input" are not enough. *integration tests are the most important tests.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087542)
- ` 16.7` Run the slow/integration tests (RUN_SLOW, quantization, fp8, multi-GPU) for core changes, and confirm whether failing CI is related before merging. *fast CI does not cover loading/quant/distributed.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/47677#pullrequestreview-4844720943)
- ` 13.4` Turn the bug repro into the test: it must fail on main and pass with the fix. Do not test something that already passed before. *proves the fix and blocks regression.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/46667#pullrequestreview-4497581807)
- ` 10.3` Add small, fast, self-contained unit tests for core utilities (e.g. in `tests/utils/test_core_model_loading.py`, covering every conversion op's reversibility). *core regressions must be caught in fast CI.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/47359#pullrequestreview-4711334437)
- `  6.8` Compare with `torch.testing.assert_close`, seed with `transformers.set_seed`, use subtests to list all failing layers, and use KL divergence over many tokens for logits parity. *robust, informative failures.* (Consistent Public Surface) [↗](https://github.com/huggingface/transformers/pull/48989#discussion_r4289574446)
- `  5.8` Keep model tests minimal: inherit `CausalLMModelTester`/the closest family tester and override as little as possible. Do not hand-roll a tester class. *shared suites enforce the public surface.* (Consistent Public Surface · TRF042) [↗](https://github.com/huggingface/transformers/pull/46395#discussion_r3851820068)
- `  5.1` Use checkpoints under `hf-internal-testing`, or on the Hub with a pinned revision. Never use personal namespaces or local `/scratch` paths. *tests must be reproducible and permanent.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/47017#pullrequestreview-5608650415)
- `  4.6` Do not disable a common test for a whole model (`test_all_params_have_gradient = False`, `unittest.skip`). Fix the tester inputs, or raise so that new models must pass. *skips hide real breakage.* (Consistent Public Surface) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4369087544)

**Docs & comments**
- ` 36.8` Rewrite comments and docstrings that a newcomer cannot parse: define jargon (shard of what? pinned where? "trunk"?) and say why, not just what. *"I don't understand the comment" blocks merge.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/49980#discussion_r4374424555)
- ` 34.2` Document the motivation behind core functions and new options: when a user should opt in or out, and what tradeoff they make. *users need to know why they would enable it.* (Code is the Product · TRF057) [↗](https://github.com/huggingface/transformers/pull/48930#discussion_r4068333040)
- ` 31.2` Every new file (src, tests, docs, scripts) carries the full Apache header with the current year (`# Copyright 2026 The HuggingFace Team`). *legal hygiene, and half-licenses get flagged.* (Source of Truth · TRF028 (model files only)) [↗](https://github.com/huggingface/transformers/pull/47809#discussion_r3870006637)
- ` 16.5` Docs pages need runnable examples for every option or type, showing the input and the rendered output, plus pipeline / `transformers serve` usage where relevant. *"hard to visualize" without examples.* (Minimal User API) [↗](https://github.com/huggingface/transformers/pull/47350#discussion_r3596546916)
- ` 10.7` Explain layouts (cache blocks/pages/layers, meshes, sharding, conversion flow) with ASCII diagrams and in/out examples in docstrings or docs. *the structure is the hard part to read from code.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/48792#discussion_r4010835958)
- ` 10.3` Strip verbose or AI-generated comment noise before review. Fewer, precise comments beat line-by-line narration. *"clear the AI slop" before merge.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/49743#pullrequestreview-5637471797)
- `  3.7` Doc snippets use `device_map="auto"` (and `kernels` over `flash_attn` installs), not `torch.device("cuda" if ... else "cpu")` or a manual `.to(device)`. *the recommended API for all architectures.* (Minimal User API) [↗](https://github.com/huggingface/transformers/pull/45653#discussion_r3159606181)

**Naming**
- ` 16.3` Use full, explicit names: no single letters (`S`, `T`, `pc`), no contractions (`lits`, `ws_down`), and names that say what something does (`get_correct_attn_implementation`, `has_enough_free_blocks`). *readability is primordial.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/48865#discussion_r4141589140)

**CI & check utils**
- `  8.9` New AST/structural checks go into `mlinter` as rules, not into new `utils/check_*.py` scripts. Suggest a mlinter rule when a review comment is mechanical. *one linter, one config, one CI step.* (Standardize, Don't Abstract · all) [↗](https://github.com/huggingface/transformers/pull/43446#discussion_r4343427998)
- `  8.1` Run `make fix-repo`/`make style` and update the modular source, never only the generated file, before asking for review. *consistency checks are red otherwise.* (DRY*) [↗](https://github.com/huggingface/transformers/pull/43753#pullrequestreview-3774121798)
- `  4.4` Use the simplified lazy `__init__.py` (`define_import_structure` / `__all__` in each module, as in llama). Do not write hand-maintained `_import_structure` dicts. *one init pattern.* (Consistent Public Surface) [↗](https://github.com/huggingface/transformers/pull/44760#discussion_r2941438574)

**PR scope & hygiene**
- ` 45.3` Isolate the change: revert unrelated edits, split independent fixes into separate (or stacked) PRs, one PR per new lint rule, and leave out-of-scope refactors for later. *a reviewable diff gets merged and a mixed one stalls.* (Code is the Product) [↗](https://github.com/huggingface/transformers/pull/49206#discussion_r4229299146)
- ` 19.6` For new models, tokenizers, and processors, isolate what differs from the closest existing implementation, and inherit the rest via modular. Never import another model package's code directly. *reviewers only read the diff vs SOTA.* (DRY* · TRF009) [↗](https://github.com/huggingface/transformers/pull/45101#discussion_r3819654851)
- ` 18.3` State the motivation and the real use case. Is there a released checkpoint that needs this? Fixes for imaginary cases are declined. *every feature costs maintenance.* (Source of Truth) [↗](https://github.com/huggingface/transformers/pull/48300#discussion_r3862005799)
- ` 11.2` Keep the PR description short and accurate: highlight user-visible behaviour changes, link the issue, put benchmarks there, and add a migration-guide note when behaviour shifts. *the description is release-note input.* (Backwards Compatibility) [↗](https://github.com/huggingface/transformers/pull/49308#discussion_r4180878288)

**Quoted phrasings**
- "used only once not super needed"
- "check if can't be done with native tokenizers"
- "let's make this as simple as possible"
- "this is highly bloated, and that makes me think it just does not follow the design."
- "we can't have gemma4 specific code here"
- "any distributed should be in distributed folder as much as possible"
- "let's compute this only once"
- "can you add a test please of what was broken?"
- "as its a breaking fix let's add the red alarm?"
- "I don't understand the comment. let's make sure they are human readable before anything."
- "missing licence!"
- "do you have any bench you can publish in this PR desc before merging?"

### 3c. Other maintainers (only what Arthur doesn't already ask)

**Area owners**

Counts are inline + review items per path area over the last 12 months (2025-10-26 to 2026-10-26).
| area | top reviewers (count) |
|---|---|
| modeling / modular (all models) | vasqu 4911, zucchini-nlp 1977, ebezzam 758, molbap 540 |
| vision / VLM modeling | vasqu 1058, zucchini-nlp 936, molbap 212, Cyrilvallez 116 |
| audio / speech modeling | vasqu 370, ebezzam 326, eustlb 149, zucchini-nlp 61 |
| processors (image/video) | zucchini-nlp 741, vasqu 463, guarin 154, ebezzam 114 |
| audio feature extraction | vasqu 53, ebezzam 41, eustlb 12, zucchini-nlp 12 |
| tokenizers | vasqu 58, itazap 40, Rocketknight1 30, zucchini-nlp 15 |
| configs | vasqu 288, zucchini-nlp 255, ebezzam 117, molbap 42 |
| generation / continuous batching | remi-or 305, vasqu 271, zucchini-nlp 185, Cyrilvallez 100 |
| cache / masking | vasqu 133, Cyrilvallez 68, IlyasMoutawwakil 33, zucchini-nlp 21 |
| attention / kernels integrations | vasqu 219, remi-or 33, Cyrilvallez 20 |
| loading / TP / EP / FSDP / conversion_mapping | vasqu 221, 3outeille 204, Cyrilvallez 104, IlyasMoutawwakil 67 |
| quantization | vasqu 347, SunMarc 254, IlyasMoutawwakil 179 |
| modeling_utils core | vasqu 88, Cyrilvallez 73, SunMarc 36, zucchini-nlp 33 |
| trainer / training_args | SunMarc 164, qgallouedec 30, stevhliu 24, kashif 16 |
| pipelines | ebezzam 53, vasqu 49, zucchini-nlp 48, Rocketknight1 30 |
| serving / CLI | vasqu 183, SunMarc 70, LysandreJik 48, Wauplin 21 |
| exporters (ONNX/dynamo/executorch) | IlyasMoutawwakil, vasqu |
| tests (common + per-model) | vasqu 1136, zucchini-nlp 386, IlyasMoutawwakil 137, molbap 131 |
| CI / repo utils | vasqu 117, tarekziade 89, ydshieh 73, zucchini-nlp 69 |
| docs | vasqu 662, stevhliu 430, ebezzam 216, zucchini-nlp 181 |

**Modular and modeling design**
- `159.1` When a block is identical or near-identical to an existing model's (attention, decoder layer, projector, ISTFT head, tokenizer codec), inherit or import it in modular instead of redefining it. *duplicated blocks drift, and reviewers have to diff them by eye.* (One Model, One File / DRY* · TRF009 (no cross-model imports outside modular) · vasqu,ebezzam,zucchini-nlp) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4309810616)
- ` 13.3` In modular, drop inherited attributes with `attr = AttributeError()` instead of setting them to `None`/`[]`. *the converter deletes the attribute, while a value silently changes behaviour.* (One Model, One File · vasqu,zucchini-nlp,ebezzam) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4309805918)
- `  9.3` Use `base_model_prefix = "model"` (only omni/special composites deviate), and define `base_model_prefix`/`_no_split_modules` once on `<Model>PreTrainedModel`. *loading and conversion_mapping key off the prefix.* (Consistent Public Surface · TRF002, TRF005, TRF022 · zucchini-nlp,vasqu,Cyrilvallez) [↗](https://github.com/huggingface/transformers/pull/43265#discussion_r4338371001)
- `  6.8` Put custom audio/TTS `generate` in a separate `generation_<model>.py` mixin (VibeVoice pattern), not inline in the model class. *the model file stays a model definition.* (One Model, One File · ebezzam,zucchini-nlp,guarin) [↗](https://github.com/huggingface/transformers/pull/48249#discussion_r4166016241)
- `  5.7` Name multimodal parts canonically: `language_model`, `audio_tower`/`vision_tower`, `multi_modal_projector`, `text_config`/`audio_config`/`vision_config`, with towers built via `AutoModel.from_config`. *shared mixins and conversion rely on the names.* (Consistent Public Surface · TRF023 (dims only) · ebezzam,zucchini-nlp,vasqu) [↗](https://github.com/huggingface/transformers/pull/48249#discussion_r4166184322)

**Config**
- ` 16.3` Name magic numbers or read them from the config, and do not hardcode per-checkpoint values in code. *hidden constants break other checkpoints.* (Source of Truth · TRF024, TRF032 · zucchini-nlp,vasqu,ebezzam) [↗](https://github.com/huggingface/transformers/pull/46771#discussion_r4282896723)
- ` 16.1` Put invariants (matching dims across sub-configs, supported layer counts) in `validate_architecture` and call `super()`. Do not force-copy or cross-reference values between sub-configs in `__post_init__`. *invalid configs then raise, and other frameworks can still read the saved config.* (Source of Truth · TRF030 (related) · vasqu,ebezzam,zucchini-nlp) [↗](https://github.com/huggingface/transformers/pull/49012#discussion_r4288268492)
- `  4.1` No config manipulation in modeling code (`self.self_attn.config = config`, `config.x = ...`, `copy(config)` with edits). Saved values must already be right, and sub-config defaults come from init kwargs / `sub_config_defaults`. *hidden mutation breaks save/reload.* (Source of Truth · TRF029, TRF030, TRF033 · vasqu,zucchini-nlp,tarekziade) [↗](https://github.com/huggingface/transformers/pull/49594#discussion_r4279452449)

**Performance, compile, kernels**
- ` 19.7` Avoid needless clones/copies (`scores.clone()`, `copy.copy(output)` over all hidden states); operate in place or slice. *memory blow-ups at generation scale.* (Code is the Product · zucchini-nlp,Cyrilvallez,vasqu) [↗](https://github.com/huggingface/transformers/pull/49753#discussion_r4356349060)

**Tests**
- ` 86.7` Run the slow tests (`run-slow: <model>`) before merging any model/loading/processor change. *fast CI misses checkpoint regressions.* (Source of Truth · vasqu,zucchini-nlp,younesbelkada) [↗](https://github.com/huggingface/transformers/pull/49728#discussion_r4355765343)
- ` 45.1` Reject redundant tests: shape-only checks, conversion/roundtrip tests, eager-vs-sdpa duplicates and mock-heavy tests that the common suite or integration tests already cover ("AI loves to produce tests"). *test bloat costs CI time and maintenance.* (Code is the Product · vasqu,zucchini-nlp,Cyrilvallez) [↗](https://github.com/huggingface/transformers/pull/48918#discussion_r4359851103)
- ` 22.3` Add integration tests on real checkpoints with explicit expected outputs (`Expectations`, loaded through Auto classes), plus a gist/link to the reproducer script for audio models. *real-weight outputs are the only proof of parity.* (Source of Truth · TRF038 · ebezzam,vasqu,zucchini-nlp) [↗](https://github.com/huggingface/transformers/pull/49715#discussion_r4309713884)
- ` 21.4` Host test images, audio and video on `hf-internal-testing`, and load them through `url_to_local_path` / `URLS_FOR_TESTING_DATA`. Never use external URLs or local files. *CI caches hub assets, so external URLs are flaky.* (Source of Truth · vasqu,ydshieh,zucchini-nlp) [↗](https://github.com/huggingface/transformers/pull/49794#discussion_r4332915547)
- ` 18.2` Split multi-purpose tests into focused ones. Parametrize only when cases are truly uniform, and prefer separate tests plus an `Expectations` class for integration variants. *failures point at one thing.* (Code is the Product · vasqu,zucchini-nlp,ydshieh) [↗](https://github.com/huggingface/transformers/pull/48677#discussion_r4337807622)
- ` 14.6` Compare numerics with `torch.testing.assert_close`/allclose, not exact equality, and check flakiness over 100-200 runs for generation/compile parity tests. *tiny numeric drift accumulates.* (none · zucchini-nlp,vasqu,ydshieh) [↗](https://github.com/huggingface/transformers/pull/49753#discussion_r4356363398)
- ` 11.9` Fix the model instead of skipping common tests, remove stale skips, and never skip critical tests (embeds input, pooler-output shape) under any condition. *a skip hides a real bug.* (Consistent Public Surface · vasqu,zucchini-nlp,Cyrilvallez) [↗](https://github.com/huggingface/transformers/pull/49827#discussion_r4346569300)
- ` 10.2` Use the shared testers (`CausalLMModelTest`, `VLMModelTest`/`ALMModelTest`, `ImageProcessingTestMixin`), keep tiny configs inside the Tester, and add no per-model mixins. For fast tests, use an existing tiny hub model and `torch_device`, not a full checkpoint, hardcoded `"cpu"` or a `save_pretrained` built in the test (S=7.2 n=26, https://github.com/huggingface/transformers/pull/49505#discussion_r4310524996). *common coverage comes for free.* (Standardize, Don't Abstract · TRF042 (tokenizers) · zucchini-nlp,vasqu,Cyrilvallez) [↗](https://github.com/huggingface/transformers/pull/49435#discussion_r4321148898)

**Processors and multimodal inputs**
- ` 17.9` Keep the PIL and torchvision backends equivalent (EXIF transpose, RGB conversion, 2D arrays), and do not change `load_image` semantics in one backend only. *users get different pixels per backend.* (Consistent Public Surface · zucchini-nlp,molbap,ydshieh) [↗](https://github.com/huggingface/transformers/pull/49915#discussion_r4358623730)
- ` 15.3` Rely on Auto classes: do not hardcode `feature_extractor_class`/`tokenizer_class` when auto resolves them. Register new processors in the auto mappings and use `AutoModel`/`AutoProcessor` in docs and tests. *one resolution path.* (Minimal User API · vasqu,zucchini-nlp,ebezzam) [↗](https://github.com/huggingface/transformers/pull/47844#discussion_r4250774723)
- ` 13.8` Prepare model inputs with `processor.apply_chat_template(..., return_dict=True)` and a proper chat template (write one in the conversion script if needed), not hand-built prompts or `qwen_vl_utils`. *the processor owns input formatting.* (Minimal User API · ebezzam,zucchini-nlp,Rocketknight1) [↗](https://github.com/huggingface/transformers/pull/49382#discussion_r4281870525)
- `  8.3` Keep static per-class constants as `ClassVar`s rather than saved config/processor fields, and do not turn class attributes into instance attributes at runtime (`self.base_model_tp_plan = ...`). Processors stay stateless. *instance writes change shared semantics and serialization.* (Source of Truth · TRF046, TRF047 · zucchini-nlp,stevhliu,IlyasMoutawwakil) [↗](https://github.com/huggingface/transformers/pull/49589#discussion_r4311962364)
- `  5.4` Drop processor `_defaults` and class-level modality kwargs that just repeat the sub-processor or tokenizer default, and ship real defaults in `processor_config.json` on the hub. Accept the break if a default was wrong. *duplicated defaults override hub configs silently.* (Source of Truth · TRF019 · molbap,zucchini-nlp,guarin) [↗](https://github.com/huggingface/transformers/pull/49435#discussion_r4356569983)

**Code style and readability**
- ` 88.9` Cut verbose or AI-style docstrings and comments ("too much yapping") to the one non-obvious point, itemize long explanations, and drop self-evident comments. *reviewers and readers skim.* (Code is the Product · vasqu,zucchini-nlp,sgugger) [↗](https://github.com/huggingface/transformers/pull/43265#discussion_r4336949584)
- ` 64.4` Use `@auto_docstring` and remove hand-written arg docs that auto-doc already provides (`mm_encoder_outputs`, common processor kwargs). Add autodocs upstream for recurring kwargs instead of copying them. *a single doc source.* (DRY* · TRF017, TRF057 · zucchini-nlp,vasqu,Cyrilvallez) [↗](https://github.com/huggingface/transformers/pull/49089#discussion_r4357503623)
- ` 30.6` Give public helpers and non-obvious tests a short docstring (what/why), and document new arguments where they are declared. *public surface needs docs.* (Consistent Public Surface · TRF057 · vasqu,zucchini-nlp,thomwolf) [↗](https://github.com/huggingface/transformers/pull/48361#discussion_r4344649355)
- ` 12.7` Make helpers only used internally private (`_name`), keep `apply_chat_template`-level entry points public, and document that private methods may break. Place generic helpers in general utils (`pytorch_utils`, distributed utils) and single-use ones next to their only caller, never as methods on unrelated mixins (S=8.9 n=27, e.g. https://github.com/huggingface/transformers/pull/49512#discussion_r4359596729). *smaller public surface means more freedom to refactor.* (Minimal User API · vasqu,zucchini-nlp,sgugger) [↗](https://github.com/huggingface/transformers/pull/49382#discussion_r4221261393)

**PR process and backward compatibility**
- `127.5` Split unrelated or reviewable-in-isolation changes (loss refactor, tester migration, core loading changes, bench scripts) into a separate or stacked PR. *smaller diffs get the right reviewer and a safe revert.* (none · vasqu,sgugger,zucchini-nlp) [↗](https://github.com/huggingface/transformers/pull/49089#discussion_r4357503623)
- ` 14.3` Do not "fix" theoretical bugs found by code reading or AI search. Require a real reproducer, and close agent-written PRs that ignore review comments. Ask for a minimal reproducer before accepting any fix and turn it into the regression test (ebezzam/zucchini-nlp/SunMarc, S=15.0 n=58, Also-Arthur yes: https://github.com/huggingface/transformers/pull/47919#pullrequestreview-5602122048). *maintainer time.* (none · zucchini-nlp,Rocketknight1,remi-or) [↗](https://github.com/huggingface/transformers/pull/49512#pullrequestreview-5628309826)

**Docs (model cards, guides)**
- ` 14.1` In doc examples, use `device_map="auto"` and drop `attn_implementation="sdpa"` (it is the default), `.eval()` (from_pretrained does it), manual `dtype`/`device` args unless needed, and sampling (use `do_sample=False` for reproducibility). *examples become copy-paste defaults.* (Minimal User API · stevhliu,vasqu,zucchini-nlp) [↗](https://github.com/huggingface/transformers/pull/49697#discussion_r4316233024)
- ` 13.6` Write concise docs: no repeated intros, link to the sibling page instead of duplicating it, wrap pipeline/AutoModel variants in `<hfoptions>`, and put caveats in `> [!NOTE]`/`[!WARNING]`. *readers scan.* (Minimal User API · stevhliu,zucchini-nlp,vasqu) [↗](https://github.com/huggingface/transformers/pull/49869#discussion_r4349778801)
- `  6.9` Check doc links render on GitHub/hub (`./page.md` relative links), and point to the single source page (for example the gguf doc) rather than duplicating content. *broken links rot.* (Source of Truth · stevhliu,sgugger,thomwolf) [↗](https://github.com/huggingface/transformers/pull/43265#discussion_r4336917868)

**Long-standing rules from the sgugger/LysandreJik era (2019-2023, still valid)**
- `  2.5` No lambdas or `nn.Sequential` in model modules; use explicit submodules / `nn.ModuleList` and plain if/else. *lambdas make models unpicklable, and Sequential hides forward flow.* (Code is the Product · TRF036 · vasqu,zucchini-nlp,sgugger) [↗](https://github.com/huggingface/transformers/pull/49551#discussion_r4294455956)

**Disagreements with Arthur** — Arthur's side wins when drafting; mention the other view only if the PR author is that maintainer.

| topic | others ask | Arthur asks | evidence |
|---|---|---|---|
| deferring work to follow-up PRs | vasqu/zucchini-nlp routinely accept "fine for now, follow-up PR" (n=523 matches, highest-support process rule) | "strong strong rejection of deferred follow up. to remove" | others: https://github.com/huggingface/transformers/pull/49015#discussion_r4097653427 https://github.com/huggingface/transformers/pull/49089#discussion_r4147078996 Arthur: https://github.com/huggingface/transformers/pull/46419#discussion_r3603704248 |
| adding tests | vasqu/Cyrilvallez push to remove small or extra tests and rely on integration tests ("let's be really careful about what we add") | frequently "missing some tests", "let's add a test" on review approval (147 hits) | others: https://github.com/huggingface/transformers/pull/49551#discussion_r4294489679 https://github.com/huggingface/transformers/pull/49596#discussion_r4275046575 Arthur: https://github.com/huggingface/transformers/pull/46229#pullrequestreview-4669872470 https://github.com/huggingface/transformers/pull/43934#pullrequestreview-3797564169 |
| keeping the PIL backend | zucchini-nlp: keep PIL and torchvision backends equivalent, and do not drop PIL paths | "why even have a PIL when torch is needed anyway?" (vasqu sides with Arthur: "don't mind dropping the pil version") | zucchini: https://github.com/huggingface/transformers/pull/49794#discussion_r4332903141 vasqu: https://github.com/huggingface/transformers/pull/49685#discussion_r4328473676 Arthur: https://github.com/huggingface/transformers/pull/45045#discussion_r3004366606 |
| `# Copied from` | older NielsRogge/sgugger/zucchini-nlp (2022-2024): "please add Copied from everywhere possible" | "If there is copied from it means modular can be used! Let's use modular!", and no new Copied from (CLAUDE.md) | others: https://github.com/huggingface/transformers/pull/20219#discussion_r1024879999 https://github.com/huggingface/transformers/pull/31792#discussion_r1680851468 Arthur: https://github.com/huggingface/transformers/pull/36248#discussion_r2210555016 |
| BC for v5 changes | zucchini-nlp: v5 was deliberately breaking, so no BC shims for `rope_scaling`/processor-saving changes | "BUT we need to keep BC" for user-facing paths, and BC is a tenet (he does agree on no BC paths for brand-new models) | zucchini: https://github.com/huggingface/transformers/pull/49964#pullrequestreview-5646232201 https://github.com/huggingface/transformers/pull/49470#discussion_r4246015297 Arthur: https://github.com/huggingface/transformers/pull/41540#pullrequestreview-3465354170 |
| comment length | vasqu/zucchini-nlp: shorten comments hard ("too much yapping"), though vasqu once defended an "intentionally long" one | asks to "document why we do X" more often than to shorten | vasqu: https://github.com/huggingface/transformers/pull/49184#discussion_r4144356408 Arthur: https://github.com/huggingface/transformers/pull/48857#pullrequestreview-5361152533 |

<!-- CORPUS:END -->
