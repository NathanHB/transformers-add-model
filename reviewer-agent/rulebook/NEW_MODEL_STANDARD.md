# New-model standard and common findings (from the transformers deep-review skill)

## New-model standard: novelty is not a waiver

A new model file (`new_model` mode, or any newly added `modular_*.py` / `modeling_*.py`) is held to the **current** framework standard, not to what legacy models happen to contain. "This architecture is novel / not like any other model in the codebase" is the single most common justification a review wrongly accepts; it raises the bar for *how* a convention is applied, never *whether* it applies. When a draft finding's disposition is about to read "acceptable because the model is novel" or "justified given the architecture," that is the signal to write the finding, not to drop it — let the author supply the specific reason no standard alternative exists. The reviewer does not pre-grant that reason.

This is a coverage mechanism for the systemic issues that per-symbol review misses. A high symbol count tempts the reviewer to disposition each module "neutral; novel block" and move on; that is the failure this section prevents. Check each item against the whole new model, file-wide, not symbol-by-symbol:

1. **Legacy ("v4") idioms in new code.** Each of these is a finding in a new model even though it exists in older models, and it is **not** graded against legacy prevalence (see Verification, "new code vs legacy prevalence"):
   - `return_dict` / `output_hidden_states` / `output_attentions` in a forward signature, or manual resolution (`x = x if x is not None else self.config.x`); the decorator stack (`@can_return_tuple`, `@auto_docstring`, `_can_record_outputs` / `@capture_outputs`) owns these.
   - Returning a `ModelOutput`/dict with no tuple path, or hand-assembling an intermediate tuple/“return intermediate” plumbing, instead of the decorator-provided BC.
   - Bespoke output dataclasses that duplicate a generic one (`MaskedLMOutput`, `TokenClassifierOutput`) to add one field.
   Severity `warning`: the new model is the place to set the current standard, and a port that ships pre-v5 plumbing has not been ported.

2. **Modules must take `config`.** An `nn.Module` constructed from loose scalar dims (`SomeBlock(d_model=2560, d_z=256, num_layers=80)`) instead of receiving the `config` object is a finding. Values derivable from config but recomputed at `__init__` from loose args are the same finding. The convention is `__init__(self, config)`; architecture-defining knobs live in the config, not as constructor defaults or call-site literals. `warning` when a released checkpoint variant cannot be expressed because the knob is not a config field.

3. **Sampling / generation parameters belong in a generation config.** A `sample()` / `generate()` / inference method that takes `num_steps`, `noise_scale`, `step_scale`, `max_sigma`, `temperature`, etc. as method arguments instead of reading them from a `GenerationConfig` is a finding. Hyperparameters as method defaults are config fields in disguise.

4. **Forward size and arity.** A `forward` longer than ~100 LOC is a decomposition finding — the body belongs in named submodules the reader can follow (tenets 2, 3). A `forward` with a large positional-argument count (≳10, especially a long run of same-typed tensors) is a finding — bundle related inputs (a features dict, a dataclass, or config) and split the model into submodules that each own their slice. A 200-line forward and a 20-argument forward are each a finding on their own, before any per-line review.

5. **Codepath proliferation (tenet 6).** Count the distinct codepaths a new model adds: chunked vs unchunked, varlen vs dense, cache vs no-cache, multiple public inference entrypoints, bespoke setup/toggle methods (a per-instance compile switch, a chunk-size setter, a custom inference helper) that the standard flow does not require. Each parallel path the user must learn or the maintainer must keep alive is a finding; prefer one path through the standard flow. A method that mutates global or process state (a framework's global compile/threading config) as an instance side effect is a `warning`.

6. **Hardcoded tables/constants belong in the config on the hub.** A large hardcoded numeric table (reference coordinates, vocabularies, lookup tables) baked into a modeling or util file is a finding; the fix is to store it in the checkpoint config on the hub and load it through `from_pretrained`, not to "add a source comment." Data in Python source is data outside the model's load contract.

7. **Cross-model imports in the generated modeling file.** The generated `modeling_*.py` must be self-contained — the converter inlines parents. An `from ..other_model.modeling_other import X` surviving in the *generated* file is a finding (tenet 2). The `modular_*.py` may import from other models (that is the authoring source); the generated file may not.

**Modular inheritance floor.** A `modular_*.py` that is almost entirely bare `nn.Module` definitions with near-zero inheritance is itself a file-level finding, not a neutral observation. The modular mechanism exists to inherit; a novel architecture raises the bar for the per-module reuse analysis (`references/modular_review.md`, "Read the root before judging the leaf") but does not remove it. For each new `nn.Module`, state the nearest existing implementation and the count of what survives inheritance; if the file inherits from almost nothing, say so as a file-level finding and require the author to justify each bare module — do not justify the file on the author's behalf.

**Verdict and ordering.** When a new-model PR exhibits a cluster of the above (no inheritance + config-less modules + giant forward + legacy idioms + sampling params as args), lead the review with the systemic assessment and set the verdict to `Request changes` at minimum. Do not let a high symbol count or a "novel architecture" framing dilute a cluster of systemic findings into a list of `discussion` items. A model that needs structural rework is `Request changes`, stated plainly, however individually defensible each line is.

## Common Findings

- Generated `modeling_*.py`, `configuration_*.py`, processor, or image processing files edited while a `modular_*.py` source exists.
- `# Copied from` block changed without updating the source or breaking the copy link.
- Task head reimplemented when a generic head in `modeling_layers.py` applies.
- `_can_record_outputs` points to the wrong module class, omits `OutputRecorder`, or captures the wrong tuple index.
- `@capture_outputs` or `@can_return_tuple` missing from a forward that returns a `ModelOutput` and supports BC tuple behavior.
- New model duplicates a parent architecture because conversion names do not match, when `WeightRenaming` would align them.
- Modular declares class attributes the converter derives from the parent (`base_model_prefix`, `_no_split_modules`, `_can_record_outputs`) — removable when equal to the parent's value renamed (`references/modular_review.md`).
- `@capture_outputs` stacked with `@can_return_tuple` on one forward — capture pops `return_dict` itself; one of the two is dead.
- `@capture_outputs` on two levels of one call chain (Encoder and Model) — the ContextVar collector shadows; the outer level's captures come back empty.
- `@filter_output_hidden_states` below a Backbone-level `@capture_outputs` whose body never sets `hidden_states` — the filter has nothing to strip; dead decorator.
- `get_input_embeddings` override returning what the inherited `_input_embed_layer` already resolves; vestigial attributes (`self.pooler = None`) absent on the base ref with no reader.
- A public forward newly accepts or forwards `attention_mask` without `create_bidirectional_mask` conversion on one of its paths (Model converts, Backbone passes raw).
- Image preprocessing uses ad hoc PIL/NumPy when `TorchvisionBackend` or `PilBackend` applies.
- Processor expands placeholder tokens without the matching `replace_*_token` method.
- Integration tests assert only `.shape`, skip without a concrete blocker, or omit numerical slices / logits / task outputs.
- New model written to a pre-v5 standard: `return_dict`/`output_*` in signatures, manual flag resolution, dict/intermediate-tuple output without decorator BC, bespoke output dataclasses (see "New-model standard").
- `nn.Module` taking loose scalar dims instead of `config`; architecture knobs as constructor defaults or call-site literals rather than config fields.
- Sampling / inference hyperparameters (`num_steps`, `noise_scale`, `max_sigma`) as method arguments instead of a `GenerationConfig`.
- A `forward` over ~100 LOC or with ≳10 positional args, undecomposed into submodules.
- A `modular_*.py` with near-zero inheritance (bare `nn.Module` definitions throughout) — file-level finding, not a neutral "novel architecture" disposition.
- Hardcoded numeric tables/constants in a modeling or util file that belong in the checkpoint config on the hub.
- Bespoke public methods that add a parallel codepath or mutate global/process state as an instance side effect; cross-model imports surviving in the generated `modeling_*.py`.
- New/edited norm, activation, or rotary module matching a hub-kernel layer name without `@use_kernel_forward_from_hub`, or a modular override dropping the parent's kernel decorator (check the generated file).
- Vendored kernel source or inline `import triton` in a model directory instead of the kernels hub (`_HUB_KERNEL_MAPPING` + `lazy_load_kernel`).
- Legacy `*_ATTENTION_CLASSES` dispatch dict or inline `if self.config._attn_implementation == ...:` branching in new code; per-model attention wrapper duplicating `integrations/{flash,sdpa,flex}_attention.py`.
- MoE experts hand-rolled as a Python loop instead of an `Experts` module under `@use_experts_implementation` (`integrations/moe.py`).
- Load-time module swap via config flag + `__init__` branch instead of a `ModuleFusionSpec` (`fusion_mapping.py`) or `register_patch_mapping` (`monkey_patching.py`); a fused layout without reverse `make_transforms` (breaks `save_pretrained` round-trip).
- New conversion block duplicating a pattern reachable by one `_MODEL_TO_CONVERSION_PATTERN` alias line; a `convert_*_to_hf.py` script doing pure renames the registry expresses.
- `_supports_sdpa`/`_supports_flash_attn`/`_supports_flex_attn`/`_supports_attention_backend` asserted without interface dispatch, or left `False` over standard dispatch; `_tied_weights_keys` as a list; `_can_compile_fullgraph = True` with data-dependent branching in forward.
- `get_input_embeddings`/`set_input_embeddings` override that the `EmbeddingAccessMixin` resolution order already covers; a getter override with no matching setter (breaks `resize_token_embeddings`).
- Mechanism behavior changed without updating its contract doc (`kernels.md`, `fusion_mapping.md`, `multimodal_processing.md`, `attention_interface.md`, `monkey_patching.md`, `weightconverter.md`).

## Test Standard

- Skips require a concrete blocker.
- New models require modeling, processor / image processor, loading / conversion, and integration tests.
- Preprocessing tests compare representative numerical `pixel_values` or equivalent outputs with tolerances.
- Forward tests compare logits, hidden states, masks, boxes, decoded text, or task outputs.
- Slow tests may be marked slow but must be runnable with `RUN_SLOW=1`.
- Targeted check example: `RUN_SLOW=1 pytest tests/models/<name>/test_modeling_<name>.py -xvs`.

