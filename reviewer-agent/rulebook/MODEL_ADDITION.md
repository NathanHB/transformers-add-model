# How Arthur wants new models added and reviewed

Distilled from his own Claude Code sessions (16) + memory. Quotes are his words. Applies to adding a model AND to reviewing a model PR.

Sessions: ded02629/1041c5fa/85e6e372 (jev/decision models), e51451ea (Cellpose), bfdd867c (K2 Horizon + new-model PR sweep),
d8acb8d1 (MiniCPM-OCR modular + llama.cpp tokenizer), cf031edd (PR #49596 UltraBERT), 6f8e1a34 (PR #49012 processor dupes),
8045ca68/517ac1fb/c36dba63 (clean-fp8 loading/quant), 36ea80cd (PR perf/compile check), f3254136 (repo triage), e8307c1b (radar).
8f8ebbb4 (hall of fame) and 8be7f748 have nothing on model addition.

## Model-addition rules

- Inherit as much as possible, so the modular file holds only the delta. Too little inheritance is the main review finding. (x6) — "not enough inheritance, preparing my review" (bfdd867c); "make the code as miinimal as possible, inherit as much as possible" (d8acb8d1); "maximum inheritant. Make it as minimal as possible" (bfdd867c); "let's create a draft PR for both with modular" (e51451ea)
- Find the parent for every class with the Block Atlas before writing or accepting a block. (x4) — "according to visual atlast pretty sure the attention already exists" (cf031edd); "use the visual atlas ... to find closes func" (bfdd867c); "read also the visual atlas, the model addition skills" (e51451ea)
- Pick a parent whose semantics match, not just its arithmetic: an encoder must not inherit a cached decoder attention. — "ministral has cache so no not a good case" (cf031edd)
- If the parent already does the job, delete the override completely. Don't shrink it. — "the attention part needs to be removed! because it does nt need it" (cf031edd)
- A class never inherits from its own model's class. Look for the real family (Jamba, routing attention). — "K2HorizonMoVAAttention should not inherit from itself. looks more like jamba?" (bfdd867c)
- Check every flag and branch against the released configs: router scoring function, shared experts, query norm, rope, `rope_head_dim == head_dim`. If rope is always partial, hardcode partial. (x2) — "Check released config for the scoring (router func). + shared experts" (bfdd867c); "The rope is afaik not needed" (bfdd867c)
- When the diff vs an existing model is config-only, reject the new model. Fix the Hub config to point at the existing `model_type` instead. — "model_type llama ... tie_word_embeddings: true ... drop auto_map ... that's just a llama" (bfdd867c)
- Reuse an existing model when no if/else is needed. Otherwise make a new modular model. — "re-use jev? if no if else sure, otherwise new modular" (ded02629)
- Unbloat, again and again: no hand-rolled code, no mega-functions, no file or helper for code used once. (x12) — "bro the amount of bloat is kinda insane" (ded02629); "10K loc just to tell me you used mm input" (ded02629); "yeah... obviously bloatman" (85e6e372); "not sure src/transformers/decision/utils.py is even useful to have for stuff used once" (1041c5fa); "big pass on all code check if we did not already write some of the functions" (e51451ea); "all the quantizers ... fully fucking AI made" (8045ca68)
- Before writing a helper, find the library primitive (ProcessorMixin, `apply_chat_template`, `tokenizers` post-processor, `encode_special_tokens`, batch encode). If it lacks a flag, add the flag there. (x7) — "sanitize_control_tokens to apply_chat_tempalte's processing mixin is almost free ... upstream for unbloat" (ded02629); "tokenizer.s post processor has the info...." (ded02629); "when tokenizer supports batch encoding?????" (ded02629); "token type ids are entirely supported outptus by `tokenizers`" (ded02629); "tokenizer should produce the correct type ids no?" (1041c5fa)
- Load the original checkpoints through `conversion_mapping` (WeightConverter/WeightRenaming). Don't write a convert script or a custom loader. (x4) — "We can use weight conversion mapping for loading directly!" (e51451ea); "no conversion, use conversion mapping..... otherwise on ArthurZ for now" (e51451ea); "update teh conversion mappping fof clef to scope it properly duh" (ded02629); "There is no way this should not be a WeightConversionOperation" (8045ca68)
- Loading transforms are explicit and prefixed from the root. A sub-model gets its prefix from its parent. Don't exclude by `model_type` and don't strip prefixes by hand. (x3) — "root tranformers need to be root prefixed ... This is just AI slope" (85e6e372); "strip is a weight rename thing that happens already" (85e6e372)
- Composite models: `from_pretrained` loads any sub-config's weights from that config's own repo (or the cache), computed once at init. Never walk `named_modules()`, and don't add a second `from_pretrained`. (x4) — "from_pretrained to be able to load any of the subconfigs from another repo. Its not backbone specific" (ded02629); "pretty fucking sure the config has the sub configs... why check named modules?" (ded02629); "at init time, to build the sub_pretrained_model list / chain. Once and only once" (ded02629)
- Logic without weights stays out of the model: calibration, bands, logit slicing and validation belong in the pipeline or decision function. (x3) — "both should be handled in the decision func. not in the model? ... 0 weights involved" (1041c5fa); "no weights involved here" (ded02629); "check_decision to remove, just write slice of the logits here?" (ded02629)
- New heads/components are added like models, named after the first model that introduced them, with modular for the variants. No sprawl of one-off classes. (x2) — "the heads need to be named after the first model that introduced them. use modular for other potential heads" (1041c5fa); "heads need to be added like \"models\". we don't want thousands of stuff" (1041c5fa)
- Banned inside modeling: `nn.MultiheadAttention`, `nn.Sequential`, `float("-inf")`, device handling, loose ctor args. Modules take `config` only. (x4) — "nn.MultiheadAttention ... Bro absolutely not never" (1041c5fa); "we want to go with config only as input. float(\"-inf\"))? no torch min dtype?" (1041c5fa); "modular should not handle device in general" (1041c5fa)
- Precision: put `_keep_in_fp32_modules` on the head class or config, not in common-config plumbing, and use no if/else casts. (x2) — "keep in fp32 in the config for the head should work for that" (ded02629); "keep_in_fp32_modules ... this is in config common, not here" (ded02629)
- Don't import pipeline/domain types (Question) into modeling. Store sizes in the config. — "this is weird we don't want to import questions there. store in config?" (ded02629)
- Readability: no recursion, define before use, no single letters, no `for k in k for x in x`, and real names (not `variables`/`stack`/`child`). (x5) — "recurssion is horrible, horrible to debug, and functs defined before they are even used" (85e6e372); "no single letter variable. simplify further make it readable" (8045ca68); "namings are weird. variables? stack? child? make it make sense" (85e6e372); "get load op -> get load operation" (8045ca68)
- Don't support cases nobody ships. Drop the branch and its test. (x2) — "it does not fucking exist.... no one does that... drop the case" (85e6e372); "Dict are ordered by default ... This is a bloat ... Prove me wrong" (85e6e372)
- Keep behaviour that already shipped (e.g. serve's `/v1/systemone` fallback). — "was it supported in the previous system one from transformers serve?" → "yes." (85e6e372)
- Standardize the input side on chat templates. Most custom model code exists because the authors misunderstood templates. (x2) — "It JUST fucking chat templates" (1041c5fa); "everything uses decision template no? that's how we are standardisin?" (85e6e372)
- Server, pipeline and model share the same functions (one source of truth). — "better server and pipeline run the same functs" (ded02629); "Make server use our stuff" (ded02629)
- Fail early on unsupported tokenizer setups, and keep ids exact. — "Error out on prepend scheme" (1041c5fa); "i want exact ids, but yeah config key is better" (1041c5fa)
- Tokenizer contract: asking for a class gives you that class's pipeline. Use `TokenizersBackend` to read the file as-is. Explicit user kwargs override the file. (x2) — "if you want a LLama like tokenizer ... you will get one. Whatever the tokenizer.json" (d8acb8d1); "If user ASKS add bos token why would you NOT overwrite??" (d8acb8d1)
- Processor: no duplicate work between processor and image processor. Keep image processors as simple as possible. (x3) — "in replace_image_token why both processor and image processor do it?" (6f8e1a34); "how bloated the image processor is ... make it as simple as possible" (e51451ea)
- Input validation: typed dataclasses with tight `Literal` types, validated once from JSON. Collect all errors, give hints, no hand-written checks, no vendored SDK schemas. (x4) — "the way you are validating is barbaric. Old scool ... from_json -> checks all?" (ded02629); "yeah tighten types" (ded02629); "we wanna make sure people's inputs are helped around" (ded02629)
- Cache any per-call recomputation. — "yeah cache it for god sake" (85e6e372)
- Vendor post-processing only when new, keep it minimal, and tag it `Vendored from`. Simplify instead of dropping features, check that diffusers/SOTA repos don't already have it, and check the license. (x4) — "post processing is new, we can vendor but it should be as simple as possible" (e51451ea); "don't skip flow error just simplify" (e51451ea); "flow following, is this not implemented in diffusers or any sota repos?" (e51451ea); "mark code that is vendored to ease review" (e51451ea)
- Fix a root cause you find in a related model in the same PR (DINOv3 rope periods), after checking relore for why it is that way. — "Check with relore why we do this periosd vs bf16 rounded" → "yeah let's fix it! in the same PR" (e51451ea)
- Host converted weights/heads under `ArthurZ/` for now, public. Defaults in docs: no `dtype`, no `device_map="auto"`. (x3) — "I will host for now" (ded02629); "why not public?" / "no dtype needed default dtype please" / "device map auto is default as well" (ded02629)
- LoRA/adapters go through peft out of the box. Don't invent "adapter" plumbing. (x2) — "For lora it should alreaady have a peft config no?" (ded02629); "self.model.load_adapter is weird... these are not adapters per say" (1041c5fa)
- Use the pipeline plus a doc usage guide, so models are easy to use. — "what about pipeline ? how easy is it to use these models now? did you add in the doc nice usage guides?" (e51451ea)
- Docs/docstrings show a concrete example of every transformation step (raw → template → tokens), not prose. (x4) — "replace this shit with an example :)" (ded02629); "you are missing hte -> <|imgstart|>IMGTOKEN... the final arrow" (85e6e372); "this is un understandable" (85e6e372)
- Numerics: compare against fp32. Random-weight top-token checks are meaningless. — "compare against fp32 for fairness" (36ea80cd)
- Perf: profile per stage first. Bench the original vs HF in bf16 / compile / kernels / quantized, never fp32. Cover CUDA and MPS and check the torch version. (x6) — "yeah profile that's super important" (e51451ea); "original + compile? HF + kernels?" (e51451ea); "don't bench fp32...." (e51451ea); "check each variant, and if its a torch version or not" (e51451ea); "check: that its compile compatible; that the perfs do hold up" (36ea80cd)
- Parity doesn't block opening the draft PR. — "open the PR please we don't need paritty :)" (e51451ea)
- Survey all the families first, then support the most-downloaded ones with 1 model per family plus integration tests. PR description: a minimal bullet list of supported models. (x3) — "TLDR 1 model per family of models" (1041c5fa); "we need the most downloaded models to be supported with from_pretrained" (1041c5fa); "make a bullet point of all models that are supported by this PR. Minimal please" (ded02629)
- Update an existing test rather than adding one, and keep it small. Consistency across all quantizers/models. (x2) — "turn it into a small test or update one if already exists" (517ac1fb); "consistency please" (c36dba63)
- Loading/quant changes must not raise peak memory. Cast in the scheduled materialize path, and the quantizer decides dtype. — "I don't want to change peak memory" (8045ca68); "the vall should be quantizer.get_new_dtype(param, ref)" (8045ca68)

## Workflow

1. **Pick the model.** Check the radar (`arthurz-atlas.hf.space`) for popular missing models: downloads, "vLLM supports it, we don't", popular `trust_remote_code` repos. Estimate difficulty by distance from existing models (e8307c1b, bfdd867c).
2. **Check for existing work.** Use `relore inflight` / `gh pr list` and look for an existing PR or issue. Ask "we already have X?" (Cellpose → DINOv3, e51451ea).
3. **Survey the Hub.** Get every released checkpoint, config and the original code (all families), with an ASCII explanation when it's unfamiliar. Decide which flags are live (1041c5fa).
4. **Triage the addition.** Is it a config change to an existing `model_type` (reject), a reuse with no if/else, or a new modular model?
5. **Map parents.** Run the Block Atlas per class (`atlas.py --similar/--tag`), check cache/causal semantics, and grep precedents.
6. **Set up a worktree.** Branch off `origin/main` in `.claude/worktrees/<x>` and prefix every tool with `PYTHONPATH=<wt>/src`. If parallel parts are distinct, use ~3 agents on disjoint files (modeling / processing / tests), with the main thread coordinating.
7. **Write the modular file.** Inherit maximally. Add `conversion_mapping` entries that load the original checkpoint directly. Keep weight-free logic in the processor/pipeline. Vendor post-processing minimally and tag it.
8. **Processor/tokenizer.** Use the generic processor through `apply_chat_template`. Add missing flags upstream (ProcessorMixin / `tokenizers`).
9. **Tests.** Common mixins, plus an integration test per family on real checkpoints against the original outputs.
10. **Numerics on HF Jobs (no local weights).** Use `hf jobs uv run --detach` on `a100-large` with a branch overlay. Check parity vs the original in fp32 and attribute every non-exact delta. When a drift shows up, dig before opening the PR (relore why).
11. **Hub.** Upload converted heads/weights to `ArthurZ/*`, public, with READMEs whose snippets use defaults only.
12. **Repo checks.** `make fix-repo` (check every regenerated file), `mlinter --changed-only`, `check_modular_conversion`.
13. **Draft PR.** Report the LOC count (core vs generated vs tests vs docs). Keep the description to 1-2 lines plus the bullet list of supported models. Push to origin with `--dry-run` first, then the user confirms. Never main, never force.
14. **Usability.** Add the pipeline and doc usage guide, and check the snippet output against the original.
15. **Perf.** Profile per stage, then bench the original (+compile) vs HF (bf16, compile, kernels, quantized) on CUDA and MPS. Fix MPS issues, and file upstream (PyTorch) issues after checking for duplicates.
16. **Unbloat.** Make an agent pass for duplicates of existing library functions, single-use helpers and dead cases, and mark vendored code.
17. **CI.** Read the Grafana dashboard / Actions logs and fix the red, using `run-slow:` comments for the slow suites.

Review workflow (other people's new-model PRs):
1. Fetch the real base, open a worktree, run mlinter and the atlas match per class, compare against the released configs, then rewrite in a scratch worktree with an output check.
2. Write 1 comment + 1 suggestion per class/location, as code suggestions wherever possible.
3. Post a **pending** review only. Arthur edits and submits. Forks (`huggingface/new-model-addition-*`) get it too.
4. In a sweep: close PRs already on main with "closed by #...". Comment "we need modular" on non-modular PRs, with atlas class matches. Ignore HF-staff drafts.
5. Subagents never post. The main thread collects the comments and creates the reviews one by one (rate limits), then lists every pending review.

## Rejected approaches

| Approach the assistant took | His correction | Session |
| --- | --- | --- |
| Kept the EuroBert attention override "for flash", or proposed inheriting `MinistralAttention` | Delete the override, since the right parent already covers it; Ministral has a cache so it's the wrong parent | cf031edd |
| K2 MoVA attention inherited from its own class, with rope/query-norm flags kept | Atlas match (Jamba / routing attention), check released configs, hardcode partial rope | bfdd867c |
| Full multi-comment review of MobileLLM | Whole review = `model_type: llama` + `tie_word_embeddings` + drop `auto_map`; it's just a llama | bfdd867c |
| Agents posting reviews/comments themselves | Collect the comments in the main thread, which submits as pending drafts one by one | bfdd867c |
| Excluding root transforms by `model_type` for sub-models; a `strip` prefix tuple | Root transforms are root-prefixed and children inherit the prefix; renames already strip | 85e6e372 |
| Walking `named_modules()` + a second `from_pretrained` for the backbone, `missing_keys -= keys` | Build the sub-model chain once at init from `config.sub_configs`; don't break loading | ded02629 |
| Recursive `_image_parts` / `_number_images`, `\0index\0` render-order trick | Iterative, dict order, drop the unsupported out-of-order case | 85e6e372 |
| Hand-rolled validation, then a lenient one | Typed schema from JSON, tight `Literal`s, validate maps, helpful errors | ded02629 |
| Vendoring the typesafe SDK/OpenAPI schemas | Too much vendored bloat; a small schema/validation layer does the job | ded02629 |
| Per-label `tokenizer.encode` loop | Batch `tokenizer(labels)` | ded02629 |
| Hand-rolled control-token sanitizing, BOS probe and padding in the processor | It belongs in the tokenizer / `apply_chat_template(sanitize_control_tokens=...)` upstream | ded02629 |
| A `decision/utils.py`, then `decision/modeling_utils.py` | No file for code used once ("whyyy") | 1041c5fa |
| `nn.MultiheadAttention`, `nn.Sequential` + `nn.Identity` in the clef head | Never; use standard (llama-like) blocks | 1041c5fa |
| `ClefMLP(GroupViTMLP)` with size args, `float("-inf")` | Config-only ctor, `torch.finfo(dtype).min` | 1041c5fa |
| Device and `DecisionPrompt` handled inside the head forward | Tokenizer yields type ids; no device logic in modular | 1041c5fa |
| Calibration/noul_band inside the model | In the decision function, since no weights are involved | 1041c5fa |
| Re-encoding labels each forward | Cache it | 85e6e372 |
| Prose doc paragraph for templates | Concrete example with the final `-> tokens` arrow | ded02629, 85e6e372 |
| Explicit `dtype`/`device_map="auto"` in snippets, private Hub repos | Defaults only, public `ArthurZ/*` | ded02629 |
| `keep_in_fp32_modules` added to common config | Put it on the head's config/class | ded02629 |
| Skipping flow-error QC to save code | Keep the feature and simplify it | e51451ea |
| Waiting for the parity job before opening the PR | Open the draft PR, parity isn't needed for that | e51451ea |
| fp32 benchmarks | Bench bf16 / compile / kernels / quantized only | e51451ea |
| "A post-processor in tokenizer.json should win over `add_bos_token=False`" | An explicit user ask always wins | d8acb8d1 |
| Sniff-and-route llama tokenizers by content | v5 contract: the class defines the pipeline; read the file as-is via `TokenizersBackend` | d8acb8d1 |
| Pending review with many comments on duplicated processor logic | One simple comment with a suggestion removing every copy | 6f8e1a34 |
| Quant dtype/scale fix-ups outside WeightConversion; a "sibling" scale rule; `$` anchors | WeightConversion ops, the quantizer's `get_new_dtype`, the existing `update_*_plan`, no anchors | 8045ca68 |
| Re-deriving the TP plan from text + vision configs | The full TP plan is already materialized; edit that one | 8045ca68 |
| Repeated `f"{p}.{n}" for p ... for n ...` comprehensions | Regex, done once | 8045ca68 |
| Closing items with an opinion and no evidence | Every close cites a PR, file or maintainer comment | f3254136 |
| Making a Claude artifact for a shareable report | HF Space under ArthurZ | f3254136 |
