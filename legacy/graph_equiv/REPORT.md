# Graph equivalence on the PR #50905 cases

Question: can exported computation graphs (torch.export → core ATen → canonical form → equality/isomorphism)
show mechanically that a new block computes the same thing as an existing class, and would they have found
the parent that #50905 chose?

**Short answer: yes, with caveats.** In all 7 cases the #50905 parent lands in the rank-1 class of
candidates, but only under the right test setup. For 3 cases that setup is non-trivial: modular renaming (lfm3), train mode (gte), and the
#50905 MLCD rewrite plus the newer step3p7 caller. Graph-exact never disagreed with bitwise numerics in the
"false positive" direction: 0 graph-exact pairs that were not bitwise, over 1,861 compared pairs.

## Method (scripts in this directory)

| file | role |
|---|---|
| `ge.py` | export (`torch.export`, `strict=False`, `run_decompositions()`), fallback `trace_real` (TorchDispatchMode op log on real tensors, for data-dependent models), canonical IR, normalization, comparison (raw exact / normalized exact / VF2 isomorphism ≤400 nodes / WL-subtree similarity / op-multiset diff), weight mapping, numeric check |
| `attn_atlas.py` | discovery of every `*Attention(config, layer_idx)` class, tiny shared config, common call `block(h, position_embeddings=(cos,sin), attention_mask=mask)`, `modular_patch` (emulates `class New(Cand): pass`: renames `<Cand>X` helpers to `<New>X` and points rope/eager helpers at the new file) |
| `run_attn_case.py`, `run_attn_all.sh` | **class swap** for decoder attention (lara_mini, lfm3, molmo2): build every candidate from its own config with the tiny hyperparameters, sliding + full layer, fp32 (+ bf16 for molmo2); modes `plain` and `modular` |
| `fwd_swap.py`, `run_fwd_all.sh` | **forward swap** for everything else: build the new model's tiny test model (its ModelTester), capture the target block's real `(args, kwargs)` with a pre-hook, bind each candidate class's `forward` to the *new* instance (under `modular_patch`) and compare. `--train` re-seeds dropout |
| `summarize.py` | builds `results/summary.md` (table below) and the graph/numeric agreement count |
| `patches_mlcd_modeling_50905.diff` | the #50905 hunk for `mlcd/modeling_mlcd.py`, applied to the `*_mlcd50905` worktrees |

Canonical form: parameters/constants are anonymous leaves, inputs labelled by position or kwarg name; no-op
aliases/clones/dropout(eval)/contiguous are dropped; view/reshape/expand/(un)squeeze collapse to `view`;
permute chains compose. Normalization (to a fixed point): last-dim-preserving permutes sunk below pointwise ops
and last-dim reductions, layout ops sunk below unary pointwise ops, leading size-1 broadcast dims stripped,
then CSE and a canonical topological order (Merkle hash + backward hash for symmetric leaves). Ranking is
by `(not exact, not iso, -WL, -op_sim)`; "rank" is the rank of the candidate's equivalence class, "tie" its size.

Numeric check: identical seeded random weights mapped by normalized name (fallback: first-use order + shape),
same inputs, `bitwise` = `torch.equal`, `allclose` at default tolerances.

## Results per case

`raw` = equal before normalization, `normalized` = equal after. "compared" = candidates that built and
exported (class swap) or whose `forward` ran on the new instance (forward swap).

| case | pair (new vs …) | mode | numeric | graph | graph rank (tie) / compared |
|---|---|---|---|---|---|
| lara_mini | #50905 parent `exaone4:Exaone4Attention` | plain | bitwise | exact (normalized) | 1 (tie 3) / 127 |
| lara_mini | #50905 parent `exaone4:Exaone4Attention` | modular | bitwise | exact (normalized) | 1 (tie 4) / 127 |
| lara_mini | original parent `qwen3:Qwen3Attention` | plain | differs | no (WL 0.78) | 4 (tie 12) / 127 |
| lara_mini | original parent `qwen3:Qwen3Attention` | modular | differs | no (WL 0.78) | 5 (tie 13) / 127 |
| lfm3 | #50905 parent `step3p7:Step3p7Attention` | plain | differs | no (WL 0.46) | 22 (tie 1) / 123 |
| lfm3 | #50905 parent `step3p7:Step3p7Attention` | modular | bitwise | no (WL 0.88) | **1 (tie 1)** / 123 |
| lfm3 | original parent `qwen3:Qwen3Attention` | plain | differs | no (WL 0.68) | 1 (tie 11) / 123 |
| lfm3 | original parent `qwen3:Qwen3Attention` | modular | differs | no (WL 0.68) | 2 (tie 12) / 123 |
| molmo2 (olmo norm) fp32 | #50905 = original parent `olmo2:Olmo2Attention` | plain | bitwise | exact (normalized) | 1 (tie 5) / 115 |
| molmo2 (olmo norm) fp32 | ″ | modular | bitwise | exact (normalized) | 1 (tie 6) / 115 |
| molmo2 (olmo norm) bf16 | ″ | plain | differs | no (WL 0.66) | 2 (tie 4) / 115 |
| molmo2 (olmo norm) bf16 | ″ | modular | bitwise | exact (normalized) | 1 (tie 6) / 115 |
| molmo2 (qwen3 norm) fp32 | #50905 parent `qwen3:Qwen3Attention` | plain | bitwise | exact (normalized) | 1 (tie 10) / 115 |
| molmo2 (qwen3 norm) fp32 | #50905 parent `qwen3:Qwen3Attention` | modular | bitwise | exact (normalized) | 1 (tie 11) / 115 |
| molmo2 (qwen3 norm) fp32 | original parent `olmo2:Olmo2Attention` | plain / modular | differs | no (WL 0.38) | 49 / 67 |
| molmo2 (qwen3 norm) bf16 | #50905 parent `qwen3:Qwen3Attention` | plain / modular | bitwise | exact (normalized) | 1 (tie 10 / 11) / 115 |
| molmo2 (qwen3 norm) bf16 | original parent `olmo2:Olmo2Attention` | plain / modular | differs | no (WL 0.40) | 45 / 64 |
| gte (eval) | #50905 parent `t5gemma:T5GemmaMLP` | fwd-swap | bitwise | exact (raw) | 1 (tie 120) / 130 |
| gte (eval) | original parent `gemma:GemmaMLP` | fwd-swap | bitwise | exact (raw) | 1 (tie 120) / 130 |
| gte (train, seeded dropout) | #50905 parent `t5gemma:T5GemmaMLP` | fwd-swap | bitwise | exact (raw) | **1 (tie 2)** / 130 |
| gte (train, seeded dropout) | original parent `gemma:GemmaMLP` | fwd-swap | differs | no (WL 0.50) | 3 (tie 118) / 130 |
| moss_transcribe_diarize | #50905 parent `voxtral:VoxtralEncoder` | fwd-swap | bitwise | exact (raw) | **1 (tie 1)** / 2 |
| moss_transcribe_diarize | original parent `qwen2_audio:Qwen2AudioEncoder` | incompatible (no `avg_pooler` on the new instance) | | | |
| hyperclovax_vision_v2 | #50905 parent `exaone4_5:Exaone4_5_Model` | fwd-swap (trace_real) | bitwise | exact (normalized) | **1 (tie 1)** / 13 |
| hyperclovax_vision_v2 | original parent `video_llama_3:VideoLlama3Model` | incompatible (`get_image_features()` signature) | | | |
| step3p7 @merge | #50905 parent `mlcd:MLCDAttention` | incompatible (caller passes cos `[1,S,D]`; MLCD expects another rope layout) | | | |
| step3p7 @merge | original parent `clip:CLIPAttention` | fwd-swap | differs | no (WL 0.45) | 1 (tie 21) / 21 |
| step3p7 @merge + #50905 MLCD | #50905 parent `mlcd:MLCDAttention` | incompatible (`too many values to unpack`) | | | |
| step3p7 @merge + #50905 MLCD | original parent `clip:CLIPAttention` | fwd-swap | differs | no (WL 0.45) | 1 (tie 21) / 21 |
| step3p7 @Nov-17 | #50905 parent `mlcd:MLCDAttention` | fwd-swap | bitwise | no (WL 0.71) | 1 (tie 1) / 24 |
| step3p7 @Nov-17 | original parent `clip:CLIPAttention` | fwd-swap | allclose | no (WL 0.45) | 2 (tie 23) / 24 |
| step3p7 @Nov-17 + #50905 MLCD | #50905 parent `mlcd:MLCDAttention` | fwd-swap | bitwise | exact (normalized) | **1 (tie 1)** / 24 |
| step3p7 @Nov-17 + #50905 MLCD | original parent `clip:CLIPAttention` | fwd-swap | allclose | no (WL 0.45) | 2 (tie 23) / 24 |

Raw output: `results/summary.md`, per-case `results/*.json` / `*.log`, normalized graphs of the new class and
of the GT/original parents in `results/graphs/`.

### Notes per case

- **lara_mini.** Exaone4Attention is graph-exact and bitwise on both sliding and full layers. It ties with
  ExaoneMoe and Kolibri1, which are the same code, plus Flint in modular mode. Qwen3Attention matches only on sliding layers,
  because it applies rope on full layers too. Exact matching needed permute sinking: LaraMini applies QK-norm
  before the transpose, Exaone4 after. That is why the match is "normalized", not "raw".
- **lfm3.** Plain mode puts Step3p7 at rank 22. Its graph uses Step3p7RMSNorm (`1+w`) and partial rotary,
  so the code differs as written. With modular renaming (`Step3p7RMSNorm→Lfm3RMSNorm`, rope helpers → lfm3's,
  which is what `class Lfm3Attention(Step3p7Attention)` gives after conversion), it is the **unique** rank-1
  candidate and bitwise equal, but not graph-exact. The only remaining difference is one extra `view` on the
  gate path: Lfm3 does `sigmoid → view [2,6,4] → view [2,6,4,1]`, Step3p7 does a single view. The normalizer
  collapses view *ops* but does not fuse consecutive views. This is a known gap, left unfixed here. Earlier in
  development, with a different canonical order, this pair was exact. Qwen3 (the original parent) is the
  rank-1 class in plain mode with 11 ties, but it differs numerically because it has no output gate.
- **molmo2.** #50905 split Molmo2Attention into an Olmo2-norm variant and a Qwen3-norm variant. Each is
  exact and bitwise against its #50905 parent and ties with that parent's code family. In bf16 plain mode,
  Olmo2 is *not* equal: Olmo2RMSNorm casts at a different point. With the modular renaming
  (Olmo2RMSNorm→Molmo2RMSNorm) it is exact and bitwise. This mirrors the explicit norm override in #50905.
- **gte.** In eval mode the test is uninformative: 120 of 130 MLPs are the same `down(act(gate)·up)` graph.
  With dropout active and seeded, T5GemmaMLP (dropout between act and down) is exact and bitwise. It ties
  only with T5Gemma2MLP. GemmaMLP falls to rank 3.
- **moss_transcribe_diarize.** VoxtralEncoder is raw-exact and bitwise. WhisperEncoder is bitwise but not
  graph-equal, because it uses `embedding(arange)` where Voxtral slices the position weight. Qwen2AudioEncoder's forward
  cannot run on the new instance.
- **hyperclovax_vision_v2.** torch.export fails on data-dependent grid sizes (`.item()`), so `trace_real` is
  used. Exaone4_5_Model is uniquely exact and bitwise. Kimi_K25 and MuseGlimmer come next (WL 0.97): their
  graphs add `eq`/`bitwise_or`/`masked_fill` mask handling, and their bitwise equality depends on the inputs.
  It held only for unseeded inputs, which is why inputs are now seeded.
- **step3p7.** At the merge commit, step3p7's vision encoder passes rope as a `[1,S,D]` cos/sin pair. MLCD
  expects a different layout, so MLCD's forward cannot run on the new instance, with or without the #50905
  MLCD rewrite. On the Nov-17 tree, where the caller convention matches, MLCD is bitwise and the unique rank 1.
  Graph equality still fails (WL 0.71) because of a permute pair around `out_proj`. With the #50905 MLCD
  rewrite applied, it is exact. The graph test therefore confirms the parent only after #50905 itself changed the parent.

### Would the graph method have found the #50905 parent?

| case | #50905 parent rank (tie) | setup needed |
|---|---|---|
| gte | 1 (2) | train mode with seeded dropout; eval gives a 120-way tie |
| hyperclovax_vision_v2 | 1 (1) | `trace_real` instead of torch.export |
| lara_mini | 1 (3–4) | none (normalization) |
| lfm3 | 1 (1) by WL, not exact | modular renaming; plain mode: rank 22 |
| molmo2 (olmo / qwen3 halves) | 1 (5–6) / 1 (10–11) | split per qk_norm_type; modular renaming for bf16 |
| moss_transcribe_diarize | 1 (1) | none |
| step3p7 | 1 (1) | newer caller (Nov-17) + #50905 MLCD rewrite; at merge: incompatible |

That is 7/7 in the rank-1 class under the right setup, and 5/7 with zero setup (lara_mini, molmo2 fp32,
moss, hyperclovax via the fallback tracer, gte as a tie). For comparison, text similarity and the LLM judge
found 4/7 at best (`data/v2/pr50905/README.md`). The original parent is rank 1 only where it equals the #50905 parent
(molmo2 olmo) or in the uninformative gte eval tie.

### Graph vs numerics, all pairs

Over every compared (candidate, mode) pair across all runs:

| graph exact & bitwise | graph exact only | bitwise only | neither |
|---|---|---|---|
| 192 | **0** | 13 | 1656 |

- Graph-exact never claimed an equivalence that numerics refuted. The 13 misses ("bitwise only") are
  normalization gaps:
  - unfused view chains: lfm3/Step3p7
  - `embedding(arange)` vs weight slice: Whisper
  - permute around matmul: MLCD @Nov-17, Pe*/Sapiens2 in fwd molmo2
  - extra no-op mask ops: MiniMaxM2 plain
  - a bf16 cast order that happens to round identically on this input: Lfm2 in qwen3 bf16
- Bitwise equality on a single random input is not a proof (Kimi/MuseGlimmer showed input dependence). The
  graph check is the stronger of the two claims when it holds.

## What broke export, and the workarounds

| problem | where | workaround |
|---|---|---|
| dependency pins differ per tree | step3p7 (tokenizers ≤0.23.0), hyperclovax (hub <2, tokenizers ≥0.23.1) | three venvs: `.venv`, `.venv-aug`, `.venv-sep` |
| data-dependent sizes (`.item()`, grid_thw) → `GuardOnDataDependentSymNode`; `make_fx` refuses `.item()` too | hyperclovax | `ge.trace_real`: log ATen ops on real tensors and rebuild an fx graph (specializes sizes) |
| `DynamicCache` inputs not exportable | forward swap of decoder attention | `trace_real`. Cache `cat` ops then pollute the graph, so decoder attention uses class swap instead |
| candidate `__init__`/signature differences (`is_sliding`, extra ctor args, missing config fields) | 81–89 of ~210 attention classes per run: 26 build errors on config annotation, 15–21 broadcast errors (MLA / partial rope / other head layouts), dataclass validation | listed as skipped. A real atlas needs per-family call adapters |
| caller conventions (rope layout, positional args) | step3p7 ↔ MLCD at merge | none at the merge commit; works with the Nov-17 caller |
| parent helpers differ but are renamed by the modular converter | lfm3 (RMSNorm `1+w`), molmo2 bf16 (norm cast) | `modular_patch` emulates the converter's renaming |
| behaviour invisible in eval | gte (dropout placement) | `--train` with re-seeded RNG per call |
| semantically equal but structurally different code | QK-norm before/after transpose; leading `unsqueeze(0)`; symmetric leaves merged by CSE; sigmoid/view order | permute sinking, view collapsing, leading-1 stripping, backward-hash leaf disambiguation, fixed-point canonical order |
| still unhandled | view-chain fusion, `embedding(arange)` vs slice, permute ↔ matmul transposition | open; they account for all 13 bitwise-only pairs |
| VF2 isomorphism blow-up (one lfm3 run took 4253 s) | big attention graphs | iso capped at 400 nodes (WL only above). The full class-swap rerun now takes 5 min 37 s |
| unseeded tester inputs | hyperclovax (Kimi/MuseGlimmer flip) | seed `random`/`numpy`/`torch` before building tester inputs |

## Recommendation: is an "exact atlas" worth building?

**Yes, as a high-precision index for confirming or ranking candidate parents. Not as the only search
signal, and not keyed on raw code.**

For:
- **Zero false positives** in 1,861 pairs. A graph-exact hit is safe to propose as `class New(Parent): pass`
  without a human checking the math.
- It found the #50905 parent at rank 1 in every case where the call convention allowed the test. It
  separated look-alikes that text methods confuse: Qwen3 vs Exaone4 rope-on-sliding-only, Gemma vs T5Gemma
  dropout, Olmo2 vs Qwen3 QK-norm, Voxtral vs Whisper.
- The equivalence classes are useful in themselves. Exaone4/ExaoneMoe/Kolibri1 and the Qwen3 family of 10
  are classes of identical attention. That is direct input for modular deduplication.

Against, or required work before it pays off:
1. **Keys must be computed under modular renaming.** Plain graphs miss lfm3 and molmo2-bf16. An atlas
   entry should be "graph of `Cand` with the new model's leaf helpers substituted", so it depends on the new
   model. The practical form is therefore a query-time comparison against a cached set of exported
   candidates, not a static hash table.
2. **Call conventions dominate the failures.** About 40% of attention classes don't build or export with one
   generic call (step3p7 is the GT example). A useful atlas needs to capture real `(args, kwargs)` from each
   model's tester (as `fwd_swap.py` does) and record caller-incompatibility as its own outcome.
3. **Train-mode and dtype variants** (dropout, bf16 casts) must be part of the key, or eval/fp32 classes
   are too coarse. In gte's eval mode, 120 MLPs fall in one class.
4. **Normalization gaps** cost recall, not precision. View fusion and `embedding(arange)`→slice are cheap to
   add. Permute/matmul transposition is harder.
5. Keep **WL similarity as the fallback ranking**. It put the parent first in the non-exact cases (lfm3
   modular, step3p7 Nov-17).

Suggested shape: per block kind (attention, MLP, norm, encoder or model), export each class once per
(mode, dtype) from captured real calls. Store the normalized graph and its WL histogram. At query time, apply
the modular substitution, then rank by exact → iso → WL, and confirm with a bitwise check. Do not build it
before (1) and (2) exist. Without them, plain-mode exact matching finds only about 4 of the 7 #50905 cases,
roughly the same as text similarity.

## Reproduce

Run from `work/graph_equiv/`. CPU only. Worktrees are in `trees/<case>` at the commits listed below; the
`*_mlcd50905` trees also have `patches_mlcd_modeling_50905.diff` applied.

| tree | commit |
|---|---|
| lara_mini, step3p7_nov (+ `_mlcd50905`) | a2a53c3 |
| gte | 57296d1 |
| hyperclovax_vision_v2 | a6cf156 |
| lfm3 | 7d6cae0 |
| molmo2 | f27b9b1 |
| moss_transcribe_diarize | 9d59c2c |
| step3p7 (+ `_mlcd50905`) | c49429e |

```bash
# venvs (uv): .venv = torch 2.15 + recent deps; .venv-aug = tokenizers<0.23, huggingface_hub<2;
# .venv-sep = tokenizers 0.23.x, huggingface_hub<2; all with pytest parameterized datasets httpx networkx
./run_attn_all.sh                # class swap: lara_mini, lfm3, molmo2 (fp32 + bf16), about 6 min
./run_fwd_all.sh                 # forward swap: gte (+train), moss, step3p7 x4, hyperclovax, decoder attention
.venv/bin/python summarize.py    # -> results/summary.md
```

`results/fwd_{lara_mini,lfm3,molmo2}.json` are forward-swap runs on decoder attention. They are kept for
completeness but are not used above: the GT parents are incompatible there (ctor differences, and the
DynamicCache path is traced with cache ops in the graph).
