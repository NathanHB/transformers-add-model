# Brief: computation-graph equivalence of transformers blocks (prototype)

## Goal
Find out whether **exported computation graphs** can tell, mechanically, that a newly added model's block
computes the same thing as an existing transformers class, which would justify inheriting it. Ground truth:
huggingface/transformers PR #50905 ("Modular cleanup post merge", by ArthurZucker), which moves 7 classes of
recently added models to a closer existing parent, "bitwise equal on tiny models".

Text similarity and a feature-tag atlas both failed on several of these. The question is whether graph
structure (torch.export / FX → canonical form → equality or isomorphism) does better.

## The 7 cases (class in the merged adding PR → parent #50905 uses)
| model | adding PR | class | parent in the merged PR | #50905 parent |
|---|---|---|---|---|
| gte | #48416 | GteMLP | GemmaMLP | T5GemmaMLP |
| hyperclovax_vision_v2 | #44314 | HyperCLOVAXVisionV2Model | VideoLlama3Model | Exaone4_5_Model |
| lara_mini | #50819 | LaraMiniAttention | Qwen3Attention | Exaone4Attention |
| lfm3 | #50322 | Lfm3Attention | Qwen3Attention | Step3p7Attention |
| molmo2 | #43451 | Molmo2Attention | Olmo2Attention | split into Molmo2OlmoAttention(Olmo2Attention) + Molmo2Qwen3Attention(Qwen3Attention) |
| moss_transcribe_diarize | #48386 | MossTranscribeDiarizeAudioModel | Qwen2AudioEncoder | VoxtralEncoder |
| step3p7 | #46658 | Step3p7VisionAttention | CLIPAttention | MLCDAttention |

Merge and parent commits: `data/v2/pr50905/<pr>/meta.json` (fields `merge`, `parent`, `model`).
The #50905 diff: `/private/tmp/claude-501/-Users-nathan-habib-repos-transformers-model-envs/da5e0783-cc47-431f-ab7b-d20020f8f255/scratchpad/pr50905.diff`.
For context, see what text similarity and an LLM judge found: `data/v2/pr50905/README.md`.

## What to do
1. For each case, get the tree at the adding PR's **merge commit**. Use the local clone
   `~/repos/transformers-model-envs/transformers` and `git worktree add --detach` under `work/graph_equiv/trees/`.
   The clone is blobless, so a checkout fetches blobs; that's fine.
2. Build the new class and the candidate parents (the #50905 parent, the PR's original parent, a few other
   classes of the same role) on a **tiny config** (small hidden size, 1–2 layers, the right flags, e.g.
   sliding / non-sliding layer types where it matters), with the **same weights** mapped by shape and role.
3. **Numeric check:** are the outputs bitwise or allclose-equal? That's the ground-truth confirmation of
   #50905's claim in your setup.
4. **Graph check:** export each block (torch.export or torch.fx; eager attention; fixed config) and
   canonicalize: ATen ops in topological order, with constants and shapes, parameters identified by role
   and shape, not name. Compare exact equality first, then a looser match (graph isomorphism, or the
   difference in ops). Report which candidates have the same graph as the new class.
5. Note what breaks export (data-dependent control flow, attention dispatch, caches) and how you worked
   around it.

## Environment
- Python with torch: `/private/tmp/claude-501/-Users-nathan-habib-repos-transformers-model-envs/da5e0783-cc47-431f-ab7b-d20020f8f255/scratchpad/dsv4ref/ref/bin/python`
  has torch 2.11 and transformers' deps as of 2026-05. Point `PYTHONPATH` at a tree's `src/`. If a newer
  tree needs newer deps, make your own venv under `work/graph_equiv/` with `uv`.
- CPU only. Keep configs tiny.

## Constraints
- Local only: don't push, don't open PRs, don't comment on GitHub, don't upload anything.
- Don't modify `~/repos/transformers-model-envs/transformers` beyond adding worktrees under
  `work/graph_equiv/trees/`. Don't touch other work in this repo.
- Never read or print `.claude_token`, `.hf_inference_token` or HF tokens.
- Keep it a prototype: scripts in `work/graph_equiv/`, no packaging.

## Deliverable
`work/graph_equiv/REPORT.md` with:
- a table per case: numeric equality (new class vs #50905 parent, and vs the original parent), and graph
  equality / match (same pairs)
- whether the graph method would have *found* the #50905 parent among candidates (its rank)
- what broke and the workarounds
- a recommendation: is an "exact atlas" (equivalence classes of blocks by canonical graph) worth building?

Keep the scripts that produced the table.
