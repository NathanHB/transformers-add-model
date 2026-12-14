# Review judge: benchmark and measurements

Work in progress; numbers per step. Reproduce with the commands in README.md.

## Step 1: benchmark from real maintainer reviews

32 model-addition PRs merged 2023-06..2026-11 (stratified by era, remote code, size), 20 dev / 12 test.
For each maintainer-reviewed commit the snapshot is rebuilt (`git diff merge-base..commit`, generated files,
conversion scripts and utils/ dropped); 97.3% of inline comments find their commented line in it.
2722 maintainer comment units labeled by Claude Sonnet (type, category, severity, code_visible); 50 spot-checked
by hand (type 45/50, category 46/50, code_visible no error found; data/SPOTCHECK.md).

Benchmark items = substantive (major/blocking) code-visible defects by non-co-authors: 1257 (dev 819, test 438),
median 30 per PR. Top categories: reuse/modular 269, config 197, scope 102, tests 102, processing 80, docs 74.

## Step 2: the current judge, Kimi (moonshotai/Kimi-K3 via pi, review/kimi_judge.py, unchanged prompt)

Judged per PR: the first round with >= 5 items (`first`), the round with most items if different (`max`), and
the merged diff: 72 runs (all succeeded, ~2-15 min each). Recall over the items of the judged rounds (611).
Matcher: Claude Sonnet pairs judge issues with maintainer comments (`same` / `related`); spot-check of 20 `same`
pairs: 17 clearly right, 3 generous; 10 unmatched items: 8 true misses, 2 borderline.

| | dev (20 PRs) | test (12 PRs) | all |
|---|---|---|---|
| recall strict, micro | 0.274 | 0.190 | 0.242 |
| recall strict, macro (per PR) | 0.328 | 0.247 | 0.297 |
| recall lenient (same or related) | 0.467 | 0.371 | 0.430 |
| recall strict, item's file in view | 0.313 | 0.253 | 0.293 |
| issues per reviewed run | 12.9 | 13.7 | 13.2 |
| precision proxy (issue matches any maintainer ask, that round or later) | 0.525 | 0.558 | 0.538 |
| merged diff: issues / load (mean) | 10.4 / 17.8 | 10.4 / 17.9 | 10.4 / 17.8 |
| merged diffs with a `blocking` issue | 11/20 | 6/12 | 17/32 |
| first-round load (mean) | 25.1 | 25.9 | 25.4 |
| merged load < first-round load | 18/20 | 10/12 | 28/32 |
| Spearman(first-round load, PR review load) | 0.44 | 0.60 | 0.48 |

Recall by category (all, strict): reuse/modular 50/147 (34%), config 27/104 (26%), tests 12/42, scope 20/41
(49%), docs 7/38, processing 4/35 (11%), naming 8/33, attention 5/30, style 2/27, correctness 1/26, api 2/25,
generation 4/20, outputs 3/14, perf 1/12, weights_loading 0/11.

Failure modes seen so far
- Low recall, and fixed output size: ~13 issues per run whatever the PR (esmc's first round has 67 items).
  Grouping "repeats of the same ask" makes one broad issue stand for many specific maintainer comments.
- Merged code still scores high: mean load 17.8 on accepted code vs 25.4 on the first reviewed draft (only
  -30%), and 17/32 merged diffs get a `blocking` issue. Spot-checked jais2 merged: two blockings are false
  (modular renaming makes Jais2MLP replace LlamaMLP; `del self.rms_norm_eps` is the modular idiom).
- Strong on what the rubric names (reuse, dead flags/scope, template leftovers), weak on what it does not:
  processors, config details, attention/mask specifics, correctness, style.
- Ranking is the usable part: merged < draft on 28/32, and draft load correlates moderately with the review
  load (0.48).

## Step 3: improving the judge without training (dev split only; test untouched except the MiniMax demo)

Variants (all Kimi-K3 via review/kimi_judge.py):
- v2 (`prompts/v2.md`, `prompts/checklist_v2.json`): checklist distilled from dev comments (general rules, no
  PR-specific examples), the repository AT THE REVIEWED COMMIT (generated files readable), a modular-idioms
  primer, "judge by this snapshot's conventions", one issue per distinct ask/place, blocking only if verified.
- v2+verify (`verify.py`): a second Kimi call checks every issue in the snapshot; wrong -> dropped, unsure -> nit.
- v3: v2 + 25 past maintainer comments retrieved by TF-IDF on code identifiers (`retrieve.py`; 5373 comments
  from dev PRs + 45 extra reviewed PRs, the PR under review and test PRs excluded).

Recall/precision here use a FREE heuristic matcher (`match_heur.py`: same file, line within 40, word overlap),
because the LLM matcher was not approved for these runs. Against the LLM matcher on the baseline it agrees at
F1 0.60 per item, and it under-credits issues that cite a different file than the maintainer (seen on olmo,
cohere, jais2): treat recall/precision as rough. Merged-diff and ranking columns need no matcher.

| dev (20 PRs) | baseline | v2 | v2+verify | v3 |
|---|---|---|---|---|
| recall strict micro / macro (heuristic) | 0.30 / 0.30 | 0.22 / 0.28 | 0.21 / 0.28 | 0.18 / 0.19 |
| precision proxy (heuristic) | 0.43 | 0.34 | 0.35 | 0.27 |
| issues per reviewed run | 12.9 | 19.1 | 18.1 | 19.2 |
| merged: mean load | 17.8 | 14.8 | 12.9 | 15.5 |
| merged: blocking issues (PRs) | 20 (11/20) | 2 (2/20) | 2 (2/20) | 2 (2/20) |
| first-round mean load | 25.1 | 26.4 | 22.9 | 25.9 |
| merged < first | 18/20 | 17/20 | 18/20 | 17/20 |
| Spearman(first load, review load) | 0.44 | 0.44 | 0.50 | 0.36 |

Findings
- v2 removes the false blockers on accepted code (20 -> 2); both remaining are real bugs humans missed
  (olmo static cache on a weightless LayerNorm; audioflamingo3 batch_decode returning str).
- The verifier confirms 95% of issues: it mostly re-grades severity (helps load and ranking), and one of its 37
  drops was a real maintainer ask (phimoe sparsemixer).
- v3 by hand finds asks v2 misses (jais2: simplified __init__, duplicated integration tests; cohere: class
  prefix), but scores lower with the heuristic matcher; undecided until matched with the LLM matcher.
- MiniMax (#35831, test, inspected only): data/minimax_35831_comparison.md -- 4 hits / ~7 related / ~11 misses
  on round 2; v2 anticipates 4 later-round asks; 5 merged-code findings verified real (wrong model name in the doc,
  broken quantization snippet, placeholder outputs, personal test checkpoint, gradient checkpointing lost).

### Same variants, LLM matcher (Claude Sonnet, approved 2026-11-26; v2 $3.44, v3 $1.83, v2+verify derived)

| dev (20 PRs, 379 items) | baseline | v2 | v2+verify | v3 |
|---|---|---|---|---|
| recall strict micro / macro | 0.274 / 0.328 | 0.224 / 0.218 | 0.222 / 0.216 | 0.211 / 0.208 |
| recall lenient (same or related) | 0.467 | 0.391 | 0.380 | 0.317 |
| precision proxy | 0.525 | 0.419 | 0.433 | 0.422 |
| reuse/modular recall | 35/88 | 16/88 | 16/88 | 8/88 |

The heuristic matcher had the right direction. v2 traded recall for fewer false blockers. The loss is almost
all reuse/modular: the baseline's broad "this file re-implements the Llama stack" issues covered many
class-by-class maintainer asks ("Copied from LlamaModel", "...ForCausalLM"); v2's "one issue per place" + "drop
what you can't confirm" made it list local findings instead, and its era note made it stop asking for
`# Copied from` on 2024 PRs (cohere -5, phimoe -5, esmc -6). Retrieval (v3) made reuse recall worse still
(attention to retrieved local asks). Next: v4 = v2 + an explicit class-by-class reuse pass.
