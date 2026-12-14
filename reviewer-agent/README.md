# reviewer-agent/ — a measured reviewer for model-addition patches

## Review an agent run

    hf buckets sync hf://buckets/SaylorTwift/transformers-add-model-legacy/judge/data reviewer-agent/data   # once
    JUDGE_SET=mic python3 reviewer-agent/mic_agents.py run sonnet_pr <variant> --prefix <job name> --tasks <m ...>
    JUDGE_SET=mic python3 reviewer-agent/mic_agents.py report sonnet_pr <variant> [<variant> ...]

The trials are read from `.cache/mic-data/<job name>*/` (`hf buckets sync` them from the jobs bucket). `sonnet_pr`
reviews the whole PR the way a maintainer sees it (generated files and conversion scripts included), with the
maintainers' rulebook (`rulebook/`) and the canonical atlas, and is told the repo checks already passed. Each review
costs about $2 (Claude Sonnet through `claude -p`, read-only tools). `open_agent_prs.py` and `post_review.py` put
agent ports and their reviews on GitHub PRs of a fork. `review_judge.py` / `kimi_judge.py` / `calibrate_review.py`
are the first, single-call judge (used by `build.py revise` and as `run_judge.py`'s Kimi runner).

## How the judges were built and calibrated

Step 1 (benchmark from real maintainer reviews). Run from `reviewer-agent/bench/`:

    python3 fetch.py pool                 # census -> data/pool.json (185 PRs: merged >= 2023-06, >= 40 review comments)
    python3 select_prs.py candidates      # 52 candidates, stratified by era x remote-code x size
    python3 fetch.py gh <prs...>          # gh api (read-only) -> .cache/judge-gh/<pr>/
    python3 select_prs.py final           # data/prs.json: 32 PRs (>= 15 maintainer root comments), 20 dev / 12 test
    python3 rounds.py <prs...>            # data/prs/<pr>/{meta,comments}.json, merged.patch, rounds/<k>_<sha>/patch.diff
    python3 label.py                      # claude -p (sonnet, no tools) -> data/prs/<pr>/labels.json
    python3 stats.py                      # data/stats.json, data/units.json (flat, with `target` flag)

Git objects are fetched into `.cache/transformers` (a `--shared` clone of `.cache/transformers`), never into
the shared clone. `data/` is local only (not published).

Benchmark item ("target"): a maintainer unit labeled `defect`, severity major/blocking, `code_visible`, not
written by a co-author of the PR (a maintainer with >= 30% of its commits). Test split = `split == "test"` in
data/prs.json; never tune on it.
