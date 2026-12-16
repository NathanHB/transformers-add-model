Review rulebook given to the sonnet_deep judge (reviewer-agent/review.py, the conventions pass), copied 2026-12-10 from
hf://buckets/ModelAdders/transformers-deep-review-bucket (the transformers deep-review skill):
RULES.md = transformers-review/rules.md (tenets, mlinter TRF invariants, corpus rules mined from maintainer comments),
MODEL_ADDITION.md = transformers-review/model_addition.md, REVIEW_DIMENSIONS.md, references/*_review.md (text-model ones),
NEW_MODEL_STANDARD.md = SKILL.md "New-model standard" + "Common Findings" + "Test Standard".
Leakage: rules.md cites 115 PRs, none of the 27 benchmark PRs; REVIEW_DIMENSIONS.md cites 43166 (youtu), fidelity_review.md
cites 49446 (bailing_hybrid). The corpus (~300 PRs) may include benchmark PRs' comments in aggregate.
