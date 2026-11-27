---
title: transformers-model-envs traces
emoji: 🔎
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

Agent traces from the no-tests variant of
[transformers-model-envs](https://huggingface.co/datasets/SaylorTwift/transformers-model-envs): an agent adds a
model architecture to `transformers` and is graded on matching the reference implementation's outputs.

Served live from the jobs bucket (mounted read-only at `/data`): runs still going appear as their trials
finish. `app.py` is the server, `index.html` the page (shared with `scripts/build_trace_space.py`).
