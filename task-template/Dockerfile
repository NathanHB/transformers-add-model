FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git make g++ curl ca-certificates && rm -rf /var/lib/apt/lists/*
# Shared libs opencv-python needs at import; the slim image lacks them.
RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv
# Claude Code baked in: Harbor's claude-code agent skips its own (flaky, per-rollout) download
# when `claude` is already on PATH.
RUN apt-get update && apt-get install -y --no-install-recommends nodejs npm procps && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash \
 && ln -sf /root/.local/bin/claude /usr/local/bin/claude && claude --version
# pi baked in the way Harbor's pi agent installs it (nvm, Node 22, npm -g), so a run skips the install
# (--ak skip_install=true) and the sandbox's network allowlist can hold from setup to verifier.
RUN curl -fsSL https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | env -u NODE_VERSION bash \
 && bash -c '. /root/.nvm/nvm.sh && nvm install 22 && nvm alias default 22 \
    && npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.10.0 && pi --version'
WORKDIR /app
# Repo at the PR's parent commit; history after it is dropped so the answer isn't in git.
RUN git init transformers && cd transformers \
 && git remote add origin https://github.com/huggingface/transformers.git \
 && git fetch --depth 1 origin $parent && git checkout -q FETCH_HEAD \
 && git checkout -q -b main && git remote remove origin
# Deps as of the merge date: today's torch can break the old conftest.py.
RUN cd transformers && uv pip install --system --no-cache \
      torch==$torch torchvision --index-url https://download.pytorch.org/whl/$torch_index \
 && uv pip install --system --no-cache --exclude-newer $merged_at -e ".[testing,vision]" ruff libcst pytest-timeout
# Optional test deps, one at a time and best effort: an old pin that can't resolve on this
# Python (e.g. librosa -> numba -> llvmlite) must not break the whole install.
RUN cd transformers && for p in accelerate scipy timm sentencepiece protobuf tiktoken librosa soundfile av num2words; do \
      uv pip install --system --no-cache --exclude-newer $merged_at "$$p" || echo "optional dep $$p skipped"; done
# torchaudio matching torch, best effort: audio-capable models' processor tests (e.g. gemma3n) need it to import,
# and they run as regression tests when a PR touches those models.
# A torchaudio whose compiled library doesn't load next to this torch raises OSError at import (transformers only
# guards ImportError), which breaks every import of transformers' audio utilities: then remove it.
RUN (uv pip install --system --no-cache torchaudio==$torch --index-url https://download.pytorch.org/whl/$torch_index \
      && python -c "import torchaudio" \
      || { echo "torchaudio unusable: removed"; uv pip uninstall --system torchaudio || true; })
# The original code, as released, and a separate venv with what it was written for, so it runs as its
# authors ran it, next to the repo's own transformers.
COPY original/ /app/original/
RUN uv venv -q -p 3.12 /opt/original/venv \
 && uv pip install -q -p /opt/original/venv/bin/python torch==$torch --index-url https://download.pytorch.org/whl/$torch_index \
 && uv pip install -q -p /opt/original/venv/bin/python $original_requirements safetensors numpy
# Tools: a standalone copy of transformers' model debugger (model_addition_debugger_context).
COPY tools/ /opt/tools/
WORKDIR /app/transformers
