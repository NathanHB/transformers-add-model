# The image launch.sh runs Harbor in: cr.hf.co/saylortwift/transformers-add-model-sandbox:runner
# Built as a public Docker Space, then copied to the registry:
#   hf upload SaylorTwift/transformers-add-model-runner runner . --repo-type space
#   hf containers copy --job registry.hf.space/saylortwift-transformers-add-model-runner:latest \
#     cr.hf.co/saylortwift/transformers-add-model-sandbox:runner
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git git-lfs ca-certificates \
 && rm -rf /var/lib/apt/lists/* && git lfs install --system
RUN pip install --no-cache-dir 'harbor[hf-sandbox]==0.27.0'
# (only so the Space that builds this image stays up)
CMD ["python", "-m", "http.server", "7860"]
