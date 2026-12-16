# The image launch.sh runs Harbor in: cr.hf.co/saylortwift/harbor
# Built as a public Docker Space, then copied to the registry:
#   hf upload SaylorTwift/transformers-add-model-runner runner . --repo-type space
#   hf containers copy --job registry.hf.space/saylortwift-transformers-add-model-runner:latest \
#     cr.hf.co/saylortwift/harbor
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git git-lfs ca-certificates \
 && rm -rf /var/lib/apt/lists/* && git lfs install --system
# huggingface_hub 2.6: 2.7 runs sandbox commands unprivileged, which our root-owned task images don't support
RUN pip install --no-cache-dir 'harbor[hf-sandbox]==0.27.0' 'huggingface_hub==2.6.0'
# A sandbox gets 120 s to come up, too short for a GPU machine pulling a CUDA image, and Harbor has no option for it
# (TODO: add one upstream): raise huggingface_hub's default to 30 min. The grep fails the build if the default moved.
RUN f=$(python -c "import huggingface_hub._sandbox as s; print(s.__file__)") \
 && sed -i 's/start_timeout: float = 120.0/start_timeout: float = 1800.0/' "$f" \
 && [ "$(grep -c 'start_timeout: float = 1800.0' "$f")" = 2 ]
# The dataset is gated, so Harbor's git clone needs credentials: hand git the
# job's HF_TOKEN (read at run time, nothing stored in the image).
RUN git config --system credential.https://huggingface.co.helper \
    '!f() { echo username=hf; echo "password=$HF_TOKEN"; }; f'
# (only so the Space that builds this image stays up)
CMD ["python", "-m", "http.server", "7860"]
