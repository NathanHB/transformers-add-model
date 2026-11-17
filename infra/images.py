"""Build task images as private Docker Spaces, so hf-sandbox can run them (it needs a prebuilt
image, and accepts `hf.co/spaces/<owner>/<space>`).

  python infra/images.py create <model>...   # create/update the Spaces from tasks/<model>/environment (HF builds them)
  python infra/images.py status <model>...   # build stage per Space

The Space is the env's Dockerfile plus a tiny CMD so the Space itself stays healthy; Harbor
only uses the built image. Nothing in it is secret: transformers at the parent commit + deps.
"""

import io
import os
import sys

from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWNER = os.environ.get("SPACE_OWNER", "SaylorTwift")
PREFIX = os.environ.get("PREFIX", "tme2")
CARD = """---
title: {m} task image
sdk: docker
app_port: 7860
pinned: false
---
Image of the `{m}` "add a model to transformers" task. Private: it holds the task's environment.
"""


def space_id(m):
    return f"{OWNER}/{PREFIX}-{m.replace('_', '-')}"


def create(api, m):
    env_dir = os.path.join(ROOT, "tasks", m, "environment")
    dockerfile = open(os.path.join(env_dir, "Dockerfile")).read()
    dockerfile += '\nCMD ["python", "-m", "http.server", "7860"]\n'
    sid = space_id(m)
    api.create_repo(sid, repo_type="space", space_sdk="docker", private=True, exist_ok=True)
    if set(os.listdir(env_dir)) - {"Dockerfile"}:
        api.upload_folder(folder_path=env_dir, repo_id=sid, repo_type="space", ignore_patterns=["Dockerfile"],
                          commit_message=f"{m} build context")
    api.upload_file(path_or_fileobj=io.BytesIO(dockerfile.encode()), path_in_repo="Dockerfile",
                    repo_id=sid, repo_type="space", commit_message=f"{m} env image")
    api.upload_file(path_or_fileobj=io.BytesIO(CARD.format(m=m).encode()), path_in_repo="README.md",
                    repo_id=sid, repo_type="space", commit_message="card")
    print(f"{m} -> hf.co/spaces/{sid}")


def main(cmd, envs):
    api = HfApi()
    for m in envs:
        if cmd == "create":
            create(api, m)
        else:
            # A rebuild keeps serving the old image (RUNNING_BUILDING); it's current only once
            # the runtime sha matches the Space's latest commit.
            rt = api.get_space_runtime(space_id(m))
            current = rt.raw.get("sha") == api.space_info(space_id(m)).sha
            print(f"{m} {rt.stage}{'' if current else '_STALE'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
