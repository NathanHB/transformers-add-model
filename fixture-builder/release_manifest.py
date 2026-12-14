"""Record a released checkpoint's layout (tensor name patterns, dtype, rank, file layout) from the Hub's safetensors
headers (range requests only, no weights downloaded). The fixture builder checks its output against this.

  <python with huggingface_hub> fixture-builder/release_manifest.py <env> <repo> [<revision>]
"""
import json, os, re, sys
from huggingface_hub import HfApi, get_safetensors_metadata

env, repo = sys.argv[1], sys.argv[2]
rev = sys.argv[3] if len(sys.argv) > 3 else None
md = get_safetensors_metadata(repo, revision=rev)
info = HfApi().model_info(repo, revision=rev)
pats = {}
for fname, fm in md.files_metadata.items():
    for n, t in fm.tensors.items():
        p = re.sub(r"\.\d+\.", ".N.", n)
        pats.setdefault(p, {"dtype": t.dtype, "rank": len(t.shape), "example_shape": t.shape, "count": 0})["count"] += 1
out = {"env": env, "repo": repo, "revision": rev, "sha": info.sha, "sharded": md.sharded,
       "files": sorted(md.files_metadata), "patterns": dict(sorted(pats.items()))}
path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", env, "release_manifest.json")
json.dump(out, open(path, "w"), indent=1)
print(path, len(pats), "patterns")
