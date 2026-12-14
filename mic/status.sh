#!/bin/bash
# Fast status of MIC jobs: one sync of the result.json files per job, then a summary.  bash mic/status.sh <job>...
B=hf://buckets/SaylorTwift/transformers-model-envs-jobs
D=$(mktemp -d)
for J in "$@"; do
  hf buckets sync "$B/$J" "$D/$J" --include "*/result.json" >/dev/null 2>&1
  n=$(hf buckets ls "$B/$J" 2>/dev/null | grep -cE '__[A-Za-z0-9]+/$')
  python3 - "$D/$J" "$J" "$n" <<'PY'
import json, glob, os, sys
d, job, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = {}
for p in glob.glob(os.path.join(d, "*__*", "result.json")):
    x = json.load(open(p)); m = os.path.basename(os.path.dirname(p)).split("__")[0]
    v = ((x.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    e = (x.get("exception_info") or {}).get("exception_type")
    rows.setdefault(m, []).append("1" if v == 1 else "0" if v is not None else "E")
done = sum(len(v) for v in rows.values())
print(f"{job}: {done}/{n} done | " + "  ".join(f"{m} {''.join(sorted(v, reverse=True))}" for m, v in sorted(rows.items())) + "   (1 pass, 0 fail, E error)")
PY
done
rm -rf "$D"
