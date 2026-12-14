"""Retrieve past maintainer comments on code similar to a diff (TF-IDF over code identifiers, pure Python).

  python reviewer-agent/retrieve.py <patch> [--exclude PR ...] [-k 25]   -> prints the retrieved comments

Corpus: maintainer root comments (inline, with the diff hunk they were left on) from
  - the benchmark's dev PRs (labeled: defect/nit only, co-author notes excluded), and
  - data/retrieval_prs.json (45 more reviewed model PRs, unlabeled: heuristic filter),
never from test-split PRs. The PR under review is always excluded (pass --exclude / exclude=).
"""

import argparse
import collections
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench"))
from common import DATA, GH_CACHE, MAINTAINERS, load  # noqa: E402

TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
SKIP_BODY = re.compile(r"^\s*(lgtm|thanks|thank you|nice|great|cool|done|same here|same|\+1|ok)\b", re.I)
CACHE = os.path.join(DATA, "retrieval_corpus.json")


def tokens(text):
    out = []
    for t in TOKEN.findall(text):
        out.append(t.lower())
        parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", t.replace("_", " "))
        out += [p.lower() for p in parts if len(p) > 2 and p.lower() != t.lower()]
    return out


def hunk_code(h, n=8):
    lines = [x[1:] for x in (h or "").splitlines() if x and x[0] in "+ " and not x.startswith("@@")]
    return "\n".join(lines[-n:])


def strip_suggestion(body):
    return re.sub(r"```suggestion.*?```", "[suggested change]", body or "", flags=re.S).strip()


def build_corpus():
    docs = []
    test = {x["pr"] for x in load(f"{DATA}/prs.json") if x["split"] == "test"}
    for u in load(f"{DATA}/units.json"):
        if u["split"] != "dev" or u["kind"] != "inline" or u["coauthor"] or u["lab"]["type"] not in ("defect", "nit"):
            continue
        full = {str(c["id"]): c for c in load(f"{DATA}/prs/{u['pr']}/comments.json")}.get(str(u["id"]), {})
        docs.append({"pr": u["pr"], "path": u["path"], "code": hunk_code(full.get("diff_hunk")),
                     "comment": strip_suggestion(u["body"])[:500], "ask": u["lab"]["ask"], "who": u["who"]})
    for x in load(f"{DATA}/retrieval_prs.json"):
        g = f"{GH_CACHE}/{x['pr']}"
        if x["pr"] in test or not os.path.isfile(f"{g}/commits.json"):
            continue
        author = load(f"{g}/pull.json")["user"]["login"]
        for c in load(f"{g}/review_comments.json"):
            body = strip_suggestion(c["body"])
            if (c["user"]["login"] not in MAINTAINERS - {author} or c.get("in_reply_to_id") or len(body) < 40
                    or SKIP_BODY.match(body)):
                continue
            docs.append({"pr": x["pr"], "path": c["path"], "code": hunk_code(c["diff_hunk"]), "comment": body[:500],
                         "ask": None, "who": c["user"]["login"]})
    json.dump(docs, open(CACHE, "w"))
    return docs


class Index:
    def __init__(self):
        self.docs = load(CACHE) if os.path.isfile(CACHE) else build_corpus()
        self.tf = [collections.Counter(tokens(d["code"] + "\n" + d["comment"] + "\n" + os.path.basename(d["path"] or "")))
                   for d in self.docs]
        df = collections.Counter(t for tf in self.tf for t in tf)
        n = len(self.docs)
        self.idf = {t: math.log((n + 1) / (k + 1)) + 1 for t, k in df.items()}
        self.vec = [self._norm({t: (1 + math.log(c)) * self.idf[t] for t, c in tf.items()}) for tf in self.tf]

    @staticmethod
    def _norm(v):
        s = math.sqrt(sum(x * x for x in v.values())) or 1
        return {t: x / s for t, x in v.items()}

    def query_vec(self, text):
        tf = collections.Counter(tokens(text))
        return self._norm({t: (1 + math.log(c)) * self.idf.get(t, 0) for t, c in tf.items() if t in self.idf})

    def search(self, patch, exclude=(), k=25, per_pr=3, chunk_lines=40):
        """Top comments over the diff's added-code chunks: each chunk votes with its best matches."""
        chunks, cur, path = [], [], ""
        for line in patch.splitlines():
            if line.startswith("diff --git "):
                if cur:
                    chunks.append((path, "\n".join(cur)))
                cur, path = [], line.split(" b/")[-1]
            elif line.startswith("+") and not line.startswith("+++"):
                cur.append(line[1:])
                if len(cur) >= chunk_lines:
                    chunks.append((path, "\n".join(cur)))
                    cur = []
        if cur:
            chunks.append((path, "\n".join(cur)))
        best = {}
        for path, text in chunks:
            q = self.query_vec(text + "\n" + os.path.basename(path))
            scores = []
            for i, v in enumerate(self.vec):
                if self.docs[i]["pr"] in exclude:
                    continue
                s = sum(w * v.get(t, 0) for t, w in q.items())
                # same kind of file (modular/config/test/doc/processing) as the chunk
                if self.docs[i]["path"] and kind(self.docs[i]["path"]) == kind(path):
                    s *= 1.2
                scores.append((s, i))
            for s, i in sorted(scores, reverse=True)[:3]:
                if s > best.get(i, (0, None))[0]:
                    best[i] = (s, path)
        out, per = [], collections.Counter()
        for i, (s, path) in sorted(best.items(), key=lambda kv: -kv[1][0]):
            d = self.docs[i]
            if per[d["pr"]] >= per_pr:
                continue
            per[d["pr"]] += 1
            out.append(dict(d, score=round(s, 3), near=path))
            if len(out) >= k:
                break
        return out


def kind(path):
    b = os.path.basename(path or "")
    for k in ("modular_", "configuration_", "test_", "processing_", "image_processing", "tokenization_", "video_processing"):
        if b.startswith(k):
            return k
    return "doc" if path and path.endswith(".md") else "other"


def render(hits):
    out = []
    for h in hits:
        code = "\n".join("    " + x for x in h["code"].splitlines()[-5:])
        out.append(f"- PR #{h['pr']} `{os.path.basename(h['path'] or '')}` (similar to {h['near']}):\n{code}\n"
                   f"  maintainer: {json.dumps(h['comment'][:350])}")
    return "\n".join(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("patch")
    a.add_argument("--exclude", nargs="*", type=int, default=[])
    a.add_argument("-k", type=int, default=25)
    a = a.parse_args()
    idx = Index()
    print(len(idx.docs), "docs")
    print(render(idx.search(open(a.patch).read(), set(a.exclude), a.k)))
