"""Fetch the curated papers (data/papers_curated.json) as text into data/paper_text/<model>/.

  python3 scripts/fetch_papers.py [<model> ...]      (needs `hf` on PATH; pypdf for PDF sources)

arXiv papers come from `hf papers read` (markdown); other sources are PDFs converted with pypdf.
The texts are shipped in the env (paper/ at the repo root) so the agent reads them offline.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def slug(paper):
    return paper.get("arxiv") or re.sub(r"[^a-z0-9]+", "_", paper["title"].lower()).strip("_")[:60]


def fetch(paper):
    if paper.get("arxiv"):
        return subprocess.run(["hf", "papers", "read", paper["arxiv"]], capture_output=True, text=True, check=True).stdout
    import pypdf
    with tempfile.NamedTemporaryFile(suffix=".pdf") as f:
        f.write(urllib.request.urlopen(paper["url"], timeout=120).read())
        f.flush()
        text = "\n\n".join(p.extract_text() or "" for p in pypdf.PdfReader(f.name).pages)
    return f"Title: {paper['title']}\n\nURL Source: {paper['url']}\n\n{text}"


def main(models):
    curated = json.load(open(os.path.join(ROOT, "data", "papers_curated.json")))
    for m in models or [k for k in curated if not k.startswith("_")]:
        out = os.path.join(ROOT, "data", "paper_text", m)
        os.makedirs(out, exist_ok=True)
        for paper in curated[m]:
            path = os.path.join(out, f"{slug(paper)}.md")
            if not os.path.isfile(path):
                open(path, "w").write(fetch(paper))
            print(f"{m}: {os.path.basename(path)} {os.path.getsize(path):,} bytes")


if __name__ == "__main__":
    main(sys.argv[1:])
