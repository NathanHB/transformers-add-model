"""Post a judge's review of an agent patch as a GitHub pull-request review (inline comments) on a fork PR.

  python reviewer-agent/post_review.py <review.json> <judged.patch> <owner/repo> <pr number> [--dry-run]

Each issue's `where` names `path:line` (or a range); the judges sometimes give PATCH.diff line numbers instead of file
lines, so both readings are tried and the one whose code mentions an identifier from the issue wins. A line outside
the PR's diff is moved to the nearest line of the diff in that file; an issue with no usable place goes in the
review body. GitHub data written here is the judge's text only; `@` is neutralised so nobody gets pinged.
"""
import json
import re
import subprocess
import sys
import time


def parse_patch(patch):
    """file -> set of new-file lines in the diff; PATCH.diff line (1-based) -> (file, new line)."""
    lines_in, pmap, f, n = {}, {}, None, 0
    for i, l in enumerate(patch.splitlines(), 1):
        if l.startswith("+++ "):
            f = l[6:] if l.startswith("+++ b/") else None
            lines_in.setdefault(f, set())
        elif l.startswith("@@"):
            n = int(re.match(r"@@ -\S+ \+(\d+)", l).group(1)) - 1
        elif f and not l.startswith(("---", "diff ", "index ", "new file", "deleted file", "similarity", "rename")):
            if l.startswith("-"):
                continue
            n += 1
            lines_in[f].add(n)
            pmap[i] = (f, n)
    return lines_in, pmap


def idents(text):
    return {w for w in re.findall(r"`([A-Za-z_][A-Za-z0-9_.]{2,})", text or "")} | set(
        re.findall(r"\b([A-Z][a-z]+[A-Z][A-Za-z0-9]+)\b", text or ""))


def place(issue, lines_in, pmap, files):
    where = str(issue.get("where") or "")
    m = re.search(r"([\w./-]+\.(?:py|md|yml|yaml|json))(?::(\d+))?", where)
    if not m:
        return None, None
    path = m.group(1)
    path = next((f for f in lines_in if f and (f == path or f.endswith("/" + path))), None)
    if not path:
        return None, None
    if not m.group(2):
        return path, min(lines_in[path])
    num = int(m.group(2))
    want = idents((issue.get("what") or "") + " " + where)
    cands = []
    if num in lines_in[path]:
        cands.append(num)
    if num in pmap and pmap[num][0] == path:
        cands.append(pmap[num][1])
    if not cands:  # outside the diff: nearest diff line of that file
        cands.append(min(lines_in[path], key=lambda x: abs(x - num)))

    def score(ln):
        src = "\n".join(files[path][max(0, ln - 3):ln + 6])
        return sum(w.split(".")[-1] in src for w in want)
    return path, max(cands, key=score)


def body_of(issue):
    sev = str(issue.get("severity") or "").lower()
    head = {"blocking": "**Blocking.** ", "major": "", "nit": "nit: "}.get(sev, "")
    txt = head + str(issue.get("what") or "").strip()
    if issue.get("instead"):
        txt += "\n\n" + str(issue["instead"]).strip()
    return sanitize(txt)


def sanitize(txt):
    """No rulebook wording, no upstream cross-links (owner/repo#N, github URLs to PRs/issues, #N), no @-pings."""
    txt = re.sub(r"(?i)\b(the|our) rulebook('s)? (says|flags|lists|treats|requires)( that)?", "by the library's conventions,", txt)
    txt = re.sub(r"(?i)(the )?`?REVIEW_RULEBOOK/[\w./-]+`?", "the library's conventions", txt)
    txt = re.sub(r"(?i)\b(the )?rulebook\b", "the library's conventions", txt)
    txt = re.sub(r"https?://github\.com/[\w.-]+/[\w.-]+/(pull|issues)/(\d+)\S*", r"PR \2", txt)
    txt = re.sub(r"\b[\w.-]+/[\w.-]+#(\d+)", r"PR \1", txt)
    txt = re.sub(r"(?<![\w&])#(\d{2,})", r"PR \1", txt)
    return txt.replace("@", "@​")


def replace_old(repo, pr):
    """Delete the inline comments of earlier reviews on the PR and mark their summaries as replaced."""
    me = subprocess.run(["gh", "api", "user", "-q", ".login"], capture_output=True, text=True).stdout.strip()
    revs = json.loads(subprocess.run(["gh", "api", f"repos/{repo}/pulls/{pr}/reviews?per_page=100"],
                                     capture_output=True, text=True, check=True).stdout)
    for rv in revs:
        if rv["user"]["login"] != me:
            continue
        cs = json.loads(subprocess.run(["gh", "api", f"repos/{repo}/pulls/{pr}/reviews/{rv['id']}/comments?per_page=100"],
                                       capture_output=True, text=True, check=True).stdout)
        for c in cs:
            subprocess.run(["gh", "api", "-X", "DELETE", f"repos/{repo}/pulls/comments/{c['id']}"], capture_output=True)
            time.sleep(1.5)  # GitHub's secondary rate limit counts every deletion as content creation
        if not rv.get("body", "").startswith("Replaced"):
            subprocess.run(["gh", "api", "-X", "PUT", f"repos/{repo}/pulls/{pr}/reviews/{rv['id']}", "-f",
                            "body=Replaced by the updated review below."], capture_output=True)
        print(f"cleared review {rv['id']}: {len(cs)} comments")


def main():
    review, patch_file, repo, pr = sys.argv[1:5]
    dry = "--dry-run" in sys.argv
    if "--replace" in sys.argv and not dry:
        replace_old(repo, pr)
    d = json.load(open(review))
    patch = open(patch_file).read()
    lines_in, pmap = parse_patch(patch)
    head = json.loads(subprocess.run(["gh", "pr", "view", pr, "--repo", repo, "--json", "headRefOid"],
                                     capture_output=True, text=True, check=True).stdout)["headRefOid"]
    files = {}
    for f in lines_in:
        if f:
            r = subprocess.run(["gh", "api", f"repos/{repo}/contents/{f}?ref={head}", "-H",
                                "Accept: application/vnd.github.raw"], capture_output=True, text=True)
            files[f] = r.stdout.splitlines() if r.returncode == 0 else []
    comments, general = [], []
    order = {"blocking": 0, "major": 1, "nit": 2}
    for x in sorted(d["issues"], key=lambda x: order.get(str(x.get("severity")).lower(), 3)):
        path, line = place(x, lines_in, pmap, files)
        if path:
            comments.append({"path": path, "line": line, "side": "RIGHT", "body": body_of(x)})
        else:
            general.append("- " + body_of(x).replace("\n\n", " "))
    # one comment per place: near-duplicates (same file, lines within 3, similar wording) are dropped, other asks at
    # the same place are joined into that comment
    def words(s):
        return set(re.findall(r"[a-z_]{4,}", s.lower()))
    merged = []
    for c in comments:
        same = next((m for m in merged if m["path"] == c["path"] and abs(m["line"] - c["line"]) <= 3), None)
        if same is None:
            merged.append(dict(c, parts=[c["body"]]))
            continue
        w = words(c["body"])
        if any(len(w & words(p)) / max(1, len(w | words(p))) > 0.25 for p in same["parts"]):
            continue
        same["parts"].append(c["body"])
    comments = [{"path": m["path"], "line": m["line"], "side": "RIGHT",
                 "body": "\n\n---\n\n".join(m["parts"])} for m in merged]
    body = ("Thanks for the PR! A first pass below; the main themes are reuse via modular, the config shape and the "
            "tests.")
    if general:
        body += "\n\nA few PR-wide points:\n" + "\n".join(general)
    payload = {"commit_id": head, "event": "COMMENT", "body": body, "comments": comments}
    print(f"{len(comments)} inline comments, {len(general)} in the body")
    if dry:
        for c in comments:
            print(f"{c['path']}:{c['line']}  {c['body'][:110]!r}")
        return
    r = subprocess.run(["gh", "api", f"repos/{repo}/pulls/{pr}/reviews", "--input", "-"], input=json.dumps(payload),
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-1500:] + r.stdout[-1500:])
    print(json.loads(r.stdout)["html_url"])


if __name__ == "__main__":
    main()
