"""Shared helpers: the repository, the starting commit, and findings."""

import json
import os
import subprocess
from dataclasses import asdict, dataclass, field


@dataclass
class Finding:
    tool: str
    kind: str  # short slug, e.g. "other_model_changed"
    where: str  # file[:line]
    what: str  # the fact
    suggest: str = ""  # what to do
    detail: str = ""  # e.g. a diff
    extra: dict = field(default_factory=dict)


@dataclass
class Context:
    repo: str
    model: str
    config: str | None  # the released config.json, if available
    base_override: str | None = None  # the starting commit, if not the repository's first commit

    def git(self, *args):
        return subprocess.run(["git", "-C", self.repo, *args], capture_output=True, text=True).stdout

    @property
    def base(self):
        """The starting commit: the repository's first commit (task images have no history before it)."""
        if not hasattr(self, "_base"):
            self._base = self.base_override or self.git("rev-list", "--max-parents=0", "HEAD").split()[-1]
        return self._base

    def changed_files(self):
        """Files that differ from the starting commit, committed or not, including untracked ones."""
        out = set(self.git("diff", "--name-only", self.base).split())
        out |= set(self.git("ls-files", "--others", "--exclude-standard").split())
        return sorted(out)

    def at_base(self, path):
        """Contents of `path` at the starting commit, or None if it didn't exist."""
        r = subprocess.run(["git", "-C", self.repo, "show", f"{self.base}:{path}"], capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None

    def read(self, path):
        full = os.path.join(self.repo, path)
        return open(full, errors="replace").read() if os.path.isfile(full) else None

    @property
    def model_dir(self):
        return f"src/transformers/models/{self.model}"

    def released_config(self):
        return json.load(open(self.config)) if self.config and os.path.isfile(self.config) else None


def render(findings, as_json=False):
    if as_json:
        return json.dumps([asdict(f) for f in findings], indent=1)
    if not findings:
        return "No findings."
    out, by_tool = [], {}
    for f in findings:
        by_tool.setdefault(f.tool, []).append(f)
    titles = {"checks": "checks: FAIL GRADING as is (fix these first)"}
    for tool, fs in by_tool.items():
        out.append(f"## {titles.get(tool, tool + ': suggestions')} ({len(fs)})\n")
        for f in fs:
            out.append(f"- [ ] **{f.kind}** `{f.where}`: {f.what}")
            if f.suggest:
                out.append(f"  - do: {f.suggest}")
            if f.detail:
                out.append("    ```\n" + "\n".join("    " + line for line in f.detail.splitlines()) + "\n    ```")
        out.append("")
    return "\n".join(out)
