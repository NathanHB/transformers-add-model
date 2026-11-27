"""Harness² benchmark adapter over envs/: Claude Code executor, codex surface, Harbor rollouts.

The refinement loop only sees the task prompt, the trajectory and the agent's patch
(verifier/agent.patch, saved before the hidden tests are copied in). The hidden-test result
(verifier/details.json) is read only by score(), which harness2 calls after selection.
"""

import json
import os
import re
import subprocess
from pathlib import Path

import leak_check
from harness2.core import tree
from harness2.core.spec import BenchPrompts, BenchSpec, ChannelSpec
from harness2.substrate.codex import CodexSubstrate

ROOT = Path(__file__).resolve().parents[2]
ENVS = ROOT / "envs"
RUNS = ROOT / "runs" / "h2"
HARBOR = os.environ.get("H2_HARBOR", "harbor==0.24.0")
EXEC_MODEL = os.environ.get("H2_EXEC_MODEL", "anthropic/claude-sonnet-5-5")

DOMAINS = {
    "encoder": {"gte", "eurobert", "jina_embeddings_v3"},
    "vision": {"pixio", "slanet", "uvdoc"},
}

BASE_AGENTS_MD = """\
Complete the task in the repository checked out in the current directory (`/app/transformers`).
"""

PROMPTS = BenchPrompts(
    work=(
        "Adding a new model architecture to the huggingface/transformers library from a short "
        "request plus the materials the original contributor had (a Hub checkpoint and its "
        "config, sometimes a paper or reference code). The work product is a repository change: "
        "a modular_<model>.py file built by inheriting from the closest existing models, the "
        "configuration/modeling files generated from it, auto-mapping and package "
        "registrations, a doc page and tests. The repository's existing models, the modular "
        "converter and the repo consistency checks are the available specification."
    ),
    domain_word="model family",
    deliverable_word="repository change",
    inv_levers=(
        "- read the checkpoint's config.json and weight names before writing code, and map every "
        "config field and module to an existing model in the repo\n"
        "- find the closest existing models and inherit from them in the modular file instead of "
        "writing modeling code by hand\n"
        "- regenerate the modeling files with the modular converter after every modular edit, "
        "then run the model's tests and the repo checks named in the request\n"
        "- inspect the final diff for missing registrations, hand-edited generated files and debris"
    ),
    dom_levers=(
        "- encode reusable mechanics for the model family: which existing models to inherit from "
        "for which architectural feature, how config attributes and weight names map to modules, "
        "and which registrations and checks every addition needs\n"
        "- learn conventions from recent model additions in the repository rather than asserting "
        "the library API from memory"
    ),
    yardstick=(
        "Did it read the checkpoint, reuse the closest existing models through the modular file, "
        "generate rather than hand-write the modeling code, register the model everywhere it must "
        "be registered, keep the requested public class names, and run the model tests and repo "
        "checks before finishing?"
    ),
    selection_checks=(
        "Prefer the change that implements the requested architecture faithfully to the "
        "checkpoint, reuses existing models through the modular file, passes the converter and "
        "consistency checks, registers the model completely, includes tests in the repository's "
        "tester style, and contains no hand-edited generated code or debris."
    ),
)


def _public_classes() -> list[str]:
    names = set()
    for m in _picked():
        names.update(json.loads((ENVS / m / "metadata.json").read_text())["public_api"])
    return sorted(names, key=len, reverse=True)


def _picked() -> list[str]:
    return [line.split()[0] for line in open(ROOT / "data" / "picked.txt") if line.strip()]


TARGET_CLASS_DEF = re.compile(r"^\s*class\s+(" + "|".join(map(re.escape, _public_classes())) + r")\b", re.M)


class TmeAdapter:
    def __init__(self, improver_model: str = "claude"):
        self.substrate = CodexSubstrate()
        channel = ChannelSpec("claude_cli", improver_model)
        self.spec = BenchSpec(
            name="tme",
            runs_root=RUNS,
            install_mode="codex_root",
            prompts=PROMPTS,
            channels={"proposer": channel, "selector": channel},
            domain_word="model family",
            allow_subagents=False,
            proposer_deliverables="contents",
        )
        base = RUNS / "base_harness"
        if not tree.is_tree(self.substrate.surface(), base):
            tree.write_tree(self.substrate.surface(), {"AGENTS.md": BASE_AGENTS_MD}, base)

    def tasks(self, split: str = "all") -> list[str]:
        return _picked()

    def domain_of(self, task_id: str) -> str:
        return next((d for d, ms in DOMAINS.items() if task_id in ms), "causal-lm")

    def task_prompt(self, task_id: str) -> str:
        text = (ENVS / task_id / "instruction.md").read_text(encoding="utf-8")
        return text.split("\nGrading:")[0].rstrip() + "\n"

    def task_files(self, task_id: str) -> None:
        return None

    def base_harness(self) -> Path:
        return RUNS / "base_harness"

    def validate_tree(self, harness: tree.Tree) -> None:
        """The improver runs on the host with open internet. Reject a harness that carries a
        target model's implementation, i.e. defines any env's public class."""
        found = sorted({f"{path}: class {m.group(1)}" for path, text in harness.items()
                        for m in TARGET_CLASS_DEF.finditer(text)})
        if found:
            raise ValueError(
                "The harness defines classes of the models these tasks ask the agent to add; the "
                "harness must not carry a target implementation. Remove: " + "; ".join(found[:10]))

    def execute(self, task_id: str, harness_dir: Path | None, run_id: str, *, timeout: int | None = None) -> Path:
        job = re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)[:120]
        jobs_dir = RUNS / "rollouts"
        done = self._trial(jobs_dir / job)
        if done and (done / "verifier" / "details.json").is_file():
            return done  # idempotent by run_id; trials that died before grading are re-run
        harness = Path(harness_dir or self.base_harness()).resolve()
        token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "")
        cmd = [
            "uvx", "--from", HARBOR, "harbor", "run", "--path", str(ENVS), "-i", task_id,
            "--agent", "h2.agent:HarnessClaudeCode", "-m", EXEC_MODEL,
            "--ak", f"harness_dir={harness}", "--ak", "disable_web_search=true",
            "--ae", f"CLAUDE_CODE_OAUTH_TOKEN={token}",
            "--ae", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
            "-k", "1", "--jobs-dir", str(jobs_dir), "--job-name", job, "-y",
        ]
        env = {**os.environ, "PYTHONPATH": str(ROOT / "scripts")}
        (jobs_dir).mkdir(parents=True, exist_ok=True)
        with open(jobs_dir / f"{job}.log", "w") as log:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=timeout or 3 * 3600, check=False)
        trial = self._trial(jobs_dir / job)
        if not trial:
            raise RuntimeError(f"harbor produced no trial for {run_id}; see {jobs_dir / job}.log")
        return trial

    @staticmethod
    def _trial(job_dir: Path) -> Path | None:
        trials = sorted(p for p in job_dir.glob("*__*") if p.is_dir()) if job_dir.is_dir() else []
        return trials[-1] if trials else None

    def delivered(self, run_dir: Path) -> bool:
        return bool(self.deliverable_text(run_dir).strip())

    def trajectory(self, run_dir: Path, *, obs_trunc: int) -> str:
        """ATIF trajectory -> harness2's [THOUGHT]/[ACTION]/[OBSERVATION] grammar."""
        path = Path(run_dir) / "agent" / "trajectory.json"
        if not path.is_file():
            return "(no trajectory)"
        clip = lambda s, n: s if len(s) <= n else s[:n] + f"... [{len(s) - n} chars clipped]"
        lines = []
        for step in json.loads(path.read_text(encoding="utf-8")).get("steps", []):
            if step.get("source") != "agent":
                continue
            for tag, key in (("THOUGHT", "reasoning_content"), ("MESSAGE", "message")):
                if isinstance(step.get(key), str) and step[key].strip():
                    lines.append(f"[{tag}] {clip(step[key].strip(), obs_trunc)}")
            for call in step.get("tool_calls") or []:
                args = json.dumps(call.get("arguments"), ensure_ascii=False, default=str)
                lines.append(f"[ACTION] {call.get('function_name', 'tool')}({clip(args, 2000)})")
            for res in (step.get("observation") or {}).get("results") or []:
                content = res.get("content")
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False, default=str)
                lines.append(f"[OBSERVATION] {clip(content, obs_trunc)}")
        return "\n".join(lines) or "(no parseable steps in trajectory)"

    def deliverable_text(self, run_dir: Path) -> str:
        path = Path(run_dir) / "verifier" / "agent.patch"
        return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""

    def deliverable_files(self, run_dir: Path) -> dict[str, str]:
        return {"agent.patch": self.deliverable_text(run_dir)}

    def score(self, run_dir: Path, task_id: str) -> dict | None:
        path = Path(run_dir) / "verifier" / "details.json"
        if not path.is_file():
            return None
        d = json.loads(path.read_text(encoding="utf-8"))
        checks = {c["name"]: c["ok"] for c in d["checks"]}
        # Re-run the leak check here from the agent's actions, so trials graded by an older
        # verifier (which grepped harness text too) are scored the same way as new ones.
        if "no_upstream_leak" in checks:
            merge = json.loads((ENVS / task_id / "metadata.json").read_text())["merge_commit"]
            leaks = leak_check.hits(str(Path(run_dir) / "agent"), task_id, merge)
            checks["no_upstream_leak"] = not leaks
        n_passed = sum(checks.values())
        return {"n_passed": n_passed, "n_criteria": len(checks), "all_pass": n_passed == len(checks),
                "tests": d.get("tests"), "checks": checks}
