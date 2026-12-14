"""pi with the self-review tools: harbor's pi agent plus a pi extension (self_review.ts) that the harness adds.

The tasks stay the same for every agent; this agent adds the tools at run time:

  harbor run --path tasks --agent-import-path pi_sr:PiSelfReview --ak tasks_dir=tasks -m <provider/model> ...

Before pi starts, it finds the trial's task folder (harbor gives agents the instruction, not the task folder: the
task is the one whose instruction.md is the instruction), builds the per-task data from that task's tests/ (the
same files the grader uses) and uploads to /opt/harness in the sandbox:
  self_review.ts    the pi extension (tools `self_review` and `parity`, one system-prompt step)
  manifest.json     {model, parity}
  self_review/      the checker (from tools_dir) + graded/ (env.json, config.json, fidelity/auto-mapping checks)
  config.json       the released config.json
  parity/           only for originals that run as plain Hub remote code: parity.sh + the grader's grade.py (and, for
                    a vision-language env, grade_mm.py, mm_inputs.py and the remote adapter shipped with the original)
It lists /app/original in the sandbox (for the parity rule), then prebuilds the existing-classes index (~30 s) and
runs pi with `--extension /opt/harness/self_review.ts`.
"""

import json
import os
import shlex
import shutil
import tempfile
from pathlib import Path

from pydantic import Field

from harbor.agents.installed.pi import Pi, PiOptions

HERE = Path(__file__).resolve().parent
REMOTE = "/opt/harness"
PREBUILD = ("import sys; sys.path.insert(0, sys.argv[1]); from common import Context; from parents import load_index; "
            "load_index(Context(repo='/app/transformers', model=sys.argv[2], config=None))")
GRADED_KEYS = ("model", "modular", "own_utils", "allowed_mapping_changes", "repo_checks", "checkpoint")


class PiSelfReviewOptions(PiOptions):
    tasks_dir: str = Field(default=os.environ.get("TASKS_DIR", "/work/tasks"),
                           description="Folder holding the task folders of this run (harbor run --path).")
    tools_dir: str = Field(default=os.environ.get("SELF_REVIEW_TOOLS", str(next(
        (d for d in (HERE / "tools", HERE.parent / "task-template" / "tools") if d.is_dir()), HERE / "tools"))),
                           description="Folder holding the self_review/ and parity/ sources.")


def find_task(tasks_dir: str | Path, instruction: str) -> Path:
    """The task folder whose instruction.md is this instruction: in tasks_dir (a local `harbor run --path`), or in
    Harbor's task cache (`harbor run --repo ...` downloads each task to ~/.cache/harbor/tasks/<id>/<task>/)."""
    from harbor.constants import TASK_CACHE_DIR

    want = instruction.strip()
    roots = [Path(tasks_dir)] + (sorted(p for p in Path(TASK_CACHE_DIR).iterdir() if p.is_dir())
                                 if Path(TASK_CACHE_DIR).is_dir() else [])
    for root in roots:
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            f = d / "instruction.md"
            if f.is_file() and f.read_text().strip() == want:
                return d
    raise RuntimeError(f"pi-sr: no task in {tasks_dir} or Harbor's task cache has this instruction")


def stage(task: Path, tools: Path, out: Path, originals: list[str]) -> dict:
    """Write the harness files for `task` into `out` (uploaded as /opt/harness). `originals`: the entries of
    /app/original in the sandbox (job.sh strips environment/ on the host: the images hold the original). Returns the
    manifest."""
    tests = task / "tests"
    env = json.loads((tests / "env.json").read_text())
    ignore = shutil.ignore_patterns("__pycache__", ".cache", "tests", "graded")
    shutil.copytree(tools / "self_review", out / "self_review", ignore=ignore)
    graded = out / "self_review" / "graded"
    graded.mkdir()
    (graded / "env.json").write_text(json.dumps({k: env[k] for k in GRADED_KEYS}, indent=1) + "\n")
    for f in ("config.json", "fidelity_check.py", "auto_mappings_check.py"):
        shutil.copy(tests / f, graded / f)
    shutil.copy(tests / "config.json", out / "config.json")

    # Parity: as in the task builds, only for originals that run as plain remote code: a Hub original with nothing
    # added next to it (no CPU kernels or runner), i.e. /app/original holds the original's folder alone. A
    # vision-language env (env.json `equivalence`, kind generation) may ship one file next to it, the adapter that
    # calls the remote code the way transformers calls the model (`equivalence.remote_adapter`, via original.extra);
    # its parity also needs grade_mm.py, mm_inputs.py and the `equivalence` section.
    eq = env.get("equivalence")
    adapter = (eq or {}).get("remote_adapter")
    plain = [o for o in originals if o != adapter]
    parity = len(plain) == 1 and (adapter is None or adapter in originals) \
        and "Hub repo `" in (task / "instruction.md").read_text()
    if parity:
        p = out / "parity"
        p.mkdir()
        if eq is None:
            shutil.copy(tools / "parity" / "parity.sh", p)
        else:  # parity.sh also prints the generation kind's image-feature gate and the weight search's log
            text = (tools / "parity" / "parity.sh").read_text()
            keys = 'for k in ("logprobs", "logprobs_padded", '
            assert text.count(keys) == 1, "parity.sh: report keys line not found"
            (p / "parity.sh").write_text(text.replace(keys, keys + '"image_features", "refine", '))
        mm = ("grade_mm.py", "mm_inputs.py") if eq is not None else ()
        for f in ("grade.py", "equivalence.py", "model_debugging_utils.py", "tiny_config.json", *mm):
            shutil.copy(tests / f, p / f)
        penv = {"original": f"/app/original/{plain[0]}"}
        if eq is not None:  # grade.py reads `equivalence` from the env.json next to the tiny config
            penv["equivalence"] = eq
        if "tolerance" in env:  # the env's log-prob tolerance (equivalence.tolerance reads it from here too)
            penv["tolerance"] = env["tolerance"]
        (p / "env.json").write_text(json.dumps(penv) + "\n")

    manifest = {"model": env["model"], "parity": parity}
    (out / "manifest.json").write_text(json.dumps(manifest) + "\n")
    shutil.copy(HERE / "self_review.ts", out / "self_review.ts")
    return manifest


class PiSelfReview(Pi):
    options_model = PiSelfReviewOptions
    options: PiSelfReviewOptions

    @staticmethod
    def name() -> str:
        return "pi-sr"

    def build_cli_flags(self) -> str:
        return f"{super().build_cli_flags()} --extension {REMOTE}/self_review.ts".strip()

    async def run(self, instruction, environment, context) -> None:
        task = find_task(self.options.tasks_dir, self.render_instruction(instruction))
        ls = await self.exec_as_root(environment, command="ls -1 /app/original")
        originals = sorted(x for x in (ls.stdout or "").split() if x)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = stage(task, Path(self.options.tools_dir), Path(tmp), originals)
            await self.exec_as_root(environment, command=f"rm -rf {REMOTE} && mkdir -p {REMOTE}")
            await environment.upload_dir(tmp, REMOTE)
        await self.exec_as_root(environment, command=f"chmod -R a+rwX {REMOTE}")
        # Prebuild the existing-classes index (~30 s), so the tool's first `parents` call takes seconds. Call
        # load_index directly: `self_review parents` returns early while the model has no modeling file yet.
        model = shlex.quote(manifest["model"])
        await self.exec_as_agent(
            environment,
            command=f"cd /app/transformers && python -c {shlex.quote(PREBUILD)} {REMOTE}/self_review {model} "
                    "> /dev/null 2>&1 || true")
        await super().run(instruction, environment, context)
