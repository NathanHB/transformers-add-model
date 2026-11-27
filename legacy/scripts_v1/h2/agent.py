"""Harbor agent: Claude Code running with a Harness² harness tree (codex surface) installed.

  harbor run ... --agent h2.agent:HarnessClaudeCode --ak harness_dir=/abs/tree   (PYTHONPATH=scripts)

The tree is uploaded to /opt/harness, then mapped onto Claude Code:
  AGENTS.md            -> $CLAUDE_CONFIG_DIR/CLAUDE.md (user memory; the repo's own AGENTS.md stays)
  .agents/skills/<n>/  -> $CLAUDE_CONFIG_DIR/skills/<n>/ and <repo>/.agents/skills/<n>/ (the
                          AGENTS.md trigger lines point at the repo-relative path)
  scripts/*.py         -> <repo>/scripts/
  .codex/hooks.json    -> <repo>/.claude/settings.json (it already uses the Claude Code hook schema)
Paths placed in the repo are listed in /opt/harness/FILES so verify.sh leaves them out of the patch.
"""

import shlex
from pathlib import Path

from pydantic import Field

from harbor.agents.installed.claude_code import ClaudeCode, ClaudeCodeOptions

REPO = "/app/transformers"
HARNESS = "/opt/harness"

INSTALL = """\
set -e
H={harness}; R={repo}; C={config}
mkdir -p "$C/skills"; : > "$H/FILES"
if [ -f "$H/AGENTS.md" ]; then cp "$H/AGENTS.md" "$C/CLAUDE.md"; fi
if [ -d "$H/.agents/skills" ]; then
  cp -r "$H/.agents/skills/." "$C/skills/"
  mkdir -p "$R/.agents" && cp -r "$H/.agents/skills" "$R/.agents/" && echo .agents >> "$H/FILES"
fi
for f in "$H"/scripts/*.py; do
  [ -e "$f" ] || continue
  cp "$f" "$R/scripts/" && echo "scripts/$(basename "$f")" >> "$H/FILES"
done
if [ -f "$H/.codex/hooks.json" ]; then
  mkdir -p "$R/.claude" && cp "$H/.codex/hooks.json" "$R/.claude/settings.json" && echo .claude >> "$H/FILES"
fi
"""


class HarnessClaudeCodeOptions(ClaudeCodeOptions):
    harness_dir: str | None = Field(default=None, description="Host path of the harness tree.")


class HarnessClaudeCode(ClaudeCode):
    options_model = HarnessClaudeCodeOptions
    options: HarnessClaudeCodeOptions

    async def run(self, instruction, environment, context):
        if self.options.harness_dir:
            await environment.upload_dir(Path(self.options.harness_dir), HARNESS)
            config = (self.environment_logs_dir / "sessions").as_posix()
            script = INSTALL.format(harness=HARNESS, repo=REPO, config=shlex.quote(config))
            await self.exec_as_agent(environment, command=f"bash -c {shlex.quote(script)}")
        await super().run(instruction, environment, context)
