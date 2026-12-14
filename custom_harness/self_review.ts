// pi extension: the self-review tools, added by the harness (not the task).
//
// The harness (pi_sr.py) uploads, next to this file: manifest.json ({model, parity}), self_review/ (the checker
// with its graded data), config.json (the released config) and, when the original runs as plain remote code,
// parity/. This file registers `self_review` (and `parity`) as pi tools and adds one step to the system prompt.
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { Type } from "typebox";

const HERE = process.env.PI_SELF_REVIEW_DIR || dirname(fileURLToPath(import.meta.url));
const M = JSON.parse(readFileSync(join(HERE, "manifest.json"), "utf8")) as { model: string; parity: boolean };
const REPO = process.env.PI_SELF_REVIEW_REPO || "/app/transformers";
const MAX_CHARS = 40_000;
const SECTIONS = ["all", "scope", "config", "parents", "checks"] as const;

const STEP = `## Self-review tools

Before you finish, call the \`self_review\` tool and address what it reports: it checks what transformers maintainers
ask for most in review (reusing existing classes, a canonical config without dead fields or unreleased branches, and
what your patch changes outside the model) and runs the graded repo checks the way the grader does. Fix each finding,
or say in your final report why it doesn't apply. Its findings are suggestions, not the grade, and none of them is
worth breaking the match with the original: re-run your comparison after each change. The full run (section \`all\`)
takes several minutes because its last section runs the graded repo checks; sections \`scope\`, \`config\`,
\`parents\` take seconds each. \`make check-repo\` and \`utils/check_modular_conversion.py\` without \`--files\` also take
minutes; one killed by a timeout leaves \`*_temp_pattern__.py\` files in other models, so delete those.${
  M.parity
    ? `

The \`parity\` tool compares your model with the original exactly the way the grader does (batch and left-padded
log-probabilities, generation with and without the cache, tolerance included). Call it after every change,
refactors for review findings included, and before you finish: it must report PARITY OK.`
    : ""
}`;

function clip(text: string, name: string): string {
  if (text.length <= MAX_CHARS) return text;
  const dir = mkdtempSync(join(tmpdir(), `${name}-`));
  const path = join(dir, "output.txt");
  writeFileSync(path, text, "utf8");
  return `${text.slice(0, MAX_CHARS)}\n\n[output truncated: the full output is in ${path}]`;
}

async function run(pi: any, cmd: string, args: string[], signal: AbortSignal | undefined, minutes: number, name: string) {
  const r = await pi.exec(cmd, args, { signal, timeout: minutes * 60_000, cwd: REPO });
  let text = [r.stdout, r.stderr].filter((s: string) => s && s.trim()).join("\n");
  if (r.killed) text += `\n[${name} stopped after ${minutes} minutes]`;
  return { text: clip(text || `(${name}: no output, exit code ${r.code})`, name), code: r.code };
}

export default function (pi: any) {
  pi.registerTool({
    name: "self_review",
    label: "self review",
    description:
      `Review your ${M.model} patch the way transformers maintainers do and run the graded repo checks. Returns ` +
      "located findings, each with what to do. section: all (default, several minutes), or one of scope, config, " +
      "parents (seconds each), checks (the graded repo checks, minutes).",
    parameters: Type.Object({
      section: Type.Optional(Type.Union(SECTIONS.map((s) => Type.Literal(s)), { description: "default: all" })),
    }),
    async execute(_id: string, params: { section?: string }, signal: AbortSignal | undefined) {
      const args = [join(HERE, "self_review"), M.model, params.section || "all", "--repo", REPO,
                    "--config", join(HERE, "config.json")];
      const r = await run(pi, "python", args, signal, 30, "self_review");
      return { content: [{ type: "text", text: r.text }], details: undefined };
    },
  });

  if (M.parity) {
    pi.registerTool({
      name: "parity",
      label: "parity",
      description:
        "Compare your model with the original exactly as the grader does (log-probabilities on a batch and a " +
        "left-padded batch, greedy generation with and without the cache, on a tiny config with random weights). " +
        "Reports PARITY OK or what disagrees.",
      parameters: Type.Object({}),
      async execute(_id: string, _params: object, signal: AbortSignal | undefined) {
        const r = await run(pi, "bash", [join(HERE, "parity", "parity.sh")], signal, 20, "parity");
        return { content: [{ type: "text", text: r.text }], details: undefined };
      },
    });
  }

  pi.on("before_agent_start", (event: any) => ({ systemPrompt: `${event.systemPrompt}\n\n${STEP}` }));
}
