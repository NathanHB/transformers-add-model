"""Run the review judge as a pi agent on an open model through HF Inference Providers.

  python reviewer-agent/kimi_judge.py <prompt.md> <repo_snapshot> <answer.json> [--model M] [--sessions DIR]

The prompt comes from `review_judge.py prompt ... --repo <repo_snapshot>`. pi runs in the snapshot with read-only
tools (read, grep, find, ls), no context files, skills, extensions or MCP, and must end with the JSON answer the
prompt asks for. Its session (the full trace) goes to --sessions. The token is read from TOKEN_FILE (default:
.hf_inference_token next to this repo) and passed to pi in the environment only.
"""

import argparse
import json
import os
import re
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASK = ("The attached file is your full task: a pull request diff to review and the instructions. Do exactly what it "
       "says, using your read-only tools on the repository snapshot (your working directory). Your final message must "
       "be the JSON answer only.")


def extract_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    return json.loads(text[text.find("{"):text.rfind("}") + 1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("repo")
    p.add_argument("answer")
    p.add_argument("--model", default="huggingface/moonshotai/Kimi-K3")
    p.add_argument("--sessions")
    p.add_argument("--attempts", type=int, default=4)
    a = p.parse_args()
    token = open(os.environ.get("TOKEN_FILE", os.path.join(ROOT, ".hf_inference_token"))).read().strip()
    cmd = ["pi", "-p", "--no-context-files", "--no-skills", "--no-extensions", "--no-mcp", "--no-prompt-templates",
           "--tools", "read,grep,find,ls", "--model", a.model]
    cmd += ["--session-dir", os.path.abspath(a.sessions)] if a.sessions else ["--no-session"]
    cmd += [f"@{os.path.abspath(a.prompt)}", ASK]
    for attempt in range(a.attempts):
        r = subprocess.run(cmd, cwd=a.repo, capture_output=True, text=True, env=dict(os.environ, HF_TOKEN=token))
        try:
            answer = extract_json(r.stdout)
        except (ValueError, json.JSONDecodeError):
            print(f"attempt {attempt + 1}: no JSON answer (exit {r.returncode}): {r.stdout[-500:]} {r.stderr[-500:]}")
            time.sleep(120 * (attempt + 1))  # connection errors (network drop, provider hiccup): wait before retrying
            continue
        json.dump(answer, open(a.answer, "w"), indent=1)
        print(json.dumps({"issues": len(answer.get("issues", []))}))
        return
    raise SystemExit("judge gave no JSON answer")


if __name__ == "__main__":
    main()
