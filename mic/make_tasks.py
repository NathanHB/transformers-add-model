"""Variant tasks graded MIC-style on the vendor's checkpoint format: .cache/mic-tasks/<m> from tasks/<m>.

  python3 mic/make_tasks.py [<env> ...]      (default: nanochat olmo_1124 hrm_text blt xlstm)

Each variant is the built task with:
  - tests/mic/: check.py, compare.py, common.py, mic_verify.sh and the fixtures fx/<kind>/{native, native-st,
    config.json, ref.pt} (.cache/mic-fx/<m>-native-<kind>; hrm_text: its Hub-format fixture, which is the vendor's)
  - tests/verify.sh: the equivalence step runs tests/mic/mic_verify.sh instead of grade.py (same step name)
  - instruction.md: the shared template's API bullet and grading paragraph rewritten for MIC (the env paragraph is
    the minimal one already in tasks/<m>)
The original tasks/ are not touched.
"""
import json
import os
import re
import shutil
import sys

R = "/Users/nathan_habib/repos/transformers-add-model"
OUT = os.environ.get("MIC_TASKS_OUT", os.path.join(R, ".cache", "mic-tasks"))
FX = os.path.join(R, ".cache", "mic-fx")
ENVS = sys.argv[1:] or ["nanochat", "olmo_1124", "hrm_text", "blt", "xlstm", "glm", "lfm2", "youtu", "ernie4_5_moe",
                        "deepseek_v2", "axk1", "hyperclovax", "lfm3", "hunyuan_v1_moe", "nemotron_h"]

API_OLD = re.compile(r"- Minimal user API: `AutoConfig` / `AutoModelForCausalLM` / `from_pretrained` on the released\n"
                     r"  checkpoint must just work, with the checkpoint's own config.json and weight names \(use the\n"
                     r"  conversion mapping, not a conversion script, when the layout you choose differs\)\.\n")
API_NEW = ("- Minimal user API: `AutoConfig` / `AutoModelForCausalLM` / `from_pretrained` must just work on the\n"
           "  checkpoint described above, after your conversion: a script\n"
           "  `src/transformers/models/{m}/convert_*.py --input_dir <checkpoint dir> --output_dir <dir>`, or a\n"
           "  conversion mapping that `from_pretrained` applies. Weight names and layout are yours.\n")
GRADING_OLD = re.compile(r"Grading: your model is built from a shrunk version.*?Weights are matched by name and\nshape, so "
                         r"internal naming is yours\. ", re.S)
GRADING_NEW = ("Grading: a shrunk checkpoint in the format of the checkpoint named above (random and trained weights) is\n"
               "converted with your script, or loaded through your conversion mapping, and loaded with `from_pretrained`; it\n"
               "must give the reference implementation's log-probabilities (left padding included) and greedy generations,\n"
               "with and without the cache. A missing, unexpected or mismatched weight fails. Where the original hard-codes a\n"
               "lower precision than the model's dtype (bfloat16 tables or buffers, say), use float32. Your script must also\n"
               "run on a checkpoint folder that holds only the config files (no weights), writing just your config: the\n"
               "full-size model built from it must have the checkpoint's parameter count.\n")
# The private config (the merged implementation's) is the grader's, never shown: the agent's config is its own.
CONFIG_BLOCK = re.compile(r"The released checkpoint's `config\.json`:\n\n```json\n.*?\n```\n\n", re.S)
FOR_MODEL = re.compile(r"- `AutoConfig\.for_model\(\"\w+\", \*\*config\)` with the config\.json above, unchanged, must work, and so\n"
                       r"  must building `\w+` from it \(on the `meta` device: it doesn't allocate the weights\)\.\n")
SAME_STRUCT = ("same structure as the config.json above, small sizes", "same structure as the released config, small sizes")
ALSO_OLD = ("Also graded: the repo checks, the real config.json through the public\nAPI (the checkpoint's parameter count), "
            "existing models' tests, and the leak check.")
ALSO_NEW = "Also graded: the repo checks, existing models' tests, and the leak check."

# agents keep the original's config fields next to their renamed versions (config_attributes fails: stored, never read)
RENAMED = ("- Don't store config fields you renamed or converted (the original's name next to yours): the config keeps\n"
           "  only what the model uses.\n")


def trim(s, m):
    """The user's trimmed layout: no "## Requirements" heading and no modular / registration how-to bullets (the
    remaining bullets continue the tenets list: shared code, tests, repo checks, then padding), `make check-repo`
    without the list of checks, and "the original in the repo linked above"."""
    s, n1 = re.subn(r"\n\n## Requirements\n\n- Write `src/transformers/models/\w+/modular_\w+\.py`.*?\n- Register it like the "
                    r"existing models:.*?`docs/source/en/_toctree\.yml`\.\n", "\n", s, flags=re.S)
    pad = re.search(r"- Padding works the way it does in every transformers model.*?\n(?=- )", s, re.S)
    s = s[:pad.start()] + s[pad.end():]
    s, n2 = re.subn(r"- The repo checks must pass: `make check-repo` \(it runs ruff.*?or run the one fixer you need\.\n",
                    lambda _: "- The repo checks must pass: `make check-repo`.\n" + RENAMED + pad.group(0), s, flags=re.S)
    s, n3 = re.subn(r"You have the original running here, so", "You have the original in the repo linked above, so", s)
    assert (n1, n2, n3) == (1, 1, 1), (m, n1, n2, n3)
    return re.sub(r"\n{3,}", "\n\n", s)



def era(s, m):
    """The prompt names the APIs of today's transformers; rewrite each clause whose API doesn't exist at the task's
    starting commit (the PR's parent), so the agent isn't sent after code it can't find: the attention registry,
    masking_utils (and its mask builders), apply_mask_to_padding_states, LFM2 as an example, and `make check-repo`
    (older repos: `make repo-consistency` + `make quality`; the grader runs the same utils/ checks either way)."""
    import subprocess

    parent = json.load(open(os.path.join(R, "models", f"{m}.json")))["parent"]
    git = ["git", "-C", os.path.join(R, ".cache", "transformers")]

    def has_path(path):
        return subprocess.run(git + ["cat-file", "-e", f"{parent}:{path}"], capture_output=True).returncode == 0

    def has_text(text):
        return bool(subprocess.run(git + ["grep", "-l", text, parent, "--", "src/transformers"],
                                   capture_output=True, text=True).stdout.strip())

    def sub(pattern, repl):
        nonlocal s
        rx = r"\s+".join(re.escape(w) for w in pattern.split())  # the prompt is wrapped: any whitespace between words
        s, n = re.subn(rx, repl, s)
        assert n == 1, (m, pattern[:50], n)

    if not has_text("ALL_ATTENTION_FUNCTIONS"):
        sub("attention goes through `ALL_ATTENTION_FUNCTIONS` with an `eager_attention_forward` fallback; ", "")
    if not has_path("src/transformers/masking_utils.py"):
        sub("masks come from `masking_utils`; ", "")
        sub("the model turns `attention_mask` into attention masks with `masking_utils` (`create_causal_mask`, "
            "`create_sliding_window_causal_mask`, ...), and those masks only mask attention scores.",
            "the model turns `attention_mask` into a 4-D attention mask the way the library's\n  existing decoders "
            "do, and that mask only masks attention scores.")
    if not has_text("apply_mask_to_padding_states"):
        sub(" (`apply_mask_to_padding_states`)", "")
    if not has_path("src/transformers/models/lfm2/__init__.py"):
        sub("the library's Mamba and LFM2 models", "the library's Mamba models")
    makefile = subprocess.run(git + ["show", f"{parent}:Makefile"], capture_output=True, text=True).stdout
    if not re.search(r"(?m)^check-repo:", makefile):
        sub("`make check-repo`.", "`make repo-consistency` and `make quality`.")
    s = re.sub(r"(?<=\S)  +", " ", s)  # spaces left by a removed clause (not indentation)
    return re.sub(r" +,", ",", s)

def fixture_dirs(m):
    if m == "hrm_text":  # the vendor's format is the Hub safetensors (made by the repo's own conversion/convert_to_hf.py)
        out = {}
        for k in ("random", "overfit"):
            d = os.path.join(FX, f"hrm_text-vendor-{k}")
            shutil.rmtree(d, ignore_errors=True)
            for sub in ("native", "native-st"):
                shutil.copytree(os.path.join(FX, f"hrm_text-{k}"), os.path.join(d, sub),
                                ignore=shutil.ignore_patterns("fixture_info.json"))
            shutil.copy(os.path.join(FX, f"hrm_text-{k}", "config.json"), os.path.join(d, "config.json"))
            shutil.copy(os.path.join(R, ".cache", "mic-out", f"hrm_text-{k}-ref.pt"), os.path.join(d, "ref.pt"))
            out[k] = d
        return out
    return {k: os.path.join(FX, f"{m}-native-{k}") for k in ("random", "overfit")
            if os.path.isfile(os.path.join(FX, f"{m}-native-{k}", "ref.pt"))}


def make(m):
    dst = os.path.join(OUT, m)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(os.path.join(R, "tasks", m), dst, ignore=shutil.ignore_patterns("__pycache__"))
    # solution/: the oracle is the merged PR; transformer_models_fixes/<m>.patch, when there is one, fixes where the PR
    # disagrees with the original (applied after it, as build.py does for models/<m>.json reference_fix)
    fix = os.path.join(R, "transformer_models_fixes", f"{m}.patch")
    if os.path.isfile(fix):
        shutil.copy(fix, os.path.join(dst, "solution", "mic_reference_fix.patch"))
        with open(os.path.join(dst, "solution", "solve.sh"), "a") as f:
            f.write('git apply "$(dirname "$0")/mic_reference_fix.patch"\n')
    t = os.path.join(dst, "tests")
    mic = os.path.join(t, "mic")
    os.makedirs(os.path.join(mic, "fx"))
    for f in ("check.py", "compare.py", "common.py", "mic_verify.sh", "fidelity_mic.py"):
        shutil.copy(os.path.join(R, "mic", f), mic)
    shutil.copytree(os.path.join(FX, f"{m}-release"), os.path.join(mic, "release"))  # mic/release.py
    fxs = fixture_dirs(m)
    assert fxs, f"{m}: no fixture"
    for k, d in fxs.items():
        q = os.path.join(mic, "fx", k)
        os.makedirs(q)
        shutil.copytree(os.path.join(d, "native"), os.path.join(q, "native"))
        for f in ("config.json", "ref.pt"):
            shutil.copy(os.path.join(d, f), q)
    # verify.sh: the equivalence step runs MIC (same step name, so the reward is computed as before)
    v = open(os.path.join(t, "verify.sh")).read()
    i = v.index("equivalence() {")
    j = v.index("\n}\n", i) + 3
    v = v[:i] + ('equivalence() {  # MIC-style: the vendor\'s checkpoint format, converted by the agent (tests/mic)\n'
                 '  REPO="$REPO" LOGS="$LOGS" PY="$PY" budget "${EQ_CHECK_BUDGET:-1500}" bash "$HERE/mic/mic_verify.sh"\n'
                 '}\n') + v[j:]
    fid = 'run fidelity "$PY" "$HERE/fidelity_check.py" "$HERE"'
    assert fid in v, m
    v = v.replace(fid, 'run fidelity "$PY" "$HERE/mic/fidelity_mic.py" "$HERE"  # MIC: the release config, converted by the agent')
    open(os.path.join(t, "verify.sh"), "w").write(v)
    # instruction.md (the env paragraph from models/<m>.json "mic_prompt" when there is one)
    s = open(os.path.join(dst, "instruction.md")).read()
    text = json.load(open(os.path.join(R, "models", f"{m}.json"))).get("mic_prompt")
    specific = None
    if text:
        # models/<m>.json "mic_prompt": the env paragraph, then optionally "## Model specific" (the env's own rules),
        # which goes after the general conventions, right before "## Check it against the original"
        text = text.strip()
        para, _, specific = text.partition("\n## Model specific")
        s, n0 = re.subn(r"(?m)^The original implementation, in .*$", lambda _: para.strip(), s, count=1)
        assert n0 == 1, (m, "env paragraph")
    s, n1 = API_OLD.subn(API_NEW.format(m=m), s)
    s, n2 = GRADING_OLD.subn(GRADING_NEW, s)
    assert n1 == 1 and n2 == 1, (m, n1, n2)
    s, n3 = CONFIG_BLOCK.subn("", s)
    s, n4 = FOR_MODEL.subn("", s)
    assert n3 == 1 and n4 == 1 and SAME_STRUCT[0] in s and ALSO_OLD in s, (m, n3, n4)
    s = s.replace(*SAME_STRUCT).replace(ALSO_OLD, ALSO_NEW)
    assert "config.json above" not in s, m
    s = era(trim(s, m), m)
    if specific and specific.strip():
        assert s.count("## Check it against the original") == 1, m
        s = s.replace("## Check it against the original", "## Model specific\n\n" + specific.strip() + "\n\n## Check it against the original")
    open(os.path.join(dst, "instruction.md"), "w").write(s)
    size = sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(mic) for f in fs)
    print(f"{m}: {dst} (fixtures {sorted(fxs)}, tests/mic {size / 1e6:.1f} MB)")


if __name__ == "__main__":
    for m in ENVS:
        make(m)
