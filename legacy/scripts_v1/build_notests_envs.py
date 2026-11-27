"""No-tests variant: like the paper variant, but the agent writes the tests itself.

  python3 scripts/build_notests_envs.py <model> ...   -> envs_notests/<model>

Built from envs_paper/<model>: the paper, no Hub checkpoints (forbidden.txt), the held-out parameter
count. The given tests are dropped, and so are the base variant's behaviour notes (they restate the
hidden tests). What a contributor would have instead: the public class names and the key names of
the released checkpoint's config.json (no values), plus the few config argument names the hidden
tests pass that the checkpoint config doesn't have (they can't be guessed). Grading is the base one:
the contributor's tests replace the agent's, plus repo checks, held-out count and leak check.
The agent's own tests are then run on its code and on the merged code (details.json
"agent_tests", not part of the reward).
"""

import ast
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def added_files(patch: str) -> dict[str, str]:
    """New files in a unified diff -> their content."""
    out, cur, new = {}, None, False
    for line in patch.splitlines():
        if line.startswith("diff --git"):
            cur, new = None, False
        elif line.startswith("new file mode"):
            new = True
        elif line.startswith("+++ "):
            cur = line[6:] if new and line.startswith("+++ b/") else None
            if cur:
                out[cur] = []
        elif cur and line.startswith("+"):
            out[cur].append(line[1:])
    return {k: "\n".join(v) for k, v in out.items()}


def config_args(src: str) -> dict[str, list[str]]:
    """Config class -> its argument names (__init__ parameters, or dataclass-style annotated fields)."""
    out = {}
    for node in ast.parse(src).body:
        if not (isinstance(node, ast.ClassDef) and node.name.endswith("Config")):
            continue
        init = next((n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if init:
            names = [a.arg for a in init.args.args + init.args.kwonlyargs if a.arg != "self"]
        else:
            names = [n.target.id for n in node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)]
        out[node.name] = [n for n in names if not n.startswith("_") and n not in ("model_type", "base_config_key")]
    return out


# config.json keys that every PretrainedConfig has or that only describe the file.
GENERIC = {"architectures", "auto_map", "model_type", "quantization_config", "torch_dtype", "dtype",
           "transformers_version", "_name_or_path", "id2label", "label2id", "output_attentions",
           "output_hidden_states", "return_dict", "problem_type", "chunk_size_feed_forward",
           "is_encoder_decoder", "use_return_dict", "pruned_heads", "tf_legacy_loss", "torchscript"}


def checkpoint_keys(cfg: dict) -> dict[str, list[str]]:
    """"" (top level) and each nested *_config -> its key names."""
    out = {"": [k for k in cfg if k not in GENERIC]}
    for k, v in cfg.items():
        if isinstance(v, dict) and k.endswith("_config") and k not in GENERIC:
            out[k] = [x for x in v if x not in GENERIC]
    return out


def test_only_args(configs: dict[str, list[str]], keys: dict[str, list[str]], hidden: str) -> list[str]:
    """Config arguments the hidden tests pass by name that the checkpoint config doesn't have."""
    have = {k for ks in keys.values() for k in ks} | set(keys)
    return sorted({a for args in configs.values() for a in args
                   if a not in have and re.search(rf"\b{a}\s*=", hidden)})


def build(m: str):
    src, out = os.path.join(ROOT, "envs_paper", m), os.path.join(ROOT, "envs_notests", m)
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(src, out)
    meta = json.load(open(f"{out}/metadata.json"))
    models = meta.get("models") or [m]
    shutil.rmtree(f"{out}/environment/tests")
    os.remove(f"{out}/tests/VISIBLE_TESTS")
    df = open(f"{out}/environment/Dockerfile").read().replace("COPY tests/ /app/transformers/tests/\n", "")
    open(f"{out}/environment/Dockerfile", "w").write(df)

    files = added_files(open(f"{out}/solution/oracle.patch").read())
    configs = {}
    for name, content in files.items():
        if re.search(r"models/[^/]+/configuration_[^/]+\.py$", name):
            configs.update(config_args(content))
    if not configs:
        sys.exit(f"{m}: no configuration file in the merged patch")
    # Graded by output equivalence (data/equivalence/<m>/): the grader only goes through the model_type,
    # the config class and the checkpoint's architecture class, so that is all the API there is to agree
    # on. Otherwise the contributor's tests are graded and import every public name.
    equiv = os.path.isdir(os.path.join(ROOT, "data", "equivalence", m))
    ck = f"{out}/tests/checkpoint/config.json"
    if equiv:
        ckcfg = json.load(open(ck))
        api = ", ".join(f"`{c}`" for c in [*configs, ckcfg["architectures"][0]])
        api_intro = (f"Public API (the grader loads your model through these, with `model_type = \"{ckcfg['model_type']}\"`;\n"
                     "the config class must accept the checkpoint's config.json):")
    else:
        api = ", ".join(f"`{c}`" for c in meta["public_api"])
        api_intro = ("Public API, agreed with the maintainers in advance (the hidden tests import these names; the config\n"
                     "class must accept the checkpoint's config.json):")
    hidden = "".join(open(os.path.join(d, f)).read() for d, _, fs in os.walk(f"{out}/tests/hidden")
                     for f in fs if f.endswith(".py"))
    if os.path.isfile(ck):
        keys = checkpoint_keys(json.load(open(ck)))
        fmt = lambda ks: ", ".join(f"`{k}`" for k in ks)
        if equiv:
            # The values are shown: a contributor has the config.json. Only the parameter count stays held out.
            shown = {k: v for k, v in json.load(open(ck)).items()
                     if k not in ("architectures", "auto_map", "quantization_config", "transformers_version", "torch_dtype")}
            body = json.dumps(shown, indent=2)
            body = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda g: "[" + re.sub(r",\s+", ", ", g.group(1)) + "]", body)
            cfg = "- The released checkpoint's `config.json`:\n\n```json\n" + body + "\n```"
        else:
            cfg = "- The released checkpoint's `config.json` (values held out) has these keys: " + fmt(keys[""]) + "."
            cfg += "".join(f"\n  - `{k}`: {fmt(ks)}" for k, ks in keys.items() if k)
        extra = [] if equiv else test_only_args(configs, keys, hidden)
        if extra:
            cfg += f"\n- The tests also build configs with these arguments: {fmt(extra)}."
    else:
        cfg = "- Config arguments:\n" + "\n".join(f"  - `{c}`: {', '.join(f'`{a}`' for a in args)}"
                                               for c, args in configs.items())
    paths = lambda f: ", ".join(f.format(x) for x in models)
    instr = open(f"{src}/instruction.md").read()
    paper = re.search(r"Paper:\n(.*?)\n\n", instr, re.S).group(1)
    # Curated papers (data/papers_curated.json, text from scripts/fetch_papers.py) ship in the env as
    # paper/ at the repo root, so reading them needs no network; they replace the Hub-tag list.
    curated = json.load(open(os.path.join(ROOT, "data", "papers_curated.json")))
    texts = os.path.join(ROOT, "data", "paper_text", m)
    paper_note = ""
    if m in curated:
        shutil.rmtree(f"{out}/environment/paper", ignore_errors=True)
        lines = []
        for entry in curated[m]:
            name = (entry.get("arxiv") or re.sub(r"[^a-z0-9]+", "_", entry["title"].lower()).strip("_")[:60]) + ".md"
            os.makedirs(f"{out}/environment/paper", exist_ok=True)
            shutil.copy(os.path.join(texts, name), f"{out}/environment/paper/{name}")
            src = f"https://arxiv.org/abs/{entry['arxiv']}" if entry.get("arxiv") else entry["url"]
            lines.append(f"- `paper/{name}`: {entry['title']} ({src})")
        if lines:
            paper = "\n".join(lines)
            paper_note = ("\nThe full text is in `paper/` at the repo root. It is the specification: read it before writing code\n"
                          "and take every architectural detail from it (norm placement, attention, positional encoding,\n"
                          "MLP/MoE routing, layer layout), not from a model it resembles. Where the paper and what you\n"
                          "remember about similar models disagree, the paper wins. For sizes (heads, dimensions, vocabulary,\n"
                          "layer counts), the checkpoint's config.json is authoritative, even where the paper reports different\n"
                          "numbers. If you reuse an existing model, check each of its components against the paper and override\n"
                          "what differs.\n")
        else:
            paper = "- None published for this architecture: work from the checkpoint's config.json and the model family."
    # Without a paper, the code the lab released before the transformers PR (data/reference_code.json,
    # files in data/reference_code/<m>/) ships as reference_code/ and is the specification instead.
    spec = "paper" if paper_note else "config"
    refs = json.load(open(os.path.join(ROOT, "data", "reference_code.json")))
    shutil.rmtree(f"{out}/environment/reference_code", ignore_errors=True)
    if m in refs:
        shutil.copytree(os.path.join(ROOT, "data", "reference_code", m), f"{out}/environment/reference_code")
        r = refs[m]
        if not paper_note:
            paper = "- None published for this architecture."
        if paper_note:
            paper += ("\n\nThe full text is in `paper/` at the repo root: read it for the design. The reference code is the\n"
                      "exact definition of what the model computes.")
            paper_note = ""
        paper += (f"\n\nReference code: {r['title']}" + (f", {r['url']}" if r.get("url") else "") + ".\n"
                  f"It is in `reference_code/` at the repo root: {r['files']} It is the\n"
                  "specification: port its computation exactly, written the transformers way. Where it and"
                  + (" the paper\nor " if "paper/" in paper else "\n") + "what you remember about similar models disagree, the code wins.")
        spec = "reference code"
    held = re.search(r"- Held out:.*?\n(?:  .*\n)*", instr)
    rule = re.search(r"Don't look up.*?scores it 0\.\n", instr, re.S).group(0)
    if spec != "paper":
        rule = re.sub(r"work\s+from the paper\.", "work from\nthe " + ("reference code" if spec == "reference code" else "config and the model family") + ".", rule)
    if equiv:
        grading = f"""Grading: your model is built from a shrunk version of the checkpoint's `config.json` (through
`AutoConfig` and `{json.load(open(ck))["architectures"][0]}`), given random weights, and must compute what the reference
implementation does: same logits and same greedy generation. Weights are matched to the reference's by
name and shape, so internal naming is yours to choose. Plus the repo checks{' and the held-out parameter count' if held else ''}."""
    else:
        grading = f"""Grading: the maintainers' own tests for the new model replace yours and are run with
`pytest -m "not slow"` on CPU, together with the repo checks{' and the held-out parameter count' if held else ''}."""
    # The checks the grader runs, in the agent's own hands: a fresh process through the public imports,
    # the default attention implementation, the real config.json, padding, and a long cached generation.
    real_config = (f"""
- Load the real config: `AutoConfig.for_model("{m}", **config)` with the checkpoint's config.json above,
  unchanged (every key, the values as written), must work, and so must building the model from it
  (on the `meta` device, so it doesn't allocate the weights).""" if equiv else "")
    done = f"""Before you finish:
- Time is not a constraint: keep working until everything below passes. A model that runs and is right
  matters more than finishing early.
- Run it the way the grader does, in a fresh Python process: import {api} from the
  top-level `transformers` package, build a small config through `AutoConfig.for_model("{m}", ...)` that
  sets every key of the checkpoint's config.json (small sizes, same structure), and create the model
  with `AutoModelForCausalLM.from_config`, keeping the default attention implementation. Then check:
  - a forward pass on a batch with left padding and an `attention_mask` runs, and changing the token ids
    at the padded positions doesn't change the logits at the real positions;
  - greedy generation of at least 30 new tokens gives the same tokens with and without the cache;
  - the model does what the {spec} describes.{real_config}
- Run your full test suite and the repo checks, not a subset, and fix what fails. Don't weaken, skip or
  delete a test or check to make it pass.
- Report honestly: say the work is done only if all of the above pass. Otherwise list what still fails.
"""
    open(f"{out}/instruction.md", "w").write(f"""\
Add the **{'** and **'.join(models)}** model architecture{'s' if len(models) > 1 else ''} to the `transformers` repo checked out at `/app/transformers`
(editable install, CPU-only torch, no GPU).

Paper:
{paper}
{paper_note}
{api_intro}
- Classes: {api}.
{cfg}

Requirements:
- Write it the modular way: {paths('`src/transformers/models/{0}/modular_{0}.py`')}, then generate the
  configuration/modeling files with `python utils/modular_model_converter.py --files <modular file>`.
  Reuse an existing model in the repo wherever the architecture matches.
- Register it: `src/transformers/models/__init__.py`, the auto mappings in `src/transformers/models/auto/`,
  and a doc page per model in `docs/source/en/model_doc/` listed in `docs/source/en/_toctree.yml`.
- Write the tests yourself in {paths('`tests/models/{0}/`')}, in the style of the repo's other model
  tests (a model tester with a tiny config, the common test mixins, plus tests for what is specific
  to this architecture), and make them pass. There are no tests for this model in the repo yet.
- Supporting it may need changes to shared library code or to a model it builds on. Keep such
  changes backward compatible: existing models' tests are run too.
- Repo checks must pass: `python utils/check_modular_conversion.py --files <modular files>`,
  `python utils/check_copies.py`, `python utils/check_dummies.py`, `python utils/check_inits.py`.
{held.group(0) if held else ''}
{done}
{rule}
{grading}
""")
    toml = open(f"{out}/task.toml").read()
    toml = toml.replace(f'name = "transformers-model-envs/paper-add-{m}"', f'name = "transformers-model-envs/notests-add-{m}"')
    toml = toml.replace('description = "From the paper and tests: add ', 'description = "From the paper, writing its own tests: add ')
    open(f"{out}/task.toml", "w").write(toml)
    # verify.sh also runs the agent's tests on the merged implementation (informational).
    open(f"{out}/tests/AGENT_TESTS", "w").write("")
    shutil.copy(f"{out}/solution/oracle.patch", f"{out}/tests/reference.patch")
    # The oracle writes tests too: the contributor's own.
    for d in open(f"{out}/tests/new_test_dirs.txt").read().split():
        shutil.copytree(f"{out}/tests/hidden/{d}", f"{out}/solution/{d}")
    open(f"{out}/solution/solve.sh", "a").write('cp -R "$(dirname "$0")/tests/." tests/\n')
    toml = toml.replace("[verifier]\ntimeout_sec = 1800.0", "[verifier]\ntimeout_sec = 4800.0")
    # Output equivalence (data/equivalence/<m>/): grades the model instead of the contributor's tests,
    # which become informational. The reference, and so the oracle, include later fixes to the model.
    eq = os.path.join(ROOT, "data", "equivalence", m)
    if os.path.isdir(eq):
        os.makedirs(f"{out}/tests/equivalence")
        shutil.copy(os.path.join(ROOT, "scripts", "equivalence.py"), f"{out}/tests/equivalence/")
        shutil.copy(f"{eq}/tiny_config.json", f"{out}/tests/equivalence/")
        open(f"{out}/tests/info_checks.txt", "w").write("# graded by output equivalence instead\npytest\n")
        if os.path.isfile(f"{eq}/reference_fix.patch"):
            shutil.copy(f"{eq}/reference_fix.patch", f"{out}/tests/equivalence/")
            shutil.copy(f"{eq}/reference_fix.patch", f"{out}/solution/")
            open(f"{out}/solution/solve.sh", "a").write('git apply "$(dirname "$0")/reference_fix.patch"\n')
    open(f"{out}/task.toml", "w").write(toml)
    meta.update(variant="notests", config_args=configs)
    meta.pop("given_tests", None)
    json.dump(meta, open(f"{out}/metadata.json", "w"), indent=1)
    print(f"{m}: {len(configs)} config classes, {sum(map(len, configs.values()))} args")


if __name__ == "__main__":
    for m in sys.argv[1:]:
        build(m)
