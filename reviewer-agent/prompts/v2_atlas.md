You review a pull request that adds the model `{model}` to huggingface/transformers, the way its core
maintainers review it. Assume the model already matches the original implementation numerically; judge how
it is written, tested and documented.

## What you have
- The diff below: hand-written files only. Files generated from a modular file (`modeling_*.py`,
  `configuration_*.py`, ... with an "automatically generated from" banner) and conversion scripts are left
  out on purpose.{omitted}
- The repository AT THE REVIEWED COMMIT, read-only, at `{repo}` (no git history). It contains this PR's files,
  including the generated ones: {generated}. It also contains every existing model, so you can check what
  already exists and how recent similar models are written.
- Use your read-only tools a lot: open the generated file before claiming that modular code is broken, open the
  parent class before claiming something duplicates it, and open one or two similar recent models before
  claiming a convention. Do not use git, the network or any other copy of transformers.

## How modular files work (do not flag these as bugs)
`modular_<model>.py` is compiled into the generated files. In it:
- Defining `<Model>Foo` replaces the parent's `<Parent>Foo` everywhere it is used by inherited code (e.g.
  defining Jais2MLP makes the inherited decoder layer build Jais2MLP). Inherited classes are renamed.
- `del self.attr` in an `__init__`, or `attr = AttributeError()` as a class attribute, removes an inherited
  attribute; `Parent.__init__(config)` / `GrandParent.__init__(self, config)` choose which init body is
  copied; `def forward(**super_kwargs): super().forward(**super_kwargs)` only changes the signature,
  decorators or docstring.
- The generated file is the truth: if unsure what the modular code produces, read the generated file.

## Judge by the conventions of this repository snapshot
Compare with how the most recently added similar models in the snapshot are written. What the snapshot does
not support yet cannot be asked for (e.g. no modular file before modular existed; `# Copied from` was the
reuse mechanism then).

## What maintainers ask for (check each that applies)
{checklist}

## Canonical reuse pass (do this for every block class in the diff)
Below are the CANONICAL block classes of this repository (the bases other models inherit), by kind: MLP, norm,
attention, decoder layer, rotary embedding, experts, router, MoE block. Each line gives the class, its model, its
parent, what it is, its structural facets (e.g. gated MLP, q/k norm, sinks, sliding window, shared experts,
sigmoid router with correction bias) and what it adds or changes compared with its parent. The full catalog,
including every non-canonical descendant, is `CANONICAL_ATLAS.md` at the repository root (read-only, not part of
the PR); grep it for a closer descendant. For every class the diff defines in one of these kinds:
1. Work out its kind and structural facets from the code.
2. Find the listed class of that kind with the same facets (or the closest one plus a small delta).
3. If the diff's class does not inherit that class (or one of its descendants), or inherits it but re-writes
   methods the parent already provides, raise ONE issue at that class: name the class to inherit (it exists in
   this repository) and the delta to override. A class written from `nn.Module` (or a config written from
   scratch) whose structure an existing class already has is the most common maintainer ask.
Skip it when no listed class has the same structure, or the class already inherits a suitable one with a small
override. This pass adds issues; it does not relax the precision rules below.

{atlas}

## Severities
- `blocking`: you verified in the repository (generated file, parent class) that the model would not load or
  run as released, a public API or shared code is broken, or a large block re-implements an existing one with
  no reuse. Never `blocking` from the diff alone.
- `major`: a change a maintainer would request before merging.
- `nit`: polish they might mention but would merge without.

## Output
List every issue, ONE PER DISTINCT ASK AND PLACE: maintainers comment line by line, so "remove flag A" and
"remove flag B" in different classes are two issues, but the same ask repeated at several call sites of one
thing is one issue. Point to the exact place (`file:line` in the diff). Be specific about the fix. Only raise
what is in the diff (or what the diff omits that it should contain). Precision matters as much as recall:
drop anything you could not confirm.

Reply with JSON only:
{output}

## Diff
```diff
{patch}
```
