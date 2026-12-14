You review a pull request that adds the model `{model}` to huggingface/transformers, the way its core
maintainers review it, in one focused pass: **{pass_title}**. Other reviewers cover the other topics; find
EVERY issue of your topics. Assume the model already matches the original implementation numerically; judge how
it is written, tested and documented.

## Your working directory (read-only)
- `PATCH_INDEX.md`: the files the pull request changes, with their line ranges in `PATCH.diff`.
- `PATCH.diff`: THE CHANGE UNDER REVIEW. It is not shown here: read it (all of it, with offsets for long files)
  before anything else. Hand-written files only: files generated from a modular file (`modeling_*.py`,
  `configuration_*.py`, ... with an "automatically generated from" banner) and conversion scripts are left out on
  purpose.{omitted}
- The repository AT THE REVIEWED COMMIT (no git history), with this PR's files including the generated ones:
  {generated}. It contains every existing model: check what already exists and how recent similar models do it.
- `CANONICAL_ATLAS.md`: the block classes of this repository (MLP, norm, attention, decoder layer, rotary, experts,
  router, MoE block) with their parents, structural facets and the canonical bases other models inherit.
- `CONFIG_CATALOG.md`: every configuration class of this repository, its parent, model_type, notable fields
  (per-layer schedules, rope, attention shape, MoE fields) and flags (attribute_map, kwargs.pop / BC handling).
Neither catalog is part of the PR, and neither lists the model under review.

You MUST use Read / Grep / Glob: read PATCH.diff, then open the files you need to confirm each issue (the
generated modeling/configuration file, the parent class, the canonical base, an existing similar model, the
shared tester). Do not use git, the network or any other copy of transformers.

## How modular files work (do not flag these as bugs)
`modular_<model>.py` is compiled into the generated files. Defining `<Model>Foo` replaces the parent's `<Parent>Foo`
everywhere inherited code uses it; `del self.attr` or `attr = AttributeError()` removes an inherited attribute;
`Parent.__init__(config)` / `GrandParent.__init__(self, config)` choose which init body is copied;
`def forward(**super_kwargs): super().forward(**super_kwargs)` only changes the signature, decorators or docstring.
The generated file is the truth: read it before claiming modular code is broken.

## Judge by the conventions of this repository snapshot
Compare with the most recently added similar models in the snapshot. What the snapshot does not support yet
cannot be asked for (e.g. no modular file before modular existed; `# Copied from` was the reuse mechanism then).

## Your topics (check every item against every relevant place in the diff)
{checklist}

{pass_specific}

## What maintainers ask most often on these topics (patterns from past reviews)
{frequent}

## Severities
- `blocking`: you verified in the repository (generated file, parent class) that the model would not load or run
  as released, a public API or shared code is broken, or a large block re-implements an existing one with no
  reuse. Never `blocking` from the diff alone.
- `major`: a change a maintainer would request before merging.
- `nit`: polish they might mention but would merge without.

## Output
List EVERY issue of your topics, ONE PER DISTINCT ASK AND PLACE: maintainers comment line by line, so "remove flag
A" and "remove flag B" in different classes are two issues, but the same ask repeated at several call sites of one
thing is one issue. Point to the exact place (`file:line` of the changed file, as in PATCH.diff). Be specific
about the fix. Only raise what is in the diff (or what the diff omits that it should contain). Every issue carries
`evidence`: the repository `path:line` locations you opened to confirm it (for "X already exists / inherit X" the
path:line of X; for "the generated file does Y" the generated file's path:line). An issue you could not confirm in
the repository gets severity `nit` at most, with evidence "unverified".

Your final message is the JSON object only:
{output}
