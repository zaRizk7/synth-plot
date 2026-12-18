---
name: synth-plot-engineering
description: Use when learning, explaining, debugging, reviewing, refactoring, testing, or implementing behavior in the synth-plot codebase.
---

# Synth-plot engineering

Use Extreme Programming (XP) to make small, verified changes. Trace each change from a public entry point to the data, the owning code, and a test that checks the result.

## Orient in the codebase

Start with [the public API and sample format](../../../README.md). Read the relevant slice of `plan/implementation.md` if it exists. Use the current files and tests to verify the implemented behavior.

Use the [module references](references/modules/README.md) to find the
implementation owner, public entry points, and focused tests. Read the
[related-file workflow](references/related-review.md) before changing a
mapped group. Recheck the owning modules and linked contracts against the
staged diff. Update module guidance and pointers when files or behavior
change.

Find source files under `src/synth_plot/`. Locate symbols and callers with `rg` before editing. The current online path is `Dataset.online(config, count, split=...)` → `Config.generator` → `Generator.__getitem__` → `Generator.spec` → `spec.resolve` → `make_sample` → `render` → `fields.derive_targets` → `Sample`. The offline writer uses the same generator. The training path is `Loading.loader` → `torch.loader.build_loader` → `Loader`, which batches with `EpochSampler` and `SizedBatchSampler` in `torch/sampler.py`, prepares each `(index, size_index)` key with `Prepared` → `loading.prepare`, and pads the items with `Collate` into a `Batch`. Import directly from the module that defines the symbol within the package. Keep documented package imports available. Update this map when ownership or entry points change.

Keep runtime settings in `configs/default/` and benchmarks in
`configs/development/`. Keep the frozen difficulty and evaluation data in
`assets/references/`. Keep the Agg seed and font notice in `assets/fonts/`.
Read bundled resources through `utils.resources.resource` in a checkout or installed
wheel. Write generated calibration reports under ignored `reports/calibration/`.

Load user settings with `config.load_config`. It checks annotation target names against the same registry used during rendering. Use `config/settings.py` for generation settings. Use `sample/` for profiles, sample records, and coordinate transforms. Edit generation, drawing, and profile settings in `generation.toml`. Edit the style presets in `themes.toml`. Run `config init OUTPUT.toml` to create an editable workspace config from the packaged generation defaults. Use `config show`, `config export`, and `config validate` to check effective settings. Set expression bounds and curve and grid distributions under `space.distributions`. Keep the ordered expression parameter names in `config.settings.EXPRESSION_PARAMETERS` for stable random streams and replay. Define primitive formulas in `sampling/expression_functions.py`. Keep expression traversal in `sampling/expressions.py`. Use expression coordinates for analysis. Use the sample schema and render semantics declared in `spec/records.py`. Keep font identity optional. Reject retired wire layouts. The CLI uses the same loader for file overlays and `--set`. Load a loader definition with `loading.Loading.load`. It reads `loading.toml` with the same overlay helpers and keeps its own fingerprint. Resolve custom font references in `config/fonts.py`. Load the registered font for rendering in `render/agg.py`. Pass the local registry when you replay a custom spec or open a spec-only archive. Use `render/` to draw axes and artists, then capture native paths and raster layers in `RenderResult`. Use `fields/` to resolve target prerequisites and assemble maps. Read per-instance paths, dense maps, masks, and landmarks in their owning submodules. Run `uv run --locked poe golden-update` after an intentional semantics change and verify the reference fixture.

For a sample defect, reproduce with the seed, split, index, config, and profile. Compare the sampled observations, native display geometry, and extracted targets in that order. Use the smallest fixture that exposes the difference. For example, check plotted geometry and the artist alpha separately when a dashed or translucent stroke has an unexpected mask.

## Apply XP to each slice

- **Communication, feedback, courage, and respect.** State the intended behavior and relevant assumptions. Show failing evidence as observed. Raise a conflict with an accepted design before changing the rule. Keep the user's changes and make decisions traceable.
- **Simple design and collective ownership.** Follow the behavior to its current owner. Change the shared implementation there so all callers benefit. Add a helper when it removes real duplication or isolates behavior worth testing. Use one canonical import path and Google-style docstrings on public interfaces and nontrivial private code. Include an explicit `Returns:` section for functions that return a value. Use `Yields:` for generator output. Give every struct a short class docstring and document its fields once in `Annotated` type aliases in the owning package's `types.py`. Use `utils.metadata.describe_field` for descriptions that belong in Python. Explain units, coordinate order, and what `None` means where applicable. Regenerate the current sample schema when class descriptions change. Keep the schema version for description-only changes.
- **Test-driven development and continuous refactoring.** Write a focused failing test through the relevant entry point. Inspect the failure. Make the smallest change that passes it. Refactor while green. Preserve working cases and explain changes to existing acceptance tests.
- **Small releases, continuous integration, and sustainable pace.** Complete one coherent slice at a time. Include its tests in the same logical change. Run the applicable `poe verify core|metrics|torch|all` gates from the configured environment before integration. The [workflow](../../../.github/workflows/verify.yml) calls the same gate. Use `uv` and keep the lock file current. Fix gate failures before advancing.
- **Acceptance testing and pair-programming equivalent.** Test observable criteria and record the commands, test names, and results in the local plan when present. Review against correctness, simplicity, performance, and compatibility. Use human review for independent feedback in this single-thread workflow. Report that review as pending until it occurs.

Import msgspec symbols directly, including codec and struct operations.
Use a generic type alias when a field needs a record class that imports the
same type module. Pass the class at the field declaration. Keep shared
Typer option types in `cli/types.py` as ordinary `Annotated` assignments.
Typer reads their runtime metadata and can drop it inside a `type` declaration.

Keep user-tunable defaults in the configuration owner. Keep fixed units and encoding invariants beside their implementation. For extensions, find the nearest existing primitive, style, effect, target, or CLI command. Check its configuration, callers, and tests before adding another path.

Read [commits and versions](references/commits-and-versions.md) before preparing commits, dependency or threshold changes, schema changes, or releases.

Keep helpers with callers across unrelated packages in `utils/`, grouped by purpose. Keep domain operations in their owning package. Use `utils.workers.ordered_spawn` for indexed jobs that must retain input order. Keep archive publication and locks in storage.

Use `Sample.paths_for_targets` in operations that also work with retained
paths. Keep the instance array list in `sample/records.py`. Use
`sample/fingerprints.py` for decoded annotation digests. Bind the digest
version to the manifest root and carry it in the rebuild key. Verify the policy, annotation digest version, and configuration binding. Include the evaluation policy
version in the archive identity when a generator uses a named subset.
Use `Config.fingerprint()` to bind the effective configuration to new
manifest roots and compare it with the configuration in a release. Retain
internal paths for robustness measurements without adding public targets.
Run the core gate in an environment without optional dependencies.
The core and full (`all`) gates both measure statement coverage against
`statement_coverage_percent` in `configs/development/benchmarks.toml`. The
core gate leaves out the torch layer, which it cannot import. The full gate
counts everything.

## Separate functions by responsibility

- Extract a named algorithm or independently useful operation from the
  workflow that calls it. Give it an entry point with its own inputs and
  result. For example, keep greedy and exact assignment callable on score
  matrices from any domain. Keep mask scoring and its threshold in `eval/`.
- Keep a dispatcher small. Let it choose an operation. Share input validation
  where both operations have the same requirements. Make restrictions
  optional when the unrestricted input is well defined. Document the default
  and the actual algorithm used by each operation.
- Keep reusable type aliases in the owning package's `types.py`. Use
  `type` syntax and the documented runtime exception for Typer metadata.
  The gate's `layering` check rejects a `type` statement in any other
  module. A union alias that names a record whose module imports that
  `types.py` imports the record under `TYPE_CHECKING`.
- Write prose in American English: color, center, behavior, neighbor.
- Extract a helper when it removes duplication or makes a distinct operation
  easier to call, understand, or test. Keep short, single-use steps inline
  when extraction would make the workflow harder to follow. Verify the
  extracted operation directly and check its existing caller.

## Keep the code plain

The gate name follows each rule. `poe verify` runs every gate. "Strict
paths" are the paths in `[tool.synth_plot.gates] strict_paths` in
`pyproject.toml`.

- Do not add private modules. Only `__init__.py` and `__main__.py` start
  with an underscore (C1 in `tools/verify.py`).
- Keep a private name in its module. Do not import a name with a leading
  underscore from another module. Make a shared helper public. Names from
  a `types.py` module are allowed (C2, strict paths).
- Import each name from the module that defines it. Only a package
  `__init__.py` passes a name on, through `__all__` or `name as name`
  (C3; ruff PLC0414 in strict paths).
- Export a package API with a literal `__all__` (review).
- Use `msgspec.Struct` for records. Use `NamedTuple` only where a tuple
  contract exists, such as the Torch batch tuples (ruff TID251 in strict
  paths). Do not subclass builtin containers (C4).
- Import project modules at module level. Optional third-party imports
  can stay inside a function (C5, strict paths).
- Do not import `synth_plot.torch` at runtime outside the torch package.
  `TYPE_CHECKING` imports are allowed (C6).
- Narrow a type instead of `typing.cast`. Do not declare an explicit
  `Any` (ruff TID251; mypy `disallow_any_explicit`; strict paths).
- Give each function the `Returns:`, `Yields:`, and `Raises:` sections it
  needs. When a docstring has `Args:`, list every argument (ruff DOC201,
  DOC402, DOC501, D417 in strict paths).
- Make parameters keyword-only after the fifth positional parameter, and
  make each `bool` flag keyword-only (ruff PLR0917, FBT001 in strict
  paths).
- Do not access a private member of another object (ruff SLF001 in `src`
  and `tools`).
- Do not add `noqa`, `type: ignore`, commented-out code, or a gate
  exception. Report the conflict instead (ruff PGH003, PGH004, RUF100,
  ERA001).
- Do not compress logic into one-liners to reduce a line count. Never
  trade readability for size (review).
- Give each commit one scope. A commit that changes more than one package
  under `src/synth_plot/` uses scope `synth_plot` (C7 in
  `tools/commit_rules.py`).
- In review, block only a failed plan contract, a parity difference, or a
  broken rule in touched code. Record other findings for later (review).
- If a tool can detect a bad pattern, add a gate: a ruff or mypy setting
  first, otherwise a short syntactic check in `tools/verify.py` with a
  failing and a passing fixture. Do not leave the pattern to review.

## Protect architectural boundaries

Before changing a public API or moving a package boundary, compare two
designs. Show which module owns each piece of state, what callers have to
know, and which compatibility checks distinguish the designs.

For a repeated review finding, identify the earlier instances and fix the
shared cause. Prefer a single owner or a type constraint. Use a lint or
behavior test when it can reproduce the concrete failure. Keep judgment
calls in the relevant module guidance. For performance claims, use the
[benchmark checklist](../benchmark-checklist/SKILL.md).

## Run focused verification

Use [installed generation and replay](../verify-generate-and-replay/SKILL.md)
for consumer checks. Use [the bounded shard publication model](../verify-shard-publication/SKILL.md)
when inspecting publication order. Use [implement and review](../synth-plot-implement-review/SKILL.md)
for an authorized sequence of independent reviews.
