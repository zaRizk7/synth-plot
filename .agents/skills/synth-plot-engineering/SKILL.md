---
name: synth-plot-engineering
description: Use when learning, explaining, debugging, reviewing, refactoring, testing, or implementing behavior in the synth-plot codebase.
---

# Synth-plot engineering

Use Extreme Programming (XP) to make small, verified changes. Trace each change from a public entry point to the data, the owning code, and a test that checks the result.

## Orient in the codebase

Start with [the public API and sample format](../../../README.md). Read the relevant slice of [the local implementation plan](../../../plan/implementation.md) if it exists. Use the current files and tests to verify the implemented behavior.

| Work | Start here |
| --- | --- |
| Configuration, defaults, and validation | `config/loader.py`, `config/settings.py`, `configs/default/generation.toml`, `tests/test_splits.py` |
| Resolved specs, canonical encoding, and replay | `spec/resolution.py`, `spec/records.py`, `spec/replay.py`, `tests/test_splits.py` |
| Evaluation quotas, policy checks, and manifests | `split/`, `configs/default/evaluation.toml`, `tests/test_evaluation_splits.py` |
| Seeds, expression trees, observations, and holdouts | `sampling/`, `tests/test_splits.py` |
| Difficulty measures and training calibration | `sampling/complexity.py`, `tools/calibrate.py` |
| Native drawing, transforms, clipping, and artist layers | `render/`, `tests/test_geometry.py` |
| Path resampling, landmarks, crossings, and masks | `fields/`, `tests/test_geometry.py` |
| Sample generation, loading, archive integrity, and resume | `dataset.py`, `storage/bundles.py`, `storage/shards/`, `tests/test_acceptance.py`, `tests/test_shards.py` |
| Warps, corruptions, metrics, and inspections | `views/`, `render/effects.py`, `eval/`, `cli/inspection.py`, `tests/test_views.py` |
| Shared assignment, codecs, digests, resources, and workers | `utils/`, `tests/test_shards.py` |
| Release preparation and verification | `release/`, `sample/fingerprints.py`, `tools/verify.py`, `tools/commit_rules.py`, `tests/test_release.py` |
| Command-line interface and optional PyTorch adapter | `cli/`, `torch/__init__.py`, `tests/test_torch.py` |

Find source files under `src/synth_plot/`. Locate symbols and callers with `rg` before editing. The current online path is `Generator.__getitem__` → `Generator.spec` → `spec.resolve` → `make_sample` → `render` → `fields.derive_targets` → `Sample`. The offline writer uses the same generator. Import directly from the module that defines the symbol within the package. Keep documented package imports available. Update this map when ownership or entry points change.

Keep runtime settings in `configs/default/` and benchmarks in
`configs/development/`. Keep the frozen difficulty and evaluation data in
`assets/references/`. Keep the Agg seed and font notice in `assets/fonts/`.
Read bundled resources through `utils.resources.resource` in a checkout or installed
wheel. Write generated calibration reports under ignored `reports/calibration/`.

Load user settings with `config.load_config`. It checks annotation target names against the same registry used during rendering. Use `config/settings.py` for generation settings. Use `sample/` for profiles, sample records, and coordinate transforms. Edit generation, drawing, and profile settings in `generation.toml`. Edit the style presets in `themes.toml`. Run `config init OUTPUT.toml` to create an editable workspace config from the packaged generation defaults. Use `config show`, `config export`, and `config validate` to check effective settings. Set expression bounds and curve and grid distributions under `space.distributions`. Keep the ordered expression parameter names in `config.settings.EXPRESSION_PARAMETERS` for stable random streams and replay. Define primitive formulas in `sampling/expression_functions.py`. Keep expression traversal in `sampling/expressions.py`. Use expression coordinates for analysis and retain the legacy detection rules for stored specs. The CLI uses the same loader for file overlays and `--set`. Resolve custom font references in `config/fonts.py`. Load the registered font for rendering in `render/agg.py`. Pass the local registry when you replay a custom spec or open a spec-only archive. Use `render/` to draw axes and artists, then capture native paths and raster layers in `RenderResult`. Use `fields/` to resolve target prerequisites and assemble maps. Read per-instance paths, dense maps, masks, and landmarks in their owning submodules. Run `uv run --locked poe golden-update` after an intentional semantics change and verify the reference fixture.

For a sample defect, reproduce with the seed, split, index, config, and profile. Compare the sampled observations, native display geometry, and extracted targets in that order. Use the smallest fixture that exposes the difference. For example, check plotted geometry and the artist alpha separately when a dashed or translucent stroke has an unexpected mask.

## Apply XP to each slice

- **Communication, feedback, courage, and respect.** State the intended behavior and relevant assumptions. Show failing evidence as observed. Raise a conflict with an accepted design before changing the rule. Keep the user's changes and make decisions traceable.
- **Simple design and collective ownership.** Follow the behavior to its current owner. Change the shared implementation there so all callers benefit. Add a helper when it removes real duplication or isolates behavior worth testing. Use one canonical import path and Google-style docstrings on public interfaces and nontrivial private code. Include an explicit `Returns:` section for functions that return a value. Use `Yields:` for generator output. Give every struct a short class docstring and document its fields once in `Annotated` type aliases in the owning package's `types.py`. Use `utils.metadata.describe_field` for descriptions that belong in Python. Explain units, coordinate order, and what `None` means where applicable. Regenerate the current sample schema when class descriptions change. Keep the schema version for description-only changes.
- **Test-driven development and continuous refactoring.** Write a focused failing test through the relevant entry point. Inspect the failure. Make the smallest change that passes it. Refactor while green. Preserve working cases and explain changes to existing acceptance tests.
- **Small releases, continuous integration, and sustainable pace.** Complete one coherent slice at a time. Include its tests in the same logical change. Run the applicable `poe verify core|science|torch|all` gates from the configured environment before integration. The [workflow](../../../.github/workflows/verify.yml) calls the same gate. Use `uv` and keep the lock file current. Fix gate failures before advancing.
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
version to the manifest root and carry it in the rebuild key. Verify earlier
manifests with their original digest rules. Include the evaluation policy
version in the archive identity when a generator uses a named subset.
Use `Config.fingerprint()` to bind the effective configuration to new
manifest roots and compare it with the configuration in a release. Retain
internal paths for robustness measurements without adding public targets.
Run the core gate in an environment without optional dependencies.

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
- Extract a helper when it removes duplication or makes a distinct operation
  easier to call, understand, or test. Keep short, single-use steps inline
  when extraction would make the workflow harder to follow. Verify the
  extracted operation directly and check its existing caller.
