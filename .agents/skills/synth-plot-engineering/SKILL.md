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
| Configuration, defaults, and validation | `config.py`, `configs/default/generation.toml`, `model.py`, `tests/test_splits.py` |
| Resolved specs, canonical encoding, and replay | `spec.py`, `tests/test_splits.py` |
| Evaluation quotas, manifests, and association audits | `split/`, `configs/default/evaluation.toml`, `tests/test_evaluation_splits.py` |
| Seeds, expression trees, observations, and holdouts | `sampling/`, `tests/test_splits.py` |
| Difficulty measures and training calibration | `complexity.py`, `tools/calibrate.py` |
| Native drawing, transforms, clipping, and artist layers | `render/`, `tests/test_geometry.py` |
| Path resampling, landmarks, crossings, and masks | `fields/`, `tests/test_geometry.py` |
| Sample generation, loading, archive integrity, and resume | `dataset.py`, `storage.py`, `shards/`, `tests/test_acceptance.py`, `tests/test_shards.py` |
| Warps, corruptions, metrics, and inspections | `views.py`, `effects.py`, `eval.py`, `inspection.py`, `tests/test_views.py` |
| JSON encoding and archive file operations | `serialization.py`, `archive_files.py`, `tests/test_shards.py` |
| Release preparation and verification | `release.py`, `tools/verify.py`, `tools/commit_rules.py`, `tests/test_release.py` |
| Command-line interface and optional PyTorch adapter | `cli.py`, `torch.py`, `tests/test_torch.py` |

Find source files under `src/synth_plot/`. Locate symbols and callers with `rg` before editing. The current online path is `Generator.__getitem__` → `Generator.spec` → `spec.resolve` → `make_sample` → `render` → `fields.derive_targets` → `Sample`. The offline writer uses the same generator. Update this map when ownership or entry points change.

Keep runtime settings in `configs/default/` and benchmarks in
`configs/development/`. Keep the frozen difficulty and evaluation data in
`assets/references/`. Keep the Agg seed and font notice in `assets/fonts/`.
Read bundled resources through `defaults.resource` in a checkout or installed
wheel. Write generated calibration reports under ignored `reports/calibration/`.

Load user settings with `config.load_config`. It checks annotation target names against the same registry used during rendering. Use `model.py` for configuration types and invariants. Edit generation, drawing, and profile settings in `generation.toml`. Edit the style presets in `themes.toml`. Run `config init OUTPUT.toml` to create an editable workspace config from the packaged generation defaults. Use `config show`, `config export`, and `config validate` to check effective settings. Set expression bounds and curve and grid distributions under `space.distributions`. Keep the ordered expression parameter names in `model.EXPRESSION_PARAMETERS` for stable random streams and replay. Define primitive formulas in `sampling/expression_functions.py`. Keep expression traversal in `sampling/expressions.py`. Use expression coordinates for analysis and retain the legacy detection rules for stored specs. The CLI uses the same loader for file overlays and `--set`. Resolve custom font references in `font_assets.py`. Pass the local registry when you replay a custom spec or open a spec-only archive. Use `render/` to draw axes and artists, then capture native paths and raster layers in `RenderResult`. Use `fields/` to resolve target prerequisites and assemble maps. Read per-instance paths, dense maps, masks, and landmarks in their owning submodules. Run `uv run --locked poe golden-update` after an intentional semantics change and verify the reference fixture.

For a sample defect, reproduce with the seed, split, index, config, and profile. Compare the sampled observations, native display geometry, and extracted targets in that order. Use the smallest fixture that exposes the difference. For example, check plotted geometry and the artist alpha separately when a dashed or translucent stroke has an unexpected mask.

## Apply XP to each slice

- **Communication, feedback, courage, and respect.** State the intended behavior and relevant assumptions. Show failing evidence as observed. Raise a conflict with an accepted design before changing the rule. Keep the user's changes and make decisions traceable.
- **Simple design and collective ownership.** Follow the behavior to its current owner. Change the shared implementation there so all callers benefit. Add a helper when it removes real duplication or isolates behavior worth testing. Use one canonical import path and Google-style docstrings on public interfaces and nontrivial private code. Include an explicit `Returns:` section for functions that return a value. Use `Yields:` for generator output. Document public attributes on their class. Keep the published docstrings of wire records verbatim. Put additional class documentation in adjacent comments because msgspec copies class docstrings into JSON Schema.
- **Test-driven development and continuous refactoring.** Write a focused failing test through the relevant entry point. Inspect the failure. Make the smallest change that passes it. Refactor while green. Preserve working cases and explain changes to existing acceptance tests.
- **Small releases, continuous integration, and sustainable pace.** Complete one coherent slice at a time. Include its tests in the same logical change. Run the applicable `poe verify core|science|torch|all` gates from the configured environment before integration. The [workflow](../../../.github/workflows/verify.yml) calls the same gate. Use `uv` and keep the lock file current. Fix gate failures before advancing.
- **Acceptance testing and pair-programming equivalent.** Test observable criteria and record the commands, test names, and results in the local plan when present. Review against correctness, simplicity, performance, and compatibility. Use human review for independent feedback in this single-thread workflow. Report that review as pending until it occurs.

Use direct imports for msgspec record definitions and when a module qualifier
causes Ruff to wrap a line. Use module-level `type` aliases for long
`Annotated` field types. Use ordinary module-level assignments for shared
or long Typer `Annotated` types. Typer reads their runtime metadata and can
drop it inside a `type` declaration.

Keep user-tunable defaults in the configuration owner. Keep fixed units and encoding invariants beside their implementation. For extensions, find the nearest existing primitive, style, effect, target, or CLI command. Check its configuration, callers, and tests before adding another path.

Read [commits and versions](references/commits-and-versions.md) before preparing commits, dependency or threshold changes, schema changes, or releases.

Use `workers.ordered_spawn` for indexed jobs that must retain input order. Keep archive publication and locks in the owning writer.
