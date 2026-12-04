# Commits and versions

Apply these rules to implementation commits in this checkout. Use a Git message file and `git commit -F` for bodies or trailers.

- Commit one logical change at a time. Include its tests in the same commit. Keep refactors in separate `refactor` commits. Require a green gate for each commit. Integrate by rebase and keep the atomic commit history.
- Use `type(scope): summary`, or `type(scope)!: summary` for a breaking change. Use an imperative, lowercase summary with no final period. The entire subject has a limit of 60 characters. Types are `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `build`, `ci`, `chore`, and `revert`.
- Derive the scope from the changed paths. Use the package or module name for `src/synth_plot/` code and scope `configs/default/` to `config`, `configs/development/` and `tools/` to `tools`, `assets/fonts/` to `render`, and repository-wide files, root package exports, and `py.typed` to `project`. Define repository-wide paths such as `.github/workflows/` in the scope table for this checkout. Tests, `pyproject.toml`, and `uv.lock` can accompany any scope. Use `project` when only shared paths change. Split a change that needs two scopes.
- An optional body has one to five single-line `- ` bullets, each at most 50 characters, written as a fragment without a final period. Match `so`, `since`, `because`, and `which` as whole words in any case. Reject a semicolon anywhere in a bullet.
- Leave one blank line before trailers. Record one `Co-authored-by: <Model name> (<Roles>) <email>` line per contributing agent. Use the role order `Orchestrator, Planner, Architect, Implementer, Reviewer, Tester`. Every commit credits an Orchestrator. For work in the GPT-6.2 Sol engineer role, use `Co-authored-by: GPT-6.2 Sol (Orchestrator, Planner, Implementer, Tester) <noreply@openai.com>` when all four roles apply. Include only work actually done. Humans appear as Git authors under the original rule.
- Use `Dependency-Change: <reason>` for `uv.lock` changes and changes to dependency declarations, extras, dependency groups, or build requirements. Use `Threshold-Change: <reason>` for changes to verification limits and commit-rule settings. Use `Semantics-Change: <reason>` for changes to released image or target semantics. Use `BREAKING CHANGE: <description>` when applicable. Record the reason and affected commit under **Applied in** in the local implementation plan when present for each dependency or threshold change.
- When implementing commit enforcement, keep rules in one codebase configuration. Use a local `pre-commit` hook for staged checks, `commit-msg` for message rules, and `pre-push` for the full gate. Audit the complete history with the same rules. Maintain an audit marker and advance it only after verification. Include controlled failure cases for bypasses and allow legitimate fixes to a failed audit.

The retained development history starts at package 0.1.0 and advances
the minor for each feature commit. The first wire and render contracts
start at 0.1. The current milestone uses package 0.20.0, sample
schema 0.10, render semantics 0.7, ZIP schema 0.8, and indexed
archive schema 0.7. The sequences advance independently. Increment only the minor during
pre-release development. Tie a schema bump to a wire-contract change.
Tie a render semantics bump to a change in pixels or targets.
Record the contract and evidence in the commit.

| Version | Rule |
| --- | --- |
| Package | Use Commitizen from the last `vX.Y.Z` tag with `uv run cz bump --yes` at release. Before 1.0, features and breaking changes bump minor. Include fixes and performance changes in the next minor. From 1.0, fixes and performance changes bump patch, features bump minor, and breaking changes bump major. Verify this mapping with representative commit histories, including `perf` and the release to 1.0.0. Package version lives only in `pyproject.toml`. Read `__version__` from package metadata. Generate the changelog from commits. |
| Schema | Use `MAJOR.MINOR`. Adding an optional field bumps minor with `feat(spec)`. Removing or retyping a field uses `feat(spec)!`. Bump minor before 1.0 and major from 1.0. Check the version against the generated JSON Schema diff. Keep field encoding versions independent. |
| Render and target semantics | Use an independent `MAJOR.MINOR` version. Increase its minor number by one when a supported spec changes pixels or targets. Update its reference fixtures through a verified `poe golden-update` task. Make the change a `feat` or `fix` with `Semantics-Change:`. |
| Archive schemas | Use independent `MAJOR.MINOR` versions for ZIP and indexed layouts. Bump the minor before 1.0 when a stored layout, encoding, or validation contract changes. Update the [archive history](../../../../schemas/archives.md) and check write, read, and resume. |
| Dataset release | Take the package version, effective config hash, and manifest Merkle root on clean `main`. Publish 1.0.0 for the v1 dataset release. Use the tag commit time as `SOURCE_DATE_EPOCH` for release builds. |

The history audit checks the version in both historical module layouts.
