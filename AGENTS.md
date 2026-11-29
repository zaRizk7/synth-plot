# Synth-plot

Synth-plot generates scientific line charts and aligned training targets.

- Read the [project engineering skill](.agents/skills/synth-plot-engineering/SKILL.md) before explaining or changing the code. Use the local `plan/implementation.md` when it is available.
- Use the code, tests, configuration, and public documentation as the project record. Update the engineering skill when ownership, entry points, or verification commands change.
- Follow Extreme Programming. Define observable acceptance checks. Test a change through its normal entry point. Refactor while the tests pass. Keep each change small enough to verify.
- Prefer direct code and one owner for each operation. Add a helper when it removes duplication or isolates a distinct operation. Keep tunable defaults in configuration.
- Use `uv` for environments and dependencies. Run the applicable checks in [the verification workflow](.github/workflows/verify.yml). Report the observed results and any unchecked behavior.
- Follow the [commit and version rules](.agents/skills/synth-plot-engineering/references/commits-and-versions.md).
