---
name: create-verification-skill
description: Create or extend a repository-local Codex skill that verifies a user-facing synth-plot workflow through its CLI or Python API. Use for authoring runnable verification recipes.
---

# Create a verification skill

1. Read [the engineering skill](../synth-plot-engineering/SKILL.md).
   Find the public entry point in the README, its implementation in the
   module references, and the tests or fixtures that already exercise it.
2. Write or extend a focused `verify-<area>` skill under `.agents/skills/`.
   Record the environment, readiness command, user action, expected
   outcome, and cleanup. Use a fixed seed and disposable output paths.
   Use the [generation and replay example](references/generate-and-replay.md)
   for the CLI and Python API. Add a feature index when the skill has
   several distinct journeys.
3. Exercise one complete journey through the real entry point. Check the
   exit status and read the resulting data through its public reader.
   Record the command, revision, environment, and observed result outside
   the scratch output directory. Remove only the temporary files from the
   run. Confirm the evidence is still present.
4. Fix instructions that fail on working behavior and rerun them. Report
   product failures or missing prerequisites with the attempted command.
   State which platforms and paths the run exercised.

Use [the maintenance skill](../maintain-verification-skill/SKILL.md) when a
runnable recipe already exists. See [pstack provenance](../../verification/upstream.md).
