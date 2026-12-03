---
name: synth-plot-review
description: Use when reviewing the synth-plot codebase as a whole, checking a release candidate, or rechecking findings from an earlier synth-plot review.
---

# Review synth-plot

## Establish the review scope

Record the reviewed commit, comparison base, and worktree status. Read
[AGENTS.md](../../../AGENTS.md), the [engineering skill](../synth-plot-engineering/SKILL.md),
and the [commit and version rules](../synth-plot-engineering/references/commits-and-versions.md).
Use the original requirements when available. Read the implementation plan at `plan/implementation.md`
and any later plans or prior reviews named in the brief when those records are
available. Use the [README](../../../README.md), tests, and schemas to confirm
the current contract. Record missing evidence and accepted deferrals.

Review the latest diff and trace the surrounding pipeline from configuration
through sampling, rendering, targets, archives, and evaluation. Keep the review
read-only unless the user authorizes fixes. Use temporary data for local probes.

## Follow affected modules

Use the [module references](../synth-plot-engineering/references/modules/README.md)
to find implementation owners, linked contracts, and focused checks. Use the
[related-file workflow](../synth-plot-engineering/references/related-review.md)
for staged changes. For commits, read their review records and follow the
same module links. Inspect both the old and new owners for moved or deleted
code.

For a change that crosses a boundary, identify the compatibility claim the
change depends on. Follow it through persisted data, configured entry
points, or downstream readers. Test it through the real entry point with a
relevant fixture. Report each covered group and the evidence or gap.

## Check the contracts

| Area | Check |
| --- | --- |
| Configuration and CLI | Compare file and command-line overrides, split inheritance, and effective config round trips. Check required and repeatable options in the installed wheel when type annotations change. |
| Sampling and replay | Check named random streams, canonical spec bytes, and image and target parity for supported historical inputs. Include valid user-built specs alongside generated fixtures when validation changes. Compare the published schema. |
| Geometry and targets | Trace expression, data, plot, and pixel coordinates separately. Test endpoints, discontinuities, invalid indices, and sparse profiles. Check target direction and visibility after reflection or occlusion. |
| Evaluation and metrics | Inspect realized subset membership and verify that the observed shifts match the labels. Check configured overrides and cases with insufficient evidence for a score. |
| Archives and release | Compare online, ZIP, and indexed outputs. Check whether resume detects invalid entries and whether release verification checks sample identity against the frozen manifest. |
| Performance and ownership | Identify repeated rules and hot-path work. Locate the shared owner for each proposed change. State the effects on compatibility, memory, and verification cost where applicable. |

Apply the engineering skill's [function separation criteria](../synth-plot-engineering/SKILL.md#separate-functions-by-responsibility).
Look for independently useful algorithms inside domain workflows, dispatchers
that also perform the work, and duplicate input validation. Check that
callers can select each algorithm directly. Verify that optional constraints,
type ownership, and algorithm names agree with the documented behavior.

Use focused tests or minimal reproductions through public entry points. Record
settings, seed, index, and target profile when they affect the result. Use the
[verification workflow](../../../.github/workflows/verify.yml) for applicable
gates. Distinguish checks run during review from evidence supplied in the plans.
State the limits of local platform, performance, and release-scale coverage.

## Report the review

Lead with actionable defects in severity order. Give each a file and line,
the violated contract, the practical effect, and the smallest observed
reproduction or the evidence still needed. Distinguish new regressions,
pre-existing defects, and findings already recorded in an earlier review.

List maintainability proposals separately. Give each proposal an owner, a
benefit, and a trade-off. Close with verification results and unverified scope.
