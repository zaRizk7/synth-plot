---
name: maintain-verification-skill
description: Audit and update existing synth-plot behavioral verification recipes after changes to their code, docs, or skills, then rerun their public entry points.
---

# Maintain a verification skill

1. Locate the named verification skill and its feature map. If the
   workflow has no recipe, use [the create skill](../create-verification-skill/SKILL.md).
2. Read the [module references](../synth-plot-engineering/references/modules/README.md)
   for each mapped journey. Check the docs against the current CLI or
   Python API. Identify moved paths, missing features, and stale commands.
3. Run each mapped journey with its documented environment and scratch
   files. Combine journeys with shared setup when their checks remain
   independent. Record the command, exit status, and observed result.
4. Fix inaccurate instructions or verification helpers and rerun their
   journeys. Report product defects separately. Identify any untested
   journey and its missing prerequisite. Keep evidence after cleanup.

Apply the [related-file check](../synth-plot-engineering/references/related-review.md)
to edits that affect a mapped group. Report which recipes are current,
updated, or blocked. See [pstack provenance](../../verification/upstream.md).
