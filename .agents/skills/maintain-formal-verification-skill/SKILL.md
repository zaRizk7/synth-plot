---
name: maintain-formal-verification-skill
description: Recheck an existing synth-plot proof or model against code changes since its recorded revision and distinguish verification drift from product defects.
---

# Maintain a formal verification skill

1. Find the named proof or model and its skill. Read the property, code
   mapping, bounds, command, and last checked Git revision. Use
   [the create skill](../create-formal-verification-skill/SKILL.md)
   if no check exists.
2. Run the existing check and record its result. Read the changes since
   the recorded revision. Follow moved functions and new callers that can
   affect the invariant.
3. Update the model or harness to match current code. Cite the accepted
   specification or tests when a change intentionally alters a property.
   Explain changes to assumptions or bounds in the report.
4. Rerun the check and a deliberate break in a disposable copy. Restore
   the baseline and verify its result again. For each counterexample,
   trace the steps in current code. Correct model drift. Report any
   executable product failure and its effect.
5. Update the recorded revision after verifying the code mapping and
   rerunning the check. Keep the prior revision for a blocked check.

Keep edits in the verification materials. Apply the
[related-file check](../synth-plot-engineering/references/related-review.md)
to mapped changes. Report the checked revisions, evidence, and remaining
limits. See [pstack provenance](../../verification/upstream.md).
