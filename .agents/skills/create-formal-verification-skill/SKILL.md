---
name: create-formal-verification-skill
description: Create a repository-local Codex skill for a formal proof or bounded model check of a specific synth-plot invariant, such as archive publication order.
---

# Create a formal verification skill

1. Choose one invariant and state the harm if it fails. Use the
   [module references](../synth-plot-engineering/references/modules/README.md)
   to trace the operations that establish it. Start with the area the user named.
2. Choose a verifier for the property. Model event order when the concern
   is concurrency or publication. Use a proof or code-level verifier when
   the property concerns values. For each model step, name its source
   operation and justify its assumed atomicity. Record the assumptions and
   bounds. Treat generated-input tests as tests when a verifier is unavailable.
3. Save a focused skill under `.agents/skills/`. Record the property,
   source paths and symbols, verifier version and command, scope, and
   checked revision. Explain counterexamples in terms of project actions.
4. Run the check on its baseline. In a disposable copy, introduce a break
   that the invariant should catch. Run again and record the failure.
   Restore the baseline and rerun. For a model, verify that the negative
   control corresponds to a real operation the implementation could perform.
5. Report the result, evidence, and limits. Report valid counterexamples
   as findings. Keep verifier prerequisites outside ordinary test gates
   unless the project explicitly adopts them.

Use [the maintenance skill](../maintain-formal-verification-skill/SKILL.md)
after a covered change. See [pstack provenance](../../verification/upstream.md).
