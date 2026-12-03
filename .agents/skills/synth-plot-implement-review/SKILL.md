---
name: synth-plot-implement-review
description: Run an authorized sequence of synth-plot implementation and independent whole-codebase review cycles. Use when the user asks for the implement–review loop.
---

# Implement and review synth-plot

Read [the engineering skill](../synth-plot-engineering/SKILL.md),
[the full review skill](../synth-plot-review/SKILL.md), and the accepted plans.
Record the starting revision, checkout, requested cycle count, acceptance
checks, resource limits, and proposed logical commits. Keep evidence in
ignored project storage. Use a separate checkout when the user requests one.

For each authorized cycle, in order:

1. Implement the accepted slice. Resolve confirmed findings from the previous
   cycle. Run focused checks and the applicable project gates. Run one
   verification workload or reviewer at a time. Record any missing evidence.
2. Freeze the candidate during review. Record HEAD, the comparison base,
   the Git tree ID of the complete pending contents, and the tree ID and scope
   of each proposed commit. Include new files and deletions. Use a temporary
   Git index if the working index has unrelated changes.
3. Start a fresh read-only reviewer. In T3, use a shared checkout for pending
   work and give the reviewer the checkout path and snapshot IDs. Use the
   requested model and effort. Follow the tool's returned next action.
   Ask the reviewer to reproduce the candidate identity before reviewing.
4. Supply the original requirements, plans, proposed commit boundaries,
   verification logs, and prior findings. Require a whole-codebase review
   under every section of the review skill. Require an evidence matrix with
   each criterion, the files or probes checked, and the result. Mark blocked
   or unverified checks with reasons. Require explicit approval or changes
   required for each proposed commit and its exact tree.
5. Check the review coverage and decisions. Reproduce actionable findings.
   Carry confirmed findings into the next cycle. After the final cycle, fix
   and verify confirmed defects within scope. Leave changes that lack
   exact approval uncommitted. Start additional reviews only when authorized.

Use the [commit rules](../synth-plot-engineering/references/commits-and-versions.md)
for approved, verified commits. Check the approved tree again before committing.
Report both candidate identities and the review links, coverage and decisions,
gates and measurements, commits and pending changes, and any blockers. Send
the report to the originating thread when authorized.
