---
name: benchmark-checklist
description: Verify claims about synth-plot runtime, memory, archive size, or parallel scaling with repeatable workloads and output checks.
---

# Check a benchmark

1. State the workload and metric. Use the existing profiles and settings
   in [benchmarks.toml](../../../configs/development/benchmarks.toml).
   Record the revisions, locked environment, hardware, seed, warmup, size,
   workers, and fields. Keep benchmark settings equal across revisions.
2. Read what the harness times and counts. Consume lazy outputs if their
   cost is in scope. Check sample counts, failures, and expected outputs
   before comparing times. Use an independent run for profiling.
3. Alternate before and after runs to reduce the effect of machine load
   and warmup. Report the run count, median, range, and units. For a quick
   estimate, label a single run. If the ranges overlap enough to make the
   result unclear, report that uncertainty.
4. Connect the measurement to the user workflow. For a helper speedup,
   measure its share of the full operation. For memory, identify whether
   the number is resident memory or traced allocations.
5. Save the commands and results in ignored `reports/` or `plan/` and
   state the observed bottleneck. A fixed-workload gate is evidence for
   that workload. Apply the project's separate rules for threshold changes.

See [the engineering skill](../synth-plot-engineering/SKILL.md) and
[pstack provenance](../../verification/upstream.md).
