---
name: verify-shard-publication
description: Check the bounded synth-plot shard publication model and relate changes in writer, reader, and resume behavior to its invariant.
---

# Check shard publication

Run `uv run --locked --no-sync python tools/check_shard_publication.py`.
Expect every reachable state to keep the published prefix readable. Run
the same command with `--early-manifest` and again with `--skip-integrity`.
Expect exit 1 and a trace for each control.
Keep the command, Python version, source revision, and outputs under
ignored `reports/`.

Read the [storage map](../synth-plot-engineering/references/modules/storage.md).
The model starts with an empty archive after configuration setup. Check
the initial marker separately with `test_initial_marker_interruption_allows_retry`.
That test interrupts the write before replacement and verifies that a retry
works for both indexed formats.

The model covers one serial writer, one reader, and two shards
with capacity for two entries each. The search allows up to three entries. It permits interruption before or after each file
replacement, with any number of identical retries. It treats a reader
as an observation of the visible files between writer events.

| Model event | Source operation |
| --- | --- |
| Start or retry | `write_shards` takes the writer lock and checks configuration and count. `_current_shard` may reuse an already complete pair. |
| Publish configuration | `write_shards` replaces the marker atomically before writing any shard. The interruption test covers this event outside the model. |
| Replace tar | `_generate_shard` writes temporary contents and uses `os.replace`. |
| Replace index | `_generate_shard` publishes offsets and digests with `atomic_json`. |
| Publish manifest | `write_shards` consumes all jobs before it calls `atomic_json` for the manifest. |
| Observe the prefix | `ShardArchive.__getitem__` checks the manifest count and the index slot. `read_entry` checks the sample identity and member digest. |

The count stands for a complete deterministic prefix. The model assumes both
formats retain stable bytes and offsets for the existing prefix on append,
replacement is atomic, the writer lock works, and the reader uses valid
settings. Rewriting the tar or index can only preserve or extend that prefix.
A manifest can expose a new entry only after both components contain it.
One control publishes a count before its files are ready. Another control
bypasses the member identity check. The reader must reject the mismatched
member in each state with a visible entry.

The search checks this event model. Use the archive tests for implementation
coverage. The model excludes external corruption, power-loss durability,
filesystem behaviors outside atomic replacement, and parallel shard writers. Read [formal maintenance](../maintain-formal-verification-skill/SKILL.md)
after a covered change.
