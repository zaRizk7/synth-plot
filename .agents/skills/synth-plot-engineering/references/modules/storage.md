# Archive readers and writers

Start with `open_archive` for format selection. Use `write_dataset` for ZIP and `write_shards` for tar or spec-only storage. Check publication, interrupted first writes, and parity through `Dataset.offline`. The writer publishes the configuration marker atomically before creating shards. Convert plot bounds with `swap_archive_plot_bounds` when you write or read stored coordinates. See the [archive history](../../../../../schemas/archives.md) for the separate ZIP and indexed schema versions.

| Module | Responsibility |
| --- | --- |
| [`storage/__init__.py`](../../../../../src/synth_plot/storage/__init__.py) | Public imports for storage operations and records. |
| [`storage/archive.py`](../../../../../src/synth_plot/storage/archive.py) | Dispatch archive readers and audit archives across splits. |
| [`storage/bundles.py`](../../../../../src/synth_plot/storage/bundles.py) | Read and write the ZIP sample bundle format. |
| [`storage/files.py`](../../../../../src/synth_plot/storage/files.py) | Writer locks and atomic metadata writes shared by archive formats. |
| [`storage/metadata.py`](../../../../../src/synth_plot/storage/metadata.py) | Renderer identity shared by archive formats. |
| [`storage/shards/__init__.py`](../../../../../src/synth_plot/storage/shards/__init__.py) | Indexed tar archive records, readers, and writers. |
| [`storage/shards/index.py`](../../../../../src/synth_plot/storage/shards/index.py) | Describe shard indexes and verify their member payloads. |
| [`storage/shards/reader.py`](../../../../../src/synth_plot/storage/shards/reader.py) | Provide indexed access to materialized and spec-only samples. |
| [`storage/shards/records.py`](../../../../../src/synth_plot/storage/shards/records.py) | Encode and decode indexed ground truth and deferred target maps. |
| [`storage/shards/types.py`](../../../../../src/synth_plot/storage/shards/types.py) | Field types for tar shard indexes and ground truth records. |
| [`storage/shards/validation.py`](../../../../../src/synth_plot/storage/shards/validation.py) | Validate an indexed entry against its stored sample specification. |
| [`storage/shards/writer.py`](../../../../../src/synth_plot/storage/shards/writer.py) | Verify and atomically publish complete indexed shards. |
| [`storage/types.py`](../../../../../src/synth_plot/storage/types.py) | Font registry type shared by the archive readers. |

Focused checks: [`tests/test_acceptance.py`](../../../../../tests/test_acceptance.py), [`tests/test_shards.py`](../../../../../tests/test_shards.py).

```related-files
[storage]
prefixes = ["src/synth_plot/storage/"]
files = [
    ".agents/skills/verify-generate-and-replay/SKILL.md",
    ".agents/skills/verify-shard-publication/SKILL.md",
    "tools/check_shard_publication.py",
    "tools/verify_installed_replay.py",
    "README.md",
    "schemas/archives.md",
    "src/synth_plot/spec/records.py",
    "docs/usage.md",
    "notebooks/03-replay-and-archives.ipynb",
    "tests/test_acceptance.py",
    "tests/test_custom_fonts.py",
    "tests/test_shards.py",
]
symbols = [
    "src/synth_plot/cli/diagnostics.py:audit",
    "src/synth_plot/config/records.py:Config",
    "src/synth_plot/config/fonts.py:font_bytes",
]
```
