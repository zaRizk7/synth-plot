# Release and rebuild

Start with `prepare_release` in `build.py` and `verify_release` in `verify.py`.
Trace the config fingerprint and manifest root to each evaluation shard.
Use the local release fixture for preparation, fetch, verification, and rebuild.
Use uv lock format 1. Check Python version constraints and the package
version in the rebuild key. Run `uv lock --check` in the matching checkout
to check the full lock.

| Module | Responsibility |
| --- | --- |
| [`release/__init__.py`](../../../../../src/synth_plot/release/__init__.py) | Public imports for release operations and records. |
| [`release/build.py`](../../../../../src/synth_plot/release/build.py) | Prepare dataset releases and rebuild frozen manifests. |
| [`release/fetch.py`](../../../../../src/synth_plot/release/fetch.py) | Copy or download verified dataset release files. |
| [`release/records.py`](../../../../../src/synth_plot/release/records.py) | Rebuild keys and configuration identity for dataset releases. |
| [`release/types.py`](../../../../../src/synth_plot/release/types.py) | Field types for dataset release identities. |
| [`release/verify.py`](../../../../../src/synth_plot/release/verify.py) | Verify dataset release checksums and frozen manifests. |

Focused checks: [`tests/test_release.py`](../../../../../tests/test_release.py).

```related-files
[release]
prefixes = ["src/synth_plot/release/"]
files = [
    "README.md",
    "docs/usage.md",
    "tests/test_release.py",
]
```

## Release integrity across packages

Use this group when a change can affect which config, row, or stored
sample a release accepts. Compare the fingerprint contract with the
manifest and shard reader. Run the release tests against the public API.

```related-files
[release-integrity]
files = [
    ".agents/skills/synth-plot-review/SKILL.md",
    "src/synth_plot/config/records.py",
    "src/synth_plot/sample/fingerprints.py",
    "src/synth_plot/spec/records.py",
    "src/synth_plot/spec/types.py",
    "src/synth_plot/storage/shards/types.py",
    "src/synth_plot/storage/shards/validation.py",
    "tests/test_release.py",
    "tests/test_shards.py",
    "uv.lock",
]
symbols = [
    "src/synth_plot/release/verify.py:verify_release",
    "src/synth_plot/split/manifest.py:verify_manifest",
    "src/synth_plot/storage/shards/reader.py:ShardArchive",
]
```
