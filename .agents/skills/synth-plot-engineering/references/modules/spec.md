# Specifications and replay

Start with `resolve` in `resolution.py` for generation or `make_sample` in `replay.py` for saved specs. Check canonical encoding, rendering semantics, and the current schema against the replay fixture. See the [schema history](../../../../../schemas/README.md) for the wire changes and archived snapshots.

| Module | Responsibility |
| --- | --- |
| [`spec/__init__.py`](../../../../../src/synth_plot/spec/__init__.py) | Public imports for spec operations and records. |
| [`spec/appearance.py`](../../../../../src/synth_plot/spec/appearance.py) | Apply conditional dataset strokes and effects to a resolved spec. |
| [`spec/records.py`](../../../../../src/synth_plot/spec/records.py) | Versioned sample specifications and canonical encoding. |
| [`spec/replay.py`](../../../../../src/synth_plot/spec/replay.py) | Render resolved sample specifications and assemble their targets. |
| [`spec/selection.py`](../../../../../src/synth_plot/spec/selection.py) | Select a finite specification with a measured result and bounded retries. Retry after a candidate exceeds the path point limit. |
| [`spec/resolution.py`](../../../../../src/synth_plot/spec/resolution.py) | Resolve generation settings into reproducible sample specifications. |
| [`spec/types.py`](../../../../../src/synth_plot/spec/types.py) | Field types for resolved sample specifications. |

Focused checks: [`tests/test_splits.py`](../../../../../tests/test_splits.py), [`tests/test_geometry.py`](../../../../../tests/test_geometry.py).

```related-files
[spec]
prefixes = ["src/synth_plot/spec/"]
files = [
    "tests/test_dataset_config.py",
    "src/synth_plot/config/overlap.py",
    "tests/fixtures/axis-encoding-schema-0.10.msgpack",
    "notebooks/03-replay-and-archives.ipynb",
    "schemas/README.md",
    "schemas/history/sample-0.10-551a943.json",
    "schemas/history/sample-0.7-3be2a1f.json",
    "schemas/history/sample-0.7-5ac9daf.json",
    "schemas/sample-0.1.json",
    "schemas/sample-0.10.json",
    "schemas/sample-0.2.json",
    "schemas/sample-0.3.json",
    "schemas/sample-0.4.json",
    "schemas/sample-0.5.json",
    "schemas/sample-0.6.json",
    "schemas/sample-0.7.json",
    "schemas/sample-0.8.json",
    "schemas/sample-0.9.json",
    "tests/test_geometry.py",
    "tests/test_splits.py",
]
```
