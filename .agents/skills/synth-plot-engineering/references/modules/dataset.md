# Public dataset API

Start with `Generator` for deterministic indexing and `Dataset` for online or offline access. Follow a spec into replay or archive loading. Check public imports and profile parity.

| Module | Responsibility |
| --- | --- |
| [`__init__.py`](../../../../../src/synth_plot/__init__.py) | Synthetic scientific line plots and spatial training annotations. |
| [`dataset.py`](../../../../../src/synth_plot/dataset.py) | Deterministic sample access and optional transforms. |

Focused checks: [`tests/test_acceptance.py`](../../../../../tests/test_acceptance.py), [`tests/test_splits.py`](../../../../../tests/test_splits.py), [`tests/test_shards.py`](../../../../../tests/test_shards.py).

```related-files
[dataset]
files = [
    "notebooks/01-quickstart.ipynb",
    "src/synth_plot/__init__.py",
    "src/synth_plot/dataset.py",
    "tests/test_acceptance.py",
    "tests/test_shards.py",
    "tests/test_splits.py",
]
```
