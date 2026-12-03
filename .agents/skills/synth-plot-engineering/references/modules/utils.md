# Shared operations

Use the owning function for assignment, digest, serialization, image, path, and worker operations. Check any encoding or process change through affected callers. Preserve optional dependencies at their call sites.

| Module | Responsibility |
| --- | --- |
| [`utils/__init__.py`](../../../../../src/synth_plot/utils/__init__.py) | Shared helpers used across the package. |
| [`utils/assignment/__init__.py`](../../../../../src/synth_plot/utils/assignment/__init__.py) | Select one-to-one pairs from a matrix of scores. |
| [`utils/assignment/types.py`](../../../../../src/synth_plot/utils/assignment/types.py) | Result types for one-to-one assignment. |
| [`utils/digest.py`](../../../../../src/synth_plot/utils/digest.py) | Content and identity digests shared across the package. |
| [`utils/files.py`](../../../../../src/synth_plot/utils/files.py) | Manage temporary files on the destination filesystem. |
| [`utils/images.py`](../../../../../src/synth_plot/utils/images.py) | Encode PNG files and decode RGB pixel arrays. |
| [`utils/metadata.py`](../../../../../src/synth_plot/utils/metadata.py) | Build Python metadata for record fields. |
| [`utils/resources.py`](../../../../../src/synth_plot/utils/resources.py) | Locate bundled files in source and installed distributions. |
| [`utils/serialization.py`](../../../../../src/synth_plot/utils/serialization.py) | Encode project JSON and preserve the original identity and archive bytes. |
| [`utils/workers.py`](../../../../../src/synth_plot/utils/workers.py) | Run jobs in index order with bounded process submissions. |

Focused checks: [`tests/test_acceptance.py`](../../../../../tests/test_acceptance.py), [`tests/test_shards.py`](../../../../../tests/test_shards.py), [`tests/test_views.py`](../../../../../tests/test_views.py).

```related-files
[utils]
prefixes = ["src/synth_plot/utils/"]
files = [
    "tests/test_acceptance.py",
    "tests/test_shards.py",
    "tests/test_views.py",
]
```
