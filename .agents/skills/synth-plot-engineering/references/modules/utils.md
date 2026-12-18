# Shared operations

Use the owning function for assignment, digest, serialization, image, path, and worker operations. Check any encoding or process change through affected callers. Preserve optional dependencies at their call sites.

| Module | Responsibility |
| --- | --- |
| [`utils/__init__.py`](../../../../../src/synth_plot/utils/__init__.py) | Shared helpers used across the package. |
| [`utils/assignment/__init__.py`](../../../../../src/synth_plot/utils/assignment/__init__.py) | Select one-to-one pairs from a matrix of scores. |
| [`utils/assignment/types.py`](../../../../../src/synth_plot/utils/assignment/types.py) | Result types for one-to-one assignment. |
| [`utils/boxes.py`](../../../../../src/synth_plot/utils/boxes.py) | Convert box layouts and reference deltas in the input array namespace. Check eligible boxes with `check_xyxy`. Compute intersection over union and generalized intersection over union with `overlaps`. |
| [`utils/digest.py`](../../../../../src/synth_plot/utils/digest.py) | Content and identity digests shared across the package. |
| [`utils/files.py`](../../../../../src/synth_plot/utils/files.py) | Manage temporary files on the destination filesystem. |
| [`utils/geometry.py`](../../../../../src/synth_plot/utils/geometry.py) | Own point, segment, and Chamfer distances. Reduce bounded pairwise blocks with `nearest_scores` and `chamfer`. Project offsets onto segments with `projection_fraction`. |
| [`utils/grids.py`](../../../../../src/synth_plot/utils/grids.py) | Select stride cells in float64 and gather values on their input device. |
| [`utils/images.py`](../../../../../src/synth_plot/utils/images.py) | Encode PNG files and decode RGB pixel arrays. |
| [`utils/masks.py`](../../../../../src/synth_plot/utils/masks.py) | Compute the mask overlap used by evaluation, the split audit, and `fields.masks`. Count mask areas and check cell and instance support. |
| [`utils/metadata.py`](../../../../../src/synth_plot/utils/metadata.py) | Build Python metadata for record fields. |
| [`utils/resources.py`](../../../../../src/synth_plot/utils/resources.py) | Locate bundled files in source and installed distributions. |
| [`utils/serialization.py`](../../../../../src/synth_plot/utils/serialization.py) | Encode project JSON and preserve the original identity and archive bytes. |
| [`utils/statistics.py`](../../../../../src/synth_plot/utils/statistics.py) | Own the `Contribution` and `MetricReducer` records. Apply label and chart reductions with `with_metric_reductions`. Reduce eligible loss terms with `reduce_loss_terms`. |
| [`utils/types.py`](../../../../../src/synth_plot/utils/types.py) | Define the shared box layouts, the Array API protocols, and the reduction options. Check arrays with `array_of` and `aligned_arrays`. |
| [`utils/workers.py`](../../../../../src/synth_plot/utils/workers.py) | Run jobs in index order with bounded process submissions. |

Greedy assignment accepts NumPy arrays and torch tensors. It keeps eligible scores in descending score, row, and column order. Exact assignment uses SciPy on demand.

Use [`tests/test_eval_arrays.py`](../../../../../tests/test_eval_arrays.py) to check both backends and shared box conversions. Use [`tests/test_eval_curves.py`](../../../../../tests/test_eval_curves.py) to check distances and Chamfer. Other checks: [`tests/test_acceptance.py`](../../../../../tests/test_acceptance.py), [`tests/test_shards.py`](../../../../../tests/test_shards.py), [`tests/test_views.py`](../../../../../tests/test_views.py).

```related-files
[utils]
prefixes = ["src/synth_plot/utils/"]
files = [
    "tests/test_acceptance.py",
    "tests/test_eval_arrays.py",
    "tests/test_eval_curves.py",
    "tests/test_eval_dense.py",
    "tests/test_eval_grids.py",
    "tests/test_losses.py",
    "tests/test_shards.py",
    "tests/test_views.py",
]
```
