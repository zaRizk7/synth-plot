# PyTorch adapter

Pass `Collate(loading, split)` to a `DataLoader` as the collation function of `Prepared` items. It rejects an item prepared for another split. The canvas is the largest chart, rounded up to the least common multiple of the split geometry's `pad_multiple` and the largest requested stride. Each chart sits at the top left, and the bottom and right padding takes the geometry's `fill` and is never supervised, which the `canvas` frame and the later `unpadded()` rely on. A dense field pads each stride to `ceil(canvas / s)`. Fields in `SERIES_MAPS` are `(N, S, ..., h, w)` and pad the series axis to the most `series_present` slots in the batch. The others are `(N, h, w, ...)`. The target is zero wherever it is not supervised, so the distance's `+inf` never reaches a batch. Bool stays bool, labels widen to int64, and floats become float32. Records come from `Loading.encode` with the batch canvas as `(width, height)`, stay float64, and pad with `present` or `valid` false, zero coordinates, and -1 in `labels`, `series`, and `kind`. The masks, not the -1, mark padding. An encoding error names the chart's `sample_id`. A per-series field whose slot count differs from its item's `series_present` raises. Every tensor is a fresh copy, because an identity item may share arrays with its chart. `Batch` holds the split, image, `valid`, transforms, sources, and the requested fields, then `series_present`, with `to(device)` and `pin_memory()` over every tensor. Its fields are a `BatchFields` dict, whose missing key raises a `KeyError` naming the split and the fields it holds, and which survives `to`, `pin_memory`, and pickling. Check layouts, dtypes, and zero fill with `test_dense_fields_keep_their_layout_dtype_and_zeros`, the canvas frame with `test_canvas_frame_uses_the_padded_canvas` and `test_canvas_frame_scales_points_and_boxes`, the missing-field error with `test_missing_field_names_the_split`, and pickling with `test_collate_runs_in_a_spawned_worker`. Verify equal training batch counts of `EpochSampler` with the torch extra.

| Module | Responsibility |
| --- | --- |
| [`torch/__init__.py`](../../../../../src/synth_plot/torch/__init__.py) | Optional PyTorch adapter with `Collate`, `Batch`, and `EpochSampler`. Import this module after installing the torch extra. |
| [`torch/collate.py`](../../../../../src/synth_plot/torch/collate.py) | Pad prepared charts of one split into a batch of dense fields, records, and series slots. |
| [`torch/types.py`](../../../../../src/synth_plot/torch/types.py) | Field types for padded PyTorch batches. |

Focused checks: [`tests/test_torch.py`](../../../../../tests/test_torch.py). It prepares charts with the shared helpers in [`tests/loading_support.py`](../../../../../tests/loading_support.py).

```related-files
[torch]
prefixes = ["src/synth_plot/torch/"]
files = [
    "notebooks/05-pytorch-training.ipynb",
    "docs/usage.md",
    "src/synth_plot/loading/prepare.py",
    "tests/loading_support.py",
    "tests/test_torch.py",
]
```
