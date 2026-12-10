# PyTorch adapter

Pass `Collate(loading, split)` to a `DataLoader` as the collation function of `Prepared` items. It rejects an item prepared for another split. The canvas is the largest chart, rounded up to the least common multiple of the split geometry's `pad_multiple` and the largest requested stride. Each chart sits at the top left, and the bottom and right padding takes the geometry's `fill` and is never supervised, which the `canvas` frame and the later `unpadded()` rely on. A dense field pads each stride to `ceil(canvas / s)`. Fields in `SERIES_MAPS` are `(N, S, ..., h, w)` and pad the series axis to the most `series_present` slots in the batch. The others are `(N, h, w, ...)`. The target is zero wherever it is not supervised, so the distance's `+inf` never reaches a batch. Bool stays bool, labels widen to int64, and floats become float32. Records come from `Loading.encode` with the batch canvas as `(width, height)`, stay float64, and pad with `present` or `valid` false, zero coordinates, and -1 in `labels`, `series`, and `kind`. The masks, not the -1, mark padding. An encoding error names the chart's `sample_id`. A per-series field whose slot count differs from its item's `series_present` raises. Every tensor is a fresh copy, because an identity item may share arrays with its chart. `Batch` holds the split, image, `valid`, transforms, sources, and the requested fields, then `series_present`, with `to(device)` and `pin_memory()` over every tensor. Its fields are a `BatchFields` dict, whose missing key raises a `KeyError` naming the split and the fields it holds, and which survives `to`, `pin_memory`, pickling, and selection. `batch[i]` is a `Chart` and `batch[a:b]` a `Batch`, both views of the batch tensors with no copy, and `chart.fields` is a `BatchFields` of the same split, so it raises the same error. A chart keeps the padded canvas until `unpadded()` crops the images and each dense stride to `ceil(h / s) × ceil(w / s)` of `transform.warp.size`. Records and `series_present` are not cropped, so records in the `canvas` frame stay relative to the batch canvas. `chart.series` yields a `SeriesView` for each present slot in order, with the `[slot]` slice of every loaded per-series map, the slot's `points` row, and the present keypoints of that slot, or `None` when the split loads no keypoints. In `instance`, slot `s` has value `s + 1`. Check layouts, dtypes, and zero fill with `test_dense_fields_keep_their_layout_dtype_and_zeros`, the canvas frame with `test_canvas_frame_uses_the_padded_canvas` and `test_canvas_frame_scales_points_and_boxes`, the missing-field error with `test_missing_field_names_the_split`, selection with `test_batch_index_and_slice_are_views`, `test_series_view_gathers_one_series`, `test_series_view_skips_padded_slots_and_absent_fields`, `test_unpadded_crops_to_the_chart`, and `test_chart_source_identifies_the_chart`, and pickling with `test_collate_runs_in_a_spawned_worker`. Verify equal training batch counts of `EpochSampler` with the torch extra.

| Module | Responsibility |
| --- | --- |
| [`torch/__init__.py`](../../../../../src/synth_plot/torch/__init__.py) | Optional PyTorch adapter with `Collate`, `Batch`, `Chart`, `SeriesView`, and `EpochSampler`. Import this module after installing the torch extra. |
| [`torch/collate.py`](../../../../../src/synth_plot/torch/collate.py) | Pad prepared charts of one split into a batch of dense fields, records, and series slots, and select charts and series from it. |
| [`torch/sampler.py`](../../../../../src/synth_plot/torch/sampler.py) | Order charts for an epoch across distributed replicas. |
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
