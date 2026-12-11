# PyTorch adapter

## Collation

`Collate(loading, split)` in `collation.py` is the collation function of `Prepared` items.

- It rejects an item prepared for another split, naming the chart and both splits. It rejects an item prepared by another definition: `Item.definition_fingerprint` holds `Loading.fingerprint()`, computed once per `Prepared` and once per direct `Loading.prepare` call, and `Collate` compares it with its own fingerprint, naming the chart and both fingerprints.
- The strides of each dense field come from the collator's definition. The canvas is the largest chart, rounded up to the least common multiple of the split geometry's `pad_multiple` and the largest requested stride, whether `strides` is an integer or an array. Each chart sits at the top left, and the bottom and right padding takes the geometry's `fill` and is never supervised, which the `canvas` frame and the later `unpadded()` rely on.
- A dense field pads each stride to `ceil(canvas / s)`. A field whose `strides` is an integer is one `FieldTensor` of `target`, `supervised`, and `stride`. A field whose `strides` is an array is a `dict[int, FieldTensor]` keyed by stride in the array's order, and a key always equals its value's `stride`. `FieldTensor.stride` lets `unpadded()` crop a single level without the definition.
- Fields in `SERIES_MAPS` are `(N, S, ..., h, w)` and pad the series axis to the most `series_present` slots in the batch. The others are `(N, h, w, ...)`. The target is zero wherever it is not supervised, so the distance's `+inf` never reaches a batch. Bool stays bool, labels widen to int64, and floats become float32.
- Records come from `Loading.encode` with the batch canvas as `(width, height)`, stay float64, and pad with `present` or `valid` false, zero coordinates, and -1 in `labels`, `series`, and `kind`. The masks, not the -1, mark padding. An encoding error names the chart's `sample_id`, and a record of the wrong type names its field and both types.
- A per-series field whose slot count differs from its item's `series_present` raises. Every tensor is a fresh copy, because an identity item may share arrays with its chart.

## Batches

`Batch` in `batch.py` holds the split, image, `valid`, transforms, sources, and the requested fields, then `series_present`.

- `to(device, non_blocking=False, *, coordinates=None)` and `pin_memory()` act on every tensor. `to` picks the record coordinates by field kind, which are the `keypoints` of `keypoints`, the `points` of `points`, the `boxes` of `boxes`, and `plot_box`, never by dtype. It finds the kind with `isinstance`, so a subclass of a record keeps its type through indexing, slicing and `to`, as `test_batch_keeps_a_record_subclass_when_selecting_and_casting` checks. It casts them to `coordinates` on every call, so a batch cast to float32 casts back to float64. With None it keeps their dtype, except on MPS, which gets float32. `torch.float64` for an MPS device raises a `ValueError` before any tensor moves. It keeps every other dtype.
- The fields are a `BatchFields` dict, whose missing key raises a `KeyError` naming the split and the fields it holds, and which survives `to`, `pin_memory`, pickling, and selection.
- `batch[i]` is a `Chart` and `batch[a:b]` a `Batch`, both views of the batch tensors with no copy, and `chart.fields` is a `BatchFields` of the same split, so it raises the same error. A chart keeps the padded canvas until `unpadded()` crops the images and each dense level to `ceil(h / s) × ceil(w / s)` of `transform.warp.size`. Records and `series_present` are not cropped, so records in the `canvas` frame stay relative to the batch canvas.
- `chart.series` yields a `SeriesView` for each present slot in order, with the `[slot]` slice of every loaded per-series map, the slot's `points` row, and the present keypoints of that slot, or `None` when the split loads no keypoints. A chart without present series gives `()`. In `instance`, slot `s` has value `s + 1`.

| Module | Responsibility |
| --- | --- |
| [`torch/__init__.py`](../../../../../src/synth_plot/torch/__init__.py) | Optional PyTorch adapter. Import this module after installing the torch extra. |
| [`torch/batch.py`](../../../../../src/synth_plot/torch/batch.py) | Hold a padded batch of one split, with its field tensors and records, and select charts and series from it. |
| [`torch/collation.py`](../../../../../src/synth_plot/torch/collation.py) | Pad prepared charts of one split into a batch of dense fields, records, and series slots. |
| [`torch/types.py`](../../../../../src/synth_plot/torch/types.py) | Field types for padded PyTorch batches, the batch, chart, and series field unions, `BoxCoding`, `BatchKeys`, and `LoaderOptions`. |

Focused checks are in [`tests/test_torch.py`](../../../../../tests/test_torch.py). It prepares charts with the shared helpers in [`tests/loading_support.py`](../../../../../tests/loading_support.py).

- Collation: `test_predict_batch_has_image_valid_and_transform_only`, `test_collate_rejects_items_of_another_definition`, `test_batched_scalar_stride_gives_one_level`, `test_batched_array_strides_give_a_stride_table`, `test_dense_fields_keep_their_layout_dtype_and_zeros`, `test_canvas_frame_uses_the_padded_canvas`, `test_canvas_frame_scales_points_and_boxes`, and `test_wrong_record_types_name_the_field`.

```related-files
[torch]
prefixes = ["src/synth_plot/torch/"]
files = [
    "notebooks/05-pytorch-training.ipynb",
    "docs/usage.md",
    "src/synth_plot/loading/definition.py",
    "src/synth_plot/loading/geometry.py",
    "src/synth_plot/loading/prepare.py",
    "tests/loading_support.py",
    "tests/test_torch.py",
]
```
