# PyTorch adapter

Start with `Loading.loader`, which imports `build_loader` from `loader.py` only when called. `build_loader` wraps the dataset in `Prepared`, orders it with `EpochSampler`, batches that order with `SizedBatchSampler`, and returns a `Loader`. `Collate` in `collation.py` pads the prepared items into a `Batch`, which `batch.py` owns with its `Chart` and `SeriesView` selections. `Loading` in `loading/definition.py` holds the definition that every part checks. The [usage guide](../../../../../docs/usage.md) states the public behavior.

## Loader

`loader.py` builds the loader of one split.

- `build_loader` takes the split from `dataset.split`, the seed from `dataset.identity` unless one is given, and the rank and world size from `torch.distributed` when it is initialized.
- `Loader` is the `DataLoader` subclass that owns the one cast of `Prepared` to a torch `Dataset`. It uses persistent workers when `workers > 0`, takes `pin_memory` from `torch.cuda.is_available()` by default, and has `set_epoch` and `describe()`. `describe()` reports the `loading` fingerprint, the `dataset` identity, the `split`, the `count`, and the `synth_plot` version.
- Keep spawned-worker tests to two workers and a few charts.

## Sampling

`sampler.py` orders the charts and batches them with their output size indices.

- `EpochSampler` shuffles only `train`, and `SizedBatchSampler` draws size indices only from `split_geometry(split).size`. One size gives 0. `batch` draws `choose_size` from `seed:epoch:rank:batch`. `chart` gives None, and `Prepared` passes it to `prepare`, which draws by the sample ID.
- `aspect` reads each chart's size once through the `source_size` that `build_loader` passes, `Dataset.source_size`, which resolves a generator's spec without rendering and reads an archive chart. It groups the charts with `aspect_group` and forms batches within each group in the epoch order of all charts. It deals the batches to the replicas in turn, repeating or truncating to a multiple of the replicas in training like `EpochSampler`.
- Verify equal training batch counts of `EpochSampler` with the torch extra.

## Collation

`Collate(loading, split)` in `collation.py` is the collation function of `Prepared` items.

- It rejects an item prepared for another split, naming the chart and both splits. It rejects an item prepared by another definition: `Item.definition_fingerprint` holds `Loading.fingerprint()`, computed once per `Prepared` and once per direct `Loading.prepare` call, and `Collate` compares it with its own fingerprint, naming the chart and both fingerprints.
- The strides of each dense field come from the collator's definition. The canvas is the largest chart, rounded up to the least common multiple of the split geometry's `pad_multiple` and the largest requested stride, whether `strides` is an integer or an array. Each chart sits at the top left, and the bottom and right padding takes the geometry's `fill` and is never supervised, which the `canvas` frame and the later `unpadded()` rely on.
- A dense field pads each stride to `ceil(canvas / s)`. A field whose `strides` is an integer is one `FieldTensor` of `target`, `valid`, and `stride`. A field whose `strides` is an array is a `dict[int, FieldTensor]` keyed by stride in the array's order, and a key always equals its value's `stride`. `FieldTensor.stride` lets `unpadded()` crop a single level without the definition.
- Fields in `SERIES_MAPS` are `(N, S, ..., h, w)` and pad the series axis to the most `series_present` slots in the batch. The others are `(N, h, w, ...)`. The target is zero wherever it is not supervised, so the distance's `+inf` never reaches a batch. Bool stays bool, labels widen to int64, and floats become float32.
- `mask_instance_valid[field][stride]` holds Boolean eligibility for per-series
  masks and coverage. It combines `series_present` with one image-support
  check per chart. Requested fields and strides share the flags. Padding
  and charts without image support give false. A valid empty mask keeps
  its true flag.
- Records come from `Loading.encode` with the batch canvas as `(width, height)`, stay float64, and pad with `present` or `valid` false, zero coordinates, and -1 in `labels`, `series`, and `kind`. The masks, not the -1, mark padding. An encoding error names the chart's `sample_id`, and a record of the wrong type names its field and both types.
- A per-series field whose slot count differs from its item's `series_present` raises. Every tensor is a fresh copy, because an identity item may share arrays with its chart.

## Batches

`Batch` in `batch.py` holds the split, image, `valid`, transforms, sources, and the requested fields, then `series_present`.

- `to(device, non_blocking=False, *, coordinates=None)` and `pin_memory()` act on every tensor. `to` picks the record coordinates by field kind, which are the `keypoints` of `keypoints`, the `points` of `points`, the `boxes` of `boxes`, and `plot_box`, never by dtype. It finds the kind with `isinstance`, so a subclass of a record keeps its type through indexing, slicing and `to`, as `test_batch_keeps_a_record_subclass_when_selecting_and_casting` checks. It casts them to `coordinates` on every call, so a batch cast to float32 casts back to float64. With None it keeps their dtype, except on MPS, which gets float32. `torch.float64` for an MPS device raises a `ValueError` before any tensor moves. It keeps every other dtype.
- The fields are a `BatchFields` dict, whose missing key raises a `KeyError` naming the split and the fields it holds, and which survives `to`, `pin_memory`, pickling, and selection.
- `batch[i]` is a `Chart` and `batch[a:b]` a `Batch`, both views of the batch tensors with no copy, and `chart.fields` is a `BatchFields` of the same split, so it raises the same error. A chart keeps the padded canvas until `unpadded()` crops the images and each dense level to `ceil(h / s) × ceil(w / s)` of `transform.warp.size`. Records and `series_present` are not cropped, so records in the `canvas` frame stay relative to the batch canvas.
- `chart.series` yields a `SeriesView` for each present slot in order, with the `[slot]` slice of every loaded per-series map, the slot's `points` row, and the present keypoints of that slot, or `None` when the split loads no keypoints. A chart without present series gives `()`. In `instance`, slot `s` has value `s + 1`.
- Slices and views preserve the mask flags. A chart drops the batch axis.
  Unpadding leaves the flags as they are.
- `Collate` sets `definition_fingerprint` to `Loading.fingerprint()`.
  Slices, chart selections, unpadding, device moves, and pinning keep it.

## Losses

Pass probabilities to [`soft_dice_loss`](../../../../../src/synth_plot/losses.py).
Pass `field.valid` for cell support. Use the compact mask flags for
instance eligibility. Use `batchmean` to divide the total by the chart
count. Use `instance_mean` to divide by the eligible mask count.

Pass aligned `xyxy` boxes to
[`generalized_box_iou_loss`](../../../../../src/synth_plot/losses.py). Pass
the box presence flags as `valid`. It uses the same `overlaps` geometry as
the box scores. Check both losses
with [`tests/test_losses.py`](../../../../../tests/test_losses.py).

## Boxes

`torch.convert_boxes` and `torch.boxes.convert_boxes` are the shared `convert_boxes(boxes, source, target, *, reference=None)` in `utils/boxes.py`. Conversion keeps the device and stays differentiable. Integer layouts that need division follow PyTorch dtype promotion.

- Equal formats return the input, and `xywh`, `cxcywh`, and both sides of a delta keep a stored width and height without a corner round trip, so a narrow box survives float16. An unknown format names `source` or `target` and lists the accepted layouts.
- `dxdydwdh` takes a reference in the other side's format, converted to center and size. It rejects a missing or needless reference, deltas on both sides, and a reference width or height of 0 or less.

| Module | Responsibility |
| --- | --- |
| [`torch/__init__.py`](../../../../../src/synth_plot/torch/__init__.py) | Optional PyTorch adapter with `Loader`, `build_loader`, `Collate`, `Batch`, `Chart`, `SeriesView`, `EpochSampler`, `SizedBatchSampler`, and `convert_boxes`. Import this module after installing the torch extra. |
| [`torch/batch.py`](../../../../../src/synth_plot/torch/batch.py) | Hold a padded batch of one split, with its field tensors and records, and select charts and series from it. |
| [`torch/boxes.py`](../../../../../src/synth_plot/torch/boxes.py) | Keep the `torch.boxes.convert_boxes` import path for the shared converter in `utils/boxes.py`. |
| [`torch/collation.py`](../../../../../src/synth_plot/torch/collation.py) | Pad prepared charts of one split into a batch of dense fields, records, and series slots. |
| [`torch/loader.py`](../../../../../src/synth_plot/torch/loader.py) | Build a data loader of one split in one call. |
| [`torch/sampler.py`](../../../../../src/synth_plot/torch/sampler.py) | Order charts for an epoch across distributed replicas, and batch them with their output size indices. |
| [`torch/types.py`](../../../../../src/synth_plot/torch/types.py) | Field types for padded PyTorch batches, the batch, chart, and series field unions, `BoxCoding`, `BatchKeys`, and `LoaderOptions`. |

Focused checks are in [`tests/test_torch.py`](../../../../../tests/test_torch.py). It prepares charts with the shared helpers in [`tests/loading_support.py`](../../../../../tests/loading_support.py).

- Loader: `test_loader_trains_a_tiny_model`, `test_describe_reports_fingerprints`, `test_loader_reads_rank_from_torch_distributed`, and `test_spawned_workers_match_in_process_batches`, which also pins pickling into spawned workers.
- Sampling: `test_batch_sizes_are_shared_and_repeatable`, `test_evaluation_uses_the_first_size_and_no_shuffle`, `test_aspect_batches_stay_within_one_group_in_epoch_order`, `test_aspect_batches_drop_and_deal_by_hand`, `test_distributed_ranks_get_disjoint_charts`, and `test_aspect_ranks_equal_batch_counts_cover_all_one_size_per_batch`.
- Whole entry points: `test_online_and_archive_loaders_give_identical_batches` compares a generator's loader with its ZIP archive's under one explicit `seed` for a whole epoch. `test_mixed_letterboxed_batch_maps_records_back_to_source` decodes a keypoint, a point, and a box of each chart in a mixed-size 512 × 512 batch to source pixels within 1e-6 px with `rtol=0`.
- Collation: `test_predict_batch_has_image_valid_and_transform_only`, `test_collate_rejects_items_of_another_definition`, `test_batched_scalar_stride_gives_one_level`, `test_batched_array_strides_give_a_stride_table`, `test_dense_fields_keep_their_layout_dtype_and_zeros`, `test_canvas_frame_uses_the_padded_canvas`, `test_canvas_frame_scales_points_and_boxes`, and `test_wrong_record_types_name_the_field`.
- Batches: `test_batch_rejects_float64_coordinates_for_mps_before_moving` (checked without MPS hardware), `test_batch_moves_coordinates_in_a_chosen_dtype`, `test_batch_casts_coordinates_again_after_a_cast`, and on a Mac `test_record_batches_move_to_mps`. Selection: `test_missing_field_names_the_split`, `test_batch_index_and_slice_are_views`, `test_series_view_gathers_one_series`, `test_series_view_skips_padded_slots_and_absent_fields`, `test_unpadded_crops_to_the_chart`, and `test_chart_source_identifies_the_chart`.
- Boxes: `test_box_deltas_match_the_reference_parameterization`, `test_half_precision_boxes_keep_their_width_and_height`, `test_box_formats_round_trip`, `test_box_deltas_need_one_valid_reference`, and `test_box_deltas_need_a_reference_with_positive_size`.

```related-files
[torch]
prefixes = ["src/synth_plot/torch/"]
files = [
    "notebooks/05-pytorch-training.ipynb",
    "docs/usage.md",
    "README.md",
    "src/synth_plot/loading/definition.py",
    "src/synth_plot/loading/geometry.py",
    "src/synth_plot/loading/prepare.py",
    "src/synth_plot/losses.py",
    "tests/loading_support.py",
    "tests/test_eval_arrays.py",
    "tests/test_losses.py",
    "tests/test_torch.py",
]
```
