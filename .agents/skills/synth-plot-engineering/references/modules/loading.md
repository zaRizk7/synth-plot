# Loader definition

Start with `Loading.load` in `definition.py`. It reads the packaged defaults in `configs/default/loading.toml`, then files, a table, and dotted settings, with the shared overlay helpers in `config/loader.py`. `Loading.prepare` turns one chart into an `Item`, `Loading.encode` converts its records to frames, and `Loading.loader` builds the PyTorch loader. Keep tunable values in `loading.toml` and fixed vocabularies, such as `BOX_CLASSES`, beside their code. The package imports neither torch nor SciPy, and only `Loading.loader` imports the torch layer, when it is called. The root package exports `Loading` and `load_config`. The [usage guide](../../../../../docs/usage.md) states the public behavior of each field.

## Definition

`definition.py` owns the definition and its checks.

- Overlays merge as the packaged defaults, files, a table, then settings. Field options merge as defaults, then the user's `[options.<name>]`. A geometry `size` replaces the earlier size whole. An unknown field, an unknown key, or an option that does not apply to its field fails with the key in the message.
- `split_fields` and `split_geometry` give each split its fields and sizes. `option_of` returns a field's options as the class its consumer expects, and `required_option` beside it rejects an unset option that the field needs, naming the key.
- `strides` takes an integer or an array, and `MapOptions.levels` lists its strides either way. The load rejects a stride below 1, an empty array, and a repeated stride, naming `options.<field>.strides`.
- `check_coordinates` owns which frames take a signed range or pixel centers, and rejects boxes in `data`. It runs at load, with the key in the message, and on each conversion.
- `fingerprint()` is separate from `Config.fingerprint()`. `Loading` holds `options` and `splits` as `ReadOnlyDict`, a dict subclass that raises a `TypeError` on assignment, deletion, the mutating methods, and a second `__init__`. So the fingerprint that `Prepared` and `Collate` compute once cannot go stale. A deliberate `dict.__setitem__(table, ...)` bypasses the subclass and is out of scope, because the guard only stops an accidental stale fingerprint. `Loading.__post_init__` wraps the tables with `msgspec.structs.force_setattr`, so a hand-built or `replace`d definition has them too. `ReadOnlyDict` rebuilds from its items when pickled, so a pickled definition keeps its fingerprint and stays read-only. `to_builtins` reads it as a dict, so the fingerprint is the one a plain dict gave. The dicts keep `Loading` unhashable, so use `fingerprint()` as its key.

## Placement

`geometry.py` places a chart in an output size.

- `place` returns a `Transform` over a `Warp` for the `none`, `resize`, `letterbox`, or `shorter_side` mode. `content()` is the placed chart in whole output pixels.
- `apply_geometry` warps a chart by a `place` transform with `warp_sample` and returns the chart with a `valid` mask, which is `valid_region` of the warped chart. A pixel is valid when its replayed chart weight is at least `1 - 1e-6`, so a fill contribution below one millionth is ignored. The replay uses the filter of the image, so the mask is the rectangle of `content()` for an unwarped chart and drops the pixels that a chained chart does not fill. An identity placement returns the chart itself.
- `size_for` picks the output size index by `choose`: `chart` draws by the sample ID, `batch` by the batch key (the sample ID when there is none), and `aspect` takes the closest aspect ratio by the absolute log ratio, with the first listed size winning a tie. `choose_size` draws with the weights from a hash of the key, so a chart always gets the same size.

## Frames

`frames.py` converts record coordinates between output pixels and the frames.

- `encode_points` and `encode_boxes` take output pixels and return values in the selected frame. `decode_points` and `decode_boxes` take values in the selected frame and return output pixels. Boxes in output pixels are left, top, right, bottom, and encoded boxes follow the field's `format`, such as `xywh` or `cxcywh`. A `FrameContext` has a plot box and coordinates in output pixels. Box layout conversions use `utils.boxes.convert_boxes` after the loader coerces the input to float64.
- The `plot_area` and `centered` frames take their map from `sample.coordinates.plot_origin_extent`, which `Coordinates.to_plot_area` also uses with `y_direction="up"`. The loader asks for `"down"` and computes no extent itself. It gives `1 / width`, `-1 / height`, `-left / width`, and `bottom / height` with `height` as `bottom - top`, so a degenerate box gives the same signed infinities, NaNs, and warnings as the base loader.
- `points_to_source` and `boxes_to_source` take record arrays in any of the loader frames and return source pixel edges in the input namespace and device. Invalid slots keep their values.
- `points_from_source` maps source pixel edges back to any of the loader frames in the input namespace and device. It reads the same frame maps as `encode_points`. Points in the `source_pixels` frame with edges stay unchanged.
- The `image` and `canvas` frames with pixel centers divide by the axis size less one, so an axis of one pixel raises a `ValueError` naming the frame and the axis. `edges` takes any size.

## Records

`records.py` builds the record targets in output pixels, and holds `Item`, `SourceRef`, and `FieldMap`.

- `KEYPOINT_KINDS` is the channel order of `landmark_heatmaps`. `keypoint_record` takes typed `Landmark` records from `fields.landmarks.landmarks`, so it needs no landmark raster or JSON round trip. A keypoint outside the canvas, given as width and height, is not visible.
- `point_record` puts series ID `s + 1` in row `s`, keeps the observed points, subsamples them with `unique(round(linspace(...)))`, and links two kept points only when no interval between them has a `break_reasons` entry.
- `box_record` lists the anatomy boxes in a fixed order, keeps the requested classes, and clips them to the placed content with `clip`. `in_frame` is true when the clipped box has area, and legend entries carry their series slot in `series`.

## Fields

`maps.py` builds the dense fields at an output stride.

- `ink_maps` reuses `fields.masks.segmentation`. Float fields (`FLOAT_INK_FIELDS`) come from block-averaged coverage and take no `threshold`. Bool and label fields come from coverage above the `threshold`, so a thin stroke survives any stride. `downsample` zero-pads to whole blocks and averages over in-image pixels only.
- `draw_order` reads the one-based `metadata["draw_order"]` as zero-based indices through `fields.masks.paint_order`, which the archive reader also uses with one policy for both readers, and falls back to series order.
- `ink_supervision` takes the field's stride explicitly and is true where any pixel of the cell is valid. Per-series fields also need a present slot, with one flag per slot.
- `path_fields` builds the path fields at a stride, after `scale_instances` divides the paths by the stride. It is a generator and the only operation that groups the fields by radius. It builds the groups in the order their first field appears in `names`, with `centerline` and `landmark_heatmap` as one group, so `prepare` meets the same error first as one field at a time would. A dense group yields its fields in `DENSE_FIELDS` order.
- With `distances=True`, `path_fields` gives only `offset` and `tangent` the distance at their radius, which `prepare` passes to `path_supervision`, and requests no other distance. Each radius group's projection lives in `_dense_group`. A supplementary distance, which `prepare` keeps only for the supervision of `offset` and `tangent`, is released before the next radius group or the centerline raster starts. It can stay alive through the supervision of a later field of the same group, as at the base. A requested `distance` is an output and stays in the item. `path_maps` returns the arrays alone, with the dense fields first and then `centerline` and `landmark_heatmap`, and keeps no distance.
- Instances and `plot_box` are in the grid's own pixels, and each field takes `radius`, `steps`, or `sigma` from `Loading.options` through `option_of`, in grid pixels. `path_fields` reuses `nearest_segments`, `landmark_fields`, and `landmark_heatmaps`. `centerline_raster` redraws the edges of series id `s + 1` in layer `s` through `render.layers.stroke_segments`, because only `render/` may import matplotlib. That stroke is a one pixel Agg line without path simplification, so at identity it differs from the stored centerline in a few faint pixels.
- `path_supervision` takes the stride explicitly. `distance` is finite, `offset` and `tangent` need the finite `distance` on the grid, `affinity` needs both cells valid, located with `fields.paths.step_slices` as the affinity itself is, and `landmark_heatmap` supervises channels with a peak or, with `empty = "negative"`, every channel of a present series.

## Items

`prepare.py` turns one chart into an `Item`.

- `Loading.prepare` calls `prepare`. It runs `requirements` first, which names the field, the missing stored data, and the profile setting that stores it. A chart without series stores no instances, so `requirements` reads the stored target names in `metadata["field_tiers"]`, which `fields.derive_targets` writes, to tell whether the profile kept the paths. `has_paths` owns this check.
- `prepare` picks the size with `size_for` unless a size index is given, places the chart, and warps only `coverage` and `visible_coverage`, and only when an ink field is requested. Every field comes from the stored paths, those two coverage maps, and the anatomy, never from another stored map. A size index outside the split's `geometry.size` raises.
- `Item.maps` holds each requested ink and path field by name. A field whose `strides` is an integer, the packaged default of 1, is one `FieldMap` of `target` and `valid`. A field whose `strides` is an array, even of one entry, is a table of `FieldMap` keyed by stride in the array's order. The option's type decides the shape. Path fields with one radius share one projection, and offset and tangent are supervised where the distance at their own radius is finite.
- `series_present` marks the slots whose instance exists. It counts the coverage slots when the chart stores coverage, the largest series id of the paths otherwise, and the entries of `metadata["curve_provenance"]`, which every generated and archived chart stores, when it has neither. Coverage and provenance that disagree raise a `ValueError` naming both counts, and an empty provenance list is a chart with zero series. `prepare` counts the slots and runs this check on the source chart before placement, because a placement keeps only the maps its fields need. A split with fields needs one of the three.
- Sparse series ids keep their slots. `prepare` passes the slot count to `point_record` and `path_maps`, so points, centerline, and landmark heatmaps give a missing series a zero row with no supervision. The per-series ink fields (`coverage`, `visible_coverage`, `occluded_coverage`, `amodal`, `multilabel`, and `visible_multilabel`) are zeroed in those slots on a copy, because an identity placement shares the stored coverage.
- `source_dense_fields` builds the named ink and path fields of a source chart at stride 1, with every pixel valid, and returns them with the series flags. It builds them with the grid operation that `prepare` uses. It leaves out a field whose stored data the chart lacks, and keeps the fields of a chart without series.
- At an identity placement an item may share arrays with the source chart. `distance` is `+inf` beyond its radius in an item, and `Collate` zeroes every unsupervised entry. The records, `coordinates`, and `plot_box` stay in output pixels. The `predict` split, or a split without fields, fills only the image, `valid`, the transform, and the `SourceRef`.
- `Loading.encode` converts the records that a split loads from output pixels to their frames and formats, starts each record's error with its field name, keeps point padding at zero, gives points an empty link axis when `links = false`, and needs the batch `canvas` for the `canvas` frame.
- Each item keeps the definition's fingerprint in `definition_fingerprint`. `Prepared` is the picklable map-style dataset of items, and it computes the fingerprint once. Its key is a chart index, or a chart index and a size index from a batch sampler, where a size of None draws the size as a plain index does.

| Module | Responsibility |
| --- | --- |
| [`loading/__init__.py`](../../../../../src/synth_plot/loading/__init__.py) | Public imports for the loader definition and prepared charts. |
| [`loading/definition.py`](../../../../../src/synth_plot/loading/definition.py) | Load and validate the loader definition, with its split rules and fingerprint. |
| [`loading/frames.py`](../../../../../src/synth_plot/loading/frames.py) | Convert record points and boxes between output pixels and the coordinate frames. Use `points_to_source`, `points_from_source`, and `boxes_to_source` for evaluation arrays. |
| [`loading/geometry.py`](../../../../../src/synth_plot/loading/geometry.py) | Place a source chart in an output size, warp it with a valid mask, and choose its size. |
| [`loading/maps.py`](../../../../../src/synth_plot/loading/maps.py) | Derive the ink and path fields at an output stride and their supervision masks. |
| [`loading/prepare.py`](../../../../../src/synth_plot/loading/prepare.py) | Prepare one chart as an item of the fields its split loads, encode its records, and serve items as a dataset. |
| [`loading/records.py`](../../../../../src/synth_plot/loading/records.py) | Hold the prepared `Item` with its `SourceRef` and `FieldMap` fields, and build the keypoint, point, and box records in output pixels. |
| [`loading/types.py`](../../../../../src/synth_plot/loading/types.py) | Field types for the loader definition, placement, frames, records, and items, with the `Options` and `EncodedField` unions, `ChartKey`, `FrameName`, `BoxFormat`, and `EmptyPolicy`. |

Focused checks are in [`tests/test_loading.py`](../../../../../tests/test_loading.py), with the shared chart, empty chart, definition, frame context, and item comparison helpers in [`tests/loading_support.py`](../../../../../tests/loading_support.py). The warp that placement uses is checked in [`tests/test_views.py`](../../../../../tests/test_views.py).

- Definition: `test_strides_reject_invalid_values`, `test_definition_mappings_reject_assignment`, `test_definition_mappings_reject_every_change`, `test_definition_mappings_reject_initialising_again`, and `test_definition_pickles_with_read_only_mappings`.
- Placement: `test_placement_marks_the_content_rectangle_of_an_unwarped_chart`, `test_letterbox_marks_the_pixels_that_hold_the_whole_chart_weight`, `test_aspect_groups_split_tall_from_wide`, and `test_aspect_ties_go_to_the_first_listed_size`.
- Frames: `test_plot_area_frame_matches_the_base_on_degenerate_boxes`, `test_plot_area_frame_warns_once_like_the_base`, `test_pixel_centers_on_a_one_pixel_axis_name_the_field`, `test_frames_encode_hand_computed_values`, `test_points_round_trip_in_every_frame`, and `test_boxes_round_trip_in_every_frame_and_format`.
- Records: `test_points_keep_exact_links_when_subsampled`.
- Fields: `test_path_distance_is_released_after_use`.
- Items: `test_online_and_archive_items_are_identical` checks that a generator and both archive layouts give the same item. The others are `test_prepare_reads_no_stored_map_but_coverage`, `test_boxes_only_resize_checks_coverage_against_provenance`, `test_boxes_only_resize_keeps_the_coverage_slots`, `test_anatomy_only_charts_count_series_from_provenance`, `test_sparse_series_ids_keep_their_slots`, `test_sparse_series_ids_collate_in_their_slots`, and `test_absent_series_slots_have_zero_ink_rows`.

```related-files
[loading]
prefixes = ["src/synth_plot/loading/"]
files = [
    "configs/default/loading.toml",
    "docs/usage.md",
    "src/synth_plot/config/loader.py",
    "src/synth_plot/eval/inputs.py",
    "src/synth_plot/fields/landmarks.py",
    "src/synth_plot/fields/masks.py",
    "src/synth_plot/fields/paths.py",
    "src/synth_plot/render/layers.py",
    "src/synth_plot/views/transforms.py",
    "tests/loading_support.py",
    "tests/test_eval_arrays.py",
    "tests/test_eval_grids.py",
    "tests/test_eval_inputs.py",
    "tests/test_eval_reference.py",
    "tests/test_loading.py",
    "tests/test_views.py",
]
```
