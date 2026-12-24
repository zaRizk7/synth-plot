# Loader definition

## Definition

`definition.py` owns the definition and its checks.

- Overlays merge as the packaged defaults, files, a table, then settings. Field options merge as defaults, then the user's `[options.<name>]`. A geometry `size` replaces the earlier size whole. An unknown field, an unknown key, or an option that does not apply to its field fails with the key in the message.
- `split_fields` and `split_geometry` give each split its fields and sizes. `option_of` returns a field's options as the class its consumer expects, and `required_option` beside it rejects an unset option that the field needs, naming the key.
- `strides` takes an integer or an array, and `MapOptions.levels` lists its strides either way. The load rejects a stride below 1, an empty array, and a repeated stride, naming `options.<field>.strides`.
- `check_coordinates` owns which frames take a signed range or pixel centers, and rejects boxes in `data`. It runs at load, with the key in the message, and on each conversion.

## Placement

`geometry.py` places a chart in an output size.

- `place` returns a `Transform` over a `Warp` for the `none`, `resize`, `letterbox`, or `shorter_side` mode. `content()` is the placed chart in whole output pixels.
- `apply_geometry` warps a chart by a `place` transform with `warp_sample` and returns the chart with a `valid` mask, which is `valid_region` of the warped chart. A pixel is valid when its replayed chart weight is at least `1 - 1e-6`, so a fill contribution below one millionth is ignored. The replay uses the filter of the image, so the mask is the rectangle of `content()` for an unwarped chart and drops the pixels that a chained chart does not fill. An identity placement returns the chart itself.
- `size_for` picks the output size index by `choose`: `chart` draws by the sample ID, `batch` by the batch key (the sample ID when there is none), and `aspect` takes the closest aspect ratio by the absolute log ratio, with the first listed size winning a tie. `choose_size` draws with the weights from a hash of the key, so a chart always gets the same size.

## Frames

`frames.py` converts record coordinates between output pixels and the frames.

- `encode_points` and `encode_boxes` take output pixels and return values in the selected frame. `decode_points` and `decode_boxes` take values in the selected frame and return output pixels. Boxes in output pixels are left, top, right, bottom, and encoded boxes follow the field's `format`, such as `xywh` or `cxcywh`. A `FrameContext` has a plot box and coordinates in output pixels.
- The `plot_area` and `centered` frames take their map from `sample.coordinates.plot_origin_extent`, which `Coordinates.to_plot_area` also uses with `y_direction="up"`. The loader asks for `"down"` and computes no extent itself. It gives `1 / width`, `-1 / height`, `-left / width`, and `bottom / height` with `height` as `bottom - top`, so a degenerate box gives the same signed infinities, NaNs, and warnings as the base loader.
- The `image` and `canvas` frames with pixel centers divide by the axis size less one, so an axis of one pixel raises a `ValueError` naming the frame and the axis. `edges` takes any size.

## Fields

`maps.py` builds the dense fields at an output stride.

- `ink_maps` reuses `fields.masks.segmentation`. Float fields (`FLOAT_INK_FIELDS`) come from block-averaged coverage and take no `threshold`. Bool and label fields come from coverage above the `threshold`, so a thin stroke survives any stride. `downsample` zero-pads to whole blocks and averages over in-image pixels only.
- `draw_order` reads the one-based `metadata["draw_order"]` as zero-based indices through `fields.masks.paint_order`, which the archive reader also uses with one policy for both readers, and falls back to series order.
- `ink_supervision` takes the field's stride explicitly and is true where any pixel of the cell is valid. Per-series fields also need a present slot, with one flag per slot.
- Instances and `plot_box` are in the grid's own pixels, and each field takes `radius`, `steps`, or `sigma` from `Loading.options` through `option_of`, in grid pixels. `path_fields` reuses `nearest_segments`, `landmark_fields`, and `landmark_heatmaps`. `centerline_raster` redraws the edges of series id `s + 1` in layer `s` through `render.layers.stroke_segments`, because only `render/` may import matplotlib. That stroke is a one pixel Agg line without path simplification, so at identity it differs from the stored centerline in a few faint pixels.
- `path_supervision` takes the stride explicitly. `distance` is finite, `offset` and `tangent` need the finite `distance` on the grid, `affinity` needs both cells valid, located with `fields.paths.step_slices` as the affinity itself is, and `landmark_heatmap` supervises channels with a peak or, with `empty = "negative"`, every channel of a present series.

| Module | Responsibility |
| --- | --- |
| [`loading/__init__.py`](../../../../../src/synth_plot/loading/__init__.py) | Public imports for the loader definition and prepared charts. |
| [`loading/definition.py`](../../../../../src/synth_plot/loading/definition.py) | Load and validate the loader definition, with its split rules and fingerprint. |
| [`loading/frames.py`](../../../../../src/synth_plot/loading/frames.py) | Convert record points and boxes between output pixels and the coordinate frames. |
| [`loading/geometry.py`](../../../../../src/synth_plot/loading/geometry.py) | Place a source chart in an output size, warp it with a valid mask, and choose its size. |
| [`loading/maps.py`](../../../../../src/synth_plot/loading/maps.py) | Derive the ink and path fields at an output stride and their supervision masks. |
| [`loading/types.py`](../../../../../src/synth_plot/loading/types.py) | Field types for the loader definition, placement, frames, records, and items, with the `Options` and `EncodedField` unions, `ChartKey`, `FrameName`, `BoxFormat`, and `EmptyPolicy`. |

Focused checks are in [`tests/test_loading.py`](../../../../../tests/test_loading.py), with the shared chart, empty chart, definition, frame context, and item comparison helpers in [`tests/loading_support.py`](../../../../../tests/loading_support.py). The warp that placement uses is checked in [`tests/test_views.py`](../../../../../tests/test_views.py).

- Definition: `test_strides_reject_invalid_values`, `test_definition_mappings_reject_assignment`, `test_definition_mappings_reject_every_change`, `test_definition_mappings_reject_initialising_again`, and `test_definition_pickles_with_read_only_mappings`.
- Placement: `test_placement_marks_the_content_rectangle_of_an_unwarped_chart`, `test_letterbox_marks_the_pixels_that_hold_the_whole_chart_weight`, `test_aspect_groups_split_tall_from_wide`, and `test_aspect_ties_go_to_the_first_listed_size`.

```related-files
[loading]
prefixes = ["src/synth_plot/loading/"]
files = [
    "configs/default/loading.toml",
    "docs/usage.md",
    "src/synth_plot/config/loader.py",
    "src/synth_plot/fields/landmarks.py",
    "src/synth_plot/fields/masks.py",
    "src/synth_plot/fields/paths.py",
    "src/synth_plot/render/layers.py",
    "src/synth_plot/views/transforms.py",
    "tests/loading_support.py",
    "tests/test_loading.py",
    "tests/test_views.py",
]
```
