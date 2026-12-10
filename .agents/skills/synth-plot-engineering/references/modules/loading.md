# Loader definition

Start with `Loading.load` in `definition.py`. It reads the packaged defaults in `configs/default/loading.toml`, then files, a table, and dotted settings in that order, with the shared overlay helpers in `config/loader.py`. Field options merge as defaults, then the preset, then the user's `[options.<name>]`. A geometry `size` replaces the earlier size whole. Check that an unknown field, an unknown key, or an option that does not apply to its field fails with the key in the message. Check that `split_fields` and `split_geometry` give each split its fields and sizes. The definition has its own `fingerprint()`, apart from `Config.fingerprint()`. Keep tunable values in `loading.toml` and fixed vocabularies, such as `BOX_CLASSES`, beside their code. Build the ink fields at an output stride with `ink_maps` in `maps.py`. It reuses `fields.masks.segmentation`: float fields come from block-averaged coverage, and bool and label fields from coverage above the `threshold`, so a thin stroke survives any stride. `downsample` zero-pads to whole blocks and averages over in-image pixels only. `draw_order` reads the one-based `metadata["draw_order"]` as zero-based indices. `ink_supervision` takes the field's stride explicitly, is true where any pixel of the cell is valid, and per-series fields also need a present slot, with one flag per slot. Build the path fields at a stride with `path_maps` in `maps.py`, after `scale_instances` divides the paths by the stride. Instances and `plot_box` are in the grid's own pixels, and each field takes `radius`, `steps`, or `sigma` from `Loading.options` through `option_of`, in grid pixels. It reuses `nearest_segments`, `landmark_fields`, and `landmark_heatmaps`, and `centerline_raster` redraws the edges through `render.layers.stroke_segments`, because only `render/` may import matplotlib. That stroke is a one pixel Agg line without path simplification. At identity it differs from the stored centerline in a few faint pixels. `path_supervision` takes the stride explicitly: `distance` is finite, `offset` and `tangent` need the finite `distance` on the grid, `affinity` needs both cells valid, and `landmark_heatmap` supervises channels with a peak or, with `empty = "negative"`, every channel of a present series. The package imports neither torch nor SciPy.

Place a chart with `place` in `geometry.py`. It returns a `Transform` over a `Warp` for the `none`, `resize`, `letterbox`, or `shorter_side` mode, and `content()` is the placed chart in whole output pixels. `apply_geometry` warps a chart by a `place` transform with `warp_sample` and returns the chart with a `valid` mask, which is the warp's valid region within `content()`. An identity placement returns the chart itself. `size_for` picks the output size index by `choose`: `chart` draws by the sample ID, `batch` by the batch key (the sample ID when there is none), and `aspect` takes the closest aspect ratio. `choose_size` draws with the weights from a hash of the key, so a chart always gets the same size. Convert record coordinates with `encode_points`, `decode_points`, `encode_boxes`, and `decode_boxes` in `frames.py`. They take output pixels, with boxes as left, top, right, bottom, and a `FrameContext` whose plot box and coordinates are in output pixels. `check_coordinates` in `definition.py` owns which frames take a signed range or pixel centres and rejects boxes in `data`. It runs at load, with the key in the message, and on each conversion. Check a frame or format change with `test_frames_round_trip_for_every_option`.

| Module | Responsibility |
| --- | --- |
| [`loading/__init__.py`](../../../../../src/synth_plot/loading/__init__.py) | Public imports for the loader definition. |
| [`loading/definition.py`](../../../../../src/synth_plot/loading/definition.py) | Load and validate the loader definition, with its split rules and fingerprint. |
| [`loading/frames.py`](../../../../../src/synth_plot/loading/frames.py) | Convert record points and boxes between output pixels and the coordinate frames. |
| [`loading/geometry.py`](../../../../../src/synth_plot/loading/geometry.py) | Place a source chart in an output size, warp it with a valid mask, and choose its size. |
| [`loading/maps.py`](../../../../../src/synth_plot/loading/maps.py) | Derive the ink and path fields at an output stride and their supervision masks. |
| [`loading/types.py`](../../../../../src/synth_plot/loading/types.py) | Field types for the loader definition, placement, and frames. |

Focused checks: [`tests/test_loading.py`](../../../../../tests/test_loading.py). Shared chart, definition, and frame context builders: [`tests/loading_support.py`](../../../../../tests/loading_support.py).

```related-files
[loading]
prefixes = ["src/synth_plot/loading/"]
files = [
    "configs/default/loading.toml",
    "src/synth_plot/config/loader.py",
    "tests/loading_support.py",
    "tests/test_loading.py",
]
```
