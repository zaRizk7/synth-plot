# Field derivation

Start with `derive_targets` and `select_fields`. Follow native renderer geometry into instance paths, masks, dense fields, and landmarks. Check path validity, the per-path point limit, sparse profiles, and parity after transforms. Test both generation and spec replay when sampling bounds change. `landmark_fields` gives raster row `s` to series id `s + 1`, so a missing series leaves an empty row, as `test_landmark_raster_rows_follow_series_ids` checks.

| Module | Responsibility |
| --- | --- |
| [`fields/__init__.py`](../../../../../src/synth_plot/fields/__init__.py) | Select spatial targets and assemble the requested maps and metadata. |
| [`fields/instances.py`](../../../../../src/synth_plot/fields/instances.py) | Derive per-instance paths, point flags, and mathematical attributes. |
| [`fields/landmarks.py`](../../../../../src/synth_plot/fields/landmarks.py) | Yield typed landmarks with `landmarks`, mark them on a raster, and rasterize their heatmaps. `update_landmarks` writes them to metadata as JSON. |
| [`fields/masks.py`](../../../../../src/synth_plot/fields/masks.py) | Derive image-grid masks from ordered artist coverage, and read a chart's stored paint order with `paint_order`. It accepts an int, an integral float, or a base-10 integer string, and raises `ValueError` naming `draw_order` for a bool or any other value. |
| [`fields/overlap.py`](../../../../../src/synth_plot/fields/overlap.py) | Measure nearby footprints and intersection regions on the image grid. |
| [`fields/paths.py`](../../../../../src/synth_plot/fields/paths.py) | Sample native paths and measure their nearest segments and intersections. `step_slices` gives the cells of a grid whose affinity step stays inside it. |

Focused checks: [`tests/test_geometry.py`](../../../../../tests/test_geometry.py), [`tests/test_views.py`](../../../../../tests/test_views.py).

```related-files
[fields]
prefixes = ["src/synth_plot/fields/"]
files = [
    "tests/test_dataset_config.py",
    "src/synth_plot/config/overlap.py",
    "notebooks/02-configuration-and-targets.ipynb",
    "src/synth_plot/config/settings.py",
    "src/synth_plot/spec/replay.py",
    "tests/test_geometry.py",
    "tests/test_views.py",
]
```
