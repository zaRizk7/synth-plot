# Sample records and coordinates

Start with `Sample` and `Profile` in `records.py` and `Coordinates` in `coordinates.py`. Check both directions of coordinate conversion. Keep public targets distinct from retained geometry and check the digest of each format. Read `Sample.anatomy` and `Sample.landmarks` for typed geometry. Use left, top, right, bottom order for image boxes and plot bounds. Use a bottom-left origin for normalized plot coordinates. Convert the bounds at the archive and annotation digest boundaries.

`Coordinates.to_image_array` maps data points to image pixel edges in the
input array namespace. Custom axes use the adjacent knots to interpolate or
the nearest end segment to extrapolate. `Coordinates.to_data_array` maps image
pixel edges back to data units, and `AxisScale.inverse_array` inverts one axis
in the input namespace.

| Module | Responsibility |
| --- | --- |
| [`sample/__init__.py`](../../../../../src/synth_plot/sample/__init__.py) | Sample records and coordinate types. |
| [`sample/coordinates.py`](../../../../../src/synth_plot/sample/coordinates.py) | Axis scales and conversions between chart coordinate systems, with `plot_origin_extent` for the plot origin `(left, bottom)` and the extent `(right - left, y)`. Its `y_direction` selects `y`: `up` is `top - bottom`, which `Coordinates` subtracts and divides by, and `down` is `bottom - top`, which the loader frames use. A call computes only its own subtraction, so a degenerate box gives the same signed infinities, NaNs, and warnings as the base. |
| [`sample/fingerprints.py`](../../../../../src/synth_plot/sample/fingerprints.py) | Fingerprint the ground truth shared by samples and archives. |
| [`sample/localization.py`](../../../../../src/synth_plot/sample/localization.py) | Typed anatomy, artist boxes, and landmark records. |
| [`sample/records.py`](../../../../../src/synth_plot/sample/records.py) | Rendered samples and profiles that select their targets. |
| [`sample/types.py`](../../../../../src/synth_plot/sample/types.py) | Array and annotation value types shared by the sample pipeline. |

Focused checks: [`tests/test_geometry.py`](../../../../../tests/test_geometry.py), [`tests/test_shards.py`](../../../../../tests/test_shards.py), [`tests/test_release.py`](../../../../../tests/test_release.py).

```related-files
[sample]
prefixes = ["src/synth_plot/sample/"]
files = [
    "docs/usage.md",
    "notebooks/02-configuration-and-targets.ipynb",
    "tests/test_eval_inputs.py",
    "tests/test_eval_reference.py",
    "tests/test_geometry.py",
    "tests/test_release.py",
    "tests/test_shards.py",
]
```
