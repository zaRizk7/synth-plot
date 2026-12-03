# Field derivation

Start with `derive_targets` and `select_fields`. Follow native renderer geometry into instance paths, masks, dense fields, and landmarks. Check path validity, sparse profiles, and parity after transforms.

| Module | Responsibility |
| --- | --- |
| [`fields/__init__.py`](../../../../../src/synth_plot/fields/__init__.py) | Select spatial targets and assemble the requested maps and metadata. |
| [`fields/instances.py`](../../../../../src/synth_plot/fields/instances.py) | Derive per-instance paths, point flags, and mathematical attributes. |
| [`fields/landmarks.py`](../../../../../src/synth_plot/fields/landmarks.py) | Place landmarks and rasterize their heatmaps. |
| [`fields/masks.py`](../../../../../src/synth_plot/fields/masks.py) | Derive image-grid masks from ordered artist coverage. |
| [`fields/paths.py`](../../../../../src/synth_plot/fields/paths.py) | Sample native paths and measure their nearest segments and intersections. |

Focused checks: [`tests/test_geometry.py`](../../../../../tests/test_geometry.py), [`tests/test_views.py`](../../../../../tests/test_views.py).

```related-files
[fields]
prefixes = ["src/synth_plot/fields/"]
files = [
    "notebooks/02-configuration-and-targets.ipynb",
    "tests/test_geometry.py",
    "tests/test_views.py",
]
```
