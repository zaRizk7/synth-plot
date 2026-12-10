# Native renderer

Start with `render` in `__init__.py`. Follow each series from its native Agg artist to the coordinate transform and captured coverage layers. Exercise narrow domains, clipping, disjoint paths, and the render reference.

| Module | Responsibility |
| --- | --- |
| [`render/__init__.py`](../../../../../src/synth_plot/render/__init__.py) | Draw resolved charts and capture native geometry with Agg. |
| [`render/agg.py`](../../../../../src/synth_plot/render/agg.py) | Initialize Agg and resolve explicit font files. |
| [`render/artists.py`](../../../../../src/synth_plot/render/artists.py) | Create chart series, uncertainty artists, and foreground decorations. |
| [`render/axes.py`](../../../../../src/synth_plot/render/axes.py) | Set axis scales, limits, labels, and chart framing. |
| [`render/effects.py`](../../../../../src/synth_plot/render/effects.py) | Photometric changes that leave image coordinates fixed. |
| [`render/geometry.py`](../../../../../src/synth_plot/render/geometry.py) | Read native chart geometry from the final Agg drawing. |
| [`render/layers.py`](../../../../../src/synth_plot/render/layers.py) | Capture the requested Agg raster layers and spatial paths, and stroke path segments as one pixel layers. |
| [`render/types.py`](../../../../../src/synth_plot/render/types.py) | Field types for rendered artists and coverage layers. |

Focused checks: [`tests/test_geometry.py`](../../../../../tests/test_geometry.py), [`tests/test_custom_fonts.py`](../../../../../tests/test_custom_fonts.py), [`tests/fixtures/render-reference.json`](../../../../../tests/fixtures/render-reference.json).

```related-files
[render]
prefixes = ["src/synth_plot/render/"]
files = [
    "tests/fixtures/render-reference-linux-x86_64.json",
    "tests/fixtures/render-reference.json",
    "tests/test_custom_fonts.py",
    "tests/test_geometry.py",
]
```
