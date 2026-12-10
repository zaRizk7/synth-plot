# Views and corruptions

Start with `warp_sample` for geometry or `view_pair` for paired corruptions. Check image and annotation alignment, retained paths, and view identity. Read the configured corruption protocol with `catalog()`. Check that the composed warp maps from `base_sample_id` and matched stochastic steps share draws. `warp_sample` takes `maps=`, `antialias=` and `fill=`, records the first chart's size in `metadata["warp"]["source"]` and composes onto a recorded warp. `valid_region` marks pixels that map inside that chart. Map only the anatomy, landmark, and relationship geometry that synth-plot writes, and copy caller metadata unchanged. Follow metrics into `eval/`.

| Module | Responsibility |
| --- | --- |
| [`views/__init__.py`](../../../../../src/synth_plot/views/__init__.py) | Public imports for views operations and records. |
| [`views/corruptions.py`](../../../../../src/synth_plot/views/corruptions.py) | Build paired views with configured corruptions and counterfactuals. |
| [`views/transforms.py`](../../../../../src/synth_plot/views/transforms.py) | Warp sample images and their geometry together. |
| [`views/types.py`](../../../../../src/synth_plot/views/types.py) | Field types for chart warps and corruptions. |

Focused checks: [`tests/test_views.py`](../../../../../tests/test_views.py).

```related-files
[views]
prefixes = ["src/synth_plot/views/"]
files = [
    "configs/default/corruptions.toml",
    "notebooks/04-evaluation-and-robustness.ipynb",
    "tests/test_views.py",
    "tools/calibrate_corruptions.py",
    "src/synth_plot/eval/robustness.py",
    "src/synth_plot/sample/localization.py",
]
```
