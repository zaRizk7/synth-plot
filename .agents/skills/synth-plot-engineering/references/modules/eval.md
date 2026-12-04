# Evaluation metrics

Start with `evaluate_sample` for mask and geometry scores or `robustness_report` for paired corrupted views. Follow matching to the shared assignment solver. Exercise sparse profiles, explicit series matches, masks on different pixel grids, and cases with insufficient evidence. Use common eligible sample IDs for cross-condition estimates.

| Module | Responsibility |
| --- | --- |
| [`eval/__init__.py`](../../../../../src/synth_plot/eval/__init__.py) | Public imports for eval operations and records. |
| [`eval/metrics.py`](../../../../../src/synth_plot/eval/metrics.py) | Measure chart segmentation, curve recovery, and view similarity. |
| [`eval/robustness.py`](../../../../../src/synth_plot/eval/robustness.py) | Measure robustness across paired chart views and severity levels. |
| [`eval/types.py`](../../../../../src/synth_plot/eval/types.py) | Field types for robustness measurements. |

Focused checks: [`tests/test_views.py`](../../../../../tests/test_views.py).

```related-files
[eval]
prefixes = ["src/synth_plot/eval/"]
files = [
    "configs/default/corruptions.toml",
    "notebooks/04-evaluation-and-robustness.ipynb",
    "src/synth_plot/fields/masks.py",
    "src/synth_plot/sample/localization.py",
    "tests/test_views.py",
]
```
