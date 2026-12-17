# Evaluation metrics

Start with `evaluate_sample` for mask and geometry scores or `robustness_report` for paired corrupted views. Follow matching to the shared assignment solver. Exercise sparse profiles, explicit series matches, masks on different pixel grids, and cases with insufficient evidence. Use common eligible sample IDs for cross-condition estimates.

| Module | Responsibility |
| --- | --- |
| [`eval/__init__.py`](../../../../../src/synth_plot/eval/__init__.py) | Public imports for eval operations and records. |
| [`eval/axes.py`](../../../../../src/synth_plot/eval/axes.py) | Score aligned points from two axis projections. |
| [`eval/curves.py`](../../../../../src/synth_plot/eval/curves.py) | Measure the distance between two paths. |
| [`eval/dense.py`](../../../../../src/synth_plot/eval/dense.py) | Score mask overlap and structural similarity. Use `utils.masks.mask_iou` for overlap. |
| [`eval/keypoints.py`](../../../../../src/synth_plot/eval/keypoints.py) | Measure the distance between landmarks. |
| [`eval/matching.py`](../../../../../src/synth_plot/eval/matching.py) | Match instance masks and resolve paired series IDs. |
| [`eval/metrics.py`](../../../../../src/synth_plot/eval/metrics.py) | Export the standalone scores and evaluation functions. |
| [`eval/reporting.py`](../../../../../src/synth_plot/eval/reporting.py) | Select the scores for the chart targets and assemble reports. |
| [`eval/robustness.py`](../../../../../src/synth_plot/eval/robustness.py) | Measure robustness across paired chart views and severity levels. Define `darkest_score` and `similarity`. |
| [`eval/types.py`](../../../../../src/synth_plot/eval/types.py) | Types for series matches and robustness measurements. |

Use [`tests/test_eval_contracts.py`](../../../../../tests/test_eval_contracts.py) to check the metric owners. Use [`tests/test_views.py`](../../../../../tests/test_views.py) to check report behavior.

```related-files
[eval]
prefixes = ["src/synth_plot/eval/"]
files = [
    "configs/default/corruptions.toml",
    "notebooks/04-evaluation-and-robustness.ipynb",
    "src/synth_plot/fields/masks.py",
    "src/synth_plot/sample/localization.py",
    "src/synth_plot/split/audit.py",
    "src/synth_plot/utils/masks.py",
    "tests/test_eval_arrays.py",
    "tests/test_eval_contracts.py",
    "tests/test_views.py",
]
```
