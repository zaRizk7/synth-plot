# Evaluation metrics

Start with `evaluate_sample` for mask and geometry scores or `robustness_report` for paired corrupted views. Follow matching to the shared assignment solver. Exercise sparse profiles, explicit series matches, masks on different pixel grids, and cases with insufficient evidence. Use common eligible sample IDs for cross-condition estimates.

Use `ChartPrediction` for one chart. Use `map_predictions` to bind arrays to
loaded targets in batch order. Use `to_source` to check the chart ID and map
geometry to top-left source pixel edges. Dense values keep their native grid
and stride. The mapper keeps the padded canvas and loader slot metadata.
Use `dense_to_source` to sample the native dense grid at the centers of
source pixels. Declare `spatial_first` or `spatial_last` when the shape
allows both layouts. Keep native values for losses. For a hard mask, apply
the threshold to the native values before projection.

| Module | Responsibility |
| --- | --- |
| [`eval/__init__.py`](../../../../../src/synth_plot/eval/__init__.py) | Public imports for eval operations and records. |
| [`eval/axes.py`](../../../../../src/synth_plot/eval/axes.py) | Score aligned points from two axis projections. |
| [`eval/curves.py`](../../../../../src/synth_plot/eval/curves.py) | Measure the distance between two paths. |
| [`eval/dense.py`](../../../../../src/synth_plot/eval/dense.py) | Score mask overlap and structural similarity. Use `utils.masks.mask_iou` for overlap. |
| [`eval/inputs.py`](../../../../../src/synth_plot/eval/inputs.py) | Define prediction records, bind loader targets, and convert geometry to the source chart. |
| [`eval/keypoints.py`](../../../../../src/synth_plot/eval/keypoints.py) | Measure the distance between landmarks. |
| [`eval/matching.py`](../../../../../src/synth_plot/eval/matching.py) | Match instance masks and resolve paired series IDs. |
| [`eval/metrics.py`](../../../../../src/synth_plot/eval/metrics.py) | Export the standalone scores and evaluation functions. |
| [`eval/reporting.py`](../../../../../src/synth_plot/eval/reporting.py) | Select the scores for the chart targets and assemble reports. |
| [`eval/robustness.py`](../../../../../src/synth_plot/eval/robustness.py) | Measure robustness across paired chart views and severity levels. Define `darkest_score` and `similarity`. |
| [`eval/settings.py`](../../../../../src/synth_plot/eval/settings.py) | Load packaged metric defaults. |
| [`eval/types.py`](../../../../../src/synth_plot/eval/types.py) | Types for predictions, loaded targets, series matches, and robustness measurements. |

Use [`tests/test_eval_contracts.py`](../../../../../tests/test_eval_contracts.py) to check the metric owners. Use [`tests/test_views.py`](../../../../../tests/test_views.py) to check report behavior. Use [`tests/test_eval_inputs.py`](../../../../../tests/test_eval_inputs.py) to check prediction records and source geometry. Use [`tests/test_eval_grids.py`](../../../../../tests/test_eval_grids.py) to check grid projection.

```related-files
[eval]
prefixes = ["src/synth_plot/eval/"]
files = [
    "configs/default/corruptions.toml",
    "configs/default/metrics.toml",
    "notebooks/04-evaluation-and-robustness.ipynb",
    "src/synth_plot/fields/masks.py",
    "src/synth_plot/loading/frames.py",
    "src/synth_plot/sample/localization.py",
    "src/synth_plot/split/audit.py",
    "src/synth_plot/utils/boxes.py",
    "src/synth_plot/utils/grids.py",
    "src/synth_plot/utils/masks.py",
    "tests/test_eval_arrays.py",
    "tests/test_eval_contracts.py",
    "tests/test_eval_grids.py",
    "tests/test_eval_inputs.py",
    "tests/test_views.py",
]
```
