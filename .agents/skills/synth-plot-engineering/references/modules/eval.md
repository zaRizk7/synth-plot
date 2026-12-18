# Evaluation metrics

Start with `evaluate_sample` for mask and geometry scores or `robustness_report` for paired corrupted views. Follow matching to the shared assignment solver. Exercise sparse profiles, explicit series matches, masks on different pixel grids, and cases with insufficient evidence. Use common eligible sample IDs for cross-condition estimates.

Use `Evaluator` for loader predictions. Pass the loader definition and the
original chart source. Use batches that the same definition prepared. Call
`update` with each batch and its predictions. Call `report` for chart rows,
summary intervals, and optional instance rows. The evaluator scores each chart
once in `evaluator.py`. It gives the same matches and contributions to every
score that reads them. `reporting.py` keeps the chart measurements and reduces
them. Supply training pairs through `InstanceLossBatch`. A registered loss
receives native truth and the raw prediction, with `valid` and
`reduction="none"`. See the
[evaluation guide](../../../../../docs/usage.md#score-loader-predictions) for
examples and the report key migration.

Use `ChartPrediction` for one chart. Use `map_predictions` to bind arrays to
loaded targets in batch order. Use `to_source` to check the chart ID and map
geometry to top-left source pixel edges. Dense values keep their native grid
and stride. The mapper keeps the padded canvas and loader slot metadata.
Use `dense_to_source` to sample the native dense grid at the centers of
source pixels. Declare `spatial_first` or `spatial_last` when the shape
allows both layouts. Keep native values for losses. For a hard mask, apply
the threshold to the native values before projection.

Use `reference_curves` to recover paths from one dense target and stride. It
thresholds the native values, projects them to the source grid, and takes one
center per occupied column. The result keeps series slots, gaps, and the input
device. Each excluded slot has a reason. Set `truth_ceiling=True` to check the
stored truth paths for geometry that a raster can hide. The check uses the
function-of-x rules of `curves.domain`.

Use `metrics_settings()` to read the packaged metric defaults. A direct score
uses its packaged threshold when you omit that option. The dense scores take
their default tolerances and match threshold from these settings. Decorated
scores accept the reduction options of
[`utils/statistics.py`](../../../../../src/synth_plot/utils/statistics.py).

| Module | Responsibility |
| --- | --- |
| [`eval/__init__.py`](../../../../../src/synth_plot/eval/__init__.py) | Public imports for eval operations and records. |
| [`eval/axes.py`](../../../../../src/synth_plot/eval/axes.py) | Score aligned points from two axis projections. |
| [`eval/boxes.py`](../../../../../src/synth_plot/eval/boxes.py) | Score aligned boxes, plot corners, box detections, and legend links. `box_rankings` compares the boxes of each label once and ranks them for each IoU threshold. |
| [`eval/curves.py`](../../../../../src/synth_plot/eval/curves.py) | Score path distances, shared x support, series detections, and breaks. `series_evidence` measures each series pair once for all series scores. |
| [`eval/dense.py`](../../../../../src/synth_plot/eval/dense.py) | Score dense overlap, tolerance, skeletons, instance masks, field errors, ranked pixels, and structural similarity. |
| [`eval/evaluator.py`](../../../../../src/synth_plot/eval/evaluator.py) | Check the loader identity, score each source chart once, and pair instances for losses and report rows. |
| [`eval/inputs.py`](../../../../../src/synth_plot/eval/inputs.py) | Define prediction records, bind loader targets, and convert geometry to the source chart. |
| [`eval/keypoints.py`](../../../../../src/synth_plot/eval/keypoints.py) | Measure the distance between landmarks. Score keypoint detections. `match_keypoints` gives the one matching that all keypoint scores read. |
| [`eval/matching.py`](../../../../../src/synth_plot/eval/matching.py) | Match instance masks, resolve paired series IDs, pool evidence counts, order confidence scores, and rank detections. |
| [`eval/metrics.py`](../../../../../src/synth_plot/eval/metrics.py) | Export the standalone scores and evaluation functions. |
| [`eval/reference.py`](../../../../../src/synth_plot/eval/reference.py) | Recover one center per column from dense masks and report excluded series. |
| [`eval/reporting.py`](../../../../../src/synth_plot/eval/reporting.py) | Define the report records, score one sample or mask pair, and reduce chart measurements with a seeded bootstrap. |
| [`eval/robustness.py`](../../../../../src/synth_plot/eval/robustness.py) | Measure robustness across paired chart views and severity levels. Define `darkest_score` and `similarity`. |
| [`eval/settings.py`](../../../../../src/synth_plot/eval/settings.py) | Load packaged metric defaults. |
| [`eval/types.py`](../../../../../src/synth_plot/eval/types.py) | Types for predictions, loaded targets, series matches, and robustness measurements. |

Use [`tests/test_evaluator.py`](../../../../../tests/test_evaluator.py) to check loader predictions, retained instances, and reductions. Use [`tests/test_eval_contracts.py`](../../../../../tests/test_eval_contracts.py) to check the metric owners. Use [`tests/test_views.py`](../../../../../tests/test_views.py) to check report behavior. Use [`tests/test_eval_inputs.py`](../../../../../tests/test_eval_inputs.py) to check prediction records and source geometry. Use [`tests/test_eval_grids.py`](../../../../../tests/test_eval_grids.py) to check grid projection. Use [`tests/test_eval_curves.py`](../../../../../tests/test_eval_curves.py) to check curve, series, and break scores. Use [`tests/test_eval_localization.py`](../../../../../tests/test_eval_localization.py) to check box, keypoint, and legend scores. Use [`tests/test_eval_reference.py`](../../../../../tests/test_eval_reference.py) to check curve recovery. Use [`tests/test_eval_dense.py`](../../../../../tests/test_eval_dense.py) to check dense scores and [`tests/test_eval_settings.py`](../../../../../tests/test_eval_settings.py) to check the defaults.

```related-files
[eval]
prefixes = ["src/synth_plot/eval/"]
files = [
    "configs/default/corruptions.toml",
    "configs/default/metrics.toml",
    "docs/usage.md",
    "notebooks/04-evaluation-and-robustness.ipynb",
    "src/synth_plot/fields/masks.py",
    "src/synth_plot/loading/frames.py",
    "src/synth_plot/loading/prepare.py",
    "src/synth_plot/sample/localization.py",
    "src/synth_plot/split/audit.py",
    "src/synth_plot/utils/boxes.py",
    "src/synth_plot/utils/geometry.py",
    "src/synth_plot/utils/grids.py",
    "src/synth_plot/utils/masks.py",
    "src/synth_plot/utils/statistics.py",
    "tests/test_eval_arrays.py",
    "tests/test_eval_contracts.py",
    "tests/test_eval_curves.py",
    "tests/test_eval_dense.py",
    "tests/test_eval_grids.py",
    "tests/test_eval_inputs.py",
    "tests/test_eval_localization.py",
    "tests/test_eval_reference.py",
    "tests/test_eval_settings.py",
    "tests/test_evaluator.py",
    "tests/test_views.py",
]
```
