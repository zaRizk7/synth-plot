# Complexity and calibration

Make scoring changes in `sampling/complexity.py` and check the calibrated reference and quota tests.

| Module | Responsibility |
| --- | --- |
| [`sampling/complexity.py`](../../../../../src/synth_plot/sampling/complexity.py) | Score and calibrate chart difficulty. |

Focused checks: [`tests/test_evaluation_splits.py`](../../../../../tests/test_evaluation_splits.py).

```related-files
[complexity]
files = [
    "assets/references/complexity.json",
    "src/synth_plot/sampling/complexity.py",
    "tests/test_evaluation_splits.py",
    "tools/calibrate.py",
]
```
