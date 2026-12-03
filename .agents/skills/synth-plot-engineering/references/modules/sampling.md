# Scene and expression sampling

Start with `sample_scene` and `sample_curve`. Follow named random streams, configured draws, and selectors into the expression and observation code. Preserve replay and check realized constraints when changing retries or ranges.

| Module | Responsibility |
| --- | --- |
| [`sampling/__init__.py`](../../../../../src/synth_plot/sampling/__init__.py) | Assemble deterministic scenes and retain the original sampling API. |
| [`sampling/complexity.py`](../../../../../src/synth_plot/sampling/complexity.py) | Measure chart complexity against a frozen training reference pool. |
| [`sampling/curves.py`](../../../../../src/synth_plot/sampling/curves.py) | Build observed curves from sampled expressions and observation settings. |
| [`sampling/draws.py`](../../../../../src/synth_plot/sampling/draws.py) | Resolve configured draws and their dependencies. |
| [`sampling/expression_functions.py`](../../../../../src/synth_plot/sampling/expression_functions.py) | Evaluate leaf expressions in normalized curve coordinates. |
| [`sampling/expressions.py`](../../../../../src/synth_plot/sampling/expressions.py) | Represent, evaluate, inspect, and sample curve expression trees. |
| [`sampling/keys.py`](../../../../../src/synth_plot/sampling/keys.py) | Derive stable sample identities and independent random streams. |
| [`sampling/observations.py`](../../../../../src/synth_plot/sampling/observations.py) | Select observation grids, gaps, and measurement noise. |
| [`sampling/rules.py`](../../../../../src/synth_plot/sampling/rules.py) | Validate and apply selection and holdout rules. |
| [`sampling/types.py`](../../../../../src/synth_plot/sampling/types.py) | Field types for sample addresses, scenes, curves, and expressions. |

Focused checks: [`tests/test_splits.py`](../../../../../tests/test_splits.py), [`tests/test_evaluation_splits.py`](../../../../../tests/test_evaluation_splits.py), [`tests/test_geometry.py`](../../../../../tests/test_geometry.py).

```related-files
[sampling]
prefixes = ["src/synth_plot/sampling/"]
files = [
    "configs/default/generation.toml",
    "tests/test_evaluation_splits.py",
    "tests/test_geometry.py",
    "tests/test_splits.py",
]
```
