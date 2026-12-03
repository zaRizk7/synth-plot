# Versioning and commit rules

Start with the project versioning plugin. Follow commit checks into `tools/commit_rules.py` and validate the documented version transitions.

| Module | Responsibility |
| --- | --- |
| [`versioning.py`](../../../../../src/synth_plot/versioning.py) | Map project commits to package-version increments. |

Focused checks: [`tests/test_commit_rules.py`](../../../../../tests/test_commit_rules.py).

```related-files
[versioning]
files = [
    ".agents/skills/synth-plot-engineering/references/commits-and-versions.md",
    "pyproject.toml",
    "src/synth_plot/versioning.py",
    "tests/test_commit_rules.py",
    "tools/commit_rules.py",
]
```
