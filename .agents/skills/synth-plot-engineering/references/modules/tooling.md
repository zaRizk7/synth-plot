# Developer tools and verification

Use `verify.py` for local and hosted gates. Follow staged checks through `commit_rules.py` and `related_review.py`. Use the benchmark and calibration tools with their declared workloads. Review any changed command against its tests and the workflow.

| Module | Responsibility |
| --- | --- |
| [`tools/benchmark_profiles.py`](../../../../../tools/benchmark_profiles.py) | Measure declared workloads and process memory on POSIX hosts. |
| [`tools/calibrate.py`](../../../../../tools/calibrate.py) | Calibrate difficulty on a frozen prefix of the training namespace. |
| [`tools/calibrate_corruptions.py`](../../../../../tools/calibrate_corruptions.py) | Measure corruption severity against a fixed training prefix. |
| [`tools/commit_rules.py`](../../../../../tools/commit_rules.py) | Check staged changes and commit history with one set of repository rules. |
| [`tools/evaluation_reference.py`](../../../../../tools/evaluation_reference.py) | Build the fixed training feature prefix for evaluation distances. |
| [`tools/related_review.py`](../../../../../tools/related_review.py) | Generate module pointers and check review records against Git snapshots. |
| [`tools/normalize_notebooks.py`](../../../../../tools/normalize_notebooks.py) | Normalize saved teaching notebook outputs. |
| [`tools/release_build.py`](../../../../../tools/release_build.py) | Build a tagged release with a reproducible source timestamp. |
| [`tools/check_shard_publication.py`](../../../../../tools/check_shard_publication.py) | Check the bounded shard publication model. |
| [`tools/verify_installed_replay.py`](../../../../../tools/verify_installed_replay.py) | Compare CLI output with API replay in an installed environment. |
| [`tools/verify.py`](../../../../../tools/verify.py) | Run the same verification checks on local and hosted environments. |

The evaluation gate in `tools/verify.py` checks `src/synth_plot/eval/`:

- `metrics.py` holds only a docstring, imports, name aliases, and `__all__`.
- The report dispatchers in `EVAL_DISPATCHERS` use no arithmetic operator, reduction, or
  division call. Update that list when you rename or add a dispatcher.
- SciPy and scikit-image are not imported at module scope. TorchVision,
  Transformers, and `zipfile` are not imported.
- No import or attribute names a ZIP owner. Indexed shard access stays permitted.
- No call moves an array with `.cpu`, `.cuda`, `.to`, or `.numpy`.

The layer checks reject the Torch imports. The gate reads syntax only. It does
not follow an import alias to the function that the alias names.

Run `uv run --locked --no-sync ruff check .` to check lint.
Ruff permits up to 50 statements, 12 branches, and 15 local variables per
function. The maximum cyclomatic complexity is 10. Extract operations with a distinct
responsibility. Keep each operation with the subsystem that owns it.

[`tests/conftest.py`](../../../../../tests/conftest.py) clears the repository
variables that Git exports to hooks. The `pre-push` hook can then run the
suite without the git fixtures writing to the pushed repository.

Focused checks: [`tests/golden_reference.py`](../../../../../tests/golden_reference.py), [`tests/test_related_review.py`](../../../../../tests/test_related_review.py), [`tests/test_commit_rules.py`](../../../../../tests/test_commit_rules.py), [`tests/test_eval_contracts.py`](../../../../../tests/test_eval_contracts.py).

```related-files
[tooling]
prefixes = ["tools/"]
files = [
    ".agents/skills/benchmark-checklist/SKILL.md",
    ".agents/skills/create-formal-verification-skill/SKILL.md",
    ".agents/skills/create-verification-skill/SKILL.md",
    ".agents/skills/create-verification-skill/references/generate-and-replay.md",
    ".agents/skills/maintain-formal-verification-skill/SKILL.md",
    ".agents/skills/maintain-verification-skill/SKILL.md",
    ".agents/skills/synth-plot-engineering/SKILL.md",
    ".agents/skills/synth-plot-engineering/references/related-review.md",
    ".agents/skills/synth-plot-review/SKILL.md",
    ".agents/skills/synth-plot-implement-review/SKILL.md",
    ".agents/skills/verify-generate-and-replay/SKILL.md",
    ".agents/skills/verify-shard-publication/SKILL.md",
    ".githooks/commit-msg",
    ".githooks/pre-commit",
    ".githooks/pre-push",
    ".github/workflows/verify.yml",
    "configs/development/benchmarks.toml",
    "pyproject.toml",
    "tests/conftest.py",
    "tests/golden_reference.py",
    "tests/test_commit_rules.py",
    "tests/test_eval_contracts.py",
    "tests/test_related_review.py",
]
```

```related-files
[teaching-notebooks]
files = [
    "notebooks/01-quickstart.ipynb",
    "notebooks/02-configuration-and-targets.ipynb",
    "notebooks/03-replay-and-archives.ipynb",
    "notebooks/04-evaluation-and-robustness.ipynb",
    "notebooks/05-pytorch-training.ipynb",
    "notebooks/README.md",
    "pyproject.toml",
    "tests/test_normalize_notebooks.py",
    "tools/normalize_notebooks.py",
]
```

Review unassigned tracked artifacts through the repository fallback. Use
this group to check new documents, fixtures, assets, and configuration
files until they have a specific owner.

```related-files
[repository]
fallback = true
```
