# Evaluation reservations and manifests

Start with `get_subset` and `reservation_matches` in `quotas.py`. Use `build_manifest` and `verify_manifest` for frozen sample identities. Check realized membership and consistency across prefixes. Test that the
root binds the selectors, parent root, configuration, and sample rows.
Regenerate a manifest made with the previous root format before verification.

| Module | Responsibility |
| --- | --- |
| [`split/__init__.py`](../../../../../src/synth_plot/split/__init__.py) | Evaluation splits, frozen reference features, and manifest APIs. |
| [`split/audit.py`](../../../../../src/synth_plot/split/audit.py) | Audit manifest distributions and image shortcuts. Use `utils.masks.mask_iou` for overlap. |
| [`split/manifest.py`](../../../../../src/synth_plot/split/manifest.py) | Build, verify, and select immutable evaluation manifests. |
| [`split/quotas.py`](../../../../../src/synth_plot/split/quotas.py) | Define release reservations and check specification capacity. |
| [`split/reference.py`](../../../../../src/synth_plot/split/reference.py) | Describe chart provenance and distance to the frozen training set. |
| [`split/types.py`](../../../../../src/synth_plot/split/types.py) | Field types for split quotas, manifests, and training references. |

Focused checks: [`tests/test_evaluation_splits.py`](../../../../../tests/test_evaluation_splits.py), [`tests/test_release.py`](../../../../../tests/test_release.py).

```related-files
[split]
prefixes = ["src/synth_plot/split/"]
files = [
    "assets/references/evaluation-reference.json",
    "configs/default/evaluation.toml",
    "README.md",
    "src/synth_plot/release/build.py",
    "src/synth_plot/release/verify.py",
    "src/synth_plot/utils/masks.py",
    "tests/test_evaluation_splits.py",
    "tests/test_release.py",
]
```
