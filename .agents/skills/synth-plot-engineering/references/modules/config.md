# Configuration

Start with `load_config` in `loader.py` for file and command-line overlays. Follow validation into `settings.py` and effective values into `Config` in `records.py`. Check defaults, replacement, export and reload, and relative paths for fonts and dataset preset files.

| Module | Responsibility |
| --- | --- |
| [`config/__init__.py`](../../../../../src/synth_plot/config/__init__.py) | Public imports for config operations and records. |
| [`config/appearance.py`](../../../../../src/synth_plot/config/appearance.py) | Validate conditional paint settings. |
| [`config/dataset.py`](../../../../../src/synth_plot/config/dataset.py) | Validate finite dataset settings and assign quotas. |
| [`config/defaults.py`](../../../../../src/synth_plot/config/defaults.py) | Load the default generation settings shipped with the package. |
| [`config/fonts.py`](../../../../../src/synth_plot/config/fonts.py) | Identify and verify user-supplied fonts. |
| [`config/loader.py`](../../../../../src/synth_plot/config/loader.py) | Load and validate generation settings from TOML and JSON overlays. |
| [`config/records.py`](../../../../../src/synth_plot/config/records.py) | Effective generation settings and split selection. |
| [`config/overlap.py`](../../../../../src/synth_plot/config/overlap.py) | Validate finite overlap rules and attempt limits. |
| [`config/settings.py`](../../../../../src/synth_plot/config/settings.py) | Generation settings, packaged defaults, and validation rules. |
| [`config/types.py`](../../../../../src/synth_plot/config/types.py) | Field types for generator settings and effective configuration. |

Focused checks: [`tests/test_dataset_config.py`](../../../../../tests/test_dataset_config.py), [`tests/test_splits.py`](../../../../../tests/test_splits.py), [`tests/test_custom_fonts.py`](../../../../../tests/test_custom_fonts.py).

```related-files
[config]
prefixes = ["src/synth_plot/config/"]
files = [
    "README.md",
    "docs/usage.md",
    "configs/default/generation.toml",
    "configs/default/themes.toml",
    "notebooks/02-configuration-and-targets.ipynb",
    "src/synth_plot/storage/archive.py",
    "tests/test_custom_fonts.py",
    "tests/test_dataset_config.py",
    "tests/test_splits.py",
]
```
