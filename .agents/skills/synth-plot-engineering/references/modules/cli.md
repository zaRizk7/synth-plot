# Command-line interface

Start with command registration in `__init__.py`. Open the owning command module to trace option parsing through the same Python APIs used by library callers. Check help, exit status, output files, and the installed entry point.

| Module | Responsibility |
| --- | --- |
| [`cli/__init__.py`](../../../../../src/synth_plot/cli/__init__.py) | Command registration and entry point for synth-plot. |
| [`cli/__main__.py`](../../../../../src/synth_plot/cli/__main__.py) | Run the synth-plot command as a Python module. |
| [`cli/config.py`](../../../../../src/synth_plot/cli/config.py) | Commands for generation configuration. |
| [`cli/diagnostics.py`](../../../../../src/synth_plot/cli/diagnostics.py) | Commands for archive audit, inspection, benchmarking, and evaluation. |
| [`cli/generation.py`](../../../../../src/synth_plot/cli/generation.py) | Commands for sample replay and dataset generation. |
| [`cli/inspection.py`](../../../../../src/synth_plot/cli/inspection.py) | Write a standalone report with image-space annotation overlays. |
| [`cli/manifests.py`](../../../../../src/synth_plot/cli/manifests.py) | Commands for frozen evaluation manifests. |
| [`cli/releases.py`](../../../../../src/synth_plot/cli/releases.py) | Commands to prepare, fetch, and rebuild dataset releases. |
| [`cli/types.py`](../../../../../src/synth_plot/cli/types.py) | Reusable Typer option annotations for the CLI and project tools. |

Focused checks: [`tests/test_splits.py`](../../../../../tests/test_splits.py), [`tests/test_release.py`](../../../../../tests/test_release.py), [`tests/test_views.py`](../../../../../tests/test_views.py).

```related-files
[cli]
prefixes = ["src/synth_plot/cli/"]
files = [
    "notebooks/01-quickstart.ipynb",
    "tests/test_custom_fonts.py",
    "tests/test_release.py",
    "tests/test_splits.py",
    "tests/test_views.py",
]
```
