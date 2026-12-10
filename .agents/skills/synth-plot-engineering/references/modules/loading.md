# Loader definition

Start with `Loading.load` in `definition.py`. It reads the packaged defaults in `configs/default/loading.toml`, then files, a table, and dotted settings in that order, with the shared overlay helpers in `config/loader.py`. Field options merge as defaults, then the preset, then the user's `[options.<name>]`. A geometry `size` replaces the earlier size whole. Check that an unknown field, an unknown key, or an option that does not apply to its field fails with the key in the message. Check that `split_fields` and `split_geometry` give each split its fields and sizes. The definition has its own `fingerprint()`, apart from `Config.fingerprint()`. Keep tunable values in `loading.toml` and fixed vocabularies, such as `BOX_CLASSES`, beside their code. The package imports neither torch nor SciPy.

| Module | Responsibility |
| --- | --- |
| [`loading/__init__.py`](../../../../../src/synth_plot/loading/__init__.py) | Public imports for the loader definition. |
| [`loading/definition.py`](../../../../../src/synth_plot/loading/definition.py) | Load and validate the loader definition, with its split rules and fingerprint. |
| [`loading/types.py`](../../../../../src/synth_plot/loading/types.py) | Field types for the loader definition. |

Focused checks: [`tests/test_loading.py`](../../../../../tests/test_loading.py). Shared chart and definition builders: [`tests/loading_support.py`](../../../../../tests/loading_support.py).

```related-files
[loading]
prefixes = ["src/synth_plot/loading/"]
files = [
    "configs/default/loading.toml",
    "src/synth_plot/config/loader.py",
    "tests/loading_support.py",
    "tests/test_loading.py",
]
```
