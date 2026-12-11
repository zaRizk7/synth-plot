# Loader definition

## Definition

`definition.py` owns the definition and its checks.

- Overlays merge as the packaged defaults, files, a table, then settings. Field options merge as defaults, then the user's `[options.<name>]`. A geometry `size` replaces the earlier size whole. An unknown field, an unknown key, or an option that does not apply to its field fails with the key in the message.
- `split_fields` and `split_geometry` give each split its fields and sizes. `option_of` returns a field's options as the class its consumer expects, and `required_option` beside it rejects an unset option that the field needs, naming the key.
- `strides` takes an integer or an array, and `MapOptions.levels` lists its strides either way. The load rejects a stride below 1, an empty array, and a repeated stride, naming `options.<field>.strides`.
- `check_coordinates` owns which frames take a signed range or pixel centers, and rejects boxes in `data`. It runs at load, with the key in the message, and on each conversion.

| Module | Responsibility |
| --- | --- |
| [`loading/__init__.py`](../../../../../src/synth_plot/loading/__init__.py) | Public imports for the loader definition and prepared charts. |
| [`loading/definition.py`](../../../../../src/synth_plot/loading/definition.py) | Load and validate the loader definition, with its split rules and fingerprint. |
| [`loading/types.py`](../../../../../src/synth_plot/loading/types.py) | Field types for the loader definition, placement, frames, records, and items, with the `Options` and `EncodedField` unions, `ChartKey`, `FrameName`, `BoxFormat`, and `EmptyPolicy`. |

Focused checks are in [`tests/test_loading.py`](../../../../../tests/test_loading.py), with the shared chart, empty chart, definition, frame context, and item comparison helpers in [`tests/loading_support.py`](../../../../../tests/loading_support.py). The warp that placement uses is checked in [`tests/test_views.py`](../../../../../tests/test_views.py).

- Definition: `test_strides_reject_invalid_values`, `test_definition_mappings_reject_assignment`, `test_definition_mappings_reject_every_change`, `test_definition_mappings_reject_initialising_again`, and `test_definition_pickles_with_read_only_mappings`.

```related-files
[loading]
prefixes = ["src/synth_plot/loading/"]
files = [
    "configs/default/loading.toml",
    "docs/usage.md",
    "src/synth_plot/config/loader.py",
    "src/synth_plot/fields/landmarks.py",
    "src/synth_plot/fields/masks.py",
    "src/synth_plot/fields/paths.py",
    "src/synth_plot/render/layers.py",
    "src/synth_plot/views/transforms.py",
    "tests/loading_support.py",
    "tests/test_loading.py",
    "tests/test_views.py",
]
```
