# Public dataset API

Start with `Generator` for deterministic indexing and `Dataset` for online or offline access. Follow a spec into replay or archive loading. Check public imports, quota assignment, preset selection, and profile parity.

Changing the annotation profile keeps the finite sample ID. Archive
settings still include the profile. The finite dataset settings version
also binds resume to the sample identity rule. A finite generator keeps its
validated space snapshot when pickled. Copying it with a replacement space
validates and captures the replacement. The generator restores legacy
pickles when their saved recipes pass current validation.

`Dataset` also answers the loader's questions about its source:

- `Dataset.online` takes a `Generator`, or a `Config` with an optional `split` that defaults to `train`. A `split` given with a `Generator` raises `ValueError`.
- `Dataset.split` is the source's split.
- `Dataset.source_size(index)` gives a chart's width and height before the dataset's transform. A generator resolves the spec without rendering, and an archive reads the chart.
- `Dataset.identity` is `identity_digest(generator.settings())` for a generator, which differs by split, and the stored configuration digest for an archive. So a generator and the archive written from it have different identities.
- `Loading.loader` takes its split from `Dataset.split` and its default seed from `Dataset.identity`, so the two sources batch alike only when they get the same `seed`. Their items are identical either way.
- The root package also exports `load_config` and `Loading`, and imports no torch.

Check the first matching overlap rule before placement. A chart with
one curve skips placement. For a chart with two or more curves, place
curves only on a linear response axis in a space without holdouts.

| Module | Responsibility |
| --- | --- |
| [`__init__.py`](../../../../../src/synth_plot/__init__.py) | Synthetic scientific line plots and spatial training annotations. |
| [`dataset.py`](../../../../../src/synth_plot/dataset.py) | Deterministic sample access and optional transforms. |

Focused checks: [`tests/test_dataset_config.py`](../../../../../tests/test_dataset_config.py), [`tests/test_acceptance.py`](../../../../../tests/test_acceptance.py), [`tests/test_splits.py`](../../../../../tests/test_splits.py), [`tests/test_shards.py`](../../../../../tests/test_shards.py), [`tests/test_loading.py`](../../../../../tests/test_loading.py).

`tests/test_loading.py` pins the source questions: `test_archive_dataset_reports_split_and_identity` for the split and the identity, and `test_source_size_reads_the_untransformed_chart` for `source_size`.

```related-files
[dataset]
files = [
    "README.md",
    "docs/usage.md",
    "notebooks/01-quickstart.ipynb",
    "src/synth_plot/cli/generation.py",
    "src/synth_plot/config/dataset.py",
    "src/synth_plot/config/appearance.py",
    "src/synth_plot/render/agg.py",
    "src/synth_plot/sampling/__init__.py",
    "src/synth_plot/sampling/rules.py",
    "src/synth_plot/spec/appearance.py",
    "src/synth_plot/spec/selection.py",
    "src/synth_plot/config/overlap.py",
    "src/synth_plot/fields/overlap.py",
    "src/synth_plot/storage/bundles.py",
    "src/synth_plot/storage/shards/writer.py",
    "tests/test_dataset_config.py",
    "src/synth_plot/__init__.py",
    "src/synth_plot/dataset.py",
    "tests/test_acceptance.py",
    "tests/test_loading.py",
    "tests/test_shards.py",
    "tests/test_splits.py",
]
```
