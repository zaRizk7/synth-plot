"""Check the loader definition, placement, coordinate frames, and items."""

from pathlib import Path

import pytest

from synth_plot import Dataset, Generator, write_dataset


def test_online_dataset_from_config_names_its_split() -> None:
    from synth_plot.config import load_config

    data = Dataset.online(load_config(), 2, split="validation")
    assert data.split == "validation"
    assert data[0].metadata["split"] == "validation"
    assert data.identity != Dataset.online(load_config(), 2).identity


def test_online_dataset_from_config_defaults_to_train() -> None:
    from synth_plot.config import load_config

    assert Dataset.online(load_config(), 1).split == "train"


def test_split_needs_a_config() -> None:
    with pytest.raises(ValueError, match="split.*Config"):
        Dataset.online(Generator("ident"), 1, split="validation")


def test_generator_dataset_reports_split_and_identity() -> None:
    from synth_plot.utils.digest import identity_digest

    generator = Generator("ident")
    data = Dataset.online(generator, 1)
    assert data.split == "train"
    assert data.identity == identity_digest(generator.settings())


def test_archive_dataset_reports_split_and_identity(tmp_path: Path) -> None:
    from synth_plot.storage.bundles import Archive
    from synth_plot.storage.shards.reader import ShardArchive
    from synth_plot.storage.shards.writer import write_shards

    generator = Generator("ident")
    write_shards(generator, tmp_path / "tar", 1)
    write_dataset(generator, tmp_path / "zip", 1)
    shards, bundle = (Dataset.offline(tmp_path / name) for name in ("tar", "zip"))
    assert isinstance(shards.source, ShardArchive)
    assert isinstance(bundle.source, Archive)
    assert shards.split == bundle.split == "train"
    assert shards.identity == shards.source.manifest.configuration
    assert bundle.identity == bundle.source.configuration
    assert Dataset.online(generator, 1).identity not in (
        shards.identity,
        bundle.identity,
    )


def test_source_size_reads_the_untransformed_chart(tmp_path: Path) -> None:
    generator = Generator("ident")
    write_dataset(generator, tmp_path / "zip", 1)
    online = Dataset.online(generator, 1, lambda sample: sample.image[:2])
    archive = Dataset.offline(tmp_path / "zip", lambda sample: sample.image[:2])
    height, width = generator[0].image.shape[:2]
    assert online.source_size(0) == archive.source_size(0) == (width, height)


def test_dataset_rejects_a_negative_count() -> None:
    with pytest.raises(ValueError, match="nonnegative integer"):
        Dataset(Generator("count"), -1, lambda sample: sample)
