"""Compare shard storage and replay with the online generator."""

from pathlib import Path
from tarfile import open as open_tar

import numpy as np
import pytest
from msgspec.json import decode as decode_json
from msgspec.json import encode as encode_json
from msgspec.msgpack import decode as decode_msgpack

from synth_plot import Dataset, Generator, SplitSpace


@pytest.mark.parametrize(
    ("format_name", "version", "retired"),
    [("zip", "0.8", 1), ("shard", "0.7", 2), ("spec", "0.7", 2)],
)
def test_archive_versions_require_current_minor(
    tmp_path: Path, format_name: str, version: str, retired: int
) -> None:
    """Publish minor versions and reject retired archive manifests."""
    from synth_plot import write_dataset
    from synth_plot.storage.shards.writer import write_shards

    source = Generator("archive-version", space=SplitSpace(sizes=((160, 120),)))

    def write() -> None:
        if format_name == "zip":
            write_dataset(source, tmp_path, count=1)
        else:
            write_shards(source, tmp_path, count=1, spec_only=format_name == "spec")

    write()
    path = tmp_path / "manifest.json"
    manifest = decode_json(path.read_bytes())
    assert manifest["schema"] == version
    assert Dataset.offline(tmp_path)[0].metadata["schema"] == "0.8"
    manifest["schema"] = retired
    path.write_bytes(encode_json(manifest))
    with pytest.raises(ValueError, match="schema"):
        Dataset.offline(tmp_path)
    with pytest.raises(ValueError, match="schema"):
        write()
    assert path.read_bytes() == encode_json(manifest)


def test_shard_formats_match_online_and_resume(tmp_path: Path) -> None:
    from synth_plot.storage.shards.writer import write_shards

    generator = Generator("indexed-shards", space=SplitSpace(sizes=((192, 128),)))
    roots = [tmp_path / item for item in ("serial", "parallel", "spec")]
    write_shards(generator, roots[0], 3, shard_size=2)
    write_shards(generator, roots[1], 3, shard_size=2, workers=2)
    write_shards(generator, roots[2], 3, shard_size=2, spec_only=True)
    with open_tar(roots[0] / "000000.tar") as bundle:
        names = bundle.getnames()
        assert len(names) == 4
        assert names[0].endswith(".png") and names[1].endswith(".gt.msgpack")
    for root in roots:
        result = Dataset.offline(root)
        assert len(result) == 3
        for index in range(3):
            expected = generator[index]
            item = result[index]
            np.testing.assert_array_equal(item.image, expected.image)
            assert item.metadata == expected.metadata
            assert item.maps.keys() == expected.maps.keys()
            for name in item.maps:
                np.testing.assert_array_equal(item.maps[name], expected.maps[name])
    bad = roots[0] / "000000.tar"
    original = bad.read_bytes()
    with bad.open("r+b") as file:
        file.seek(512)
        file.write(b"broken")
    good = roots[0] / "000001.tar"
    unaffected = good.stat().st_mtime_ns
    with pytest.raises(ValueError, match="checksum"):
        Dataset.offline(roots[0])[0]
    write_shards(generator, roots[0], 3, shard_size=2)
    assert bad.read_bytes() == original
    assert good.stat().st_mtime_ns == unaffected


def test_indexed_archive_can_expand_partial_shard(tmp_path: Path) -> None:
    from synth_plot.cli import main

    args = [
        "generate",
        str(tmp_path),
        "--seed",
        "append",
        "--format",
        "shard",
        "--shard-size",
        "2",
        "--set",
        "space.sizes=[[192,128]]",
    ]
    assert main([*args, "--count", "1"]) == 0
    first = Dataset.offline(tmp_path)[0]
    assert main([*args, "--count", "3"]) == 0
    result = Dataset.offline(tmp_path)
    assert len(result) == 3
    assert first.metadata == result[0].metadata
    assert main([*args, "--count", "1"]) == 2


def test_shard_defers_dense_fields_and_repairs_index(tmp_path: Path) -> None:

    from synth_plot.storage.shards.records import LazyMaps
    from synth_plot.storage.shards.writer import write_shards

    generator = Generator("partial", space=SplitSpace(sizes=((192, 128),)))
    write_shards(generator, tmp_path, 1)
    first = Dataset.offline(tmp_path)[0]
    assert isinstance(first.maps, LazyMaps)
    assert "distance" in first.maps and first.maps.cache is None
    assert first.maps["distance"].shape == (128, 192)
    assert first.maps.cache is not None
    index = tmp_path / "000000.json"
    good = index.read_bytes()
    payload = decode_json(good)
    payload["entries"][0]["record"]["offset"] += 1
    index.write_bytes(encode_json(payload))
    with pytest.raises(ValueError, match="checksum"):
        Dataset.offline(tmp_path)[0]
    write_shards(generator, tmp_path, 1)
    assert index.read_bytes() == good
    assert Dataset.offline(tmp_path)[0].metadata == first.metadata


def test_shard_records_a_failed_sample_key(tmp_path: Path) -> None:

    from synth_plot import Holdout
    from synth_plot.storage.shards.writer import write_shards

    generator = Generator("fails", space=SplitSpace(exclude=(Holdout(),), attempts=1))
    with pytest.raises(ValueError, match=r"Sample train/default\[0\]"):
        write_shards(generator, tmp_path, 1)
    report = decode_json((tmp_path / "failure.json").read_text(encoding="utf-8"))
    assert report["error"].startswith("Sample train/default[0]")
    assert not (tmp_path / "manifest.json").exists()


def test_compact_record_recovers_exact_paths_and_masks(tmp_path: Path) -> None:

    from synth_plot.storage.shards.records import Record
    from synth_plot.storage.shards.writer import write_shards

    generator = Generator("compact", space=SplitSpace(sizes=((192, 128),)))
    write_shards(generator, tmp_path, 1)
    with open_tar(tmp_path / "000000.tar") as bundle:
        member = next(
            item for item in bundle.getmembers() if item.name.endswith(".gt.msgpack")
        )
        stream = bundle.extractfile(member)
        assert stream is not None
        record = decode_msgpack(stream.read(), type=Record)
    assert record.version == "0.7"
    assert "instance" in record.deferred_masks and "instance" not in record.maps
    assert all("path_data" not in item.arrays for item in record.instances)
    expected, actual = generator[0], Dataset.offline(tmp_path)[0]
    for left, right in zip(expected.instances, actual.instances, strict=True):
        np.testing.assert_array_equal(left.path_data, right.path_data)
    for name in actual.maps:
        np.testing.assert_array_equal(expected.maps[name], actual.maps[name])


def test_coverage_delta_codec_is_lossless() -> None:
    from synth_plot.storage.shards.records import ArrayRecord

    random = np.random.default_rng(34)
    coverage = random.integers(0, 256, size=(3, 30, 40)).astype(np.float32) / 255
    visible = coverage.copy()
    visible[:, 2:4, 5:7] *= 0.2
    field = ArrayRecord.from_array("visible_coverage", visible, coverage)
    assert len(field.payload) < len(
        ArrayRecord.from_array("visible_coverage", visible).payload
    )
    np.testing.assert_array_equal(field.array(coverage), visible)
    with pytest.raises(ValueError, match="base coverage"):
        field.array()


def test_resume_repairs_mismatched_index_identity(tmp_path: Path) -> None:
    from synth_plot.storage.shards.writer import write_shards

    source = Generator("index identity", space=SplitSpace(sizes=((192, 128),)))
    write_shards(source, tmp_path, 1)
    index = tmp_path / "000000.json"
    original = index.read_bytes()
    payload = decode_json(original)
    payload["entries"][0]["sample_id"] = "0" * 40
    index.write_bytes(encode_json(payload))
    with pytest.raises(ValueError, match="identity mismatch"):
        Dataset.offline(tmp_path)[0]
    write_shards(source, tmp_path, 1)
    assert index.read_bytes() == original


def test_resume_checks_stored_profile_even_with_matching_index_config(
    tmp_path: Path,
) -> None:
    from shutil import copyfile

    from msgspec.structs import replace

    from synth_plot import Profile
    from synth_plot.storage.shards.writer import write_shards

    root, other = tmp_path / "expected", tmp_path / "wrong"
    source = Generator("resume stored targets", profile=Profile(targets=("binary",)))
    write_shards(source, root, 1)
    write_shards(replace(source, profile=Profile(targets=())), other, 1)
    index = root / "000000.json"
    expected = decode_json(index.read_bytes())
    wrong = decode_json((other / index.name).read_bytes())
    wrong["configuration"] = expected["configuration"]
    index.write_bytes(encode_json(wrong))
    copyfile(other / "000000.tar", root / "000000.tar")
    assert not Dataset.offline(root)[0].maps
    write_shards(source, root, 1)
    assert "binary" in Dataset.offline(root)[0].maps


@pytest.mark.parametrize("format_name", ("zip", "shard", "spec"))
def test_named_archives_reject_resume_across_evaluation_policies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, format_name: str
) -> None:
    from synth_plot import Profile, write_dataset
    from synth_plot.storage.shards.writer import write_shards

    source = Generator(
        "review",
        "test",
        SplitSpace(sizes=((192, 128),), quality=()),
        Profile(targets=("binary",)),
        subset="id",
    )
    settings = Generator.settings

    def previous_settings(generator: Generator) -> dict[str, object]:
        result = settings(generator)
        result.pop("evaluation_version", None)
        return result

    def write(count: int) -> None:
        if format_name == "zip":
            write_dataset(source, tmp_path, count)
        else:
            write_shards(source, tmp_path, count, spec_only=format_name == "spec")

    with monkeypatch.context() as old:
        old.setattr(Generator, "settings", previous_settings)
        write(1)
    with pytest.raises(ValueError, match="[Cc]onfiguration"):
        write(2)
    archive = Dataset.offline(tmp_path)
    assert len(archive) == 1
    assert archive[0].metadata["sample_id"] == source.spec(0).sample_id


@pytest.mark.parametrize("spec_only", [False, True])
def test_initial_marker_interruption_allows_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec_only: bool
) -> None:
    from synth_plot.storage.shards.writer import write_shards

    generator = Generator("initial-marker", space=SplitSpace(sizes=((192, 128),)))
    marker = tmp_path / "shard-configuration.json"
    write_bytes = Path.write_bytes
    write_text = Path.write_text

    def interrupted_bytes(path: Path, data: bytes) -> int:
        write_bytes(path, data[:1])
        raise OSError("interrupted marker write")

    def interrupted_text(path: Path, data: str, **kwargs: str) -> int:
        write_text(path, data[:1], **kwargs)
        raise OSError("interrupted marker write")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", interrupted_bytes)
        patch.setattr(Path, "write_text", interrupted_text)
        with pytest.raises(OSError, match="interrupted marker write"):
            write_shards(generator, tmp_path, 1, spec_only=spec_only)

    assert not marker.exists()
    assert not (tmp_path / "manifest.json").exists()
    write_shards(generator, tmp_path, 1, spec_only=spec_only)
    assert (
        Dataset.offline(tmp_path)[0].metadata["sample_id"]
        == generator.spec(0).sample_id
    )
