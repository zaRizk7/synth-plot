"""Exercise generation from the public dataset API through aligned targets."""

from pathlib import Path

import numpy as np

import synth_plot


def test_render_contract() -> None:
    assert hasattr(synth_plot, "Generator")
    generator = synth_plot.Generator("acceptance")
    sample = generator[3]
    assert sample.image.dtype == np.uint8
    assert sample.image.shape[2] == 3
    assert sample.maps["coverage"].shape[0] == len(sample.instances)
    assert np.array_equal(sample.maps["binary"], sample.maps["instance"] > 0)
    for instance in sample.instances:
        np.testing.assert_allclose(
            sample.to_data(instance.path_image), instance.path_data, atol=1e-10
        )
    np.testing.assert_array_equal(sample.image, generator[3].image)


def test_parallel_offline_round_trip_and_resume(tmp_path: Path) -> None:
    assert hasattr(synth_plot, "write_dataset")
    generator = synth_plot.Generator("acceptance")
    synth_plot.write_dataset(generator, tmp_path, 2, workers=2)
    synth_plot.write_dataset(generator, tmp_path, 3, workers=1)
    dataset = synth_plot.Dataset.offline(tmp_path)
    assert len(dataset) == 3
    for index in range(3):
        expected = generator[index]
        actual = dataset[index]
        assert actual.metadata == expected.metadata
        np.testing.assert_array_equal(actual.image, expected.image)
        np.testing.assert_array_equal(
            actual.maps["instance"], expected.maps["instance"]
        )


def test_recursive_holdout() -> None:
    assert hasattr(synth_plot, "SplitSpace")
    rules = (
        synth_plot.Holdout(families=("chaotic",)),
        synth_plot.Holdout(operators=("product",)),
    )
    space = synth_plot.SplitSpace(exclude=rules)
    for index in range(4):
        scene = synth_plot.Generator("input", space=space).scene(index)
        assert all(
            "chaotic" not in curve.expression.tags()[0] for curve in scene.curves
        )
        assert all(
            "product" not in curve.expression.tags()[1] for curve in scene.curves
        )


def test_exponential_axis_limits_include_observations() -> None:
    profile = synth_plot.Profile(
        points=False, masks=False, fields=False, mathematics=False, landmarks=False
    )
    space = synth_plot.SplitSpace(y_scales=(synth_plot.AxisScale("exponential"),))
    generator = synth_plot.Generator("sweep", space=space, profile=profile)
    sample = generator[2]
    for curve in generator.scene(2).curves:
        points = sample.to_image(np.column_stack((curve.x, curve.evaluate(curve.x))))[
            curve.observed
        ]
        assert np.all((0 <= points[:, 1]) & (points[:, 1] < sample.image.shape[0]))


def test_resume_repairs_bundle_with_corrupt_deflate_data(tmp_path: Path) -> None:
    from io import BytesIO
    from struct import unpack_from
    from zipfile import ZipFile

    source = synth_plot.Generator(
        "deflate repair", profile=synth_plot.Profile(targets=("points",))
    )
    synth_plot.write_dataset(source, tmp_path, 1)
    path = tmp_path / "000000000.zip"
    with ZipFile(path) as bundle:
        members = {name: bundle.read(name) for name in bundle.namelist()}
    arrays = bytearray(members["arrays.npz"])
    with ZipFile(BytesIO(arrays)) as bundle:
        member = bundle.infolist()[0]
    name_size, extra_size = unpack_from("<HH", arrays, member.header_offset + 26)
    payload_offset = member.header_offset + 30 + name_size + extra_size
    arrays[payload_offset] = 0b111
    members["arrays.npz"] = bytes(arrays)
    with ZipFile(path, "w") as bundle:
        for name, payload in members.items():
            bundle.writestr(name, payload)
    synth_plot.write_dataset(source, tmp_path, 1)
    assert synth_plot.Dataset.offline(tmp_path)[0].metadata == source[0].metadata


def test_zip_resume_repairs_arrays_from_another_sample(tmp_path: Path) -> None:
    """Reject and replace target arrays from a different chart."""
    from zipfile import ZipFile

    import pytest

    source = synth_plot.Generator(
        "review-zip-targets",
        space=synth_plot.SplitSpace(sizes=((240, 160),), quality=()),
        profile=synth_plot.Profile(targets=("binary",)),
    )
    synth_plot.write_dataset(source, tmp_path, 2)
    dataset = synth_plot.Dataset.offline(tmp_path)
    expected = dataset[0]
    assert not np.array_equal(expected.maps["binary"], dataset[1].maps["binary"])

    path = tmp_path / "000000000.zip"
    with ZipFile(path) as bundle:
        members = {name: bundle.read(name) for name in bundle.namelist()}
    with ZipFile(tmp_path / "000000001.zip") as bundle:
        members["arrays.npz"] = bundle.read("arrays.npz")
    with ZipFile(path, "w") as bundle:
        for name, payload in members.items():
            bundle.writestr(name, payload)

    with pytest.raises(ValueError, match="Target array checksum mismatch"):
        dataset[0]
    synth_plot.write_dataset(source, tmp_path, 2)
    actual = dataset[0]
    assert actual.metadata == expected.metadata
    np.testing.assert_array_equal(actual.image, expected.image)
    np.testing.assert_array_equal(actual.maps["binary"], expected.maps["binary"])


def test_zip_resume_repairs_missing_map_in_header(tmp_path: Path) -> None:
    """Reject a header that hides a stored target array."""
    from zipfile import ZipFile

    import pytest
    from msgspec.json import decode, encode

    from synth_plot.utils.digest import byte_sha256

    source = synth_plot.Generator(
        "review-cycle2",
        space=synth_plot.SplitSpace(sizes=((240, 160),)),
        profile=synth_plot.Profile(targets=("binary",)),
    )
    synth_plot.write_dataset(source, tmp_path, 1)
    path = tmp_path / "000000000.zip"
    with ZipFile(path) as bundle:
        members = {name: bundle.read(name) for name in bundle.namelist()}
    header = decode(members["sample.json"])
    assert header["maps"] == ["binary"]
    header["maps"] = []
    members["sample.json"] = encode(header)
    members["sample.sha256"] = byte_sha256(members["sample.json"]).encode("ascii")
    with ZipFile(path, "w") as bundle:
        for name, payload in members.items():
            bundle.writestr(name, payload)

    dataset = synth_plot.Dataset.offline(tmp_path)
    with pytest.raises(ValueError, match="Target array names"):
        dataset[0]
    synth_plot.write_dataset(source, tmp_path, 1)
    np.testing.assert_array_equal(dataset[0].maps["binary"], source[0].maps["binary"])


def test_zip_resume_repairs_duplicate_instance_records(tmp_path: Path) -> None:
    """Reject two ZIP header records that refer to one series."""
    from zipfile import ZipFile

    import pytest
    from msgspec.json import decode, encode

    from synth_plot.sample.fingerprints import annotation_digest
    from synth_plot.utils.digest import byte_sha256

    source = synth_plot.Generator(
        "cycle3-inventory-review",
        space=synth_plot.SplitSpace(sizes=((192, 128),), instances=(1, 1)),
        profile=synth_plot.Profile(targets=("binary", "points")),
    )
    synth_plot.write_dataset(source, tmp_path, 1)
    path = tmp_path / "000000000.zip"
    with ZipFile(path) as bundle:
        members = {name: bundle.read(name) for name in bundle.namelist()}
    header = decode(members["sample.json"])
    (record,) = header["instances"]
    header["instances"].append(record)
    members["sample.json"] = encode(header)
    members["sample.sha256"] = byte_sha256(members["sample.json"]).encode("ascii")
    with ZipFile(path, "w") as bundle:
        for name, payload in members.items():
            bundle.writestr(name, payload)

    dataset = synth_plot.Dataset.offline(tmp_path)
    with pytest.raises(ValueError, match="Duplicate series ID"):
        dataset[0]
    synth_plot.write_dataset(source, tmp_path, 1)
    assert annotation_digest(dataset[0]) == annotation_digest(source[0])


def test_zip_resume_repairs_changed_coordinates(tmp_path: Path) -> None:
    """Reject and replace a bundle whose coordinate metadata changed."""
    from zipfile import ZipFile

    import pytest
    from msgspec.json import decode, encode

    from synth_plot.sample.fingerprints import annotation_digest

    source = synth_plot.Generator(
        "exact-tree-header",
        space=synth_plot.SplitSpace(sizes=((192, 128),)),
        profile=synth_plot.Profile(targets=("binary", "points")),
    )
    synth_plot.write_dataset(source, tmp_path, 1)
    path = tmp_path / "000000000.zip"
    with ZipFile(path) as bundle:
        members = {name: bundle.read(name) for name in bundle.namelist()}
    header = decode(members["sample.json"])
    header["coordinates"]["offset"][0] += 20
    members["sample.json"] = encode(header)
    with ZipFile(path, "w") as bundle:
        for name, payload in members.items():
            bundle.writestr(name, payload)

    dataset = synth_plot.Dataset.offline(tmp_path)
    with pytest.raises(ValueError, match="Sample header checksum mismatch"):
        dataset[0]
    synth_plot.write_dataset(source, tmp_path, 1)
    assert annotation_digest(dataset[0]) == annotation_digest(source[0])


def test_narrow_domain_derivatives_write_to_zip(tmp_path: Path) -> None:
    space = synth_plot.SplitSpace(
        families=("exponential",),
        depth=(0, 0),
        instances=(1, 1),
        observation_domain=(1e-9, 2e-9),
        x_scales=(synth_plot.AxisScale("linear"),),
        y_scales=(synth_plot.AxisScale("linear"),),
    )
    source = synth_plot.Generator(
        "narrow",
        space=space,
        profile=synth_plot.Profile(targets=("points", "mathematics")),
    )
    sample = source[0]
    assert sample.instances
    derivatives = sample.instances[0].attributes["derivative"]
    assert isinstance(derivatives, list)
    assert all(isinstance(value, float) and np.isfinite(value) for value in derivatives)
    synth_plot.write_dataset(source, tmp_path, 1)
    assert (
        synth_plot.Dataset.offline(tmp_path)[0].instances[0].attributes["derivative"]
        == derivatives
    )


def test_zip_rejects_prototype_header_with_reused_versions(tmp_path: Path) -> None:
    """Require the current format identifier even when version numbers match."""
    from zipfile import ZipFile

    import pytest
    from msgspec.json import decode, encode

    from synth_plot.utils.digest import byte_sha256

    profile = synth_plot.Profile(targets=("binary",))
    synth_plot.write_dataset(
        synth_plot.Generator("format-check", profile=profile), tmp_path, 1
    )
    path = tmp_path / "000000000.zip"
    with ZipFile(path) as bundle:
        members = {name: bundle.read(name) for name in bundle.namelist()}
    header = decode(members["sample.json"])
    del header["sample"]["spec_format"]
    members["sample.json"] = encode(header)
    members["sample.sha256"] = byte_sha256(members["sample.json"]).encode("ascii")
    with ZipFile(path, "w") as bundle:
        for name, payload in members.items():
            bundle.writestr(name, payload)
    dataset = synth_plot.Dataset.offline(tmp_path)
    with pytest.raises(ValueError, match="Unsupported sample specification format"):
        dataset[0]
