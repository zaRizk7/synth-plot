"""Exercise local release builds, checksums, fetch, and reconstruction."""

from pathlib import Path

import pytest
from msgspec.json import decode as decode_json
from msgspec.structs import replace


def test_local_release_fetch_and_rebuild_check_hashes(tmp_path: Path) -> None:
    from synth_plot.cli import main
    from synth_plot.release import verify_release

    output = tmp_path / "candidate"
    args = ["--set", "space.sizes=[[192,128]]", "--set", "profile.fields=false"]
    assert (
        main(
            [
                "release-prep",
                "--out",
                str(output),
                "--subset",
                "test/id",
                "--limit",
                "1",
                *args,
            ]
        )
        == 0
    )
    key = verify_release(output)
    assert key.dataset_version == "1.0.0"
    assert (output / "SHA256SUMS").is_file()
    assert (output / "test" / "id" / "000000.tar").is_file()
    copied = tmp_path / "fetched"
    assert main(["fetch", str(output), "--out", str(copied)]) == 0
    assert verify_release(copied) == key
    rebuilt = tmp_path / "rebuilt.json"
    assert (
        main(
            [
                "rebuild",
                "--key",
                str(copied / "rebuild-key.json"),
                "--reference",
                str(copied / "manifest.json"),
                "--out",
                str(rebuilt),
                "--config",
                str(copied / "config.json"),
                "--subset",
                "test/id",
                "--limit",
                "1",
            ]
        )
        == 0
    )
    report = decode_json(rebuilt.with_suffix(".status.json").read_text())
    assert report["canonical"] is True
    (copied / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum"):
        verify_release(copied)


def test_release_fetch_rejects_unsafe_checksum_paths(tmp_path: Path) -> None:
    from synth_plot.release import fetch_release

    source = tmp_path / "source"
    source.mkdir()
    (source / "SHA256SUMS").write_text(f"{'0' * 64}  ../outside\n", encoding="utf-8")
    output = tmp_path / "destination"
    with pytest.raises(ValueError, match="Unsafe release path"):
        fetch_release(str(source), output)
    assert not output.exists()


def test_tagged_release_build_uses_git_timestamp(tmp_path: Path) -> None:
    import subprocess
    import sys
    from datetime import UTC, datetime
    from tarfile import open as open_tar
    from zipfile import ZipFile

    checkout = tmp_path / "fixture"
    checkout.mkdir()
    module = checkout / "src" / "release_fixture"
    module.mkdir(parents=True)
    (module / "__init__.py").write_text('"""Fixture package."""\n', encoding="utf-8")
    (checkout / "pyproject.toml").write_text(
        '[project]\nname = "release-fixture"\nversion = "1.0.0"\n'
        '[build-system]\nrequires = ["uv_build>=0.11.8,<0.12.0"]\n'
        'build-backend = "uv_build"\n',
        encoding="utf-8",
    )
    for command in (
        ("init", "-q", "-b", "main"),
        ("config", "user.name", "Example Human"),
        ("config", "user.email", "example@example.org"),
        ("add", "."),
        ("commit", "--no-verify", "-qm", "chore(project): create release fixture"),
        ("tag", "v1.0.0"),
    ):
        subprocess.run(["git", *command], cwd=checkout, check=True)
    tool = Path(__file__).resolve().parents[1] / "tools" / "release_build.py"
    output = tmp_path / "dist"
    subprocess.run(
        [sys.executable, str(tool), "--out", str(output)], cwd=checkout, check=True
    )
    result = subprocess.run(
        ["git", "show", "-s", "--format=%ct"],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=True,
    )
    expected = int(result.stdout)
    (wheel,) = output.glob("*.whl")
    with ZipFile(wheel) as bundle:
        time = bundle.getinfo("release_fixture/__init__.py").date_time
    built = int(datetime(*time, tzinfo=UTC).timestamp())
    assert abs(built - expected) <= 2
    (source,) = output.glob("*.tar.gz")
    with open_tar(source) as archive:
        assert all(entry.mtime == expected for entry in archive.getmembers())


def test_unsupported_version_fails_before_render() -> None:

    from synth_plot import Generator, make_sample

    spec = Generator("unsupported").spec(0)
    modified = replace(spec, semantics_version="0.999")
    with pytest.raises(ValueError, match="Unsupported sample specification versions"):
        make_sample(modified)


@pytest.mark.parametrize("different_profile", (False, True))
def test_release_rejects_shards_with_mismatched_targets(
    tmp_path: Path, different_profile: bool
) -> None:
    from shutil import copyfile

    from synth_plot import Profile
    from synth_plot.config import load_config
    from synth_plot.release import prepare_release, verify_release
    from synth_plot.shards import write_shards
    from synth_plot.utils.digest import file_sha256

    config = load_config(
        settings=("space.sizes=[[192,128]]", 'profile.targets=["binary"]')
    )
    lock = tmp_path / "source.lock"
    lock.touch()
    output = tmp_path / "candidate"
    prepare_release(config, output, lock=lock, selectors=("test/id",), limit=1)
    other = tmp_path / "other"
    source = config.generator(split="test", subset="id")
    other_source = (
        replace(source, profile=Profile(targets=()))
        if different_profile
        else replace(source, seed="different")
    )
    write_shards(other_source, other, 1)
    for filename in ("manifest.json", "000000.json", "000000.tar"):
        copyfile(other / filename, output / "test/id" / filename)
    sums = output / "SHA256SUMS"
    names = [line.split("  ", 1)[1] for line in sums.read_text().splitlines()]
    sums.write_text(
        "".join(f"{file_sha256(output / name)}  {name}\n" for name in names)
    )
    with pytest.raises(ValueError, match="Evaluation shard identity"):
        verify_release(output)


@pytest.mark.parametrize("targets", ("points", "distance"))
def test_release_rejects_modified_observation_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, targets: str
) -> None:
    from synth_plot.config import load_config
    from synth_plot.release import prepare_release
    from synth_plot.sample.records import Profile, Sample
    from synth_plot.storage.shards import writer
    from synth_plot.storage.shards.records import Record, pack_sample

    def pack_with_wrong_flags(spec: bytes, profile: Profile, sample: Sample) -> Record:
        paths = sample.instances if sample.target_paths is None else sample.target_paths
        paths[0].observed = ~paths[0].observed
        return pack_sample(spec, profile, sample)

    monkeypatch.setattr(writer, "pack_sample", pack_with_wrong_flags)
    config = load_config(
        settings=("space.sizes=[[192,128]]", f'profile.targets=["{targets}"]')
    )
    lock = tmp_path / "source.lock"
    lock.touch()
    with pytest.raises(ValueError, match="Evaluation shard identity"):
        prepare_release(
            config, tmp_path / "candidate", lock=lock, selectors=("test/id",), limit=1
        )


@pytest.mark.parametrize("points", (False, True))
def test_manifest_labels_the_effective_point_targets(
    tmp_path: Path, points: bool
) -> None:
    from synth_plot.config import load_config
    from synth_plot.split import build_manifest

    target = "binary" if points else "points"
    config = load_config(
        settings=(
            "space.sizes=[[192,128]]",
            f"profile.points={str(points).lower()}",
            f'profile.targets=["{target}"]',
        )
    )
    manifest = build_manifest(
        config, tmp_path / "manifest.json", selectors=("test/id",), limit=1
    )
    assert manifest.samples[0].features["annotation"] == (
        "other" if points else "points"
    )


def test_versioned_annotation_digest_is_bound_to_the_manifest_root(
    tmp_path: Path,
) -> None:
    from msgspec.json import encode as encode_json

    from synth_plot.config import load_config
    from synth_plot.split import build_manifest, select_manifest, verify_manifest

    config = load_config(settings=("space.sizes=[[192,128]]", "profile.targets=[]"))
    path = tmp_path / "manifest.json"
    selected = tmp_path / "selected.json"
    build_manifest(config, path, selectors=("test/id",), limit=1)
    child = select_manifest(path, selected, ("test/id",))
    assert verify_manifest(selected, config=config) == child
    data = decode_json(path.read_bytes())
    data["annotation_version"] = 1
    path.write_bytes(encode_json(data))
    with pytest.raises(ValueError, match="Manifest digest"):
        verify_manifest(path)


@pytest.mark.parametrize("with_reference", (False, True))
def test_rebuild_accepts_an_earlier_annotation_digest(
    tmp_path: Path, with_reference: bool
) -> None:
    from importlib.metadata import version

    from msgspec.json import encode as encode_json

    from synth_plot.config import load_config
    from synth_plot.release import rebuild
    from synth_plot.release.records import DATASET_VERSION, ReleaseKey
    from synth_plot.split import build_manifest

    config = load_config(
        settings=("space.sizes=[[192,128]]", 'profile.targets=["points"]')
    )
    selectors = ("test/id",)
    reference = tmp_path / "reference.json"
    manifest = build_manifest(
        config,
        reference,
        selectors=selectors,
        limit=1,
        annotation_version=1,
        bind_config=False,
    )
    key = ReleaseKey(
        DATASET_VERSION,
        version("synth-plot"),
        config.fingerprint(),
        config.seed,
        manifest.merkle_root,
    )
    document = decode_json(encode_json(key))
    del document["annotation_version"]
    key_file = tmp_path / "rebuild-key.json"
    key_file.write_bytes(encode_json(document))
    assert rebuild(
        config,
        key_file,
        tmp_path / "rebuilt.json",
        reference=reference if with_reference else None,
        selectors=selectors,
        limit=1,
    )


@pytest.mark.parametrize(
    "override", ('profile.targets=["binary"]', 'seed="replacement"')
)
def test_release_configuration_must_match_frozen_manifest(
    tmp_path: Path, override: str
) -> None:
    from msgspec.json import encode as encode_json

    from synth_plot.config import load_config
    from synth_plot.release import prepare_release, verify_release
    from synth_plot.utils.digest import file_sha256

    settings = ("space.sizes=[[192,128]]", 'profile.targets=["points"]')
    config = load_config(settings=settings)
    replacement = load_config(settings=(*settings, override))
    lock = tmp_path / "source.lock"
    lock.touch()
    output = tmp_path / "candidate"
    key = prepare_release(config, output, lock=lock, selectors=("test/id",), limit=1)
    (output / "config.json").write_bytes(encode_json(replacement.document()))
    (output / "rebuild-key.json").write_bytes(
        encode_json(replace(key, config_hash=replacement.fingerprint()))
    )
    checksums = output / "SHA256SUMS"
    paths = [line.split("  ", 1)[1] for line in checksums.read_text().splitlines()]
    checksums.write_text(
        "".join(f"{file_sha256(output / path)}  {path}\n" for path in paths)
    )
    with pytest.raises(ValueError, match="configuration"):
        verify_release(output)
