import json
from pathlib import Path

import pytest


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
    report = json.loads(rebuilt.with_suffix(".status.json").read_text())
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
