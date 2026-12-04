"""Exercise workspace font registration and replay with or without the font."""

from hashlib import sha256
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pytest
from msgspec.json import decode as decode_json
from msgspec.json import encode as encode_json

from synth_plot import Dataset, SampleSpec, make_sample
from synth_plot.cli import main
from synth_plot.config import load_config
from synth_plot.storage import audit_splits
from synth_plot.storage.shards.writer import write_shards

BUILTIN_FONTS = Path(mpl.get_data_path()) / "fonts" / "ttf"


@pytest.fixture
def workspace_font(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    """Register a font using a path relative to its overlay.

    Returns:
        Paths to the overlay and its font.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    settings = workspace / "settings.toml"
    settings.write_text(
        "[space]\nsizes = [[192, 128]]\n"
        '[space.drawing]\nfonts = ["workspace-serif"]\n'
        "legend_rate = 1\nannotation_rate = 1\n"
        '[space.drawing.font_files]\nworkspace-serif = "original.ttf"\n',
        encoding="utf-8",
    )
    original = workspace / "original.ttf"
    original.write_bytes((BUILTIN_FONTS / "DejaVuSerif.ttf").read_bytes())
    monkeypatch.chdir(tmp_path)
    return settings, original


def test_custom_font_config_exports_and_samples(
    tmp_path: Path,
    workspace_font: tuple[Path, Path],
) -> None:
    settings, _ = workspace_font
    spec = load_config(settings).generator(seed="custom-font").spec(0)
    output = settings.with_name("export.json")
    assert main(["config", "export", str(output), "--config", str(settings)]) == 0
    assert main(["config", "export", str(output), "--config", str(settings)]) == 2
    assert load_config(output) == load_config(settings)

    chart = tmp_path / "chart"
    assert (
        main(["sample", "--index", "0", "--out", str(chart), "--config", str(output)])
        == 0
    )
    assert (
        decode_json((chart / "spec.json").read_bytes(), type=SampleSpec).font_asset
        == spec.font_asset
    )


def test_custom_font_replays_after_relocation(
    tmp_path: Path,
    workspace_font: tuple[Path, Path],
) -> None:
    settings, original = workspace_font
    source = load_config(settings).generator(seed="custom-font")
    spec = source.spec(0)
    assert spec.schema_version == "0.10"
    assert spec.font_asset is not None
    assert spec.font_asset.sha256 == sha256(original.read_bytes()).hexdigest()
    assert b"original.ttf" not in spec.encode()

    expected = source[0]
    archive = tmp_path / "spec-archive"
    write_shards(source, archive, 2, workers=2, shard_size=1, spec_only=True)
    moved = original.with_name("moved.ttf")
    original.rename(moved)
    registry = {"workspace-serif": moved}
    replayed = make_sample(spec, profile=source.profile, font_assets=registry)
    np.testing.assert_array_equal(replayed.image, expected.image)
    offline = Dataset.offline(archive, font_assets=registry)
    np.testing.assert_array_equal(offline[0].image, expected.image)

    assert audit_splits([archive], font_assets=registry) == []
    assert main(["audit", str(archive)]) == 2
    settings.write_text(
        settings.read_text(encoding="utf-8").replace("original.ttf", "moved.ttf"),
        encoding="utf-8",
    )
    assert main(["audit", str(archive), "--config", str(settings)]) == 0
    split_config = settings.with_name("split.toml")
    split_config.write_text(
        '[splits.train.drawing.font_files]\nworkspace-serif = "moved.ttf"\n',
        encoding="utf-8",
    )
    assert main(["audit", str(archive), "--config", str(split_config)]) == 0
    manifest = archive / "manifest.json"
    saved = manifest.read_bytes()
    invalid = decode_json(saved)
    del invalid["split"]
    manifest.write_bytes(encode_json(invalid))
    assert main(["audit", str(archive), "--config", str(split_config)]) == 2
    manifest.write_bytes(saved)

    with pytest.raises(ValueError, match="workspace-serif"):
        make_sample(spec)
    with pytest.raises(ValueError, match="Cannot read custom font") as generation:
        source.spec(0)
    with pytest.raises(ValueError, match="Cannot read custom font") as replay:
        make_sample(spec, font_assets={"workspace-serif": original})
    assert generation.traceback[-1].path == replay.traceback[-1].path
    assert generation.traceback[-1].name == replay.traceback[-1].name == "font_bytes"

    original.write_bytes((BUILTIN_FONTS / "DejaVuSansMono.ttf").read_bytes())
    with pytest.raises(ValueError, match="digest"):
        make_sample(spec, font_assets={"workspace-serif": original})
    changed = source[0]
    assert changed.metadata["sample_id"] != expected.metadata["sample_id"]
    assert not np.array_equal(changed.image, expected.image)
