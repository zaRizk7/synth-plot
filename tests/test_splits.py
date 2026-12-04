"""Check configuration, deterministic sampling, and specification replay."""

import subprocess
from pathlib import Path

import pytest
from msgspec.json import decode as decode_json
from msgspec.json import encode as encode_json
from msgspec.json import schema as json_schema
from msgspec.msgpack import decode as decode_msgpack
from msgspec.structs import replace

from synth_plot import (
    Choice,
    Dataset,
    Generator,
    Holdout,
    Profile,
    SplitSpace,
    audit_splits,
    write_dataset,
)
from synth_plot.cli import main

LEAN = Profile(points=False, masks=False, fields=False, landmarks=False)


def test_choice_weights_and_joint_dependencies() -> None:
    space = SplitSpace(
        choices=(
            Choice(3, (), (("style", "plotly"), ("sampling", "clustered"))),
            Choice(1, (), (("style", "matplotlib"), ("sampling", "regular"))),
            Choice(1, (("style", "plotly"),), (("instances", "1"), ("depth", "0"))),
        )
    )
    generator = Generator("distribution", space=space)
    plotly = 0
    for index in range(160):
        scene = generator.scene(index)
        if scene.style == "plotly":
            plotly += 1
            assert len(scene.curves) == scene.complexity == 1
            assert scene.curves[0].sampling == "clustered"
        else:
            assert all(curve.sampling == "regular" for curve in scene.curves)
    assert 100 < plotly < 140


def test_provenance_buckets_isolate_constituent_curves() -> None:
    groups = []
    for split, lower, upper in (("train", 0, 5), ("test", 5, 10)):
        source = Generator(
            "partition", split, SplitSpace(provenance=(lower, upper, 10))
        )
        hashes = {
            curve.provenance() for i in range(10) for curve in source.scene(i).curves
        }
        assert all(lower <= int(value, 16) % 10 < upper for value in hashes)
        groups.append(hashes)
    assert groups[0].isdisjoint(groups[1])


def test_combination_and_parameter_rules() -> None:
    required = Holdout(
        styles=("bokeh",),
        families=("linear",),
        complexity=(3, 3),
        compositions=("sum(linear,linear)",),
        parameters=(("linear", 0, 0.7, 1.2),),
    )
    space = SplitSpace(
        styles=("bokeh", "ggplot2"),
        depth=(1, 1),
        operators=("sum",),
        families=("linear",),
        require=(required,),
    )
    generator = Generator("holdout", split="test", space=space)
    for index in range(5):
        scene = generator.scene(index)
        assert scene.complexity == 3
        assert scene.style == "bokeh"
        assert any(
            0.7 <= node.parameters[0] <= 1.2
            for curve in scene.curves
            for node in curve.expression.nodes()
            if not node.children
        )
    impossible = Generator("empty", space=SplitSpace(exclude=(Holdout(),), attempts=2))
    with pytest.raises(ValueError, match="2 attempts"):
        impossible.scene(0)


def test_archive_repairs_bundle_and_preserves_identity(tmp_path: Path) -> None:
    source = Generator("repair", profile=LEAN)
    write_dataset(source, tmp_path, 1)
    path = tmp_path / "000000000.zip"
    path.write_bytes(b"interrupted")
    write_dataset(source, tmp_path, 1)
    dataset = Dataset.offline(tmp_path, lambda item: item.metadata["sample_id"])
    assert dataset[-1] == source[0].metadata["sample_id"]
    with pytest.raises(IndexError):
        dataset[1]
    with pytest.raises(ValueError, match="configuration"):
        write_dataset(Generator("different"), tmp_path, 1)
    with pytest.raises(ValueError, match="shrink"):
        write_dataset(source, tmp_path, 0)


def test_cli_reads_split_config_and_reports_duplicates(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    config.write_text(
        '{"splits":{"validation":{"sizes":[[192,128]],"styles":["bokeh"]}},'
        '"profile":{"fields":false}}',
        encoding="utf-8",
    )
    arguments = [
        "--seed",
        "alpha",
        "--split",
        "validation",
        "--count",
        "1",
        "--config",
        str(config),
    ]
    first, second = tmp_path / "first", tmp_path / "second"
    for path in (first, second):
        assert main(["generate", str(path), *arguments]) == 0
    sample = Dataset.offline(first)[0]
    assert sample.metadata["style"] == "bokeh"
    assert "distance" not in sample.maps
    assert {item["kind"] for item in audit_splits((first, second))} == {
        "geometry",
        "image",
    }
    assert main(["audit", str(first), str(second)]) == 1
    assert main(["benchmark", *arguments, "--max-median-seconds", "5"]) == 0


def test_provenance_uses_effective_parameters() -> None:
    generator = Generator(
        "parameter schema", space=SplitSpace(depth=(0, 0), families=("linear",))
    )
    expression = generator.scene(0).curves[0].expression
    assert len(expression.parameters) == 1
    with pytest.raises(ValueError, match="parameter"):
        Generator(
            "unused parameter",
            space=SplitSpace(require=(Holdout(parameters=(("linear", 1, 0, 1),)),)),
        )


def test_resume_repairs_bundle_with_missing_members(tmp_path: Path) -> None:
    from zipfile import ZipFile

    source = Generator("partial bundle", profile=LEAN)
    write_dataset(source, tmp_path, 1)
    path = tmp_path / "000000000.zip"
    with ZipFile(path) as bundle:
        header = bundle.read("sample.json")
    with ZipFile(path, "w") as bundle:
        bundle.writestr("sample.json", header)
    write_dataset(source, tmp_path, 1)
    assert Dataset.offline(tmp_path)[0].metadata == source[0].metadata


def test_packaged_config_matches_generator_defaults() -> None:
    from synth_plot import config

    assert config.load_config().generator(seed="defaults") == Generator("defaults")


def test_toml_overlays_merge_and_replace(tmp_path: Path) -> None:
    from synth_plot import config

    base = tmp_path / "base.toml"
    base.write_text(
        "[space]\nsizes = [[192, 128]]\n[profile]\nfields = false\n"
        '[splits.validation]\nstyles = ["altair", "bokeh"]\nobservations = [10, 10]\n',
        encoding="utf-8",
    )
    overlay = tmp_path / "overlay.toml"
    overlay.write_text(
        '[splits.validation]\nstyles = ["bokeh"]\n[profile]\nfield_radius = 3.5\n',
        encoding="utf-8",
    )
    assert config.load_config(base, overlay).generator(
        seed="overlays", split="validation"
    ) == (
        Generator(
            "overlays",
            "validation",
            SplitSpace(sizes=((192, 128),), styles=("bokeh",), observations=(10, 10)),
            Profile(fields=False, field_radius=3.5),
        )
    )
    overlay.write_text(
        '[splits.validation]\nreplace = true\nstyles = ["bokeh"]\n', encoding="utf-8"
    )
    resolved = config.load_config(base, overlay)
    assert resolved.space_for("validation") == SplitSpace(styles=("bokeh",))
    exported = tmp_path / "exported.json"
    exported.write_bytes(encode_json(resolved.document()))
    assert config.load_config(exported) == resolved


@pytest.mark.parametrize(
    ("source", "field"),
    [
        ("[profile]\nfields = 1\n", "profile.fields"),
        (
            '[splits.train]\nx_scales = [{kind = "linear", typo = 1}]\n',
            "splits.train.x_scales[0].typo",
        ),
        ("[space]\nobservations = [30, 2]\n", "space"),
    ],
)
def test_config_errors_identify_the_field(
    tmp_path: Path, source: str, field: str
) -> None:
    from synth_plot import config

    path = tmp_path / "invalid.toml"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError) as error:
        config.load_config(path)
    assert field in str(error.value)


def test_cli_uses_toml_overlays_in_order(tmp_path: Path) -> None:
    base, override = tmp_path / "base.toml", tmp_path / "override.toml"
    base.write_text(
        '[space]\nsizes = [[192, 128]]\nstyles = ["bokeh"]\n[profile]\nfields = false\n',
        encoding="utf-8",
    )
    override.write_text('[space]\nstyles = ["altair"]\n', encoding="utf-8")
    archive = tmp_path / "archive"
    assert (
        main(
            [
                "generate",
                str(archive),
                "--seed",
                "overlay",
                "--count",
                "1",
                "--config",
                str(base),
                "--config",
                str(override),
            ]
        )
        == 0
    )
    sample = Dataset.offline(archive)[0]
    assert sample.image.shape == (128, 192, 3)
    assert sample.metadata["style"] == "altair"
    assert "distance" not in sample.maps


def test_drawing_and_observation_overrides_reach_sample(tmp_path: Path) -> None:
    import numpy as np

    from synth_plot.config import load_config

    path = tmp_path / "drawing.toml"
    path.write_text(
        """
[space]
instances = [1, 1]
styles = ["matplotlib"]
observation_domain = [2.0, 4.0]
sampling = ["regular"]
jpeg_quality = [15, 15]
[space.drawing]
dpi = 72.0
palette = ["#ff0000"]
legend_rate = 0.0
line_width = [2.0, 2.0]
[profile]
field_radius = 2.0
""",
        encoding="utf-8",
    )
    source = load_config(path).generator(seed="drawing")
    sample = source[0]
    assert sample.metadata["dpi"] == 72
    assert "config_hash" in sample.metadata
    assert sample.metadata["config_hash"] == source[1].metadata["config_hash"]
    assert (
        sample.metadata["config_hash"]
        != Generator("drawing")[0].metadata["config_hash"]
    )
    instance = sample.instances[0]
    np.testing.assert_allclose(instance.observations_data[[0, -1], 0], [2, 4])
    stroke = instance.attributes["stroke"]
    assert isinstance(stroke, dict)
    assert stroke["color"] == "#ff0000"
    assert stroke["width_pt"] == 2.0
    anatomy = sample.metadata["anatomy"]
    assert isinstance(anatomy, dict)
    assert "legend" not in anatomy
    distance = sample.maps["distance"]
    assert np.any(np.isfinite(distance))
    assert np.max(distance[np.isfinite(distance)]) <= 2
    path.write_text(
        path.read_text().replace("jpeg_quality = [15, 15]", "jpeg_quality = [98, 98]"),
        encoding="utf-8",
    )
    other = load_config(path).generator(seed="drawing")[0]
    assert not np.array_equal(sample.image, other.image)
    np.testing.assert_array_equal(instance.path_image, other.instances[0].path_image)


def test_config_overlay_rejects_unknown_keys(tmp_path: Path) -> None:
    from synth_plot.config import load_config

    path = tmp_path / "unknown.toml"
    path.write_text("[space.drawing]\nwidth_typo = 3\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"space\.drawing\.width_typo"):
        load_config(path)


def test_packaged_defaults_load_from_wheel(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        ["uv", "build", "--wheel", "--no-sources", "--out-dir", str(tmp_path)],
        cwd=root,
        check=True,
    )
    (wheel,) = tmp_path.glob("*.whl")
    target = tmp_path / "installed"
    subprocess.run(
        ["uv", "pip", "install", "--target", str(target), "--no-deps", str(wheel)],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from pathlib import Path; import synth_plot; "
            "assert Path(synth_plot.__file__).is_relative_to(sys.argv[1]); "
            "from synth_plot.sampling.complexity import calibration; "
            "from synth_plot.split.reference import training_reference; "
            "from synth_plot.config import load_config; "
            "assert calibration()[1]; assert training_reference().rows; "
            "assert load_config().generator(seed='wheel')[0].image.ndim == 3",
            str(target),
        ],
        cwd=tmp_path,
        check=True,
    )

    env = {**os.environ, "PYTHONPATH": str(target)}
    command = [sys.executable, "-m", "synth_plot.cli"]
    path = tmp_path / "starter.toml"
    subprocess.run(
        [*command, "config", "init", str(path)], cwd=tmp_path, env=env, check=True
    )
    original = path.read_text(encoding="utf-8")
    starter = original.replace("depth = [0, 2]", "depth = [0, 0]").replace(
        "[0.5, 1.6]", "[1.25, 1.25]", 1
    )
    starter = "\n".join(
        'families = ["linear"]' if line.startswith("families =") else line
        for line in starter.splitlines()
    )
    path.write_text(starter + "\n", encoding="utf-8")
    overlay = ["--config", str(path)]
    subprocess.run(
        [*command, "config", "validate", *overlay], cwd=tmp_path, env=env, check=True
    )
    subprocess.run(
        [*command, "sample", "--index", "0", "--out", "sample", *overlay],
        cwd=tmp_path,
        env=env,
        check=True,
    )
    spec = decode_json((tmp_path / "sample/spec.json").read_bytes())
    assert all(
        curve["expression"]["parameters"] == [1.25]
        for curve in spec["content"]["curves"]
    )


def test_config_cli_exports_effective_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:

    from synth_plot.config import load_config

    config = tmp_path / "common.toml"
    config.write_text("[space.drawing]\ndpi = 80\n", encoding="utf-8")
    args = [
        "--config",
        str(config),
        "--set",
        "space.drawing.dpi=72",
        "--set",
        "profile.fields=false",
    ]
    assert main(["config", "show", *args]) == 0
    assert decode_json(capsys.readouterr().out)["space"]["drawing"]["dpi"] == 72
    export = tmp_path / "resolved.json"
    assert main(["config", "export", str(export), *args]) == 0
    restored = load_config(export)
    assert restored.space.drawing.dpi == 72
    assert not restored.profile.fields
    assert main(["config", "validate", "--config", str(export)]) == 0
    assert main(["config", "validate", "--set", "space.drawing.typo=2"]) == 2
    assert "space.drawing.typo" in capsys.readouterr().err


def test_spec_encoding_is_canonical() -> None:
    import subprocess
    import sys

    from synth_plot.spec import SampleSpec, canonical_bytes

    assert canonical_bytes({"b": 2, "a": 1}) == canonical_bytes({"a": 1, "b": 2})
    source = Generator("canonical")
    spec = source.spec(7)
    assert spec.effects.noise_seed == "16464ae5a8b081fd54940b530ab3b186"
    payload = spec.encode()
    restored = decode_msgpack(payload, type=SampleSpec)
    assert restored == spec
    assert restored.encode() == payload
    assert restored.sample_id == source[7].metadata["sample_id"]
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "from synth_plot import Generator; print(Generator('canonical').spec(7).sample_id)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert process.stdout.strip() == spec.sample_id
    with pytest.raises(ValueError, match="finite"):
        replace(spec, appearance=replace(spec.appearance, dpi=float("nan"))).encode()
    altered = replace(spec.content.x_scale, linthresh=0.20000000000000004)
    assert (
        decode_msgpack(canonical_bytes(altered), type=type(altered)).linthresh.hex()
        == altered.linthresh.hex()
    )


def test_unrelated_draw_preserves_existing_values(tmp_path: Path) -> None:
    from synth_plot.config import load_config
    from synth_plot.spec import make_sample, resolve_sample

    base = tmp_path / "base.toml"
    base.write_text(
        'seed = "isolated"\n[space.drawing]\nlegend_rate = 0.0\n', encoding="utf-8"
    )
    override = tmp_path / "legend.toml"
    override.write_text("[space.drawing]\nlegend_rate = 1.0\n", encoding="utf-8")
    plain = resolve_sample(load_config(base), split="train", index=3)
    legend = resolve_sample(load_config(base, override), split="train", index=3)
    assert plain.content == legend.content
    assert plain.effects == legend.effects
    assert plain.appearance.strokes == legend.appearance.strokes
    assert plain.appearance.legend_location is None
    assert legend.appearance.legend_location is not None
    assert plain.sample_id != legend.sample_id
    assert make_sample(plain).metadata["sample_id"] == plain.sample_id


def test_sample_cli_uses_resolved_spec(tmp_path: Path) -> None:
    from io import BytesIO
    from zipfile import ZipFile

    import numpy as np
    from PIL import Image

    from synth_plot.spec import SampleSpec, make_sample

    output = tmp_path / "sample"
    assert (
        main(
            [
                "sample",
                "--seed",
                "example",
                "--split",
                "train",
                "--index",
                "7",
                "--out",
                str(output),
                "--set",
                "profile.fields=false",
            ]
        )
        == 0
    )
    spec = decode_json((output / "spec.json").read_bytes(), type=SampleSpec)
    expected = make_sample(spec)
    assert (
        expected.metadata["sample_id"] == Generator("example")[7].metadata["sample_id"]
    )
    with ZipFile(output / "sample.zip") as bundle:
        with Image.open(BytesIO(bundle.read("rgb.png"))) as rendered:
            np.testing.assert_array_equal(np.asarray(rendered), expected.image)
        with np.load(BytesIO(bundle.read("arrays.npz")), allow_pickle=False) as targets:
            np.testing.assert_array_equal(
                targets["instance"], expected.maps["instance"]
            )
            assert "distance" not in targets


def test_spec_schema_matches_published_file(capsys: pytest.CaptureFixture[str]) -> None:
    """Compare the CLI schema with the active snapshot and check the history index."""
    from synth_plot.spec import SPEC_SCHEMA_VERSION, SampleSpec

    directory = Path(__file__).resolve().parents[1] / "schemas"
    active = directory / f"sample-{SPEC_SCHEMA_VERSION}.json"
    assert main(["schema"]) == 0
    assert capsys.readouterr().out == active.read_text(encoding="utf-8")
    assert decode_json(active.read_bytes()) == decode_json(
        encode_json(json_schema(SampleSpec))
    )
    index = (directory / "README.md").read_text(encoding="utf-8")
    snapshots = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("sample-*.json")
    }
    links = {
        row.split("](", 1)[1].split(")", 1)[0]
        for row in index.splitlines()
        if row.startswith("| [")
    }
    assert links == snapshots


def test_schema_history_preserves_git_snapshots() -> None:
    """Compare the snapshot files with all committed sample schema blobs."""
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        pytest.skip("Schema history verification requires the Git checkout")
    history = subprocess.check_output(
        [
            "git",
            "log",
            "--first-parent",
            "--format=",
            "--raw",
            "--no-abbrev",
            "--no-renames",
            "--diff-filter=AM",
            "HEAD",
            "--",
            "schemas/",
        ],
        cwd=root,
        text=True,
    )
    committed = {
        entry.split()[3]
        for entry in history.splitlines()
        if entry.startswith(":") and entry.endswith(".json")
    }
    snapshots = sorted(
        path.relative_to(root).as_posix()
        for path in (root / "schemas").rglob("sample-*.json")
    )
    present = subprocess.check_output(
        ["git", "hash-object", "--stdin-paths"],
        cwd=root,
        input="\n".join(snapshots) + "\n",
        text=True,
    ).splitlines()
    assert committed
    assert committed <= set(present)


def test_quality_tiers_resolve_size_and_dpi() -> None:
    ranges = {
        "low": ((224, 480), (50, 80)),
        "medium": ((480, 1024), (72, 120)),
        "high": ((1024, 1920), (100, 200)),
    }
    counts = dict.fromkeys(ranges, 0)
    source = Generator("quality-mix")
    for index in range(160):
        spec = source.spec(index)
        name = spec.content.quality
        assert name in ranges
        counts[name] += 1
        size, dpi = ranges[name]
        assert size[0] <= max(spec.content.size) <= size[1]
        assert dpi[0] <= spec.appearance.dpi <= dpi[1]
        if name == "high":
            assert min(spec.content.size) <= 1080
    assert 30 < counts["low"] < 65
    assert 60 < counts["medium"] < 100
    assert 15 < counts["high"] < 50


def test_shared_noisy_observations_keep_latent_values(tmp_path: Path) -> None:
    import numpy as np

    from synth_plot.config import load_config

    path = tmp_path / "observations.toml"
    path.write_text(
        """
[space]
sizes = [[192, 128]]
instances = [2, 2]
sampling = ["log"]
[space.observation]
shared_grid = true
noise_std = 0.03
heteroscedasticity = 0.5
outlier_rate = 0.1
outlier_scale = 0.1
uncertainty_asymmetry = 2.0
""",
        encoding="utf-8",
    )
    source = load_config(path).generator(seed="observation")
    spec = source.spec(0)
    first, second = spec.content.curves
    assert first.x == second.x
    assert first.noise is not None and first.noise != second.noise
    assert first.uncertainty_upper == 2 * first.uncertainty
    curve = first.build()
    sample = source[0]
    np.testing.assert_allclose(
        sample.instances[0].observations_data[:, 1],
        curve.evaluate(curve.x) + first.noise,
    )
    assert np.any(np.asarray(first.noise) != 0)


def test_curriculum_adds_indices_in_sample_order() -> None:
    from synth_plot.sampling.complexity import curriculum_indices

    source = Generator("curriculum")
    first = curriculum_indices(source, 40, max_level=1)
    later = curriculum_indices(source, 40, max_level=3)
    assert first and set(first) < set(later)
    assert later == sorted(later)
    assert curriculum_indices(source, 40, max_level=5) == list(range(40))


def test_generation_records_support_struct_updates_and_fresh_registries() -> None:
    import pickle

    first = SplitSpace()
    second = SplitSpace()
    adjusted = replace(first.drawing, dpi=83)
    updated = replace(first, drawing=adjusted)
    source = Generator("record-parity", space=updated)
    restored = pickle.loads(pickle.dumps(source))
    assert restored.spec(0).encode() == source.spec(0).encode()
    assert first.drawing.dpi != adjusted.dpi
    assert first.drawing.font_files is not second.drawing.font_files
    assert hash(first) == hash(second)


def test_default_resolved_axis_encoding_preserves_archived_identity() -> None:
    from synth_plot import SampleSpec

    packed = (
        Path(__file__).parent / "fixtures/axis-encoding-schema-0.10.msgpack"
    ).read_bytes()
    original = decode_msgpack(packed, type=SampleSpec)
    assert (original.schema_version, original.semantics_version) == ("0.10", "0.7")
    assert original.sample_id == "3beba6655df36a6694eeabb08394993c3329b060"
    assert original.encode() == packed


def test_starter_config_changes_expression_parameters(tmp_path: Path) -> None:
    from synth_plot.config import load_config

    path = tmp_path / "starter.toml"
    assert main(["config", "init", str(path)]) == 0
    starter = path.read_text(encoding="utf-8")
    assert "config validate --config" in starter
    assert load_config(path).document() == load_config().document()
    assert main(["config", "init", str(path)]) == 2
    assert path.read_text(encoding="utf-8") == starter

    custom = tmp_path / "experiment.toml"
    custom.write_text(
        '[space]\nfamilies = ["linear"]\ndepth = [0, 0]\n'
        "[space.distributions.parameters.linear]\nslope_factor = [1.25, 1.25]\n",
        encoding="utf-8",
    )
    config = load_config(path, custom)
    spec = config.generator().spec(0)
    for curve in spec.content.curves:
        assert curve.expression.parameters == (1.25,)
        assert curve.expression.metadata()["parameter_names"] == ["slope_factor"]
    assert spec.config_hash != load_config(path).generator().spec(0).config_hash

    export = tmp_path / "resolved.json"
    assert main(["config", "export", str(export), "--config", str(custom)]) == 0
    assert load_config(export).generator().spec(0) == load_config(
        custom
    ).generator().spec(0)


@pytest.mark.parametrize(
    ("table", "setting", "message"),
    [
        ("linear", "slope_factor = [2, 1]", "linear.slope_factor"),
        ("linear", "slope_factor = [0, inf]", "linear.slope_factor"),
        ("linear", "typo = [0, 1]", "linear"),
        ("unknown", "slope_factor = [0, 1]", "unknown"),
        ("exponential", "rate = [-1, 1]", "exponential.rate"),
    ],
)
def test_config_rejects_invalid_expression_bounds(
    tmp_path: Path, table: str, setting: str, message: str
) -> None:
    from synth_plot.config import load_config

    path = tmp_path / "invalid.toml"
    path.write_text(
        f"[space.distributions.parameters.{table}]\n{setting}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_export_preserves_split_with_default_sampling_bounds(tmp_path: Path) -> None:
    from synth_plot.config import load_config

    path = tmp_path / "split.toml"
    path.write_text(
        '[space]\nfamilies = ["linear"]\ndepth = [0, 0]\n'
        "[space.distributions.parameters.linear]\nslope_factor = [1.25, 1.25]\n"
        "[splits.train.distributions.parameters.linear]\nslope_factor = [0.5, 1.6]\n",
        encoding="utf-8",
    )
    config = load_config(path)
    assert config.space_for("train").distributions == SplitSpace().distributions
    assert config.space.distributions != config.space_for("train").distributions
    output = tmp_path / "exported.json"
    assert main(["config", "export", str(output), "--config", str(path)]) == 0
    restored = load_config(output)
    assert restored.space_for("train") == config.space_for("train")
    assert restored.generator().spec(0) == config.generator().spec(0)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (['profile.targets=["distanec"]'], "distanec"),
        (
            ["space.distributions.parameters.exponential.rate=[1500.0,1500.0]"],
            "exponential.rate",
        ),
        (
            ["space.distributions.parameters.exponential.rate=[5e-324,5e-324]"],
            "exponential.rate",
        ),
    ],
)
def test_config_validate_rejects_unsupported_settings(
    settings: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [arg for setting in settings for arg in ("--set", setting)]
    assert main(["config", "validate", *args]) == 2
    assert message in capsys.readouterr().err


def test_split_can_clear_inherited_font_table(tmp_path: Path) -> None:
    from synth_plot.config import load_config
    from synth_plot.utils.serialization import write_json

    overlay = tmp_path / "fonts.toml"
    overlay.write_text(
        '[space.drawing.font_files]\ncustom = "custom.ttf"\n'
        "[splits.test.drawing.font_files]\nreplace = true\n",
        encoding="utf-8",
    )
    config = load_config(overlay)
    assert "custom" in config.space.drawing.font_files
    assert config.space_for("test").drawing.font_files == {}
    exported = tmp_path / "effective.json"
    write_json(exported, config.document())
    assert load_config(exported).space_for("test") == config.space_for("test")


@pytest.mark.parametrize(
    "field", ["spec_format", "schema_version", "semantics_version"]
)
def test_spec_decoder_requires_format_and_versions(field: str) -> None:
    """Reject saved specs that do not identify their contract."""
    from msgspec import ValidationError
    from msgspec.msgpack import encode as encode_msgpack

    from synth_plot import SampleSpec

    document = Generator("version-check").spec(0).document()
    del document[field]
    with pytest.raises(ValidationError, match=f"missing required field `{field}`"):
        decode_msgpack(encode_msgpack(document), type=SampleSpec)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "0.8"),
        ("schema_version", "0.9"),
        ("schema_version", "1.0"),
        ("semantics_version", 0),
        ("semantics_version", "0.2"),
        ("semantics_version", "0.6"),
    ],
)
def test_spec_decoder_rejects_retired_versions(field: str, value: str | int) -> None:
    """Reject earlier sample versions while replaying the current format."""
    from msgspec import ValidationError
    from msgspec.msgpack import encode as encode_msgpack

    from synth_plot import SampleSpec

    document = Generator("version-check").spec(0).document()
    assert (document["schema_version"], document["semantics_version"]) == (
        "0.10",
        "0.7",
    )
    document[field] = value
    with pytest.raises(ValidationError, match=field):
        decode_msgpack(encode_msgpack(document), type=SampleSpec)
