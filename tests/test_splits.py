from pathlib import Path

import pytest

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
    assert config.load_config(base, overlay).generator(
        seed="overlays", split="validation"
    ).space == (SplitSpace(sizes=((192, 128),), styles=("bokeh",)))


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
