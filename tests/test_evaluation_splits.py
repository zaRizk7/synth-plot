"""Check split quotas, selection rules, and manifest isolation."""

from pathlib import Path

import pytest
from msgspec.json import decode as decode_json
from msgspec.json import encode as encode_json

from synth_plot.config import load_config


def test_release_subsets_have_isolated_prefixes() -> None:
    from synth_plot.split import release_subsets

    subsets = release_subsets()
    assert sum(item.count for item in subsets) == 20_000
    for split, expected in (("train", 14_000), ("validation", 2_000), ("test", 4_000)):
        assert sum(item.count for item in subsets if item.split == split) == expected
    config = load_config(settings=("space.sizes=[[192,128]]",))
    test = config.generator(split="test", subset="test/ood/structure/near")
    validation = config.generator(split="validation", subset="validation/ood/structure")
    assert test.spec(0).sample_id != validation.spec(0).sample_id
    assert test.spec(0).sample_id == test.spec(0).sample_id
    assert test[0].metadata["selection_allowed"] is False
    assert test[0].metadata["ood_axes"] == ["structure"]


def test_manifest_verifies_payload_and_selection(tmp_path: Path) -> None:
    from synth_plot.cli import main
    from synth_plot.split import verify_manifest

    path = tmp_path / "release.json"
    assert (
        main(
            [
                "manifest",
                "build",
                str(path),
                "--subset",
                "validation/id",
                "--limit",
                "2",
                "--set",
                "space.sizes=[[192,128]]",
                "--set",
                "profile.fields=false",
            ]
        )
        == 0
    )
    manifest = verify_manifest(path)
    assert [sample.index for sample in manifest.samples] == [0, 1]
    assert manifest.selectors == ("validation/id",)
    assert manifest.samples[0].spec_digest != manifest.samples[1].spec_digest
    payload = decode_json(path.read_text(encoding="utf-8"))
    payload["samples"][0]["image_digest"] = "bad"
    path.write_bytes(encode_json(payload))
    with pytest.raises(ValueError, match="Manifest digest"):
        verify_manifest(path)


def test_audit_detects_undeclared_appearance_dependency() -> None:
    from synth_plot.split import association

    content = ["linear"] * 10 + ["quadratic"] * 10
    appearance = ["red"] * 10 + ["blue"] * 10
    assert association(content, appearance) == pytest.approx(1.0)
    assert association(content, ["red", "blue"] * 10) == pytest.approx(0.0)


def test_configured_draws_share_named_dependencies(tmp_path: Path) -> None:
    config = tmp_path / "draws.toml"
    config.write_text(
        """
[space]
instances = [1, 4]
sizes = [[192, 128]]

[[space.draws]]
name = "instances"
kind = "truncated_normal"
arguments = [3, 0.2, 2, 4]

[[space.draws]]
name = "sampling"
kind = "grammar"
options = ["regular"]
[space.draws.when]
instances = "3"

[[space.joint]]
values = {family = "linear", depth = "0"}
""",
        encoding="utf-8",
    )
    sample = load_config(config).generator(seed="draws")[0]
    assert len(sample.instances) == 3
    trace = sample.metadata["draw_trace"]
    assert isinstance(trace, dict)
    assert trace["instances"] == "3"
    assert trace["sampling"] == "regular"
    assert trace["family"] == "linear"


def test_configured_draw_cycle_fails_before_render(tmp_path: Path) -> None:
    config = tmp_path / "cycle.toml"
    config.write_text(
        """
[[space.draws]]
name = "instances"
kind = "uniform"
arguments = ["$observations", 4]
[[space.draws]]
name = "observations"
kind = "normal"
arguments = ["$instances", 1]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="draw dependency cycle"):
        load_config(config).generator()


def test_subset_manifest_prefix_is_quota_independent(tmp_path: Path) -> None:
    from synth_plot.split import audit_manifest, build_manifest, select_manifest

    settings = ("space.sizes=[[192,128]]", "profile.fields=false")
    baseline = load_config(settings=settings)
    sized = tmp_path / "quotas.toml"
    sized.write_text('[quotas]\n"validation/id" = 1\n"test/id" = 0\n', encoding="utf-8")
    changed = load_config(sized, settings=settings)
    original = build_manifest(
        baseline,
        tmp_path / "first.json",
        selectors=("validation/id", "test/id"),
        limit=2,
    )
    resized = build_manifest(
        changed,
        tmp_path / "second.json",
        selectors=("validation/id", "test/id"),
        limit=2,
    )
    parallel = build_manifest(
        baseline,
        tmp_path / "parallel.json",
        selectors=("validation/id", "test/id"),
        limit=2,
        workers=2,
    )
    assert parallel == original
    assert (tmp_path / "parallel.json").read_bytes() == (
        tmp_path / "first.json"
    ).read_bytes()
    assert resized.samples == original.samples[:1]
    child = select_manifest(
        tmp_path / "first.json", tmp_path / "child.json", ("test/id",)
    )
    assert child.parent_hash == original.merkle_root
    assert len(child.samples) == 2
    assert all(row.split == "test" for row in child.samples)
    result = audit_manifest(original)
    baselines = result["shortcut_baselines"]
    assert isinstance(baselines, dict) and "darkest_iou" in baselines
    assert result["joint_cells"]
    with pytest.raises(FileExistsError):
        select_manifest(tmp_path / "first.json", tmp_path / "child.json", ("test/id",))


@pytest.mark.parametrize(
    ("kind", "arguments"),
    [
        ("uniform", (2.0, 2.0)),
        ("log_uniform", (2.0, 2.0)),
        ("normal", (2.0, 0.0)),
        ("beta", (2.0, 3.0, 2.0, 2.0)),
        ("mixture", (2.0, 3.0, 1.0)),
    ],
)
def test_numeric_draws_assemble_instance_count(
    kind: str, arguments: tuple[float, ...]
) -> None:
    settings = (
        f'space.draws=[{{name="instances",kind="{kind}",arguments={list(arguments)}}}]',
    )
    source = load_config(settings=settings).generator(seed="numeric")
    assert len(source.spec(0).content.curves) == 2


def test_structure_partition_reserves_dates_and_vertical_time() -> None:
    import numpy as np

    config = load_config(settings=("space.sizes=[[192,128]]", "profile.fields=false"))
    validation = config.generator(split="validation", subset="validation/ood/structure")
    dated = validation[1]
    anatomy = dated.metadata["anatomy"]
    assert isinstance(anatomy, dict)
    assert dated.coordinates.x.kind == "date"
    assert anatomy["x_ticks"]
    test = config.generator(split="test", subset="test/ood/structure/far")
    vertical = test[1]
    observations = vertical.instances[0]
    assert vertical.metadata["presentation"] == "vertical_time"
    assert np.all(np.diff(observations.observations_data[:, 1]) > 0)
    np.testing.assert_allclose(
        vertical.to_image(observations.path_data), observations.path_image, atol=1e-6
    )
    sparkline = test[2]
    native = sparkline.metadata["anatomy"]
    assert sparkline.metadata["presentation"] == "sparkline"
    assert isinstance(native, dict) and native["text"] == {}
    assert sparkline.instances
    graph = sparkline.metadata["scene_graph"]
    assert isinstance(graph, list)
    assert all(isinstance(edge, dict) and edge["kind"] != "has_label" for edge in graph)
    assert sparkline.anatomy is not None and not sparkline.anatomy.text


def test_mixed_partition_has_two_and_three_shift_axes() -> None:
    config = load_config(settings=("space.sizes=[[192,128]]", "profile.targets=[]"))
    mixed = config.generator(split="test", subset="test/ood/mixed")
    axes = [mixed[index].metadata["ood_axes"] for index in range(2)]
    assert [len(value) for value in axes if isinstance(value, list)] == [3, 2]
    assert 0 <= float(str(mixed[0].metadata["ood_distance"])) <= 1


def test_preflight_and_regeneration_check_selected_records(tmp_path: Path) -> None:
    from synth_plot.split import build_manifest, check_capacity, verify_manifest

    config = load_config(settings=("space.sizes=[[192,128]]", "profile.targets=[]"))
    selector = ("validation/ood/structure", "test/id")
    plan = check_capacity(config, selectors=selector, limit=2)
    for subset in selector:
        entry = plan[subset]
        assert isinstance(entry, dict) and entry["samples"] == 2
    path = tmp_path / "manifest.json"
    expected = build_manifest(config, path, selectors=selector, limit=2)
    assert verify_manifest(path, config=config) == expected
    other = load_config(
        settings=("space.sizes=[[192,128]]", "profile.targets=['points']")
    )
    with pytest.raises(ValueError, match="Manifest configuration does not match"):
        verify_manifest(path, config=other)


def test_per_call_reservation_and_cross_axis_isolation() -> None:
    from synth_plot import Generator

    config = load_config()
    base = Generator("probe", "test", config.space)
    reserved = config.generator(seed="probe", split="test", subset="ood/appearance/far")
    assert base.spec(0, subset="ood/appearance/far") == reserved.spec(0)
    for subset in ("test/ood/content/far", "test/ood/appearance/far"):
        source = config.generator(seed="probe", split="test", subset=subset)
        for index in range(12):
            spec = source.spec(index)
            assert all(
                "compose" not in curve.expression.tags()[1]
                for curve in spec.content.curves
            )
            if "content" in subset:
                assert spec.appearance.style not in ("dark", "plotly")
            else:
                assert spec.appearance.style == "dark"
                assert all(
                    not curve.expression.tags()[0].intersection(
                        {"damped", "growth", "sawtooth", "reciprocal"}
                    )
                    for curve in spec.content.curves
                )


def test_manifest_policy_cannot_be_relabeled(tmp_path: Path) -> None:
    from synth_plot.split import build_manifest, verify_manifest

    path = tmp_path / "manifest.json"
    build_manifest(load_config(), path, selectors=("test/id",), limit=1)
    payload = decode_json(path.read_bytes())
    original = payload["evaluation_version"]
    for changed in (1, original - 1, original + 1, -5):
        payload["evaluation_version"] = changed
        path.write_bytes(encode_json(payload))
        with pytest.raises(ValueError, match="Manifest digest|policy version"):
            verify_manifest(path)


def test_reservations_exclude_realized_structure_and_complexity() -> None:
    from synth_plot.sampling.complexity import difficulty

    for settings in (("space.sizes=[[768,128]]",), ("space.instances=[6,8]",)):
        config = load_config(settings=(*settings, "space.attempts=32"))
        with pytest.raises(ValueError, match="reservation test/id"):
            config.generator(split="test", subset="id").spec(0)
    spec = load_config().generator(split="test", subset="id").spec(7)
    assert difficulty(spec)["level"] != 5


def test_reservation_selects_only_eligible_configured_choices() -> None:
    from synth_plot import AxisScale, Choice, Generator, SplitSpace

    linear = Choice(1.0, (), (("x_scale", "linear"),))
    date = Choice(1.0, (), (("x_scale", "date"),))
    space = SplitSpace(
        x_scales=(AxisScale("linear"), AxisScale("date")), choices=(linear, date)
    )
    assert (
        Generator("reservation", "test", space, subset="id")
        .spec(0)
        .content.x_scale.kind
        == "linear"
    )
    reserved = Generator("reservation", "validation", space, subset="ood/structure")
    assert reserved.spec(1).content.x_scale.kind == "date"
    forced = Generator(
        "reservation",
        "validation",
        SplitSpace(
            x_scales=(AxisScale("linear"), AxisScale("date")), choices=(linear,)
        ),
        subset="ood/structure",
    )
    with pytest.raises(ValueError, match="x_scale.*no eligible reservation"):
        forced.spec(1)


def test_reservation_retries_ineligible_conditional_choices() -> None:
    from synth_plot import Choice, Generator, SplitSpace

    choice = Choice(1.0, (("style", "matplotlib"),), (("family", "sawtooth"),))
    space = SplitSpace(
        styles=("matplotlib", "seaborn"),
        families=("linear", "sawtooth"),
        choices=(choice,),
    )
    spec = Generator("review", "test", space, subset="id").spec(0)
    assert spec.appearance.style == "seaborn"
    assert all(curve.expression.name == "linear" for curve in spec.content.curves)


def test_reservation_retries_after_scene_exhaustion() -> None:
    from synth_plot import Generator, SplitSpace

    source = Generator(
        "review", "test", SplitSpace(attempts=2, instances=(1, 1)), subset="id"
    )
    assert source.spec(8).subset == "test/id"


def test_manifest_binds_selectors_and_ancestry(tmp_path: Path) -> None:
    from msgspec.structs import replace

    from synth_plot.split import build_manifest, select_manifest, verify_manifest
    from synth_plot.split.manifest import _merkle

    config = load_config(settings=("space.sizes=[[192,128]]",))
    parent = tmp_path / "parent.json"
    child = tmp_path / "child.json"
    original = build_manifest(config, parent, selectors=("test/id",), limit=1)
    selected = select_manifest(parent, child, ("test/id",))
    assert selected.parent_hash == original.merkle_root
    assert selected.merkle_root != original.merkle_root
    assert verify_manifest(child, config=config) == selected
    document = decode_json(child.read_bytes())
    assert selected.samples == original.samples
    for change in (
        {"selectors": ["test"]},
        {"selectors": ["validation/id"]},
        {"parent_hash": "a" * 64},
    ):
        child.write_bytes(encode_json(document | change))
        with pytest.raises(ValueError, match="Manifest digest|selectors"):
            verify_manifest(child)

    inconsistent = replace(selected, selectors=("validation/id",))
    child.write_bytes(
        encode_json(replace(inconsistent, merkle_root=_merkle(inconsistent)))
    )
    with pytest.raises(ValueError, match="selectors do not include"):
        verify_manifest(child)

    relative = replace(selected, samples=(replace(selected.samples[0], subset="id"),))
    child.write_bytes(encode_json(replace(relative, merkle_root=_merkle(relative))))
    with pytest.raises(ValueError, match="selectors do not include"):
        verify_manifest(child, config=config)
