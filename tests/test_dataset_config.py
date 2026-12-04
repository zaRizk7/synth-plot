"""Check finite, seeded datasets through the public config and archive APIs."""

from collections import Counter
from pathlib import Path
from typing import assert_type

import pytest

from synth_plot.config import load_config
from synth_plot.storage.bundles import write_dataset


def test_indexed_dataset_quotas() -> None:
    config = load_config(
        settings=(
            "dataset.count=7",
            'dataset.quotas=[{name="instances", weights={"1"=1,"2"=1}}]',
        )
    )
    generator = config.generator()
    assert Counter(generator.assignment(i)["instances"] for i in range(7)) == {
        "1": 4,
        "2": 3,
    }
    assert generator.assignment(3) == config.generator().assignment(3)
    assert len(generator.scene(3).curves) == int(generator.assignment(3)["instances"])
    with pytest.raises(IndexError):
        generator.spec(7)


def test_dataset_archive_rejects_mismatched_count(tmp_path: Path) -> None:
    generator = load_config(settings=("dataset.count=2",)).generator()
    with pytest.raises(ValueError, match="dataset count"):
        write_dataset(generator, tmp_path / "archive", 1)
    assert not (tmp_path / "archive").exists()


def test_finite_online_dataset_accepts_a_transform_without_count() -> None:
    from synth_plot import Dataset
    from synth_plot.sample.records import Sample

    def pixel_count(sample: Sample) -> int:
        return int(sample.image.size)

    source = load_config(
        settings=("dataset.count=1", "space.sizes=[[160,120]]", "space.quality=[]")
    ).generator()
    implicit = assert_type(Dataset.online(source, transform=pixel_count), Dataset[int])
    explicit = assert_type(Dataset.online(source, 1, pixel_count), Dataset[int])
    assert len(implicit) == 1
    assert implicit[0] == explicit[0] == 160 * 120 * 3


def test_finite_profile_changes_targets_and_archive_settings_only(
    tmp_path: Path,
) -> None:
    settings = ("dataset.count=1", "space.sizes=[[160,120]]", "space.quality=[]")
    binary = load_config(settings=(*settings, 'profile.targets=["binary"]')).generator(
        seed="profile-review"
    )
    points = load_config(
        settings=(*settings, 'profile.targets=["binary","points"]')
    ).generator(seed="profile-review")

    assert binary.spec(0).encode() == points.spec(0).encode()
    first, second = binary[0], points[0]
    assert first.metadata["sample_id"] == second.metadata["sample_id"]
    assert first.image.tobytes() == second.image.tobytes()
    assert first.maps["binary"].tobytes() == second.maps["binary"].tobytes()
    assert not first.instances and second.instances
    write_dataset(binary, tmp_path)
    with pytest.raises(ValueError, match="configuration"):
        write_dataset(points, tmp_path)


@pytest.mark.parametrize("layout", ["zip", "shard", "spec"])
def test_dataset_archive_matches_index_and_binds_count(
    tmp_path: Path, layout: str
) -> None:
    from synth_plot import Dataset
    from synth_plot.sample.fingerprints import annotation_digest
    from synth_plot.storage.shards.writer import write_shards

    def store(count: int) -> None:
        source = load_config(settings=(f"dataset.count={count}",)).generator()
        if layout == "zip":
            write_dataset(source, tmp_path, count)
        else:
            write_shards(source, tmp_path, count, spec_only=layout == "spec")

    source = load_config(settings=("dataset.count=2",)).generator()
    store(2)
    store(2)
    online = source[1]
    offline = Dataset.offline(tmp_path)[1]
    assert online.metadata["sample_id"] == offline.metadata["sample_id"]
    assert online.image.tobytes() == offline.image.tobytes()
    assert annotation_digest(online) == annotation_digest(offline)
    with pytest.raises(ValueError, match="[Cc]onfiguration"):
        store(3)


def test_quota_basis_and_eligibility_are_independent() -> None:
    quotas = (
        'dataset.quotas=[{name="kind", weights={a=1,b=1}},'
        '{name="style", weights={rare=1}, fraction=0.3, when={kind=["b"]}}]'
    )
    generator = load_config(settings=("dataset.count=5", quotas)).generator()
    rows = [generator.assignment(i) for i in range(5)]
    assert sum(row.get("style") == "rare" for row in rows) == 2
    assert all(row["kind"] == "b" for row in rows if "style" in row)
    with pytest.raises(ValueError, match="only|eligible"):
        load_config(
            settings=("dataset.count=5", quotas.replace("0.3", "0.8"))
        ).generator()


@pytest.mark.parametrize("scene", ["crossing", "overlap"])
def test_instance_quota_rejects_scene_minimum(scene: str) -> None:
    config = load_config(
        settings=(
            "dataset.count=1",
            f"space.scene_case={scene}",
            'dataset.quotas=[{name="instances", weights={"1"=1}}]',
        )
    )
    with pytest.raises(ValueError, match="at least two"):
        config.generator()


def test_generator_uses_a_dataset_snapshot(tmp_path: Path) -> None:
    import pickle

    config = load_config(
        settings=(
            "dataset.count=1",
            'dataset.quotas=[{name="instances", weights={"1"=1}}]',
        )
    )
    assert config.dataset is not None
    generator = config.generator()
    identity = generator.settings()
    weights = config.dataset.quotas[0].weights
    weights.clear()
    weights["2"] = 1
    assert generator.settings() == identity
    assert generator.assignment(0) == {"instances": "1"}
    assert pickle.loads(pickle.dumps(generator)).assignment(0) == {"instances": "1"}
    write_dataset(generator, tmp_path, 1)
    with pytest.raises(ValueError, match="configuration"):
        write_dataset(config.generator(), tmp_path, 1)


def test_count_only_does_not_allocate_rows() -> None:
    generator = load_config(settings=("dataset.count=10000",)).generator()
    assert generator._assignments == ()
    assert generator.assignment(9999) == {}
    with pytest.raises(IndexError):
        generator.assignment(10000)


def test_preset_paths_and_conditional_appearance(tmp_path: Path) -> None:
    from synth_plot.utils.serialization import write_json

    preset = tmp_path / "small.toml"
    preset.write_text(
        '[space]\nsizes = [[180,120]]\n[space.drawing]\nlabels = [["Set A","x","1","y","1"]]\n'
    )
    recipe = tmp_path / "dataset.toml"
    recipe.write_text(
        """[space]
instances = [2, 2]
[dataset]
count = 2
[dataset.presets.small]
weight = 1
path = "small.toml"
[[dataset.quotas]]
name = "finish"
weights = { soft = 1 }
fraction = 0.5
[[dataset.appearance]]
width_pt = [2, 2]
style_weights = { "--" = 1 }
marker_probability = 0
[[dataset.appearance]]
when = { finish = ["soft"] }
blur_px = [0.8, 0.8]
"""
    )
    config = load_config(recipe)
    exported = tmp_path / "effective.json"
    write_json(exported, config.document(), sort_keys=True)
    preset.unlink()
    source = config.generator()
    restored = load_config(exported).generator()
    for index in range(2):
        spec = source.spec(index)
        assert spec == restored.spec(index)
        assert source.assignment(index)["preset"] == "small"
        assert spec.content.size == (180, 120)
        assert spec.appearance.labels[0] == "Set A"
        assert all(
            stroke.width == 2 and stroke.style == "--" and stroke.marker == "None"
            for stroke in spec.appearance.strokes
        )
        if source.assignment(index).get("finish") == "soft":
            assert spec.effects.blur == 0.8


def test_weighted_presets_and_appearance_fields_have_independent_streams() -> None:
    settings = (
        "dataset.count=32",
        "dataset.presets.small.weight=1",
        "dataset.presets.large.weight=4",
        'dataset.quotas=[{name="instances", weights={"2"=1}}]',
        """dataset.appearance=[{width_pt=[1,3],alpha=[0.5,1],style_weights={"-"=1,"--"=2},
            markers=["x","o"],distinct_pairs=true,palette=["red","blue"],distinct_colors=true}]""".replace(
            "\n", ""
        ),
    )
    base = load_config(settings=settings).generator()
    changed = load_config(
        settings=(*settings[:-1], settings[-1].replace("width_pt", "blur_px"))
    ).generator()
    assert {base.assignment(index)["preset"] for index in range(32)} == {
        "small",
        "large",
    }
    for index in (1, 3, 7):
        assert base.assignment(index) == changed.assignment(index)
        first, second = base.spec(index), changed.spec(index)
        assert first.content == second.content
        strokes = first.appearance.strokes
        assert len({stroke.color for stroke in strokes}) == 2
        assert len({(stroke.style, stroke.marker) for stroke in strokes}) == 2
        assert len({stroke.width for stroke in strokes}) == 1
        assert len({stroke.alpha for stroke in strokes}) == 1
        assert [(s.style, s.marker, s.color, s.alpha) for s in strokes] == [
            (s.style, s.marker, s.color, s.alpha) for s in second.appearance.strokes
        ]


def test_quota_instance_count_is_available_to_configured_choices() -> None:
    source = load_config(
        settings=(
            "dataset.count=1",
            'dataset.quotas=[{name="instances", weights={"2"=1}}]',
            'space.joint=[{when={instances="2"},values={style="plotly"},probability=1}]',
            'space.styles=["matplotlib","plotly"]',
        )
    ).generator()
    assert dict(source.spec(0).content.draw_trace)["instances"] == "2"
    assert source.spec(0).appearance.style == "plotly"


def test_preset_replacement_and_joint_override(tmp_path: Path) -> None:
    from synth_plot.utils.serialization import write_json

    (tmp_path / "style.toml").write_text("[space.drawing]\nline_width = [4,4]\n")
    recipe = tmp_path / "recipe.toml"
    recipe.write_text(
        """[space]
styles = ["matplotlib", "plotly"]
joint = [{ values = { style = "plotly" }, probability = 1 }]
[space.drawing]
line_width = [6, 6]
[dataset]
count = 1
[dataset.presets.style]
weight = 1
path = "style.toml"
[dataset.presets.style.space]
joint = []
[dataset.presets.style.space.drawing]
replace = true
"""
    )
    config = load_config(recipe)
    target = tmp_path / "export.json"
    write_json(target, config.document())
    for source in (config.generator(), load_config(target).generator()):
        spec = source.spec(0)
        assert not spec.content.draw_trace
        assert all(stroke.width < 4 for stroke in spec.appearance.strokes)


def test_dataset_draw_can_read_partially_assigned_count() -> None:
    source = load_config(
        settings=(
            "dataset.count=2",
            'dataset.quotas=[{name="instances",weights={"2"=1},fraction=0.5}]',
            'space.styles=["matplotlib","plotly"]',
            'space.draws=[{name="style",kind="grammar",options=["plotly"],when={instances="2"}}]',
        )
    ).generator()
    for index in range(2):
        trace = dict(source.spec(index).content.draw_trace)
        if source.assignment(index):
            assert trace["style"] == "plotly"
            assert trace["instances"] == "2"
        else:
            assert "instances" not in trace


def test_distinct_pairs_validate_renderer_aliases() -> None:
    with pytest.raises(ValueError, match="too few distinct"):
        load_config(
            settings=(
                "dataset.count=1",
                "space.instances=[2,2]",
                'dataset.appearance=[{style_weights={"-"=1,solid=1},markers=["o"],distinct_pairs=true}]',
            )
        ).generator()
    with pytest.raises(ValueError, match="style|linestyle"):
        load_config(
            settings=(
                "dataset.count=1",
                'dataset.appearance=[{marker_styles=["daashed"]}]',
            )
        ).generator()


def test_overlap_miss_is_explicit_and_replays() -> None:
    pytest.importorskip("scipy")
    source = load_config(
        settings=(
            "dataset.count=1",
            "space.instances=[2,2]",
            "space.sizes=[[160,120]]",
            "space.quality=[]",
            "dataset.overlap.attempts=2",
            "dataset.overlap.on_miss=keep",
            'dataset.overlap.rules=[{name="dense",bands=[{score=[1,1],min_regions=10000}]}]',
        )
    ).generator()
    result = source.dataset_result(0)
    assert result.spec == source.spec(0)
    assert result.overlap_rule == "dense"
    assert result.overlap_status == "miss"
    assert result.attempts == 2
    assert result.measurement is not None
    assert 0 <= result.measurement.score <= 1


def test_finite_split_snapshot_is_stable_after_public_space_mutation(
    tmp_path: Path,
) -> None:
    """Send the original valid space to a worker after public inputs change."""
    import pickle

    from synth_plot import Dataset

    source = load_config(
        settings=(
            "dataset.count=1",
            'space.draws=[{name="style",kind="grammar",options=["matplotlib"],when={x_scale="linear"}}]',
        )
    ).generator()
    before = source.spec(0)
    source.space.draws[0].when.clear()
    source.space.distributions.parameters["linear"].clear()
    assert source.spec(0) == before
    restored = pickle.loads(pickle.dumps(source))
    assert restored.settings() == source.settings()
    assert restored.spec(0) == before
    write_dataset(source, tmp_path, workers=2)
    assert Dataset.offline(tmp_path)[0].metadata["sample_id"] == before.sample_id


@pytest.mark.parametrize("valid_recipe", (True, False))
def test_finite_generator_loads_legacy_pickle_arguments(valid_recipe: bool) -> None:
    """Apply current recipe validation to the original pickle format."""
    import pickle

    from synth_plot import Generator
    from synth_plot.utils.serialization import deterministic_msgpack

    palette = '["red","blue"]' if valid_recipe else '["#ff000080","#ff0000ff"]'
    config = load_config(
        settings=(
            "dataset.count=1",
            "space.instances=[2,2]",
            "space.sizes=[[240,160]]",
            "space.quality=[]",
            f"dataset.appearance=[{{distinct_colors=true,palette={palette}}}]",
        )
    )
    assert config.dataset is not None

    class LegacyPickle:
        def __reduce__(self) -> tuple[type[Generator], tuple[object, ...]]:
            return Generator, (
                config.seed,
                "train",
                config.space,
                config.profile,
                None,
                deterministic_msgpack(config.dataset),
                deterministic_msgpack(config.space),
            )

    payload = pickle.dumps(LegacyPickle())
    if not valid_recipe:
        with pytest.raises(ValueError, match="too few distinct colors"):
            pickle.loads(payload)
        return
    restored = pickle.loads(payload)
    source = config.generator()
    assert restored.settings() == source.settings()
    assert restored.spec(0) == source.spec(0)


def test_replacing_finite_space_refreshes_snapshot() -> None:
    """Resolve a new finite space without changing the original generator."""
    import pickle

    from msgspec.structs import replace

    source = load_config(
        settings=(
            "dataset.count=1",
            "space.sizes=[[240,160]]",
            "space.quality=[]",
            "space.instances=[2,2]",
            'dataset.appearance=[{distinct_colors=true,palette=["red","blue"]}]',
        )
    ).generator()
    before = source.spec(0)
    updated = replace(source, space=replace(source.space, sizes=((320, 200),)))
    assert updated.spec(0).content.size == (320, 200)
    assert pickle.loads(pickle.dumps(updated)).spec(0) == updated.spec(0)
    assert updated.settings() != source.settings()
    assert source.spec(0) == before
    with pytest.raises(ValueError, match="too few distinct colors"):
        replace(source, space=replace(source.space, instances=(3, 3)))


def test_overlap_measurement_counts_proximity_and_pair_regions() -> None:
    pytest.importorskip("scipy")
    import numpy as np

    from synth_plot.fields.overlap import EmptyFootprint, measure_footprints

    masks = np.zeros((2, 7, 7), dtype=bool)
    masks[0, 0, 1:4] = True
    masks[1, 2, 1:4] = True
    separated = measure_footprints(masks, 1)
    assert (separated.score, separated.regions) == (0, 0)
    near = measure_footprints(masks, 2)
    assert (near.score, near.regions) == (1, 0)
    masks[:, 6, 6] = True
    masks[1, 0, 2] = True
    assert measure_footprints(masks, 2).regions == 2
    masks[1] = False
    with pytest.raises(EmptyFootprint):
        measure_footprints(masks, 2)


def test_place_curves_requires_two_curves_for_second_offset() -> None:
    """Reject a second-curve offset for a chart with one curve."""
    from synth_plot.config.overlap import Placement
    from synth_plot.sampling.keys import SampleKey
    from synth_plot.spec.selection import place_curves

    source = load_config(
        settings=(
            "space.instances=[1,1]",
            'space.y_scales=[{kind="linear"}]',
            "space.quality=[]",
        )
    ).generator()
    spec = source.spec(0)
    key = SampleKey(source.seed, source.split, 0)
    placed = place_curves(spec, Placement(span=(1.0, 1.0)), key, 0)
    assert len(placed.content.curves) == 1

    with pytest.raises(ValueError, match="requires at least two curves"):
        place_curves(spec, Placement(span=(1.0, 1.0), second_offset=(1.0, 1.0)), key, 0)


def test_overlap_matches_or_fails_and_reuses_existing_archive(tmp_path: Path) -> None:
    pytest.importorskip("scipy")
    from synth_plot import Dataset
    from synth_plot.fields.overlap import measure_overlap
    from synth_plot.sample.fingerprints import annotation_digest

    settings = (
        "dataset.count=1",
        "space.instances=[2,2]",
        "space.sizes=[[160,120]]",
        "space.quality=[]",
        'dataset.overlap.rules=[{name="any",bands=[{}]}]',
    )
    config = load_config(settings=settings)
    assert config.dataset is not None and config.dataset.overlap is not None
    source = config.generator()
    result = source.dataset_result(0)
    assert result.overlap_status == "matched"
    assert result.attempts == 1
    assert result.measurement == measure_overlap(result.spec, config.dataset.overlap)
    write_dataset(source, tmp_path)
    write_dataset(source, tmp_path)
    sample = Dataset.online(source)[0]
    stored = Dataset.offline(tmp_path)[0]
    assert sample.metadata["sample_id"] == stored.metadata["sample_id"]
    assert sample.image.tobytes() == stored.image.tobytes()
    assert annotation_digest(sample) == annotation_digest(stored)
    changed = load_config(
        settings=(*settings, "dataset.overlap.proximity_px=3")
    ).generator()
    with pytest.raises(ValueError, match="configuration"):
        write_dataset(changed, tmp_path)

    impossible = load_config(
        settings=(
            *settings[:-1],
            'dataset.overlap.rules=[{name="impossible",bands=[{min_regions=10000}]}]',
        )
    ).generator()
    with pytest.raises(ValueError, match="no candidate matched"):
        impossible.dataset_result(0)
    single = load_config(settings=(*settings, "space.instances=[1,1]")).generator()
    assert single.dataset_result(0).overlap_status == "not_applicable"
    assert single.dataset_result(0).attempts == 0


def test_overlap_placement_validation_uses_the_first_matching_rule(
    tmp_path: Path,
) -> None:
    pytest.importorskip("scipy")
    recipe = tmp_path / "placement.toml"
    recipe.write_text(
        """
seed = "placement-review"
[space]
sizes = [[192, 128]]
instances = [2, 2]
quality = []
x_scales = [{ kind = "linear" }]
y_scales = [{ kind = "linear" }]
[profile]
targets = ["binary"]
[dataset]
count = 3
[dataset.presets.plain]
weight = 1
space = { provenance = [0, 1, 2] }
[dataset.presets.placed]
weight = 1
[[dataset.overlap.rules]]
name = "placed"
when = { preset = ["placed"] }
bands = [{}]
placement = { span = [1, 1] }
""".lstrip(),
        encoding="utf-8",
    )
    source = load_config(recipe).generator()
    assert source.dataset_result(0).overlap_rule == "placed"
    assert source.dataset_result(1).overlap_status == "not_applicable"

    plain = '{name="plain",when={preset=["plain"]},bands=[{}]}'
    placement = '{name="placed",bands=[{}],placement={span=[1,1]}}'
    source = load_config(
        recipe, settings=(f"dataset.overlap.rules=[{plain},{placement}]",)
    ).generator()
    assert source.dataset_result(1).overlap_rule == "plain"
    with pytest.raises(ValueError, match="held-out sampling space"):
        load_config(
            recipe, settings=(f"dataset.overlap.rules=[{placement},{plain}]",)
        ).generator()


def test_overlap_placement_skips_a_single_held_out_curve() -> None:
    pytest.importorskip("scipy")
    from synth_plot.cli import main

    settings = (
        "seed=single-placement",
        "dataset.count=1",
        "space.instances=[1,1]",
        "space.sizes=[[160,120]]",
        "space.quality=[]",
        "profile.targets=['binary']",
        "dataset.presets.plain={weight=1,space={provenance=[0,1,2]}}",
        'dataset.overlap.rules=[{name="placed",when={preset=["plain"]},'
        "bands=[{}],placement={span=[1,1]}}]",
    )
    config = load_config(settings=settings)
    source = config.generator()
    result = source.dataset_result(0)
    assert len(result.spec.content.curves) == 1
    assert result.overlap_rule == "placed"
    assert result.overlap_status == "not_applicable"
    assert result.attempts == 0
    options = [arg for setting in settings for arg in ("--set", setting)]
    assert main(["config", "validate", *options]) == 0


def test_overlap_placement_rejects_a_log_response_before_archive_creation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from synth_plot.cli import main

    recipe = tmp_path / "dataset.toml"
    recipe.write_text(
        """
seed = "log-axis"
[space]
instances = [2, 2]
sizes = [[160, 120]]
quality = []
y_scales = [{ kind = "log" }]
[dataset]
count = 1
[[dataset.overlap.rules]]
name = "placed"
bands = [{}]
placement = { span = [1, 1] }
""".lstrip(),
        encoding="utf-8",
    )
    archive = tmp_path / "archive"
    with pytest.raises(ValueError, match="requires a linear response axis"):
        load_config(recipe).generator()
    assert main(["config", "validate", "--config", str(recipe)]) == 2
    assert "requires a linear response axis" in capsys.readouterr().err
    assert main(["generate", str(archive), "--config", str(recipe)]) == 2
    assert "requires a linear response axis" in capsys.readouterr().err
    assert not archive.exists()


def test_overlap_retries_after_a_candidate_exceeds_the_path_limit() -> None:
    pytest.importorskip("scipy")
    source = load_config(
        settings=(
            "dataset.count=1",
            "space.instances=[2,2]",
            "space.sizes=[[320,240]]",
            "space.quality=[]",
            "space.observation.noise_std=3",
            "space.observations=[48,48]",
            "profile.targets=['binary']",
            "space.x_scales=[{kind='linear'}]",
            "space.y_scales=[{kind='linear'}]",
            "dataset.overlap.on_miss=keep",
            "dataset.overlap.attempts=2",
            "dataset.overlap.step_px=0.017545",
            "dataset.overlap.rules=[{name='any',bands=[{}]}]",
        )
    ).generator(seed="budget0")

    result = source.dataset_result(0)

    assert result.overlap_status == "matched"
    assert result.attempts == 2
    assert result.selected_attempt == 1


def test_overlap_retry_keeps_the_initial_curve_count() -> None:
    pytest.importorskip("scipy")
    source = load_config(
        settings=(
            "dataset.count=4",
            "space.instances=[2,3]",
            "space.sizes=[[160,120]]",
            "space.quality=[]",
            "dataset.overlap.attempts=2",
            "dataset.overlap.on_miss=keep",
            'dataset.overlap.rules=[{name="strict",bands=[{min_regions=10000}]}]',
        )
    ).generator()
    for index in range(4):
        result = source.dataset_result(index)
        assert result.overlap_status == "miss"
        assert len(result.spec.content.curves) == len(result.spec.appearance.strokes)
        assert result.attempts == 2


def test_overlap_retry_respects_the_template_holdout() -> None:
    pytest.importorskip("scipy")
    from synth_plot.sampling.rules import matches

    source = load_config(
        settings=(
            'seed="review-holdout"',
            "dataset.count=19",
            "space.instances=[2,3]",
            "space.sizes=[[160,120]]",
            "space.quality=[]",
            'space.x_scales=[{kind="linear"}]',
            'space.y_scales=[{kind="linear"}]',
            'space.styles=["matplotlib","plotly"]',
            'space.families=["spectral"]',
            "space.depth=[0,0]",
            'space.exclude=[{styles=["matplotlib"],parameters=[["spectral",0,2.2,3.5]]}]',
            "dataset.overlap.attempts=2",
            "dataset.overlap.on_miss=keep",
            'dataset.overlap.rules=[{name="dense",bands=[{score=[0.32,1]}]}]',
        )
    ).generator()
    result = source.dataset_result(18)
    assert result.spec.appearance.style == "matplotlib"
    assert not matches(source.space.exclude[0], source.scene(18))
    assert result.selected_attempt == 0


def test_distinct_colors_ignore_embedded_opacity(tmp_path: Path) -> None:
    """Reject color pools whose entries differ only in overwritten opacity."""
    from synth_plot.render.agg import line_color_identity

    settings = (
        'seed="review-paint"',
        "dataset.count=1",
        "space.instances=[2,2]",
        'dataset.appearance=[{distinct_colors=true,palette=["#ff000080","#ff0000ff"],alpha=[1,1]}]',
    )
    destination = tmp_path / "archive"
    with pytest.raises(ValueError, match="too few distinct colors"):
        write_dataset(load_config(settings=settings).generator(), destination)
    assert not destination.exists()

    valid_rule = settings[-1].replace('"#ff0000ff"]', '"#ff0000ff","blue"]')
    source = load_config(settings=(*settings[:-1], valid_rule)).generator()
    colors = {
        line_color_identity(stroke.color)
        for stroke in source.spec(0).appearance.strokes
    }
    assert colors == {line_color_identity("red"), line_color_identity("blue")}


def test_distinct_colors_resolve_cycle_aliases_with_renderer_defaults() -> None:
    """Ignore caller color cycles in capacity checks and palette draws."""
    from matplotlib import rc_context

    settings = (
        "dataset.count=1",
        "space.instances=[2,2]",
        'dataset.appearance=[{distinct_colors=true,palette=["C0","#1f77b4"]}]',
    )
    with rc_context({"axes.prop_cycle": "cycler('color', ['red'])"}):
        with pytest.raises(ValueError, match="too few distinct colors"):
            load_config(settings=settings).generator()
        valid_rule = settings[-1].replace("#1f77b4", "red")
        generator = load_config(settings=(*settings[:-1], valid_rule)).generator()
        assert {stroke.color for stroke in generator.spec(0).appearance.strokes} == {
            "C0",
            "red",
        }


def test_variable_count_paint_fails_before_archive_creation(tmp_path: Path) -> None:
    config = load_config(
        settings=(
            'seed="paint-probe"',
            "dataset.count=1",
            "space.instances=[2,3]",
            'dataset.appearance=[{distinct_colors=true,palette=["red","blue"]}]',
        )
    )
    root = tmp_path / "archive"
    with pytest.raises(ValueError, match="too few distinct colors"):
        write_dataset(config.generator(), root)
    assert not root.exists()
    fixed = load_config(
        settings=(
            "dataset.count=1",
            "space.instances=[2,3]",
            'space.joint=[{values={instances="2"},probability=1}]',
            'dataset.appearance=[{distinct_colors=true,palette=["red","blue"]}]',
        )
    ).generator()
    assert len(fixed.spec(0).appearance.strokes) == 2


@pytest.mark.parametrize(
    ("penalty", "band"),
    [
        ("1e-300", "{min_regions_per_pair=1e-300}"),
        ("1e308", "{min_regions=10000}"),
    ],
)
def test_overlap_extreme_penalties_do_not_change_acceptance(
    penalty: str, band: str
) -> None:
    pytest.importorskip("scipy")
    source = load_config(
        settings=(
            "dataset.count=1",
            "space.instances=[2,2]",
            "space.sizes=[[160,120]]",
            "space.quality=[]",
            'space.y_scales=[{kind="linear"}]',
            "dataset.overlap.on_miss=keep",
            f"dataset.overlap.region_penalty={penalty}",
            f'dataset.overlap.rules=[{{name="strict",bands=[{band}],placement={{span=[0.1,0.1],spacing=5}}}}]',
        )
    ).generator()
    result = source.dataset_result(0)
    assert result.overlap_status == "miss"
    assert result.measurement is not None and result.measurement.regions == 0


def test_overlap_scene_preserves_draw_diagnostics() -> None:
    pytest.importorskip("scipy")
    source = load_config(
        settings=(
            "dataset.count=1",
            "space.instances=[1,1]",
            'space.draws=[{name="style",kind="grammar",options=["matplotlib"]}]',
            'dataset.overlap.rules=[{name="any",bands=[{}]}]',
        )
    ).generator()
    content = source.spec(0).content
    assert content.draw_trace
    assert source.scene(0).draw_trace == content.draw_trace
    assert source.scene(0).rejections == content.rejections


def test_legacy_online_and_zip_accept_integer_subclass_count(tmp_path: Path) -> None:
    from enum import IntEnum

    from synth_plot import Dataset

    class Count(IntEnum):
        ONE = 1

    source = load_config().generator()
    assert len(Dataset.online(source, Count.ONE)) == 1
    write_dataset(source, tmp_path, Count.ONE)
    assert len(Dataset.offline(tmp_path)) == 1
