"""Check view transforms, corruption pairs, and alignment of targets."""

from pathlib import Path

import numpy as np
import pytest
from loading_support import chart

from synth_plot import Generator, SplitSpace
from synth_plot.sample.records import Sample
from synth_plot.sample.types import JSON


def test_warp_keeps_image_axes_paths_and_masks_aligned() -> None:
    from synth_plot.views import Warp, warp_sample

    source = Generator("warp", space=SplitSpace(sizes=((192, 128),), clip_rate=0))
    base = source[0]
    transform = Warp((1, 1), (5, 3), (200, 134))
    view = warp_sample(base, transform)
    np.testing.assert_array_equal(view.image[3:131, 5:197], base.image)
    np.testing.assert_array_equal(
        view.maps["binary"][3:131, 5:197], base.maps["binary"]
    )
    for original, shifted in zip(base.instances, view.instances, strict=True):
        np.testing.assert_allclose(
            shifted.path_image, original.path_image + [5, 3], atol=0.25
        )
        np.testing.assert_allclose(
            view.to_image(shifted.path_data), shifted.path_image, atol=0.25
        )
        np.testing.assert_allclose(
            view.to_data(shifted.path_image), shifted.path_data, atol=1e-9
        )
    base_anatomy, changed = base.metadata["anatomy"], view.metadata["anatomy"]
    assert isinstance(base_anatomy, dict) and isinstance(changed, dict)
    np.testing.assert_allclose(
        np.asarray(changed["axes"], dtype=float),
        np.asarray(base_anatomy["axes"], dtype=float) + [5, 3, 5, 3],
    )


def test_views_are_seeded_and_occlusion_updates_visibility() -> None:
    from synth_plot.views import Step, view_pair

    source = Generator("view", space=SplitSpace(sizes=((192, 128),), instances=(2, 2)))
    base = source[0]
    settings = (Step("noise", 3), Step("occlusion", 5))
    clean, view = view_pair(base, settings, epoch=0)
    assert clean is base
    again = view_pair(base, settings, epoch=0)[1]
    other = view_pair(base, settings, epoch=1)[1]
    np.testing.assert_array_equal(view.image, again.image)
    assert view.metadata["sample_id"] == again.metadata["sample_id"]
    assert view.metadata["sample_id"] != other.metadata["sample_id"]
    assert np.all(view.maps["visible_coverage"] <= base.maps["visible_coverage"])
    assert np.any(view.maps["visible_coverage"] < base.maps["visible_coverage"])
    np.testing.assert_array_equal(
        view.maps["geometric_coverage"], base.maps["geometric_coverage"]
    )


def test_counterfactual_reuses_observations_and_instance_ids() -> None:
    from synth_plot.views import counterfactual

    source = Generator("counterfactual", space=SplitSpace(sizes=((192, 128),)))
    base = source[0]
    order = tuple(reversed(range(1, len(base.instances) + 1)))
    changed = counterfactual(
        source.spec(0),
        palette=("#000000", "#00ff00"),
        markers=("x",),
        draw_order=order,
        legend_order=order,
    )
    assert base.metadata["sample_id"] != changed.metadata["sample_id"]
    assert changed.metadata["draw_order"] == list(order)
    assert changed.metadata["legend_order"] == list(order)
    for left, right in zip(base.instances, changed.instances, strict=True):
        assert left.id == right.id
        np.testing.assert_array_equal(left.observations_data, right.observations_data)


def test_matching_is_order_invariant_and_reports_unmatched() -> None:
    from synth_plot.eval import evaluate_masks

    first = np.zeros((4, 4), dtype=bool)
    first[:2, :2] = True
    second = ~first
    truth = np.stack((first, second))
    predicted = np.stack((second, first, np.zeros_like(first)))
    metrics = evaluate_masks(truth, predicted)
    assert metrics["instances/precision"] == pytest.approx(2 / 3)
    assert metrics["instances/recall"] == 1
    assert metrics["instances/matched_iou"] == 1
    assert metrics == evaluate_masks(truth, predicted[::-1])


def test_inspection_report_filters_archive_and_embeds_overlay(tmp_path: Path) -> None:
    from synth_plot import write_dataset
    from synth_plot.cli import main

    archive = tmp_path / "archive"
    source = Generator(
        "inspect", space=SplitSpace(sizes=((192, 128),), styles=("dark",))
    )
    write_dataset(source, archive, 1)
    out = tmp_path / "inspect.html"
    assert main(["inspect", str(archive), "--out", str(out), "--style", "dark"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "data:image/png;base64," in text and "dark" in text


def test_report_curves_keep_prefix_and_order() -> None:
    from synth_plot.eval import evaluate_sample, robustness_report

    source = Generator("paired", space=SplitSpace(sizes=((192, 128),)))
    report = robustness_report(
        source,
        count=1,
        score=lambda _: 1,
        measure_similarity=lambda *_: 1,
        interactions=True,
        scenarios=True,
    )
    conditions = report["conditions"]
    assert isinstance(conditions, dict)
    first = conditions["jpeg/1"]
    assert isinstance(first, dict)
    assert first["mean_score_ratio"] == 1
    assert first["mean_delta_interval_95"] == [0.0, 0.0]
    assert "jpeg+occlusion" in conditions and "occlusion+jpeg" in conditions
    assert report["scenarios"]
    expanded = robustness_report(
        source, count=2, score=lambda _: 1, measure_similarity=lambda *_: 1
    )
    later = expanded["conditions"]
    assert isinstance(later, dict)
    second = later["jpeg/1"]
    assert isinstance(second, dict) and isinstance(second["pairs"], list)
    assert first["pairs"] == second["pairs"][:1]
    sample = source[0]
    metrics = evaluate_sample(sample, sample)
    assert metrics["points/mean_distance_px"] == 0
    assert metrics["axes/projection_error_px"] == 0


def test_science_matching_and_similarity() -> None:
    pytest.importorskip("skimage")
    from synth_plot.eval import evaluate_masks, similarity
    from synth_plot.views import Step, view_pair

    source = Generator("science", space=SplitSpace(sizes=((192, 128),)))
    clean = source[0]
    _, degraded = view_pair(clean, (Step("noise", 5),))
    assert similarity(clean, clean) == pytest.approx(1)
    assert similarity(clean, degraded) < 0.99
    targets = clean.maps["amodal"]
    assert (
        evaluate_masks(targets, targets[::-1], optimal=True)["instances/matched_iou"]
        == 1
    )


def test_parallel_robustness_matches_serial_report() -> None:
    pytest.importorskip("skimage")
    from synth_plot.eval import robustness_report

    source = Generator("paired-workers", space=SplitSpace(sizes=((192, 128),)))
    assert robustness_report(source, count=2, workers=2) == robustness_report(
        source, count=2
    )


def test_evaluate_sample_with_only_foreground_masks() -> None:
    from synth_plot import Profile
    from synth_plot.eval import evaluate_sample

    sample = Generator("review-sparse", profile=Profile(targets=("binary",)))[0]
    metrics = evaluate_sample(sample, sample)
    assert metrics["binary/iou"] == 1
    assert metrics["instances/precision"] is None
    assert metrics["points/mean_distance_px"] is None


def test_assignment_prefers_more_eligible_pairs() -> None:
    import pytest

    from synth_plot.utils.assignment import assign_pairs

    scores = np.array([[100.0, -3.0, 1000.0], [-10.0, np.nan, np.nan]])
    eligible = np.array([[True, True, False], [True, False, False]])
    assert assign_pairs(scores, eligible) == [(0, 0, 100.0)]
    pytest.importorskip("scipy")
    assert assign_pairs(scores, eligible, optimal=True) == [(0, 1, -3.0), (1, 0, -10.0)]
    tiny = np.array([[0.0, 1e-16], [1e-16, 0.0]])
    assert assign_pairs(tiny, np.ones_like(tiny, dtype=bool), optimal=True) == [
        (0, 1, 1e-16),
        (1, 0, 1e-16),
    ]


def test_assignment_accepts_all_pairs_by_default() -> None:
    from synth_plot.utils.assignment import assign_exact, assign_greedy, assign_pairs

    scores = np.array([[5.0, 4.0], [3.0, 0.0]])
    greedy = [(0, 0, 5.0), (1, 1, 0.0)]
    assert assign_pairs(scores) == assign_greedy(scores) == greedy
    exact = [(0, 1, 4.0), (1, 0, 3.0)]
    pytest.importorskip("scipy")
    assert assign_pairs(scores, optimal=True) == assign_exact(scores) == exact


@pytest.mark.parametrize("optimal", (False, True))
def test_assignment_rejects_nonfinite_scores_without_a_mask(optimal: bool) -> None:
    from synth_plot.utils.assignment import assign_pairs

    with pytest.raises(ValueError, match="scores must be finite"):
        assign_pairs(np.array([[np.nan]]), optimal=optimal)


def test_sparse_transforms_match_full_targets_after_archive_round_trip(
    tmp_path: Path,
) -> None:
    from synth_plot import Dataset, Profile, write_dataset
    from synth_plot.storage.shards.records import LazyMaps
    from synth_plot.storage.shards.writer import write_shards
    from synth_plot.views import Step, Warp, view_pair, warp_sample

    targets = (
        "visible_coverage",
        "occluded_coverage",
        "distance",
        "offset",
        "tangent",
        "field_instance",
        "affinity",
    )
    space = SplitSpace(sizes=((192, 128),), quality=())
    sparse = Generator(
        "sparse transform", space=space, profile=Profile(targets=targets)
    )
    full = Generator(
        "sparse transform",
        space=space,
        profile=Profile(targets=(*targets, "points", "coverage")),
    )[0]
    zip_root, shard_root = tmp_path / "zip", tmp_path / "shard"
    write_dataset(sparse, zip_root, 1)
    write_shards(sparse, shard_root, 1)
    warp = Warp((-1, 1), (192, 0), (192, 128))
    steps = (Step("occlusion", 5),)
    expected = view_pair(warp_sample(full, warp), steps)[1]
    expected_occlusion = view_pair(full, steps)[1]
    for sample in (
        sparse[0],
        Dataset.offline(zip_root)[0],
        Dataset.offline(shard_root)[0],
    ):
        assert not sample.instances
        transformed = view_pair(warp_sample(sample, warp), steps)[1]
        occluded = view_pair(sample, steps)[1]
        if isinstance(sample.maps, LazyMaps):
            assert sample.maps.cache is None
        assert set(transformed.maps) == set(targets)
        assert not transformed.instances
        for target in targets:
            np.testing.assert_array_equal(
                transformed.maps[target], expected.maps[target]
            )
            np.testing.assert_array_equal(
                occluded.maps[target], expected_occlusion.maps[target]
            )


def test_robustness_reports_missing_evidence_without_inventing_scores() -> None:
    from synth_plot.eval import robustness_report

    report = robustness_report(
        Generator("no evidence", space=SplitSpace(sizes=((192, 128),), quality=())),
        count=1,
        score=lambda _: 1,
        measure_similarity=lambda *_: 0,
        interactions=True,
        scenarios=True,
    )
    assert report["worst_condition"] is None
    assert report["worst_family"] is None
    conditions = report["conditions"]
    assert isinstance(conditions, dict)
    condition = conditions["jpeg/1"]
    assert isinstance(condition, dict)
    assert condition["relative_degradation"] is None
    assert condition["evidence_floor_count"] == 1


def test_sparse_robustness_allows_a_custom_scorer_without_masks() -> None:
    from synth_plot import Profile
    from synth_plot.eval import robustness_report

    source = Generator(
        "sparse robustness",
        profile=Profile(targets=()),
        space=SplitSpace(sizes=((192, 128),), quality=()),
    )
    report = robustness_report(
        source, count=1, score=lambda _: 1, measure_similarity=lambda *_: 1
    )
    conditions = report["conditions"]
    assert isinstance(conditions, dict)
    thumbnail = conditions["thumbnail/1"]
    assert isinstance(thumbnail, dict)
    assert thumbnail["mean_score_ratio"] == 1
    assert thumbnail["inverse_warp_consistency"] is None


def test_occlusion_retains_the_applied_profile_and_updates_sparse_landmarks(
    tmp_path: Path,
) -> None:
    from synth_plot import Dataset, Profile, write_dataset
    from synth_plot.storage.shards.writer import write_shards
    from synth_plot.views import Warp, warp_sample
    from synth_plot.views.corruptions import _occlude

    source = Generator(
        "sparse landmark occlusion",
        space=SplitSpace(sizes=((192, 128),), quality=()),
        profile=Profile(
            targets=("distance", "landmark", "landmark_heatmap"), field_radius=1
        ),
    )
    zip_root, tar_root = tmp_path / "zip", tmp_path / "tar"
    write_dataset(source, zip_root, 1)
    write_shards(source, tar_root, 1)
    explicit = Profile(field_radius=5)
    for sample in (
        source[0],
        Dataset.offline(zip_root)[0],
        Dataset.offline(tar_root)[0],
    ):
        assert not sample.instances and sample.maps["landmark"].any()
        result = _occlude(sample, 1, np.random.default_rng(0), explicit)
        assert result.target_profile == explicit
        assert not result.maps["landmark"].any()
        assert not result.maps["landmark_heatmap"].any()
        labels = result.metadata["landmarks"]
        assert isinstance(labels, list) and labels
        assert all(
            isinstance(label, dict) and label["visible"] is False for label in labels
        )
        warped = warp_sample(result, Warp((1, 1), (0, 0), (192, 128)))
        np.testing.assert_array_equal(warped.maps["distance"], result.maps["distance"])


def test_sparse_robustness_uses_retained_paths_for_visibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detect full occlusion even when the profile omits point targets."""
    from msgspec.structs import replace

    from synth_plot import Profile
    from synth_plot.eval import robustness_report
    from synth_plot.views import Catalog, catalog

    settings = catalog()
    assert isinstance(settings, Catalog)
    families = settings.family
    family = families["occlusion"]
    monkeypatch.setitem(
        families, "occlusion", replace(family, levels=(*family.levels[:-1], 1.0))
    )
    space = SplitSpace(sizes=((192, 128),), quality=())
    for targets in (("points", "binary"), ("binary",), ("distance",)):
        source = Generator("review3", space=space, profile=Profile(targets=targets))
        report = robustness_report(
            source,
            count=1,
            score=lambda _: 1,
            measure_similarity=lambda *_: 1,
        )
        conditions = report["conditions"]
        assert isinstance(conditions, dict)
        occlusion = conditions["occlusion/5"]
        assert isinstance(occlusion, dict)
        pairs = occlusion["pairs"]
        assert isinstance(pairs, list)
        (pair,) = pairs
        assert isinstance(pair, dict)
        assert pair["evidence_floor"] is True


def test_direct_warp_refreshes_a_derived_view_image_digest() -> None:
    from synth_plot.utils.digest import byte_sha256
    from synth_plot.views import Step, Warp, view_pair, warp_sample

    base = Generator("warp", space=SplitSpace(sizes=((192, 128),), quality=()))[0]
    _, view = view_pair(base, (Step("brightness", 3),))
    warped = warp_sample(view, Warp((-1, 1), (192, 0), (192, 128)))
    assert warped.metadata["image_digest"] == byte_sha256(warped.image.tobytes())


def test_evaluate_cli_supplies_binary_target_for_default_score(tmp_path: Path) -> None:
    from msgspec.json import decode as decode_json

    from synth_plot.cli import main

    pytest.importorskip("skimage")
    output = tmp_path / "report.json"
    status = main(
        [
            "evaluate",
            "--count",
            "1",
            "--out",
            str(output),
            "--set",
            'profile.targets=["points"]',
            "--set",
            "space.sizes=[[192,128]]",
        ]
    )
    assert status == 0
    assert decode_json(output.read_bytes())["count"] == 1


@pytest.mark.parametrize("target", ["binary", "centerline"])
def test_sparse_metrics_reject_different_pixel_grids(target: str) -> None:
    from synth_plot import Profile
    from synth_plot.eval import evaluate_sample
    from synth_plot.views import Warp, warp_sample

    base = Generator(
        "different-grids",
        space=SplitSpace(sizes=((192, 128),)),
        profile=Profile(targets=(target,)),
    )[0]
    cropped = warp_sample(base, Warp((1, 1), (0, 0), (1, 128)))
    with pytest.raises(ValueError, match="same shape"):
        evaluate_sample(base, cropped)


def test_robustness_compares_same_eligible_samples() -> None:
    """Remove evidence-floor rows from both sides of an order comparison."""
    from synth_plot import Profile
    from synth_plot.eval import robustness_report
    from synth_plot.sample.records import Sample

    source = Generator(
        "matched-evidence",
        space=SplitSpace(sizes=((192, 128),), quality=()),
        profile=Profile(targets=()),
    )

    def score(sample: Sample) -> float:
        index = sample.metadata["index"]
        assert isinstance(index, int)
        return (0.2, 0.5, 0.8)[index] if "view" in sample.metadata else 1.0

    def evidence(base: Sample, derived: Sample) -> float:
        steps = derived.metadata["view"]
        if steps == [
            {"kind": "jpeg", "severity": 3},
            {"kind": "occlusion", "severity": 3},
        ]:
            return float(base.metadata["index"] != 2)
        if steps == [
            {"kind": "occlusion", "severity": 3},
            {"kind": "jpeg", "severity": 3},
        ]:
            return float(base.metadata["index"] != 0)
        return 1.0

    report = robustness_report(
        source,
        count=3,
        score=score,
        measure_similarity=evidence,
        interactions=True,
        severity_curves=False,
    )
    comparisons = report["pairwise"]
    assert isinstance(comparisons, dict)
    pair = comparisons["jpeg+occlusion"]
    assert isinstance(pair, dict)
    assert pair["order_difference"] == pytest.approx(0)
    assert pair["order_pair_count"] == 1


def test_matched_stochastic_steps_keep_the_same_seed() -> None:
    """Share stochastic draws between matched occurrences in a protocol."""
    from synth_plot import Profile
    from synth_plot.views import Step, view_pair

    base = Generator(
        "notebook-training",
        space=SplitSpace(sizes=((192, 128),)),
        profile=Profile(targets=("binary",)),
    )[0]
    occlusion, brightness = Step("occlusion", 5), Step("brightness", 3)
    _, single = view_pair(base, (occlusion,))
    for steps in ((occlusion, brightness), (brightness, occlusion)):
        _, added = view_pair(base, steps)
        np.testing.assert_array_equal(single.maps["binary"], added.maps["binary"])
        assert single.metadata["sample_id"] != added.metadata["sample_id"]
        assert added.metadata["view_protocol_version"] == 2


def test_view_warp_maps_base_to_final_and_profile_keeps_targets() -> None:
    """Compose geometry once from the declared base to the final frame."""
    from msgspec import convert

    from synth_plot import Profile
    from synth_plot.views import Step, Warp, view_pair, warp_sample

    base = Generator(
        "composed-warp",
        space=SplitSpace(sizes=((192, 128),)),
        profile=Profile(targets=("points", "distance")),
    )[0]
    _, view = view_pair(base, (Step("shift", 5), Step("thumbnail", 3)))
    assert view.metadata["base_sample_id"] == base.metadata["sample_id"]
    warp = convert(view.metadata["warp"], Warp)
    np.testing.assert_allclose(
        warp.points(base.instances[0].path_image), view.instances[0].path_image
    )
    changed = warp_sample(
        base, warp, profile=Profile(targets=("binary",), field_radius=1)
    )
    assert set(changed.maps) == {"distance"}
    assert (
        changed.target_profile is not None and changed.target_profile.field_radius == 1
    )
    _, bright = view_pair(view, (Step("brightness", 3),))
    assert bright.metadata["base_sample_id"] == view.metadata["sample_id"]
    assert "warp" not in bright.metadata


def test_landmark_metrics_accept_explicit_series_ids_without_masks() -> None:
    """Compare requested localization targets without any segmentation masks."""
    from msgspec.structs import replace

    from synth_plot import Profile
    from synth_plot.eval import evaluate_sample

    base = Generator(
        "sparse-localization",
        space=SplitSpace(sizes=((192, 128),), instances=(1, 1)),
        profile=Profile(targets=("points", "landmark")),
    )[0]
    assert base.anatomy is None
    assert base.landmarks is not None and any(point.visible for point in base.landmarks)
    assert evaluate_sample(base, base)["landmarks/mean_distance_px"] == 0
    other = replace(base, metadata={**base.metadata, "sample_id": "another"})
    assert evaluate_sample(base, other)["landmarks/mean_distance_px"] is None
    metrics = evaluate_sample(base, other, series_matches=((1, 1),))
    assert (
        metrics["landmarks/mean_distance_px"] == metrics["points/mean_distance_px"] == 0
    )
    assert metrics["instances/matched_iou"] is None
    with pytest.raises(ValueError, match="one-to-one"):
        evaluate_sample(base, other, series_matches=((1, 1), (1, 1)))


def _crossing_locations(metadata: dict[str, JSON]) -> list[np.ndarray]:
    """Collect stored crossing and touching locations in record order.

    Returns:
        One array of image points for each located relationship.
    """
    relations = metadata["relationships"]
    assert isinstance(relations, list)
    return [
        np.asarray(item["locations_image"], dtype=np.float64)
        for item in relations
        if isinstance(item, dict) and "locations_image" in item
    ]


def test_warp_moves_owned_geometry_and_keeps_caller_metadata() -> None:
    """Map drawn records under translation and reflection, but no caller keys."""
    from msgspec.structs import replace

    from synth_plot import Profile
    from synth_plot.utils.serialization import deterministic_msgpack
    from synth_plot.views import Warp, warp_sample

    base = Generator(
        "owned-geometry",
        space=SplitSpace(sizes=((192, 128),), instances=(2, 2)),
        profile=Profile(targets=("points", "anatomy", "landmark", "mathematics")),
    )[4]
    caller: dict[str, JSON] = {
        "image": [1, 2],
        "notes": {"image": [3, 4], "box": [0, 0, 1, 1], "axes": [0, 0, 2, 2]},
        "paths_image": [[[1, 2], [3, 4]]],
        "locations_image": [[5, 6]],
    }
    sample = replace(base, metadata={**base.metadata, **caller})
    original, landmarks = base.anatomy, base.landmarks
    assert original is not None and original.legend is not None
    assert original.distractors and landmarks is not None
    assert _crossing_locations(base.metadata)
    for warp in (
        Warp((1, 1), (16, 8), (192, 128)),
        Warp((-1, -1), (192, 128), (192, 128)),
    ):
        view = warp_sample(sample, warp)
        for key, value in caller.items():
            assert deterministic_msgpack(view.metadata[key]) == deterministic_msgpack(
                value
            )
        anatomy = view.anatomy
        assert anatomy is not None and anatomy.legend is not None
        assert anatomy.axes == warp.box(original.axes)
        assert anatomy.legend.box == warp.box(original.legend.box)
        for text, mapped_text in zip(
            (
                *original.text.values(),
                *original.x_ticks,
                *original.y_ticks,
                *original.legend.entries,
            ),
            (
                *anatomy.text.values(),
                *anatomy.x_ticks,
                *anatomy.y_ticks,
                *anatomy.legend.entries,
            ),
            strict=True,
        ):
            assert mapped_text == replace(text, box=warp.box(text.box))
        for artist, mapped_artist in zip(
            original.distractors, anatomy.distractors, strict=True
        ):
            for path, mapped_path in zip(
                artist.paths_image, mapped_artist.paths_image, strict=True
            ):
                np.testing.assert_allclose(mapped_path, warp.points(np.asarray(path)))
        for locations, mapped_locations in zip(
            _crossing_locations(base.metadata),
            _crossing_locations(view.metadata),
            strict=True,
        ):
            np.testing.assert_allclose(mapped_locations, warp.points(locations))
        assert view.landmarks is not None
        for point, mapped_point in zip(landmarks, view.landmarks, strict=True):
            np.testing.assert_allclose(
                mapped_point.image, warp.points(np.asarray(point.image))
            )
        for item, mapped in zip(base.instances, view.instances, strict=True):
            np.testing.assert_allclose(mapped.path_image, warp.points(item.path_image))


def _crossing() -> Sample:
    """Render one constructed chart in which two series cross.

    Returns:
        The first sample of a seeded crossing-scene generator.
    """
    from synth_plot.config import load_config

    config = load_config(
        settings=(
            "space.scene_case=crossing",
            "space.instances=[2,2]",
            "space.sizes=[[192,128]]",
            "space.quality=[]",
        )
    )
    return config.generator(seed="relations")[0]


def _relationships(sample: Sample, kind: str) -> list[dict[str, JSON]]:
    """Collect stored relationship records of one kind.

    Returns:
        The matching records in stored order.
    """
    records = sample.metadata["relationships"]
    assert isinstance(records, list)
    return [r for r in records if isinstance(r, dict) and r["kind"] == kind]


def test_warp_rescales_overlap_pixels() -> None:
    """Scale stored ink-overlap areas by the warp's area factor."""
    from synth_plot.views import Warp, warp_sample

    sample = _crossing()
    before = _relationships(sample, "ink_overlap")
    assert before
    warped = warp_sample(sample, Warp((2, 2), (0, 0), (384, 256)))
    after = _relationships(warped, "ink_overlap")
    assert [r["pixels"] for r in after] == [
        round(int(str(r["pixels"])) * 4) for r in before
    ]


def test_warp_drops_contacts_outside_the_canvas() -> None:
    """Remove crossings whose locations all leave the output canvas."""
    from synth_plot.views import Warp, warp_sample

    sample = _crossing()
    assert _relationships(sample, "crosses")
    warped = warp_sample(sample, Warp((1, 1), (10_000, 0), (192, 128)))
    assert not _relationships(warped, "crosses")


def test_warp_keeps_contacts_inside_the_canvas_and_recounts() -> None:
    """Keep only in-view contact points, recount them, and compose warps."""
    from synth_plot.views import Warp
    from synth_plot.views.transforms import _warp_relationships

    records: list[dict[str, JSON]] = [
        {
            "kind": "touches",
            "count": 3,
            "locations_image": [[10.0, 10.0], [60.0, 20.0], [50.0, 120.0]],
        },
        {"kind": "crosses", "count": 1, "locations_image": [[180.0, 5.0]]},
        {"kind": "ink_overlap", "pixels": 40},
    ]
    _warp_relationships(records, Warp((2, 2), (-100, 0), (192, 128)))
    assert records == [
        {"kind": "touches", "count": 1, "locations_image": [[20.0, 40.0]]},
        {"kind": "ink_overlap", "pixels": 160},
    ]
    _warp_relationships(records, Warp((0.5, 0.5), (0, 0), (96, 64)))
    assert records == [
        {"kind": "touches", "count": 1, "locations_image": [[10.0, 20.0]]},
        {"kind": "ink_overlap", "pixels": 40},
    ]


def test_warp_hides_landmarks_that_leave_the_canvas() -> None:
    """Clip stored landmark visibility when no landmark map rebuilds it."""
    from msgspec.structs import replace

    from synth_plot import Profile
    from synth_plot.views import Warp, warp_sample

    base = Generator(
        "owned-geometry",
        space=SplitSpace(sizes=((192, 128),), instances=(1, 1)),
        profile=Profile(targets=("points", "landmark")),
    )[0]
    assert base.landmarks is not None
    assert any(point.visible for point in base.landmarks)
    stored = replace(base, maps={})
    for warp in (
        Warp((1, 1), (1000, 1000), (192, 128)),
        Warp((-1, -1), (-1, -1), (192, 128)),
    ):
        moved = warp_sample(stored, warp)
        assert moved.landmarks is not None
        assert not any(point.visible for point in moved.landmarks)
    same = warp_sample(stored, Warp((1, 1), (0, 0), (192, 128)))
    assert same.landmarks == base.landmarks


def test_occlusion_hides_landmarks_without_landmark_maps() -> None:
    from msgspec.structs import replace

    from synth_plot import Profile
    from synth_plot.views.corruptions import _occlude

    source = Generator(
        "occluded records",
        space=SplitSpace(sizes=((192, 128),), quality=()),
        profile=Profile(targets=("distance", "landmark")),
    )
    sample = source[0]
    stripped = replace(sample, maps={"distance": sample.maps["distance"]})
    result = _occlude(stripped, 1, np.random.default_rng(0), Profile())
    labels = result.metadata["landmarks"]
    assert isinstance(labels, list) and labels
    assert all(
        isinstance(label, dict) and label["visible"] is False for label in labels
    )
    assert "landmark" not in result.maps


def _warp_document(sample: Sample) -> dict[str, JSON]:
    """Read the warp recorded in a sample's metadata."""
    recorded = sample.metadata["warp"]
    assert isinstance(recorded, dict)
    return recorded


def _warp_source(sample: Sample) -> JSON:
    """Read the source size recorded in a sample's warp."""
    return _warp_document(sample)["source"]


def _warp_steps(sample: Sample) -> list[dict[str, JSON]]:
    """Read the steps recorded in a sample's warp."""
    steps = _warp_document(sample)["steps"]
    assert isinstance(steps, list)
    return [step for step in steps if isinstance(step, dict)]


def test_warp_can_skip_maps() -> None:
    """Resample no maps and still warp every piece of metadata geometry."""
    from synth_plot.views import Warp, warp_sample

    sample = chart()
    warp = Warp((0.5, 0.5), (0, 0), (192, 128))
    skipped, full = warp_sample(sample, warp, maps=()), warp_sample(sample, warp)
    assert skipped.maps == {}
    assert skipped.metadata["anatomy"] == full.metadata["anatomy"]
    assert skipped.metadata["relationships"] == full.metadata["relationships"]
    assert skipped.metadata["landmarks"] == full.metadata["landmarks"]
    np.testing.assert_array_equal(skipped.image, full.image)


def test_warp_resamples_only_the_selected_maps() -> None:
    """Keep the named maps, and make them equal to a full warp's."""
    from synth_plot.views import Warp, warp_sample

    sample = chart()
    warp = Warp((1, 1), (7, 3), (400, 270))
    chosen = warp_sample(sample, warp, maps=("binary", "coverage"))
    full = warp_sample(sample, warp)
    assert set(chosen.maps) == {"binary", "coverage"}
    for name in chosen.maps:
        np.testing.assert_array_equal(chosen.maps[name], full.maps[name])


def test_antialiased_downscale_keeps_thin_lines() -> None:
    """Preserve the total ink and every series' presence when shrinking."""
    from synth_plot.views import Warp, warp_sample

    sample = chart(size=(768, 512))
    small = warp_sample(
        sample,
        Warp((0.25, 0.25), (0, 0), (192, 128)),
        maps=("coverage",),
        antialias=True,
    )
    for big, little in zip(
        sample.maps["coverage"], small.maps["coverage"], strict=True
    ):
        assert little.sum() == pytest.approx(big.sum() * 0.0625, rel=0.02)
        assert (little > 0).any() == (big > 0).any()


def test_antialiased_warp_keeps_empty_series_maps() -> None:
    """Resample per-series float maps of a chart without series."""
    from msgspec.structs import replace

    from synth_plot.views import Warp, warp_sample

    sample = chart()
    empty = replace(
        sample, maps={**sample.maps, "coverage": sample.maps["coverage"][:0]}
    )
    small = warp_sample(
        empty,
        Warp((0.5, 0.5), (0, 0), (192, 128)),
        maps=("coverage",),
        antialias=True,
    )
    assert small.maps["coverage"].shape == (0, 128, 192)
    assert small.maps["coverage"].dtype == sample.maps["coverage"].dtype


def test_antialiased_warp_pads_with_the_fill_and_uses_nearest_for_masks() -> None:
    """Paste the content on a fill canvas, and keep masks binary."""
    from synth_plot.views import Warp, valid_region, warp_sample

    sample = chart(size=(192, 128))
    padded = warp_sample(
        sample,
        Warp((0.5, 0.5), (48, 32), (192, 128)),
        maps=("binary", "coverage"),
        antialias=True,
        fill=(10, 20, 30),
    )
    assert (padded.image[:32] == (10, 20, 30)).all()
    assert (padded.image[:, :48] == (10, 20, 30)).all()
    assert padded.image[32:96, 48:144].std() > 0
    assert padded.maps["binary"].dtype == sample.maps["binary"].dtype
    assert not padded.maps["binary"][:32].any()
    assert not padded.maps["coverage"][:, :32].any()
    valid = valid_region(padded)
    assert valid[32:96, 48:144].all() and valid.sum() == 64 * 96


@pytest.mark.parametrize(
    "warp",
    [
        pytest.param(((-1, 1), (192, 0)), id="reflection"),
        pytest.param(((0.5, 0.5), (0.5, 0)), id="fractional-offset"),
    ],
)
def test_antialiased_warp_needs_positive_scales_and_whole_offsets(
    warp: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    """Reject warps whose content rectangle is not a whole-pixel resize."""
    from synth_plot.views import Warp, warp_sample

    with pytest.raises(ValueError, match="antialias"):
        warp_sample(chart(), Warp(*warp, (384, 256)), antialias=True)


def test_antialiased_warp_needs_whole_pixel_content() -> None:
    """Reject a scale that leaves a fraction of a pixel, and keep a whole one."""
    from synth_plot.views import Warp, valid_region, warp_sample

    sample = chart(size=(128, 96))
    with pytest.raises(ValueError, match=r"whole-pixel content.*x axis.*63\.6"):
        warp_sample(sample, Warp((63.6 / 128, 1), (0, 0), (64, 96)), antialias=True)
    with pytest.raises(ValueError, match=r"whole-pixel content.*y axis.*47\.5"):
        warp_sample(sample, Warp((1, 47.5 / 96), (0, 0), (128, 48)), antialias=True)
    # A size just past a whole pixel must print with enough digits to differ.
    with pytest.raises(ValueError, match=r"x axis gives .* = 1\.0000015 pixels"):
        warp_sample(sample, Warp((1.0000015 / 128, 1), (0, 0), (1, 96)), antialias=True)
    # The digits must survive in a large size too, where 12 significant digits
    # would print 1000000.
    with pytest.raises(ValueError, match=r"x axis gives .* = 1000000\.0000015 pixels"):
        warp_sample(
            sample, Warp((1000000.0000015 / 128, 1), (0, 0), (1, 96)), antialias=True
        )
    fill = (12, 34, 56)
    assert not (sample.image == fill).all(-1).any()
    half = warp_sample(
        sample, Warp((0.5, 1), (0, 0), (64, 96)), antialias=True, fill=fill
    )
    wide = warp_sample(half, Warp((8, 1), (0, 0), (512, 96)), antialias=True, fill=fill)
    assert valid_region(wide).all()
    assert not (wide.image == fill).all(-1).any()


def test_antialiased_warp_needs_content_of_at_least_one_pixel() -> None:
    """Reject a width within the tolerance of zero instead of clamping it to one."""
    from synth_plot.views import Warp, warp_sample

    sample = chart(size=(128, 96))
    with pytest.raises(ValueError, match=r"at least one pixel.*x axis.*5e-07"):
        warp_sample(sample, Warp((5e-7 / 128, 1), (0, 0), (1, 96)), antialias=True)
    with pytest.raises(ValueError, match=r"at least one pixel.*y axis.*5e-07"):
        warp_sample(sample, Warp((1, 5e-7 / 96), (0, 0), (128, 1)), antialias=True)


def test_valid_region_marks_warp_borders_through_composition() -> None:
    """Accumulate borders of repeated warps and keep the first source size."""
    from synth_plot.views import Warp, valid_region, warp_sample

    sample = chart(size=(192, 128))
    once = warp_sample(sample, Warp((1, 1), (10, 0), (192, 128)))
    twice = warp_sample(once, Warp((1, 1), (0, 6), (192, 128)))
    assert not valid_region(twice)[:, :10].any() and not valid_region(twice)[:6].any()
    assert valid_region(twice)[6:, 10:].all()
    assert _warp_source(twice) == [192, 128]
    assert twice.metadata["base_sample_id"] == sample.metadata["sample_id"]


def test_valid_region_requires_the_composed_warp_to_stay_inside() -> None:
    """Drop a column whose center leaves the source after a fractional chain."""
    from synth_plot.views import Warp, valid_region, warp_sample

    sample = chart(size=(192, 128))
    right = warp_sample(sample, Warp((1, 1), (1.25, 0), (192, 128)))
    back = warp_sample(right, Warp((1, 1), (-0.5, 0), (192, 128)))
    region = valid_region(back)
    # The first output center, 0.5, maps to x = -0.25 in the source.
    assert not region[:, 0].any()
    assert region[:, 1:-1].all()
    assert valid_region(right)[:, 1:].all() and not valid_region(right)[:, 0].any()


def test_valid_region_marks_chart_weight_lost_to_intermediate_fill() -> None:
    """Drop a column that blends the fill an earlier step left behind."""
    from synth_plot.views import Warp, valid_region, warp_sample

    sample = chart(size=(128, 96))
    narrow = warp_sample(sample, Warp((1, 1), (0.75, 0), (8, 96)))
    right = warp_sample(narrow, Warp((1, 1), (0.65, 0), (128, 96)))
    back = warp_sample(right, Warp((1, 1), (-1.4, 0), (128, 96)))
    region = valid_region(back)
    # The composed affine is the identity, but column 7 blends the fill past the
    # 8-pixel canvas, and column 0 blends the fill at its left edge. Both have
    # a chart weight below one. Rounding to a pixel marks them valid.
    assert not region[:, 7:].any()
    assert not region[:, 0].any()
    assert region[:, 1:7].all()


def _with_warp(sample: Sample, recorded: dict[str, JSON]) -> Sample:
    """Copy a chart with another recorded warp."""
    from msgspec.structs import replace

    return replace(sample, metadata={**sample.metadata, "warp": recorded})


@pytest.mark.parametrize(
    "steps",
    (
        pytest.param({}, id="object"),
        pytest.param("", id="text"),
        pytest.param(3, id="number"),
        pytest.param([{"scale": [1.0, 1.0], "size": [8, 8]}], id="missing-offset"),
        pytest.param(
            [{"scale": [1.0, 1.0], "offset": [0, 0], "size": [8, 8], "antialias": "y"}],
            id="text-flag",
        ),
    ),
)
def test_a_malformed_recorded_chain_raises_a_validation_error(steps: JSON) -> None:
    """Reject a steps container or a step that is not what a warp records."""
    from msgspec import ValidationError

    from synth_plot.views import Warp, valid_region, warp_sample

    shifted = warp_sample(chart(size=(128, 96)), Warp((1, 1), (4, 0), (128, 96)))
    broken = _with_warp(shifted, {**_warp_document(shifted), "steps": steps})
    with pytest.raises(ValidationError):
        valid_region(broken)
    with pytest.raises(ValidationError):
        warp_sample(broken, Warp((1, 1), (1, 0), (128, 96)))


@pytest.mark.parametrize(
    ("field", "value"),
    (
        pytest.param("scale", [0, 1], id="zero-scale"),
        pytest.param("size", [0, 96], id="zero-size"),
    ),
)
def test_a_recorded_step_with_an_invalid_affine_names_its_path(
    field: str, value: JSON
) -> None:
    """Raise the validation error that names the step, not a bare ValueError."""
    from msgspec import ValidationError

    from synth_plot.views import Warp, valid_region, warp_sample

    shifted = warp_sample(chart(size=(128, 96)), Warp((1, 1), (4, 0), (128, 96)))
    good = _warp_steps(shifted)[0]
    steps: list[JSON] = [good, {**good, field: value}]
    broken = _with_warp(shifted, {**_warp_document(shifted), "steps": steps})
    match = r"positive dimensions - at `\$\[1\]`"
    with pytest.raises(ValidationError, match=match):
        valid_region(broken)
    with pytest.raises(ValidationError, match=match):
        warp_sample(broken, Warp((1, 1), (1, 0), (128, 96)))


def test_a_record_without_steps_replays_as_one_bilinear_step() -> None:
    """Read an earlier record, which holds one affine and no steps."""
    from synth_plot.views import Warp, valid_region, warp_sample

    shifted = warp_sample(chart(size=(128, 96)), Warp((1, 1), (4, 0), (128, 96)))
    document = {k: v for k, v in _warp_document(shifted).items() if k != "steps"}
    plain = _with_warp(shifted, document)
    region = valid_region(plain)
    assert region.sum() == 124 * 96
    np.testing.assert_array_equal(region, valid_region(shifted))
    again = warp_sample(plain, Warp((1, 1), (1, 0), (128, 96)))
    assert [step.get("antialias") for step in _warp_steps(again)] == [None, None]


def test_valid_region_does_not_round_the_cutoff_to_float32() -> None:
    """Drop a column whose stored weight is the float32 just below the cutoff."""
    from synth_plot.views import Warp, valid_region, warp_sample

    # 1 - 17 * 2**-24 is the float32 nearest to 1 - 1e-6, and it is below it.
    nudge = 17 * 2.0**-24
    assert float(np.float32(1 - nudge)) < 1 - 1e-6
    assert np.float32(1 - nudge) == np.float32(1 - 1e-6)
    shifted = warp_sample(chart(size=(128, 96)), Warp((1, 1), (1, 0), (128, 96)))
    nudged = warp_sample(shifted, Warp((1, 1), (nudge, 0), (128, 96)))
    cropped = warp_sample(nudged, Warp((1, 1), (-1, 0), (127, 96)))
    region = valid_region(cropped)
    assert not region[:, 0].any()
    assert region[:, 1:].all()


def test_valid_region_follows_the_resampled_image() -> None:
    """Mark no pixel valid when a crop erased the whole chart from the image."""
    from synth_plot.views import Warp, valid_region, warp_sample

    sample = chart(size=(128, 96))
    fill = (12, 34, 56)
    assert not (sample.image == fill).all(-1).any()
    cropped = warp_sample(sample, Warp((1, 1), (7.75, 0), (8, 96)), fill=fill)
    wide = warp_sample(cropped, Warp((16, 1), (0, 0), (128, 96)), fill=fill)
    assert (wide.image == fill).all()
    assert not valid_region(wide).any()


@pytest.mark.parametrize(
    "steps",
    (
        pytest.param(
            [((1, 1), (1.25, 0), (128, 96)), ((1, 1), (-0.5, 0), (128, 96))], id="shift"
        ),
        pytest.param(
            [((1, 1), (7.75, 0), (8, 96)), ((16, 1), (0, 0), (128, 96))], id="crop"
        ),
        pytest.param(
            [((1, 1), (0, 0), (64, 96)), ((1, 1), (0, 0), (128, 96))], id="crop-pad"
        ),
        pytest.param(
            [((0.5, 0.5), (2.25, 0), (64, 48)), ((2, 2), (0.5, 0), (128, 96))],
            id="scale",
        ),
    ),
)
def test_valid_region_is_false_wherever_the_image_is_fill(
    steps: list[tuple[tuple[float, float], tuple[float, float], tuple[int, int]]],
) -> None:
    """Check the mask against the image of the same warp chain."""
    from synth_plot.views import Warp, valid_region, warp_sample

    fill = (12, 34, 56)
    warped = chart(size=(128, 96))
    for scale, offset, size in steps:
        warped = warp_sample(warped, Warp(scale, offset, size), fill=fill)
    is_fill = (warped.image == fill).all(-1)
    valid = valid_region(warped)
    assert not (valid & is_fill).any()
    assert valid.any() or is_fill.all()


def test_valid_region_follows_an_antialiased_resize_of_a_chained_chart() -> None:
    """Mark nothing valid where a resize leaves only fill in the image."""
    from synth_plot.views import Warp, valid_region, warp_sample

    fill = (12, 34, 56)
    sample = chart()
    assert not (sample.image == fill).all(-1).any()
    crop = warp_sample(sample, Warp((1, 1), (0, 0), (2, 2)), fill=fill)
    padded = warp_sample(crop, Warp((1, 1), (47, 31), (384, 256)), fill=fill)
    small = warp_sample(
        padded,
        Warp((4 / 384, 4 / 256), (0, 0), (4, 4)),
        antialias=True,
        fill=fill,
    )
    # The 2 by 2 patch holds a chart weight of about 0.0008 in the corner pixel.
    assert (small.image == fill).all()
    assert not valid_region(small).any()


def test_warp_sample_records_which_steps_were_antialiased() -> None:
    """Keep the flag beside each step so that a replay can use the same sampler."""
    from synth_plot.views import Warp, warp_sample

    sample = chart(size=(128, 96))
    half = warp_sample(sample, Warp((0.5, 0.5), (0, 0), (64, 48)), antialias=True)
    shifted = warp_sample(half, Warp((1, 1), (1, 0), (64, 48)))
    assert [step.get("antialias") for step in _warp_steps(half)] == [True]
    assert [step.get("antialias") for step in _warp_steps(shifted)] == [True, None]
    assert "antialias" not in _warp_document(shifted)
    wide = warp_sample(shifted, Warp((2, 2), (0, 0), (128, 96)), antialias=True)
    assert [step.get("antialias") for step in _warp_steps(wide)] == [True, None, True]


def _warped_id(source: Sample, step: dict[str, JSON]) -> str:
    """Return the ID a warp step gave before steps recorded antialiasing.

    Args:
        source: Sample the step warped.
        step: Step document without an `antialias` flag.

    Returns:
        The digest of the source ID and the step document. A chart's ID
        differs between platforms, so tests pin this rule, not a digest.
    """
    from synth_plot.utils.digest import byte_sha256
    from synth_plot.utils.serialization import deterministic_msgpack

    return byte_sha256(deterministic_msgpack([source.metadata["sample_id"], step]))


def test_the_antialias_flag_enters_the_sample_id() -> None:
    """Give a different ID to the same affine when the pixels differ."""
    from synth_plot.views import Warp, warp_sample

    sample = chart(size=(192, 128))
    bilinear = warp_sample(sample, Warp((0.75, 1.5), (3.3, 2.1), (150, 200)))
    step: dict[str, JSON] = {
        "scale": [0.75, 1.5],
        "offset": [3.3, 2.1],
        "size": [150, 200],
    }
    assert bilinear.metadata["sample_id"] == _warped_id(sample, step)
    warp = Warp((0.5, 0.5), (4, 2), (96, 64))
    plain = warp_sample(sample, warp)
    resized = warp_sample(sample, warp, antialias=True)
    assert resized.metadata["sample_id"] != plain.metadata["sample_id"]
    assert resized.metadata["base_sample_id"] == plain.metadata["base_sample_id"]
    assert (
        resized.metadata["sample_id"]
        == warp_sample(sample, warp, antialias=True).metadata["sample_id"]
    )
    chained = warp_sample(resized, Warp((1, 1), (1, 0), (96, 64)))
    assert (
        chained.metadata["sample_id"]
        != warp_sample(plain, Warp((1, 1), (1, 0), (96, 64))).metadata["sample_id"]
    )


def test_bilinear_chains_keep_their_record_and_sample_id() -> None:
    """Pin the metadata of a chain without antialiasing to its earlier bytes."""
    from synth_plot.views import Warp, warp_sample

    source = chart(size=(128, 96))
    once = warp_sample(source, Warp((0.5, 0.5), (1.25, 2.0), (64, 48)))
    twice = warp_sample(once, Warp((2.0, 2.0), (0.0, 0.5), (128, 96)))
    assert twice.metadata["warp"] == {
        "scale": [1.0, 1.0],
        "offset": [2.5, 4.5],
        "size": [128, 96],
        "source": [128, 96],
        "steps": [
            {"scale": [0.5, 0.5], "offset": [1.25, 2.0], "size": [64, 48]},
            {"scale": [2.0, 2.0], "offset": [0.0, 0.5], "size": [128, 96]},
        ],
    }
    first, second = _warp_steps(twice)
    assert once.metadata["sample_id"] == _warped_id(source, first)
    assert twice.metadata["sample_id"] == _warped_id(once, second)


def test_valid_region_is_everywhere_for_an_unwarped_chart() -> None:
    """Treat a chart that no warp touched as fully valid."""
    from synth_plot.views import valid_region

    assert valid_region(chart()).all()
    assert valid_region(chart()).shape == (256, 384)


def test_view_pair_warp_records_its_source_size() -> None:
    """Record the base chart's size in a composed view's warp."""
    from msgspec import convert

    from synth_plot.views import Step, Warp, valid_region, view_pair

    base = chart(size=(192, 128))
    _, view = view_pair(base, (Step("shift", 5), Step("thumbnail", 3)))
    assert _warp_source(view) == [192, 128]
    assert not valid_region(view).all()
    recorded = view.metadata["warp"]
    assert isinstance(recorded, dict) and isinstance(recorded["steps"], list)
    first, second = convert(recorded["steps"], list[Warp])
    composed = first.then(second)
    assert recorded["scale"] == list(composed.scale)
    assert recorded["offset"] == list(composed.offset)
    assert first.size == (192, 128) and second.size == composed.size
