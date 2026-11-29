import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from synth_plot import AxisScale, Generator, Profile, SplitSpace

SCALES = (
    AxisScale(),
    AxisScale("log"),
    AxisScale("symlog"),
    AxisScale("exponential"),
    AxisScale("custom", ((0.2, -3.0), (0.4, 0.0), (0.6, 1.0), (0.9, 5.0))),
)


@given(
    st.sampled_from(SCALES),
    st.lists(st.floats(min_value=0.01, max_value=3), min_size=1),
)
@settings(max_examples=50)
def test_scales_are_monotonic_and_invertible(
    scale: AxisScale, values: list[float]
) -> None:
    data = np.array(sorted(values))
    display = scale.forward(data)
    assert np.all(np.diff(display) >= 0)
    np.testing.assert_allclose(scale.inverse(display), data, atol=1e-12)


@pytest.mark.parametrize("scale", SCALES)
def test_data_and_native_paths_agree(scale: AxisScale) -> None:
    space = SplitSpace(x_scales=(scale,), y_scales=(scale,), sizes=((192, 128),))
    sample = Generator("axes", space=space)[1]
    for instance in sample.instances:
        np.testing.assert_allclose(
            sample.to_image(instance.observations_data), instance.observations_image
        )
        np.testing.assert_allclose(
            sample.to_image(instance.path_data), instance.path_image
        )
        assert np.all(instance.edges[:, 1] - instance.edges[:, 0] == 1)
        assert not np.any(instance.clipped & instance.visible)
        assert np.all(instance.visibility[instance.clipped] == 0)
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(instance.path_image[instance.edges], axis=1), axis=2)
            <= space.sample_step + 1e-9,
            True,
        )


def test_gap_and_missing_points_do_not_create_edges() -> None:
    space = SplitSpace(
        instances=(1, 1),
        depth=(0, 0),
        families=("step",),
        sampling=("regular",),
        observations=(30, 30),
        missing_rate=0,
        sizes=((192, 128),),
    )
    sample = Generator("step", space=space)[0]
    item = sample.instances[0]
    scene = Generator("step", space=space).scene(0)
    curve = scene.curves[0]
    (jump,) = np.flatnonzero(curve.breaks)
    left, right = curve.x[jump : jump + 2]
    assert len(item.path_data) == len(item.edges) + 2
    assert not np.any(
        (item.path_data[:, 0] > left + 1e-12) & (item.path_data[:, 0] < right - 1e-12)
    )

    missing = Generator("missing", space=SplitSpace(instances=(1, 1), missing_rate=1))[
        0
    ].instances[0]
    assert np.count_nonzero(missing.observed) == 2
    assert len(missing.path_data) == 2
    assert len(missing.edges) == 0


def test_masks_fields_and_occlusion_match_their_contract() -> None:
    space = SplitSpace(
        instances=(2, 2),
        depth=(0, 0),
        families=("linear",),
        overlap_rate=1,
        sizes=((192, 128),),
        missing_rate=0,
        clip_rate=1,
        occlusion_rate=1,
        blur=(0, 0),
        noise=(0, 0),
        jpeg_quality=None,
    )
    sample = Generator("coincident", space=space)[0]
    maps = sample.maps
    assert np.any(maps["ambiguous"])
    assert np.any(maps["occluded_coverage"] > 0)
    assert np.any(maps["unclipped"] & ~maps["amodal"])
    assert all(np.any(item.clipped) for item in sample.instances)
    assert np.all(maps["visible_coverage"] <= maps["coverage"])
    assert np.array_equal(maps["semantic"], maps["binary"])
    assert np.array_equal(
        maps["panoptic"][maps["binary"]] & 65535, maps["instance"][maps["binary"]]
    )
    finite = np.isfinite(maps["distance"])
    assert np.any(finite)
    np.testing.assert_allclose(
        np.linalg.norm(maps["offset"][finite], axis=-1),
        maps["distance"][finite],
        atol=1e-6,
    )
    assert np.any(maps["affinity"])
    landmarks = sample.metadata["landmarks"]
    assert isinstance(landmarks, list)
    assert all(isinstance(item, dict) and not item["visible"] for item in landmarks)
    assert not np.any(maps["landmark"])


def test_coverage_corresponds_to_rendered_line_color() -> None:
    space = SplitSpace(
        instances=(1, 1),
        depth=(0, 0),
        families=("linear",),
        clip_rate=0,
        blur=(0, 0),
        noise=(0, 0),
        jpeg_quality=None,
        occlusion_rate=0,
        errorbar_rate=0,
        band_rate=0,
        styles=("matplotlib",),
        sizes=((256, 192),),
    )
    sample = Generator("color", space=space)[0]
    coverage = sample.maps["coverage"][0]
    visible = sample.maps["visible_coverage"][0]
    ink = (visible == coverage) & (coverage > 0.2)
    assert np.count_nonzero(ink) > 30
    from PIL import ImageColor

    stroke = sample.instances[0].attributes["stroke"]
    assert isinstance(stroke, dict) and isinstance(stroke["color"], str)
    color = np.array(ImageColor.getrgb(stroke["color"]))
    alpha = coverage[ink, None]
    predicted = color * alpha + 255 * (1 - alpha)
    error = np.max(np.abs(sample.image[ink] - predicted), axis=-1)
    assert np.mean(error < 3) > 0.90
    assert np.any(sample.maps["landmark"])


def test_image_is_independent_of_annotation_profile() -> None:
    thin = Profile(
        points=False,
        masks=False,
        anatomy=False,
        mathematics=False,
        fields=False,
        landmarks=False,
    )
    source = Generator("profiles", profile=thin)
    sample = source[5]
    assert not sample.instances
    assert not sample.maps
    assert "anatomy" not in sample.metadata
    np.testing.assert_array_equal(sample.image, Generator("profiles")[5].image)


def test_deep_exponential_path_has_stable_inverse() -> None:
    space = SplitSpace(
        depth=(8, 8),
        families=("quadratic",),
        operators=("product",),
        instances=(2, 2),
        y_scales=(AxisScale("exponential"),),
    )
    generator = Generator("deep", space=space)
    sample = generator[2445]
    assert sample.instances
    for item in sample.instances:
        assert np.all(np.abs(item.observations_data[:, 1]) <= 8)
        np.testing.assert_allclose(
            sample.to_image(item.path_data), item.path_image, atol=1e-9
        )


def test_relationship_counts_crossing_at_observation_vertex() -> None:
    from synth_plot.fields import path_relationships

    rising = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    falling = np.array([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]])
    masks = np.zeros((2, 3, 3))
    result = path_relationships([rising, falling], masks)
    assert result == [
        {
            "source": 1,
            "target": 2,
            "kind": "crosses",
            "count": 1,
            "locations_image": [[1.0, 1.0]],
        }
    ]


def test_densify_path_does_not_link_across_gaps() -> None:
    from synth_plot import fields

    vertices = np.array(
        [[0.0, 0.0], [1.0, 0.0], [np.nan, np.nan], [4.0, 0.0], [5.0, 0.0]]
    )
    points, edges = fields.densify_path(vertices, step=0.5)
    np.testing.assert_array_equal(points[:, 0], [0, 0.5, 1, 4, 4.5, 5])
    np.testing.assert_array_equal(edges, [[0, 1], [1, 2], [3, 4], [4, 5]])
