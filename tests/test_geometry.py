"""Compare chart pixels and aligned targets with native renderer geometry."""

from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from msgspec import convert, to_builtins
from msgspec.json import decode as decode_json
from msgspec.json import encode as encode_json
from msgspec.msgpack import decode as decode_msgpack
from msgspec.msgpack import encode as encode_msgpack
from msgspec.structs import replace

from synth_plot import AxisScale, Coordinates, Generator, Profile, SplitSpace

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


@pytest.mark.parametrize(
    ("scale", "expected"),
    [
        (AxisScale("log"), (0.01, 1.0, 100.0)),
        (
            AxisScale("symlog", linthresh=1.0),
            (-(10 ** (2 - 10 / 9)), 0.0, 10 ** (2 - 10 / 9)),
        ),
    ],
)
def test_axis_inverse_accepts_integer_coordinates(
    scale: AxisScale, expected: tuple[float, ...]
) -> None:
    np.testing.assert_allclose(scale.inverse(np.array([-2, 0, 2])), expected)


def test_logit_numpy_inverse_keeps_float64_open_bounds() -> None:
    inverse = AxisScale("logit").inverse(np.array([-1000, 1000], dtype=np.float32))
    assert inverse.dtype == np.float64
    np.testing.assert_array_equal(
        inverse, [np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)]
    )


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
    full = Generator("profiles")[5]
    np.testing.assert_array_equal(sample.image, full.image)
    assert sample.metadata["sample_id"] == full.metadata["sample_id"]
    masks_only = Generator(
        "profiles", profile=Profile(points=False, mathematics=False)
    )[5]
    for name in full.maps.keys() & masks_only.maps.keys():
        np.testing.assert_array_equal(masks_only.maps[name], full.maps[name])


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
    from synth_plot.fields.paths import path_relationships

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


@pytest.mark.parametrize(
    ("style", "width", "marker"),
    [("-", 4.0, "None"), ("-", 0.6, "None"), ("--", 2.0, "None"), ("None", 2.0, "o")],
    ids=["solid", "thin", "dashed", "marker"],
)
def test_isolated_stroke_alpha_matches_composite(
    style: str, width: float, marker: str
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
    from matplotlib.figure import Figure

    from synth_plot.render.layers import raster

    figure = Figure(figsize=(2, 1), dpi=72, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1), xlim=(0, 144), ylim=(0, 72))
    axes.set_axis_off()
    (line,) = axes.plot(
        [16, 128],
        [35.5, 35.5],
        linewidth=width,
        linestyle=style,
        marker=marker,
        markersize=6,
        color="black",
        snap=False,
    )
    canvas.draw()
    coverage = raster(line, RendererAgg(144, 72, 72))
    np.testing.assert_allclose(
        np.asarray(canvas.buffer_rgba())[:, :, 0].astype(float) / 255,
        1 - coverage,
        atol=1 / 255,
    )
    row = coverage[36, 16:129]
    if width < 1:
        assert 0 < row.max() < 1
    else:
        assert row.max() == 1
    if style == "-":
        assert np.all(row[4:-4] > 0)
    else:
        assert np.any(row[4:-4] == 0)
    if marker == "o":
        assert row[0] == row[-1] == 1
        assert not np.any(row[4:-4])


def test_translucent_strokes_and_opaque_occluder_composite() -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    from synth_plot.render.layers import raster

    figure = Figure(figsize=(2, 1), dpi=72, facecolor="white")
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1), xlim=(0, 144), ylim=(0, 72))
    axes.set_axis_off()
    (back,) = axes.plot([16, 128], [35.5, 35.5], color="red", linewidth=6, alpha=0.5)
    (front,) = axes.plot([32, 112], [35.5, 35.5], color="blue", linewidth=6, alpha=0.5)
    cover = axes.add_patch(
        Rectangle((64, 28), 16, 16, color="black", linewidth=0, zorder=3)
    )
    canvas.draw()
    layer = RendererAgg(144, 72, 72)
    np.testing.assert_allclose(
        [raster(artist, layer)[36, 56] for artist in (back, front, cover)],
        [0.5, 0.5, 0],
        atol=1 / 255,
    )
    assert raster(cover, layer)[36, 72] == 1
    image = np.asarray(canvas.buffer_rgba())[:, :, :3]
    np.testing.assert_allclose(
        image[36, [24, 56, 72, 136]],
        [[255, 128, 128], [128, 64, 192], [0, 0, 0], [255, 255, 255]],
        atol=2,
    )


def test_style_override_preserves_content() -> None:
    base = Generator("style-isolation")
    plotly = Generator("style-isolation", space=SplitSpace(styles=("plotly",)))
    assert plotly.scene(0).style == "plotly"
    assert plotly.scene(0).geometry == base.scene(0).geometry


def test_plot_area_frame_on_reversed_log_axes() -> None:
    from synth_plot.config import load_config

    source = load_config(
        settings=(
            "space.x_scales=[{kind='log'}]",
            "space.y_scales=[{kind='log'}]",
            "space.reverse_x=true",
            "space.reverse_y=true",
            "space.clip_rate=0",
        )
    ).generator(seed="reversed")
    sample = source[0]
    data = sample.instances[0].observations_data
    frame = sample.coordinates
    plot = frame.to_plot_area(data)
    np.testing.assert_allclose(frame.from_plot_area(plot), data, rtol=1e-9)
    assert plot[0, 0] > plot[-1, 0]
    np.testing.assert_allclose(frame.to_centered(data), plot - 0.5)
    assert frame.to_plot_area(np.array([[10.0, 0.00001]]))[0, 0] < 0
    origin = frame.to_image(frame.from_plot_area(np.array([[0.0, 0.0]])))
    corner = frame.to_image(frame.from_plot_area(np.array([[1.0, 1.0]])))
    assert origin[0, 0] < corner[0, 0] and origin[0, 1] > corner[0, 1]


def test_plot_area_matches_the_subtract_divide_form() -> None:
    left, right = 1.0, 1.0000000000000007
    frame = Coordinates(
        AxisScale(), AxisScale(), (1.0, 1.0), (0.0, 0.0), (left, 0.0, right, 1.0)
    )
    data = np.array([[1.0000000000000002, 0.25]])
    plot = frame.to_plot_area(data)
    np.testing.assert_array_equal(plot, [[0.3333333333333333, 0.75]])
    np.testing.assert_array_equal(frame.from_plot_area(plot), data)


def test_zero_width_plot_area_maps_to_the_edge() -> None:
    frame = Coordinates(
        AxisScale(), AxisScale(), (1.0, 1.0), (0.0, 0.0), (2.0, 0.0, 2.0, 1.0)
    )
    plot = np.array([[0.3, 0.4], [-5.0, 7.0]])
    np.testing.assert_array_equal(frame.from_plot_area(plot)[:, 0], [2.0, 2.0])


def test_plot_bounds_match_anatomy_after_reflection() -> None:
    from synth_plot.views import Warp, warp_sample

    source = Generator(
        "bounds",
        space=SplitSpace(sizes=((192, 128),), quality=()),
        profile=Profile(targets=("anatomy",)),
    )
    sample = source[0]
    reflected = warp_sample(sample, Warp((-1.0, -1.0), (192.0, 128.0), (192, 128)))
    for view in (sample, reflected):
        assert view.anatomy is not None
        assert view.coordinates.plot_bounds == view.anatomy.axes
        left, top, right, bottom = view.anatomy.axes
        corners = np.array([[left, bottom], [right, top]])
        unit = np.array([[0.0, 0.0], [1.0, 1.0]])
        np.testing.assert_allclose(
            view.coordinates.to_plot_area(view.to_data(corners)), unit, atol=1e-12
        )
        np.testing.assert_allclose(
            view.to_image(view.coordinates.from_plot_area(unit)), corners, atol=1e-10
        )


def test_geometric_coverage_is_independent_of_opacity() -> None:

    from synth_plot import make_sample

    space = SplitSpace(
        sizes=((256, 192),),
        instances=(1, 1),
        families=("linear",),
        depth=(0, 0),
        x_scales=(AxisScale(),),
        y_scales=(AxisScale(),),
        styles=("matplotlib",),
        blur=(0, 0),
        noise=(0, 0),
        jpeg_quality=None,
        clip_rate=0,
        occlusion_rate=0,
        missing_rate=0,
        errorbar_rate=0,
        band_rate=0,
        drawing=replace(
            SplitSpace().drawing,
            legend_rate=0,
            grid_rate=0,
            annotation_rate=0,
            line_styles=("-",),
            markers=("None",),
            palette=("#000000",),
            line_width=(2, 2),
            line_alpha=(0.5,),
        ),
    )
    spec = Generator("opacity", space=space).spec(0)
    sample = make_sample(spec)
    opaque = Generator(
        "opacity",
        space=replace(space, drawing=replace(space.drawing, line_alpha=(1.0,))),
    )[0]
    alpha = sample.maps["geometric_coverage"][0]
    np.testing.assert_array_equal(alpha, opaque.maps["geometric_coverage"][0])
    np.testing.assert_allclose(sample.maps["coverage"][0], 0.5 * alpha, atol=1 / 255)
    interior = np.zeros(alpha.shape, dtype=bool)
    interior[20:-20, 40:-30] = True
    ink = (alpha > 0) & interior
    assert np.count_nonzero(ink) > 30
    np.testing.assert_allclose(
        sample.image[:, :, 0][ink], 255 * (1 - 0.5 * alpha[ink]), atol=2
    )


def test_dash_gap_has_path_but_no_ink() -> None:

    default = SplitSpace()
    space = replace(
        default,
        sizes=((320, 240),),
        instances=(1, 1),
        families=("linear",),
        depth=(0, 0),
        missing_rate=0,
        clip_rate=0,
        occlusion_rate=0,
        sample_step=0.25,
        drawing=replace(
            default.drawing,
            line_styles=("--",),
            markers=("None",),
            legend_rate=0,
            annotation_rate=0,
        ),
    )
    sample = Generator("dash-gap", space=space)[0]
    item = sample.instances[0]
    np.testing.assert_array_equal(item.edges[:, 1] - item.edges[:, 0], 1)
    assert len(item.edges) == len(item.path_image) - 1
    px, py = np.floor(item.path_image[item.visible]).astype(int).T
    ink = sample.maps["coverage"][0, py, px]
    assert np.any(ink == 0) and np.any(ink > 0.5)


def test_field_selection_checks_tiers_and_preserves_values() -> None:

    source = Generator("target-selection")
    full = source[0]
    chosen = replace(
        source, profile=Profile(targets=("distance", "coverage"), tiers=("derived",))
    )[0]
    assert set(chosen.maps) == {"distance", "coverage"}
    assert not chosen.instances
    assert chosen.metadata["field_tiers"] == {
        "distance": "derived",
        "coverage": "derived",
    }
    for name in chosen.maps:
        np.testing.assert_array_equal(chosen.maps[name], full.maps[name])


def test_nearest_segment_projects_between_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from synth_plot.fields.paths import nearest_segments
    from synth_plot.sample.records import Instance

    points = np.array([[0.5, 0.5], [4.5, 0.5]])
    item = Instance(
        1,
        points,
        points,
        np.ones(2, dtype=bool),
        points,
        points,
        np.array([[0, 1]]),
        np.ones(2, dtype=bool),
        np.zeros(2, dtype=bool),
        np.zeros(2, dtype=bool),
        np.ones(2, dtype=np.float32),
    )
    fields = nearest_segments([item], (3, 5), radius=2, steps=((2, 0),))
    assert fields["distance"][1, 2] == 1
    np.testing.assert_array_equal(fields["offset"][1, 2], [0, -1])
    np.testing.assert_array_equal(fields["tangent"][1, 2], [1, 0])
    assert fields["affinity"][0, 1, 0]
    assert not fields["affinity"][0, 3, 0]

    def unexpected(*_args: object, **_kwargs: object) -> None:
        raise AssertionError(
            "Distance-only projection does not need tangent or affinity"
        )

    with monkeypatch.context() as patch:
        patch.setattr("synth_plot.fields.paths._path_affinity", unexpected)
        patch.setattr("synth_plot.fields.paths.np.linalg.norm", unexpected)
        distance_only = nearest_segments(
            [item], (3, 5), radius=2, requested={"distance"}
        )
    assert set(distance_only) == {"distance"}
    np.testing.assert_array_equal(distance_only["distance"], fields["distance"])

    for invalid in (-1, len(points)):
        malformed = replace(item, edges=np.array([[0, invalid]]))
        with pytest.raises(ValueError, match="path edge"):
            nearest_segments([malformed], (3, 5), radius=2)
    degenerate = replace(item, edges=np.array([[1, 1]]))
    point_fields = nearest_segments([degenerate], (1, 5), radius=1)
    assert point_fields["distance"][0, 4] == 0
    assert not point_fields["affinity"][0, -1].any()


def test_reference_render_and_targets() -> None:
    from golden_reference import FIXTURES, reference, reference_path

    path = reference_path()
    expected = decode_json((path or FIXTURES / "render-reference.json").read_bytes())
    actual = reference()
    assert actual["versions"][0] == expected["versions"][0]
    assert actual["maps"].keys() == expected["maps"].keys()
    if path is not None:
        assert actual["platform"] == expected["platform"]
        assert actual["renderer"] == expected["renderer"]
        assert actual["image"] == expected["image"]
        assert actual["maps"] == expected["maps"]


def test_typed_localization_reads_the_stored_records() -> None:
    """Read anatomy and landmarks as typed records and report absent targets."""
    source = Generator(
        "typed-localization",
        space=SplitSpace(sizes=((192, 128),)),
        profile=Profile(targets=("anatomy", "landmark")),
    )
    sample = source[0]
    raw = sample.metadata["anatomy"]
    assert isinstance(raw, dict)
    anatomy, landmarks = sample.anatomy, sample.landmarks
    assert anatomy is not None and landmarks is not None
    typed = decode_json(encode_json(anatomy))
    assert {key: typed[key] for key in raw} == raw
    assert decode_json(encode_json(landmarks)) == sample.metadata["landmarks"]
    plain = replace(source, profile=Profile(targets=("binary",)))[0]
    assert plain.anatomy is None and plain.landmarks is None


def test_soft_mask_and_landmark_heatmap_are_selectable() -> None:

    source = Generator("heatmap", space=SplitSpace(sizes=((192, 128),)))
    full = source[0]
    chosen = replace(source, profile=Profile(targets=("soft", "landmark_heatmap")))[0]
    assert not chosen.instances
    np.testing.assert_allclose(
        chosen.maps["soft"], full.maps["visible_coverage"].sum(axis=0)
    )
    heatmaps = chosen.maps["landmark_heatmap"]
    assert heatmaps.shape == (len(full.instances), 4, 128, 192)
    assert np.all((heatmaps >= 0) & (heatmaps <= 1))
    assert np.any(heatmaps > 0.7)
    assert chosen.landmarks is not None
    kinds = ("start", "end", "minimum", "maximum")
    for point in chosen.landmarks:
        x, y = point.image
        if point.visible and 0 <= x < 192 and 0 <= y < 128:
            layer = heatmaps[point.instance - 1, kinds.index(point.kind)]
            row, column = np.unravel_index(layer.argmax(), layer.shape)
            assert abs(x - (column + 0.5)) <= 0.5
            assert abs(y - (row + 0.5)) <= 0.5


def test_field_dependency_cycle_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from synth_plot.fields import FIELD_DEPENDENCIES

    monkeypatch.setitem(FIELD_DEPENDENCIES, "ink", ("paths",))
    with pytest.raises(ValueError, match="Target dependency cycle"):
        Generator("field-cycle", profile=Profile(targets=("points",)))[0]


def test_anatomy_records_drawn_uncertainty_artists() -> None:
    base = SplitSpace(
        instances=(1, 1),
        band_rate=1,
        errorbar_rate=1,
        missing_rate=0,
        clip_rate=0,
        sizes=((256, 192),),
    )
    sample = Generator("native-uncertainty", space=base)[0]
    anatomy = sample.metadata["anatomy"]
    assert isinstance(anatomy, dict)
    artists = anatomy["distractors"]
    assert isinstance(artists, list)
    by_kind = {
        artist["kind"]: artist["paths_image"]
        for artist in artists
        if isinstance(artist, dict)
    }
    bars = np.asarray(by_kind["error_bar"])
    assert bars.shape[1:] == (2, 2)
    np.testing.assert_allclose(
        bars[:, 0, 0], sample.instances[0].observations_image[::3, 0]
    )
    band = by_kind["band_edge"]
    assert isinstance(band, list) and len(band) >= 1


@pytest.mark.parametrize("kind", ["logit", "power"])
def test_new_axis_scales_roundtrip(kind: str) -> None:
    from synth_plot.config import load_config

    generator = load_config(
        settings=(
            f'space.x_scales=[{{kind="{kind}"}}]',
            f'space.y_scales=[{{kind="{kind}"}}]',
            "space.observation_domain=[0.05,0.95]",
            "space.sizes=[[192,128]]",
        )
    ).generator(seed="axis-extension")
    sample = generator[0]
    for item in sample.instances:
        np.testing.assert_allclose(
            sample.to_data(item.path_image), item.path_data, atol=1e-9
        )
        np.testing.assert_allclose(
            sample.to_image(item.path_data), item.path_image, atol=1e-6
        )


def test_expression_analysis_reports_known_extrema_and_roots() -> None:
    from synth_plot.sampling.expressions import Expression

    expression = Expression("quadratic", (1.0, 0.4))
    np.testing.assert_allclose(expression.derivative(np.array([0.4, 0.9])), [0, 4])
    analysis = expression.analysis()
    np.testing.assert_allclose(
        np.asarray(analysis["extrema"], dtype=float), [0.4], atol=1e-3
    )
    np.testing.assert_allclose(
        np.asarray(analysis["roots"], dtype=float),
        [0.4 - np.sqrt(0.1), 0.4 + np.sqrt(0.1)],
        atol=1e-3,
    )
    assert Expression("reciprocal", (1.2,)).analysis()["asymptotes"] == [1.2]


@pytest.mark.parametrize("case", ["crossing", "overlap", "narrow_peak"])
def test_constructed_geometry_has_requested_relation(case: str) -> None:
    from synth_plot.config import load_config

    source = load_config(
        settings=(
            f"space.scene_case={case}",
            "space.sizes=[[256,192]]",
            "space.instances=[2,2]",
            "space.sampling=['regular']",
            "space.missing_rate=0",
            "space.clip_rate=0",
            "space.overlap_rate=0",
            "space.y_scales=[{kind='linear'}]",
            "space.x_scales=[{kind='linear'}]",
        )
    ).generator(seed="constructed")
    sample = source[0]
    assert sample.metadata["font_asset"] in (
        "DejaVuSans.ttf",
        "DejaVuSerif.ttf",
        "DejaVuSansMono.ttf",
    )
    if case == "narrow_peak":
        for item in sample.instances:
            values = item.observations_data
            peak = values[np.argmax(values[:, 1])]
            assert peak[0] == pytest.approx(0.55)
            assert np.max(np.diff(values[:, 1])) > 0.1
    else:
        relations = sample.metadata["relationships"]
        assert isinstance(relations, list)
        kinds = {
            str(relation["kind"])
            for relation in relations
            if isinstance(relation, dict)
        }
        assert ("crosses" if case == "crossing" else "coincident_segment") in kinds


def test_complexity_uses_versioned_training_calibration() -> None:
    sample = Generator("complexity", space=SplitSpace(sizes=((192, 128),)))[0]
    difficulty = sample.metadata["difficulty"]
    assert isinstance(difficulty, dict)
    assert difficulty["calibration"] == 1
    assert difficulty["level"] in range(1, 6)
    assert all(
        isinstance(difficulty[key], (float, int))
        for key in ("mathematical", "geometric", "visual")
    )


def test_aliased_peak_records_missing_sample_peak() -> None:
    from synth_plot.config import load_config

    source = load_config(
        settings=(
            "space.scene_case=aliased_peak",
            "space.sizes=[[192,128]]",
            "space.observations=[6,6]",
            "space.instances=[1,1]",
            "space.missing_rate=0",
            "space.y_scales=[{kind='linear'}]",
        )
    ).generator(seed="alias")
    spec = source.spec(0)
    curve = spec.content.curves[0].build()
    assert np.max(curve.values()) < curve.evaluate(np.array([0.55]))[0] - 0.1
    assert source[0].metadata["intentional_aliasing"] is True


def test_agg_import_uses_private_config_directory(tmp_path: object) -> None:
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import os,sys; os.environ['MPLCONFIGDIR']=sys.argv[1]; import synth_plot;"
            "import matplotlib; assert matplotlib.get_configdir()!=sys.argv[1];"
            "assert os.environ['MPLCONFIGDIR']==sys.argv[1];"
            "from matplotlib import font_manager as fm;"
            "from pathlib import Path;"
            "assert all(Path(entry.fname).is_relative_to(matplotlib.get_data_path()) "
            "for entry in fm.fontManager.ttflist)",
            str(tmp_path),
        ],
        check=True,
    )


def test_expression_analysis_window_and_endpoints() -> None:
    from synth_plot.sampling.expressions import Expression

    quadratic = Expression("quadratic", (0.4, 0.5))
    assert quadratic.analysis()["roots"] == [0.0, 1.0]
    assert quadratic.analysis(domain=(0.1, 0.9), resolution=9)["roots"] == []
    assert quadratic.analysis(domain=(0.1, 0.9), resolution=9)["domain"] == [0.1, 0.9]
    assert Expression("linear", (0.0,)).analysis()["roots"] == []
    linear = Expression("linear", (1.0,))
    assert Expression("product", children=(linear, linear)).analysis()["roots"] == [0.5]
    assert Expression("step", (0.42,)).analysis()["roots"] == []
    pole = Expression("reciprocal", (1.2,))
    assert pole.analysis(domain=(1.1, 1.4), resolution=4)["roots"] == []
    assert pole.analysis(domain=(1.1, 1.4), resolution=4)["asymptotes"] == [1.2]
    with pytest.raises(ValueError, match="domain"):
        quadratic.analysis(domain=(1.0, 0.0))
    with pytest.raises(ValueError, match="resolution"):
        quadratic.analysis(resolution=1)


@pytest.mark.parametrize(
    "document",
    [
        {"name": "linear", "parameters": []},
        {"name": "sum", "children": [{"name": "linear", "parameters": [1.0]}]},
        {
            "name": "unknown",
            "children": [
                {"name": "linear", "parameters": [1.0]},
                {"name": "linear", "parameters": [1.0]},
            ],
        },
    ],
)
def test_expression_rejects_invalid_tree_on_decode(document: dict[str, object]) -> None:
    from synth_plot.sampling.expressions import Expression

    payload = encode_msgpack(document)
    with pytest.raises(ValueError, match="expression"):
        decode_msgpack(payload, type=Expression)


def test_resolved_curve_checks_array_lengths_before_build() -> None:
    from synth_plot import Generator
    from synth_plot.spec import CurveSpec

    curve = Generator("curve-shapes").spec(0).content.curves[0]
    document = to_builtins(curve)
    for field in ("observed", "breaks", "noise"):
        malformed = {**document, field: [True] if field != "noise" else [0.0]}
        with pytest.raises(ValueError, match=field):
            convert(malformed, type=CurveSpec)


def test_expression_analysis_skips_poles_in_nested_nodes_and_stencils() -> None:
    from synth_plot.sampling.expressions import Expression

    reciprocal = Expression("reciprocal", (1.2,))
    constant = Expression("linear", (0.0,))
    summed = Expression("sum", children=(reciprocal, constant))
    assert summed.analysis(domain=(1.1, 1.4), resolution=5)["roots"] == []
    assert Expression("reciprocal", (0.500004,)).analysis()["extrema"] == []


def test_expression_analysis_preserves_endpoint_on_rounded_grid() -> None:
    from math import nextafter

    from synth_plot.sampling.expressions import Expression

    expression = Expression("linear", (1.0,))
    result = expression.analysis(domain=(0.5, nextafter(0.5, 1.0)), resolution=5)
    assert result["roots"] == [0.5]


def test_user_built_stochastic_spec_accepts_two_phases() -> None:
    from synth_plot import SampleSpec, make_sample

    spec = Generator("custom-stochastic").spec(0)
    document = to_builtins(spec)
    document["content"]["curves"][0]["expression"] = {
        "name": "stochastic",
        "parameters": [0.2, 0.4],
    }
    restored = decode_msgpack(encode_msgpack(document), type=SampleSpec)
    assert restored.content.curves[0].expression.parameters == (0.2, 0.4)
    assert make_sample(restored, profile=Profile(targets=("points",))).instances


def test_composition_latex_uses_the_correct_operation() -> None:
    from synth_plot import make_sample

    space = SplitSpace(
        families=("linear",),
        operators=("compose",),
        depth=(1, 1),
        instances=(1, 1),
    )
    spec = Generator("composition", space=space).spec(0)
    profile = Profile(targets=("points", "mathematics"))

    sample = make_sample(spec, profile=profile)
    analysis = sample.instances[0].attributes["expression_analysis"]
    assert isinstance(analysis, dict)
    latex = analysis["latex"]
    assert isinstance(latex, str)
    assert r"\tanh" in latex
    assert "\t" not in latex

    assert r"\circ" in latex


@pytest.mark.parametrize("domain", ("[1e-20,0.001]", "[0.5,0.9999999999999999]"))
def test_logit_axis_near_domain_boundary(domain: str, tmp_path: Path) -> None:
    from synth_plot.cli import main
    from synth_plot.config import load_config

    options = (
        'space.x_scales=[{kind="logit"}]',
        f"space.observation_domain={domain}",
        "space.sizes=[[192,128]]",
        "space.quality=[]",
        "space.errorbar_rate=1",
        "space.band_rate=0",
        'profile.targets=["points","anatomy"]',
    )
    source = load_config(settings=options).generator(seed="review")
    sample = source[0]
    for item in sample.instances:
        assert np.isfinite(item.path_image).all()
        assert np.isfinite(item.path_data).all()
        np.testing.assert_allclose(
            sample.to_image(item.observations_data), item.observations_image, atol=1e-6
        )
    args = [arg for option in options for arg in ("--set", option)]
    assert (
        main(
            [
                "sample",
                "--index",
                "0",
                "--seed",
                "review",
                "--out",
                str(tmp_path / "sample"),
                *args,
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    "domain", ("[1e-16,1e-15]", "[0.9999999999999998,0.9999999999999999]")
)
def test_logit_axis_preserves_observations_in_narrow_domains(
    domain: str, tmp_path: Path
) -> None:
    from synth_plot import Dataset, write_dataset
    from synth_plot.config import load_config
    from synth_plot.storage.shards.writer import write_shards

    source = load_config(
        settings=(
            'space.x_scales=[{kind="logit"}]',
            f"space.observation_domain={domain}",
            "space.sizes=[[192,128]]",
            "space.quality=[]",
            "space.clip_rate=0",
            "space.errorbar_rate=1",
            "space.band_rate=0",
            'profile.targets=["points","anatomy"]',
        )
    ).generator(seed="review")
    sample = source[0]
    for series in sample.instances:
        assert np.isfinite(series.path_data).all()
        assert np.isfinite(series.path_image).all()
        image = series.observations_image
        np.testing.assert_allclose(
            sample.to_image(sample.to_data(image)), image, atol=1e-6
        )
    for name, writer in (("zip", write_dataset), ("tar", write_shards)):
        output = tmp_path / name
        writer(source, output, 1)
        restored = Dataset.offline(output)[0]
        assert restored.coordinates == sample.coordinates
        for expected, actual in zip(sample.instances, restored.instances, strict=True):
            np.testing.assert_array_equal(actual.path_data, expected.path_data)


def test_replay_preserves_positive_zero_in_damped_observations() -> None:
    from synth_plot import make_sample
    from synth_plot.sampling.expressions import Expression

    space = SplitSpace(sizes=((192, 128),), instances=(1, 1), quality=())
    spec = Generator("review-signed-zero", space=space).spec(0)
    curve = replace(
        spec.content.curves[0],
        expression=Expression("damped", (1.0, 1.0)),
        x=(-0.0, 0.25, 0.5, 1.0),
        domain=(0.0, 1.0),
        observed=(True,) * 4,
        breaks=(False,) * 3,
        amplitude=1.0,
        offset=-0.0,
        gap=None,
        noise=None,
    )
    spec = replace(spec, content=replace(spec.content, curves=(curve,)))
    profile = Profile(targets=("points", "mathematics", "binary"))
    sample = make_sample(spec, profile=profile)
    assert (
        sample.instances[0].observations_data[0, 1].tobytes() == np.float64(0).tobytes()
    )


def test_path_budget_applies_to_generation_and_replay() -> None:
    from synth_plot import SampleSpec, make_sample
    from synth_plot.config import load_config

    source = load_config(
        settings=(
            "space.sizes=[[192,128]]",
            "space.sample_step=1e-320",
            'profile.targets=["points"]',
        )
    ).generator(seed="review")
    spec = source.spec(0)
    with pytest.raises(ValueError, match="path point limit"):
        source[0]
    with pytest.raises(ValueError, match="path point limit"):
        make_sample(
            decode_msgpack(spec.encode(), type=SampleSpec), profile=source.profile
        )


def test_target_derivation_leaves_render_state_and_is_repeatable() -> None:
    """Derive visible coverage twice from the same native artist layers."""
    from copy import deepcopy

    from synth_plot import Generator, Profile, SplitSpace
    from synth_plot.fields import derive_targets, select_fields
    from synth_plot.render import render
    from synth_plot.spec.replay import scene_from_spec

    source = Generator(
        "repeat-composite",
        space=SplitSpace(sizes=((192, 128),), instances=(2, 2)),
        profile=Profile(targets=("visible_coverage",)),
    )
    spec = source.spec(0)
    scene = scene_from_spec(spec)
    native = render(
        scene,
        spec,
        layers=True,
        centerline=False,
        unclipped=False,
        geometric=False,
        anatomy=False,
    )
    assert native.front is not None
    before = native.front.copy()
    metadata = deepcopy(native.metadata)
    requested, dependencies = select_fields(source.profile)
    _, first, first_metadata = derive_targets(
        scene, spec, native, source.profile, requested, dependencies
    )
    _, second, second_metadata = derive_targets(
        scene, spec, native, source.profile, requested, dependencies
    )
    np.testing.assert_array_equal(first["visible_coverage"], second["visible_coverage"])
    np.testing.assert_array_equal(native.front, before)
    assert native.metadata == metadata
    assert first_metadata is not native.metadata
    assert second_metadata is not first_metadata


def test_landmark_raster_rows_follow_series_ids() -> None:
    """Keep series id `s + 1` in raster row `s` when a series is missing."""
    from loading_support import chart

    from synth_plot.fields.landmarks import landmark_fields

    instances = chart().paths_for_targets
    _, full = landmark_fields(instances, (256, 384))
    _, sparse = landmark_fields(instances[1:], (256, 384))
    assert [item.id for item in instances] == [1, 2, 3]
    assert sparse.shape == full.shape == (3, 256, 384)
    assert not sparse[0].any() and full[0].any()
    np.testing.assert_array_equal(sparse[1:], full[1:])
