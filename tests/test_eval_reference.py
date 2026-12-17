"""Check recovery from native dense grids and its ceiling eligibility."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from loading_support import chart
from msgspec.structs import replace

from synth_plot.eval.inputs import (
    ChartPrediction,
    CurvePrediction,
    DensePrediction,
    to_source,
)
from synth_plot.loading.definition import CoordinateOptions
from synth_plot.loading.frames import points_to_source
from synth_plot.loading.geometry import Transform
from synth_plot.loading.records import SourceRef
from synth_plot.sample.records import Instance, Sample
from synth_plot.views.transforms import Warp

if TYPE_CHECKING:
    from torch import Tensor

    from synth_plot.eval.reference import ReferenceCurves

_SOURCE = CoordinateOptions("source_pixels", "unit", "edges")
_THRESHOLD = 0.5


@pytest.fixture(params=("numpy", "cpu", "mps", "cuda"))
def backend(request: pytest.FixtureRequest) -> str:
    """Return NumPy or the name of an available Torch device."""
    name = str(request.param)
    if name != "numpy":
        torch = pytest.importorskip("torch")
        if name == "mps" and not torch.backends.mps.is_available():
            pytest.skip("MPS is unavailable")
        if name == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")
    return name


@pytest.fixture(scope="module")
def source() -> Sample:
    """Return a generated chart with one continuous, function-like path."""
    return chart("space.instances=[1,1]", seed="stage-1c-reference")


def _recover(
    source: Sample,
    dense: dict[
        str, DensePrediction[np.ndarray] | dict[int, DensePrediction[np.ndarray]]
    ],
    backend: str,
    *,
    target: str,
    stride: int = 1,
    options: CoordinateOptions = _SOURCE,
    transform: Transform | None = None,
    canvas: tuple[int, int] | None = None,
    truth_ceiling: bool = False,
    series_count: int | None = None,
) -> ReferenceCurves[np.ndarray]:
    """Run recovery on the selected device and bring back data for assertions."""
    from synth_plot.eval.reference import ReferenceCurves, reference_curves

    ref = SourceRef("train", 0, str(source.metadata["sample_id"]))
    if backend == "numpy":
        normalized = to_source(
            source, ChartPrediction(ref, dense, transform=transform, canvas=canvas)
        )
        return reference_curves(
            source,
            normalized,
            target=target,
            stride=stride,
            options=options,
            truth_ceiling=truth_ceiling,
            series_count=series_count,
        )
    torch = pytest.importorskip("torch")

    def on_device(level: DensePrediction[np.ndarray]) -> DensePrediction[Tensor]:
        values: Tensor = torch.tensor(level.values, device=backend)
        return DensePrediction(
            values,
            level.canvas,
            level.present
            if isinstance(level.present, bool)
            else torch.tensor(level.present, device=backend),
            level.stride,
            level.threshold,
            level.layout,
        )

    fields: dict[str, DensePrediction[Tensor] | dict[int, DensePrediction[Tensor]]] = {
        name: (
            {stride: on_device(record) for stride, record in level.items()}
            if isinstance(level, dict)
            else on_device(level)
        )
        for name, level in dense.items()
    }
    prediction = ChartPrediction(ref, fields, transform=transform, canvas=canvas)
    native = reference_curves(
        source,
        to_source(source, prediction),
        target=target,
        stride=stride,
        options=options,
        truth_ceiling=truth_ceiling,
        series_count=series_count,
    )
    curves = native.curves
    assert (
        curves.valid is not None
        and curves.links is not None
        and curves.present is not None
    )

    def check(values: Tensor) -> np.ndarray:
        assert values.device.type == backend
        return values.cpu().numpy()

    return ReferenceCurves(
        native.target,
        native.stride,
        CurvePrediction(
            check(curves.points),
            curves.options,
            valid=check(curves.valid),
            links=check(curves.links),
            present=check(curves.present),
        ),
        native.failures,
        native.version,
    )


def _small(source: Sample, size: tuple[int, int] = (9, 6)) -> Sample:
    """Return a chart with a small raster for hand-calculated mask fixtures."""
    width, height = size
    return replace(source, image=np.zeros((height, width, 3), dtype=np.uint8))


def _mask(
    values: np.ndarray, size: tuple[int, int], *, stride: int = 1
) -> DensePrediction[np.ndarray]:
    """Declare a per-series grid and its hard threshold."""
    return DensePrediction(
        values, size, stride=stride, threshold=_THRESHOLD, layout="spatial_last"
    )


@pytest.mark.parametrize("target", ("coverage", "centerline"))
def test_reference_recovers_generated_stride_one_curves(
    source: Sample, backend: str, target: str
) -> None:
    height, width = source.image.shape[:2]
    level = _mask(source.maps[target], (width, height))
    result = _recover(
        source, {target: level}, backend, target=target, truth_ceiling=True
    )
    assert (result.version, result.target, result.stride) == (1, target, 1)
    assert result.failures == ()
    assert result.curves.options == _SOURCE
    np.testing.assert_array_equal(result.curves.present, [True])
    truth = source.paths_for_targets[0].path_image
    x, y = result.curves.points[0].T
    np.testing.assert_array_equal(
        x, np.flatnonzero((level.values[0] >= _THRESHOLD).any(axis=0)) + 0.5
    )
    order = truth[:, 0].argsort()
    assert np.max(np.abs(y - np.interp(x, truth[order, 0], truth[order, 1]))) < 2.0


def test_reference_preserves_gaps_and_output_frame(
    source: Sample, backend: str
) -> None:
    size = (9, 6)
    source = _small(source, size)
    transform = Transform(Warp((-2.0, 2.0), (18.0, -2.0), (18, 10)), size)
    canvas = (24, 16)
    raw = np.zeros((2, 8, 12), dtype=np.float32)
    raw[0, :2, (8, 7, 3)] = 0.5
    raw[0, 4, 8] = 1e-3
    raw[1, 2, 7] = 1
    raw[:, 5:, :] = raw[:, :, 9:] = 1
    level = _mask(raw, canvas, stride=2)
    expected = np.array(
        [[[0.5, 2.0], [1.5, 2.0], [5.5, 2.0]], [[1.5, 3.5], [0, 0], [0, 0]]]
    )
    valid = np.array([[True, True, True], [True, False, False]])
    links = [[True, False], [False, False]]
    ref = SourceRef("train", 0, str(source.metadata["sample_id"]))
    options_to_check = (
        _SOURCE,
        CoordinateOptions("source_pixels", "unit", "centers"),
        CoordinateOptions("pixels", "unit", "centers"),
        CoordinateOptions("image", "signed", "centers"),
        CoordinateOptions("canvas", "signed", "edges"),
        CoordinateOptions("plot_area", "unit", "edges"),
        CoordinateOptions("centered", "signed", "edges"),
        CoordinateOptions("data", "unit", "edges"),
    )
    for options in options_to_check:
        result = _recover(
            source,
            {"coverage": {2: level}},
            backend,
            target="coverage",
            stride=2,
            options=options,
            transform=transform,
            canvas=canvas,
        )
        curves = result.curves
        assert result.failures == ()
        assert curves.options == options
        np.testing.assert_array_equal(curves.valid, valid)
        np.testing.assert_array_equal(curves.links, links)
        np.testing.assert_array_equal(curves.points[~valid], 0)
        context = to_source(
            source, ChartPrediction[np.ndarray](ref, transform=transform, canvas=canvas)
        ).context
        np.testing.assert_allclose(
            points_to_source(curves.points, options, context, valid=valid),
            expected,
            atol=2e-5,
        )


def _path(
    template: Instance, series_id: int, points: list[tuple[float, float]]
) -> Instance:
    """Build a continuous path with a known geometry for ceiling checks."""
    vertices = np.array(points, dtype=np.float64).reshape(-1, 2)
    first = np.arange(max(len(vertices) - 1, 0), dtype=np.int64)
    return replace(
        template,
        id=series_id,
        path_image=vertices,
        edges=np.column_stack((first, first + 1)),
    )


def test_reference_reports_ambiguous_or_unsupported_series(
    source: Sample, backend: str
) -> None:
    size = (9, 6)
    base = source.paths_for_targets[0]
    paths = [
        _path(base, 1, [(1, 1), (2, 2), (3, 1), (1, 1)]),
        _path(base, 2, [(1, 1), (1, 2), (2, 2)]),
        _path(base, 3, [(1, 3), (3, 3)]),
        _path(base, 4, []),
        _path(base, 5, [(3, 3), (1, 3)]),
    ]
    small = replace(_small(source, size), instances=[], target_paths=paths)
    masks = np.zeros((6, 6, 9), dtype=bool)
    masks[[0, 1, 2, 4, 5], 2:4, 1:4] = True
    masks[2, 5, 2] = True
    level = _mask(masks, size)

    def recover(sample: Sample, *, ceiling: bool) -> ReferenceCurves[np.ndarray]:
        return _recover(
            sample, {"amodal": level}, backend, target="amodal", truth_ceiling=ceiling
        )

    predicted = recover(small, ceiling=False)
    assert [(f.series_id, f.reason) for f in predicted.failures] == [
        (3, "multiple_runs"),
        (4, "empty"),
    ]
    np.testing.assert_array_equal(
        predicted.curves.present, [True, True, False, False, True, True]
    )

    ceiling = recover(small, ceiling=True)
    assert [(f.series_id, f.reason) for f in ceiling.failures] == [
        (1, "not_a_function"),
        (2, "vertical_segment"),
        (3, "multiple_runs"),
        (4, "empty"),
        (6, "missing_truth_path"),
    ]
    np.testing.assert_array_equal(
        ceiling.curves.present, [False, False, False, False, True, False]
    )
    np.testing.assert_array_equal(
        ceiling.curves.points[4], [[1.5, 3.0], [2.5, 3.0], [3.5, 3.0]]
    )
    vertical = replace(
        small, metadata={**small.metadata, "presentation": "vertical_time"}
    )
    rejected = recover(vertical, ceiling=False)
    assert [(f.series_id, f.reason) for f in rejected.failures] == [
        (i, "vertical_time") for i in range(1, 7)
    ]
    assert rejected.curves.points.shape == (6, 0, 2)


def test_reference_accepts_centerline_and_instance_pair(
    source: Sample, backend: str
) -> None:
    size = (9, 6)
    source = _small(source, size)
    center = np.zeros((3, 5), dtype=np.float32)
    ids = np.zeros_like(center, dtype=np.uint16)
    ids[0, :2] = 1
    ids[1, 2:4] = 3
    ids[2, 4] = 3
    center[0, :2], center[1, 2:4], center[2, 4], center[0, 3] = 0.5, 1, 1, 1
    dense: dict[
        str, DensePrediction[np.ndarray] | dict[int, DensePrediction[np.ndarray]]
    ] = {
        "centerline": DensePrediction(center, size, stride=2, threshold=_THRESHOLD),
        "instance": DensePrediction(ids, size, stride=2),
    }
    result = _recover(
        source, dense, backend, target="centerline", stride=2, series_count=4
    )
    assert [(f.series_id, f.reason) for f in result.failures] == [
        (2, "empty"),
        (4, "empty"),
    ]
    curves = result.curves
    np.testing.assert_array_equal(curves.present, [True, False, True, False])
    np.testing.assert_array_equal(
        curves.points[0, :4], [[0.5, 1], [1.5, 1], [2.5, 1], [3.5, 1]]
    )
    np.testing.assert_array_equal(
        curves.points[2], [[4.5, 3], [5.5, 3], [6.5, 3], [7.5, 3], [8.5, 5]]
    )
    np.testing.assert_array_equal(
        curves.links, [[True, True, True, False], [False] * 4, [True] * 4, [False] * 4]
    )
