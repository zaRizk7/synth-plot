"""Check per-chart prediction records against loader and source geometry."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from typing import TYPE_CHECKING, Literal, get_args
from unittest.mock import patch

import numpy as np
import pytest
from loading_support import chart, loading
from msgspec.structs import replace

from synth_plot.loading.definition import CoordinateOptions, PlotBoxOptions, Size
from synth_plot.loading.frames import FrameContext, encode_boxes, encode_points
from synth_plot.loading.geometry import place
from synth_plot.loading.records import SourceRef
from synth_plot.loading.types import FrameName
from synth_plot.sample.coordinates import AxisScale
from synth_plot.sample.records import Sample
from synth_plot.sample.types import AxisKind
from synth_plot.utils.boxes import convert_boxes
from synth_plot.utils.types import BoxCoding, BoxFormat
from synth_plot.views.transforms import warp_sample

if TYPE_CHECKING:
    from torch import Tensor

    from synth_plot.eval.inputs import BoxPrediction, ChartPrediction
    from synth_plot.eval.types import BatchedPredictions

_SOURCE_POINTS = np.array([[101.5, 67.25], [201.25, 132.5]])
_SOURCE_BOXES = np.array([[85.25, 40.0, 204.0, 122.75]])
_REFERENCE_BOXES = np.array([[75.0, 50.0, 225.0, 135.0]])
_CPU_ATOL = 1e-6
_SOURCE_OPTIONS = CoordinateOptions("source_pixels", "unit", "edges")
_DATA_OPTIONS = CoordinateOptions("data", "unit", "edges")
_CUSTOM_KNOTS = ((-2.0, -3.0), (0.0, -1.0), (1.0, 2.0), (3.0, 6.0))


def _source(sample: Sample, index: int = 0) -> SourceRef:
    """Return the source reference for the test chart."""
    return SourceRef("train", index, str(sample.metadata["sample_id"]))


def _options() -> list[CoordinateOptions]:
    """List the frame, range, and pixel combinations accepted by the loader."""
    options: list[CoordinateOptions] = []
    for frame in get_args(FrameName.__value__):
        ranges: tuple[Literal["unit", "signed"], ...] = (
            ("unit", "signed")
            if frame in ("image", "canvas", "plot_area", "centered")
            else ("unit",)
        )
        pixels: tuple[Literal["edges", "centers"], ...] = (
            ("edges", "centers")
            if frame in ("pixels", "source_pixels", "image", "canvas")
            else ("edges",)
        )
        options.extend(
            CoordinateOptions(frame, r, p) for r, p in product(ranges, pixels)
        )
    return options


@pytest.fixture(scope="module", params=("linear", "reversed", "log", "custom"))
def axes_chart(request: pytest.FixtureRequest) -> Sample:
    """Render a chart with linear, reversed, or reversed logarithmic axes."""
    settings = ["space.x_scales=[{kind='linear'}]", "space.y_scales=[{kind='linear'}]"]
    if request.param in ("reversed", "log"):
        settings.extend(("space.reverse_x=true", "space.reverse_y=true"))
    if request.param == "log":
        settings[:2] = [
            "space.x_scales=[{kind='log'}]",
            "space.y_scales=[{kind='log'}]",
        ]
    sample = chart(*settings)
    if request.param == "custom":
        custom = AxisScale("custom", _CUSTOM_KNOTS)
        sample = replace(
            sample, coordinates=replace(sample.coordinates, x=custom, y=custom)
        )
    return sample


def _context(sample: Sample, mode: str) -> FrameContext:
    """Return placed geometry and a larger padded canvas for the chart."""
    size = Size(320, 224)
    source = (sample.image.shape[1], sample.image.shape[0])
    transform = place(source, size, loading(geometry={"mode": mode}).geometry)
    placed = warp_sample(sample, transform.warp, maps=())
    return FrameContext(
        transform, placed.coordinates.plot_bounds, placed.coordinates, (448, 320)
    )


def _box_prediction(
    coding: BoxCoding, options: CoordinateOptions, context: FrameContext
) -> BoxPrediction[np.ndarray]:
    """Encode the source box and its optional reference with the loader."""
    from synth_plot.eval.inputs import BoxPrediction

    placed = context.transform.to_output(_SOURCE_BOXES.reshape(-1, 2)).reshape(-1, 4)
    layout: BoxFormat = "xyxy" if coding == "dxdydwdh" else coding
    box_options = PlotBoxOptions(options.frame, options.range, options.pixel, layout)
    encoded = encode_boxes(placed, box_options, context)
    reference = None
    if coding == "dxdydwdh":
        placed = context.transform.to_output(_REFERENCE_BOXES.reshape(-1, 2)).reshape(
            -1, 4
        )
        reference = encode_boxes(placed, box_options, context)
        encoded = convert_boxes(encoded, "xyxy", coding, reference=reference)
    return BoxPrediction(
        encoded,
        options=options,
        format=coding,
        reference=reference,
        labels=np.array([3]),
        valid=np.array([True]),
        series=np.array([0]),
        scores=np.array([0.9]),
    )


@pytest.mark.parametrize("mode", ("none", "resize", "letterbox", "shorter_side"))
def test_record_round_trip_in_every_frame_and_geometry(
    axes_chart: Sample, mode: str
) -> None:
    from synth_plot.eval.inputs import (
        ChartPrediction,
        CurvePrediction,
        KeypointPrediction,
        to_source,
    )

    context = _context(axes_chart, mode)
    for options in _options():
        placed = context.transform.to_output(_SOURCE_POINTS)
        encoded = encode_points(placed, options, context)
        keypoints = KeypointPrediction(encoded, options=options, kind=np.array([0, 1]))
        curves = CurvePrediction(
            encoded[None, ...], options=options, links=np.array([[True]])
        )
        prediction = ChartPrediction(
            _source(axes_chart), curves=curves, keypoints=keypoints
        )
        origin = to_source(axes_chart, prediction, context=context)
        assert origin.curves is not None and origin.keypoints is not None
        assert origin.curves.options == origin.keypoints.options == _SOURCE_OPTIONS
        assert (
            origin.curves.links is curves.links
            and origin.keypoints.kind is keypoints.kind
        )
        assert (
            origin.curves.points.dtype == origin.keypoints.keypoints.dtype == np.float64
        )
        np.testing.assert_allclose(
            origin.curves.points[0], _SOURCE_POINTS, rtol=0, atol=_CPU_ATOL
        )
        np.testing.assert_allclose(
            origin.keypoints.keypoints, _SOURCE_POINTS, rtol=0, atol=_CPU_ATOL
        )
        if options.frame != "data":
            _assert_box_layouts(axes_chart, prediction, options, context)


def _assert_box_layouts(
    sample: Sample,
    prediction: ChartPrediction[np.ndarray],
    options: CoordinateOptions,
    context: FrameContext,
) -> None:
    """Check each accepted layout and preserve the box record metadata."""
    from synth_plot.eval.inputs import to_source

    for coding in (*get_args(BoxFormat.__value__), "dxdydwdh"):
        boxes = _box_prediction(coding, options, context)
        mapped = to_source(
            sample, replace(prediction, boxes=boxes), context=context
        ).boxes
        assert mapped is not None
        assert (mapped.options, mapped.format, mapped.reference) == (
            _SOURCE_OPTIONS,
            "xyxy",
            None,
        )
        assert mapped.labels is boxes.labels and mapped.series is boxes.series
        assert mapped.valid is boxes.valid and mapped.scores is boxes.scores
        assert mapped.boxes.dtype == np.float64
        np.testing.assert_allclose(mapped.boxes, _SOURCE_BOXES, rtol=0, atol=_CPU_ATOL)


def test_mixed_padded_batch_preserves_canvas_frame() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.eval.inputs import ChartPrediction, KeypointPrediction, to_source
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import KeypointBatch

    options = CoordinateOptions("canvas", "signed", "centers")
    definition = loading(
        fields=["keypoints"],
        geometry={"mode": "none", "pad_multiple": 32},
        options={
            "keypoints": {
                "frame": options.frame,
                "range": options.range,
                "pixel": options.pixel,
            }
        },
    )
    samples = [
        chart(index=i, size=size) for i, size in enumerate(((173, 129), (249, 159)))
    ]
    items = [
        definition.prepare(sample, split="train", index=i)
        for i, sample in enumerate(samples)
    ]
    batch = Collate(definition, "train")(items)
    canvas = (batch.image.shape[-1], batch.image.shape[-2])
    assert canvas == (256, 160)
    for row, (sample, item) in enumerate(zip(samples, items, strict=True)):
        unpadded = batch[row].unpadded()
        keys = unpadded.fields["keypoints"]
        assert isinstance(keys, KeypointBatch) and item.keypoints is not None
        assert item.coordinates is not None and canvas != unpadded.transform.warp.size
        context = FrameContext(item.transform, item.plot_box, item.coordinates, canvas)
        prediction = KeypointPrediction(
            keys.keypoints,
            options=options,
            valid=keys.present,
            series=keys.series,
            kind=keys.kind,
            visible=keys.visible,
        )
        mapped = to_source(
            sample,
            ChartPrediction(unpadded.source, keypoints=prediction),
            context=context,
        )
        result = mapped.keypoints
        assert mapped.context == context and result is not None
        assert result.valid is keys.present and result.visible is keys.visible
        assert result.series is keys.series and result.kind is keys.kind
        torch.testing.assert_close(
            result.keypoints[keys.present],
            torch.from_numpy(item.keypoints.keypoints),
            rtol=0,
            atol=_CPU_ATOL,
        )
        torch.testing.assert_close(
            result.keypoints[~keys.present],
            keys.keypoints[~keys.present],
            rtol=0,
            atol=0,
        )


def test_source_identity_mismatch_is_rejected() -> None:
    from synth_plot.eval.inputs import ChartPrediction, to_source

    left, right = (chart(seed=seed) for seed in ("left", "right"))
    assert _source(left).index == _source(right).index
    with pytest.raises(ValueError, match="sample_id"):
        to_source(left, ChartPrediction(_source(right)))


@pytest.mark.parametrize("axis", ("log", "custom"))
@pytest.mark.parametrize("device", ("cpu", "cuda", "mps"))
def test_array_api_frame_mapping_keeps_predictions_on_device(
    device: str, axis: AxisKind, record_property: Callable[[str, object], None]
) -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.eval.inputs import ChartPrediction, CurvePrediction, to_source

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    sample = chart("space.y_scales=[{kind='log'}]", "space.reverse_y=true")
    if axis == "custom":
        custom = AxisScale("custom", _CUSTOM_KNOTS)
        sample = replace(
            sample, coordinates=replace(sample.coordinates, x=custom, y=custom)
        )
    context = _context(sample, "letterbox")
    encoded = encode_points(
        context.transform.to_output(_SOURCE_POINTS), _DATA_OPTIONS, context
    )
    dtype = torch.float32 if device == "mps" else torch.float64
    points = torch.tensor(
        [np.vstack((encoded, [0, 0])).tolist()],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    valid: Tensor = torch.tensor([[True, True, False]], device=device)
    links = torch.tensor([[True, False]], device=device)
    scores = torch.tensor([0.7], dtype=dtype, device=device)
    curves = CurvePrediction(
        points, options=_DATA_OPTIONS, valid=valid, links=links, scores=scores
    )
    with (
        patch.object(torch.Tensor, "cpu", side_effect=AssertionError("cpu")),
        patch.object(torch.Tensor, "numpy", side_effect=AssertionError("numpy")),
        patch.object(torch.Tensor, "__array__", side_effect=AssertionError("array")),
        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("tolist")),
    ):
        result = to_source(
            sample, ChartPrediction(_source(sample), curves=curves), context=context
        ).curves
        assert result is not None
        result.points[valid].sum().backward()
    assert (
        result is not None
        and result.valid is valid
        and result.links is links
        and result.scores is scores
    )
    assert result.points.dtype == dtype and result.points.device == points.device
    assert points.grad is not None and points.grad.device == points.device
    assert torch.isfinite(points.grad).all() and (points.grad[valid] != 0).all()
    assert (points.grad[~valid] == 0).all()
    expected = torch.tensor(_SOURCE_POINTS, dtype=dtype, device=device)
    record_property(
        "max_source_error_px", (result.points[valid] - expected).abs().max().item()
    )
    atol = 2e-4 if device == "mps" else _CPU_ATOL
    torch.testing.assert_close(result.points[valid], expected, rtol=0, atol=atol)
    torch.testing.assert_close(result.points[~valid], points[~valid], rtol=0, atol=0)


def test_mapper_binds_batched_outputs_to_loader_targets() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.eval.inputs import map_predictions, to_source
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import FieldTensor, PointBatch

    definition = loading(
        fields=["points", "amodal", "boxes"],
        geometry={"mode": "none", "pad_multiple": 32},
        options={"points": {"frame": "canvas"}, "amodal": {"strides": [8, 1]}},
    )
    samples = [
        chart("space.instances=[1,1]", size=(173, 129)),
        chart("space.instances=[3,3]", size=(249, 159), index=1),
    ]
    items = [
        definition.prepare(sample, split="train", index=i)
        for i, sample in enumerate(samples)
    ]
    batch = Collate(definition, "train")(items)
    points = batch.fields["points"]
    amodal = batch.fields["amodal"]
    slots = batch.fields["series_present"]
    assert isinstance(points, PointBatch) and isinstance(amodal, dict)
    assert isinstance(amodal[8], FieldTensor) and isinstance(slots, torch.Tensor)
    assert slots.tolist() == [[True, False, False], [True, True, True]]
    values = points.points.clone().requires_grad_()
    levels = {
        s: field.target.to(dtype=torch.float32) for s, field in reversed(amodal.items())
    }
    outputs: BatchedPredictions[Tensor] = {"amodal": levels, "points": values}
    records = map_predictions(definition, batch, outputs)

    assert tuple(record.source for record in records) == tuple(batch.source)
    for row, (record, sample, item) in enumerate(
        zip(records, samples, items, strict=True)
    ):
        assert (
            record.boxes is None
            and record.keypoints is None
            and record.curves is not None
        )
        assert record.transform is batch.transform[row] and record.canvas == (256, 160)
        assert record.curves.points.data_ptr() == values[row].data_ptr()
        torch.testing.assert_close(record.curves.valid, points.valid[row])
        torch.testing.assert_close(record.curves.links, points.links[row])
        torch.testing.assert_close(record.curves.present, slots[row])
        dense = record.dense["amodal"]
        assert isinstance(dense, dict) and tuple(dense) == (8, 1)
        for stride, level in dense.items():
            assert level.stride == stride and level.canvas == (256, 160)
            assert level.threshold == 0.5
            assert level.values.data_ptr() == levels[stride][row].data_ptr()
            torch.testing.assert_close(level.present, slots[row])
        mapped = to_source(sample, record)
        assert mapped.curves is not None and item.points is not None
        torch.testing.assert_close(
            mapped.curves.points[: len(item.points.points)],
            torch.from_numpy(item.points.points),
            rtol=0,
            atol=_CPU_ATOL,
        )
    first = to_source(samples[0], records[0]).curves
    assert first is not None
    torch.autograd.backward(first.points.sum())
    assert values.grad is not None
    with pytest.raises(ValueError, match="points.*shape"):
        map_predictions(definition, batch, {"points": values[:, :, :-1]})
    with pytest.raises(ValueError, match="amodal.*stride"):
        outputs = {"amodal": {4: levels[8]}}
        map_predictions(definition, batch, outputs)
    with pytest.raises(KeyError, match="keypoints"):
        map_predictions(definition, batch, {"keypoints": values})
