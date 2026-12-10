"""Check PyTorch collation, field batches, and distributed epoch sampling."""

from __future__ import annotations

import pickle
import re
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest
from loading_support import chart, empty_chart, loading
from msgspec.structs import replace

import synth_plot
from synth_plot.loading.definition import INK_FIELDS, PATH_FIELDS, SERIES_MAPS

if TYPE_CHECKING:
    import torch

    from synth_plot.loading.prepare import Item
    from synth_plot.torch import Batch
    from synth_plot.torch.collate import Chart, FieldTensor

DENSE = frozenset((*INK_FIELDS, *PATH_FIELDS))
FIELDS = [
    "binary",
    "instance",
    "coverage",
    "amodal",
    "distance",
    "offset",
    "affinity",
    "landmark_heatmap",
    "keypoints",
    "points",
    "boxes",
    "plot_box",
    "coordinates",
]
SIZES = ((384, 256), (320, 320), (512, 288))
DENSE_CROPPED = (
    "instance",
    "amodal",
    "distance",
    "offset",
    "centerline",
    "landmark_heatmap",
)


def _dense(batch: Batch, name: str, stride: int) -> FieldTensor:
    """Return one dense field of a batch at one stride.

    Returns:
        The padded target and supervision.
    """
    field = batch.fields[name]
    assert isinstance(field, dict)
    return field[stride]


def _record[T](batch: Batch, name: str, kind: type[T]) -> T:
    """Return one field of a batch that is not dense.

    Returns:
        The field, checked to be of `kind`.
    """
    field = batch.fields[name]
    assert isinstance(field, kind)
    return field


def _tensors(batch: Batch) -> list[torch.Tensor]:
    """List every tensor of a batch in a fixed order.

    Returns:
        The image, `valid`, and each field's tensors.
    """
    import torch

    found = [batch.image, batch.valid]
    for value in batch.fields.values():
        if isinstance(value, torch.Tensor):
            found.append(value)
        elif isinstance(value, dict):
            found.extend(tensor for field in value.values() for tensor in field)
        elif isinstance(value, tuple):
            found.extend(value)
    return found


def test_core_does_not_import_torch() -> None:
    """Use a fresh process to isolate imports from test collection."""
    import subprocess

    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, synth_plot; assert 'torch' not in sys.modules",
        ],
        check=True,
    )


def test_root_package_does_not_reexport_torch_names() -> None:
    """Import the PyTorch names from synth_plot.torch, with or without torch."""
    for name in ("Batch", "TorchDataset", "collate"):
        assert not hasattr(synth_plot, name)


def test_torch_package_drops_the_old_collation() -> None:
    pytest.importorskip("torch")
    from types import ModuleType

    import synth_plot.torch as adapter

    for name in ("TorchDataset", "collate_targets", "TargetBatch"):
        assert not hasattr(adapter, name)
    assert isinstance(adapter.collate, ModuleType)


def test_collate_pads_and_keeps_only_requested_fields() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate

    defn = loading(
        fields=["centerline", "boxes"], options={"centerline": {"strides": [1, 8]}}
    )
    items = [
        defn.prepare(chart(index=i, size=size), split="train")
        for i, size in enumerate(SIZES)
    ]
    batch = Collate(defn, "train")(items)
    n, _, h, w = batch.image.shape
    assert (n, h % 32, w % 32) == (3, 0, 0)
    assert (len(batch), h, w) == (3, 320, 512)
    assert set(batch.fields) == {"centerline", "boxes", "series_present"}
    line = _dense(batch, "centerline", 8)
    assert line.target.shape[-2:] == (h // 8, w // 8)
    blocks = torch.nn.functional.max_pool2d(batch.valid[:, None].float(), 8)[:, 0]
    assert not line.supervised.any(1)[~blocks.bool()].any()
    assert batch.split == "train"
    assert batch.transform == [item.transform for item in items]
    assert batch.source == [item.source for item in items]
    for row, item in enumerate(items):
        rows, cols = item.valid.shape
        placed = torch.from_numpy(item.image).permute(2, 0, 1)
        assert torch.equal(batch.image[row, :, :rows, :cols], placed)
        assert torch.equal(batch.valid[row, :rows, :cols], torch.from_numpy(item.valid))
        assert int(batch.valid[row].sum()) == int(item.valid.sum())
        assert (batch.image[row, :, rows:] == 255).all()
        assert (batch.image[row, :, :, cols:] == 255).all()


def test_canvas_rounds_to_pad_multiple_and_the_largest_stride() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate

    sample = chart(size=(160, 100))
    for pad, strides, size in (
        (1, [1, 8], (104, 160)),
        (32, [1], (128, 160)),
        (32, [1, 64], (128, 192)),
        (32, [1, 24], (192, 192)),
    ):
        defn = loading(
            fields=["binary"],
            geometry={"pad_multiple": pad},
            options={"binary": {"strides": strides}},
        )
        batch = Collate(defn, "train")([defn.prepare(sample, split="train")])
        assert batch.image.shape[-2:] == size
        for stride in strides:
            grid = (-(-size[0] // stride), -(-size[1] // stride))
            assert _dense(batch, "binary", stride).target.shape == (1, *grid)


def test_predict_batch_has_image_valid_and_transform_only() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate

    defn = loading(fields=["centerline", "boxes"])
    items = [defn.prepare(chart(index=i), split="predict") for i in range(2)]
    batch = Collate(defn, "predict")(items)
    assert batch.split == "predict" and batch.fields == {}
    assert batch.image.shape == (2, 3, 256, 384) and bool(batch.valid.all())
    assert batch.transform == [item.transform for item in items]
    assert [source.sample_id for source in batch.source] == [
        item.source.sample_id for item in items
    ]
    with pytest.raises(ValueError, match="prepared for the predict split"):
        Collate(defn, "train")(items)
    with pytest.raises(ValueError, match="empty batch"):
        Collate(defn, "predict")([])


def test_series_axis_pads_to_the_batch_maximum() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.collate import PointBatch

    defn = loading(fields=["amodal", "landmark_heatmap", "points"])
    one, three = (
        defn.prepare(chart(f"space.instances=[{count},{count}]"), split="train")
        for count in (1, 3)
    )
    batch = Collate(defn, "train")([one, three])
    present = _record(batch, "series_present", torch.Tensor)
    assert present.tolist() == [[True, False, False], [True, True, True]]
    amodal = _dense(batch, "amodal", 1)
    heatmap = _dense(batch, "landmark_heatmap", 1)
    assert amodal.target.shape[:2] == (2, 3)
    assert heatmap.target.shape[:3] == (2, 3, 4)
    assert not amodal.supervised[0, 1:].any() and not heatmap.supervised[0, 1:].any()
    assert amodal.supervised[0, 0].any()
    assert amodal.supervised[1].any(dim=(1, 2)).all()
    points = _record(batch, "points", PointBatch)
    assert points.points.shape[:2] == (2, 3) and not points.valid[0, 1:].any()
    assert points.links.shape == (*points.valid.shape[:2], points.valid.shape[2] - 1)
    with pytest.raises(ValueError, match="series slots"):
        Collate(defn, "train")([replace(one, series_present=one.series_present[:0])])


def test_collate_mixes_empty_and_full_charts() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.collate import KeypointBatch

    defn = loading(fields=FIELDS)
    full = defn.prepare(chart(), split="train")
    empty = defn.prepare(empty_chart(), split="train")
    batch = Collate(defn, "train")([empty, full])
    present = _record(batch, "series_present", torch.Tensor)
    assert present.shape == (2, len(full.series_present))
    assert not present[0].any()
    assert not _dense(batch, "amodal", 1).supervised[0].any()
    assert not _record(batch, "keypoints", KeypointBatch).present[0].any()


def test_dense_fields_keep_their_layout_dtype_and_zeros() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate

    defn = loading(fields=FIELDS, options={"distance": {"strides": [1, 4]}})
    items = [
        defn.prepare(chart(index=i, size=size), split="train")
        for i, size in enumerate(SIZES[:2])
    ]
    batch = Collate(defn, "train")(items)
    _, _, h, w = batch.image.shape
    s = len(_record(batch, "series_present", torch.Tensor)[0])
    expected = {
        "binary": ((2, h, w), torch.bool),
        "instance": ((2, h, w), torch.int64),
        "coverage": ((2, s, h, w), torch.float32),
        "amodal": ((2, s, h, w), torch.bool),
        "distance": ((2, h, w), torch.float32),
        "offset": ((2, h, w, 2), torch.float32),
        "affinity": ((2, h, w, 2), torch.bool),
        "landmark_heatmap": ((2, s, 4, h, w), torch.float32),
    }
    for name, (shape, dtype) in expected.items():
        field = _dense(batch, name, 1)
        assert field.target.shape == field.supervised.shape == shape, name
        assert field.target.dtype == dtype, name
        assert field.supervised.dtype == torch.bool, name
        assert not field.target[~field.supervised].any(), name
        for row, item in enumerate(items):
            source = item.maps[name][1]
            region = tuple(slice(size) for size in source.target.shape)
            supervised = torch.from_numpy(source.supervised)
            assert torch.equal(field.supervised[row][region], supervised), name
            assert int(field.supervised[row].sum()) == int(supervised.sum()), name
            kept = np.where(source.supervised, source.target, 0)
            np.testing.assert_array_equal(field.target[row][region].numpy(), kept, name)
    distance = _dense(batch, "distance", 4)
    assert distance.target.shape == (2, h // 4, w // 4)
    assert torch.isfinite(distance.target).all()
    assert np.isinf(items[0].maps["distance"][1].target).any()


def test_dense_supervision_stays_in_valid_blocks() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate

    dense = [name for name in FIELDS if name in DENSE]
    defn = loading(
        fields=dense,
        geometry={"mode": "letterbox"},
        options={name: {"strides": [4]} for name in dense},
    )
    batch = Collate(defn, "train")(
        [
            defn.prepare(chart(index=i, size=size), split="train")
            for i, size in enumerate(SIZES[:2])
        ]
    )
    pooled = torch.nn.functional.max_pool2d(batch.valid[:, None].float(), 4)
    blocks = pooled[:, 0].bool()
    assert not blocks.all()
    for name in dense:
        supervised = _dense(batch, name, 4).supervised
        if name in SERIES_MAPS:
            cells = supervised.flatten(1, -3).any(1)
        else:
            cells = supervised.any(-1) if supervised.ndim == 4 else supervised
        assert cells.shape == blocks.shape, name
        assert cells[blocks].any() and not cells[~blocks].any(), name


def test_collate_copies_arrays_shared_with_the_chart() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate

    sample = chart()
    defn = loading(fields=["coverage"])
    item = defn.prepare(sample, split="train")
    coverage = item.maps["coverage"][1].target
    assert np.shares_memory(item.image, sample.image)
    assert np.shares_memory(coverage, sample.maps["coverage"])
    batch = Collate(defn, "train")([item])
    for tensor in _tensors(batch):
        for array in (sample.image, sample.maps["coverage"]):
            assert not np.shares_memory(tensor.numpy(), array)


def test_boxes_pad_with_absent_entries() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.collate import BoxBatch

    defn = loading(fields=["boxes"])
    items = [
        defn.prepare(
            chart("space.presentation=sparkline", size=(512, 112)), split="train"
        ),
        defn.prepare(chart("space.drawing.legend_rate=1.0"), split="train"),
    ]
    boxes = _record(Collate(defn, "train")(items), "boxes", BoxBatch)
    records = [item.boxes for item in items if item.boxes is not None]
    assert len(records) == 2
    counts = [len(record.labels) for record in records]
    assert counts[0] != counts[1]
    assert boxes.boxes.shape[1] == max(counts)
    for row, (record, count) in enumerate(zip(records, counts, strict=True)):
        assert boxes.present[row, :count].tolist() == record.present.tolist()
        assert not boxes.present[row, count:].any()
        assert not boxes.in_frame[row, count:].any()
        assert boxes.labels[row, :count].tolist() == record.labels.tolist()
        assert boxes.series[row, :count].tolist() == record.series.tolist()
        assert (boxes.labels[row, count:] == -1).all()
        assert (boxes.series[row, count:] == -1).all()
        assert not boxes.boxes[row, count:].any()


def test_canvas_frame_uses_the_padded_canvas() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.collate import KeypointBatch

    defn = loading(fields=["keypoints"], options={"keypoints": {"frame": "canvas"}})
    items = [
        defn.prepare(chart(index=i, size=size), split="train")
        for i, size in enumerate(SIZES)
    ]
    batch = Collate(defn, "train")(items)
    _, _, h, w = batch.image.shape
    assert (w, h) not in SIZES
    keypoints = _record(batch, "keypoints", KeypointBatch)
    assert keypoints.keypoints.dtype == torch.float64
    scale = torch.tensor([w, h], dtype=torch.float64)
    for row, item in enumerate(items):
        assert item.keypoints is not None
        count = len(item.keypoints.keypoints)
        pixels = torch.from_numpy(item.keypoints.keypoints)
        torch.testing.assert_close(
            keypoints.keypoints[row, :count] * scale, pixels, rtol=0, atol=1e-9
        )
        assert keypoints.present[row, :count].all()
        assert not keypoints.present[row, count:].any()
        assert keypoints.kind[row, :count].tolist() == item.keypoints.kind.tolist()
        assert (keypoints.series[row, count:] == -1).all()


def test_canvas_frame_scales_points_and_boxes() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.collate import BoxBatch, PointBatch

    canvas = {"frame": "canvas"}
    defn = loading(
        fields=["points", "boxes"], options={"points": canvas, "boxes": canvas}
    )
    items = [
        defn.prepare(
            chart("space.drawing.legend_rate=1.0", index=i, size=size), split="train"
        )
        for i, size in enumerate(SIZES)
    ]
    batch = Collate(defn, "train")(items)
    scale = torch.tensor(
        [batch.image.shape[3], batch.image.shape[2]], dtype=torch.float64
    )
    points = _record(batch, "points", PointBatch)
    boxes = _record(batch, "boxes", BoxBatch)
    for row, item in enumerate(items):
        assert item.points is not None and item.boxes is not None
        assert len(item.boxes.boxes) > 0
        series, count = item.points.valid.shape
        torch.testing.assert_close(
            points.points[row, :series, :count] * scale,
            torch.from_numpy(
                np.where(item.points.valid[..., None], item.points.points, 0.0)
            ),
            rtol=0,
            atol=1e-9,
        )
        torch.testing.assert_close(
            boxes.boxes[row, : len(item.boxes.boxes)] * scale.repeat(2),
            torch.from_numpy(item.boxes.boxes),
            rtol=0,
            atol=1e-9,
        )


def test_points_without_links_batch_an_empty_link_axis() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.collate import PointBatch

    defn = loading(fields=["points"], options={"points": {"links": False}})
    items = [defn.prepare(chart(index=i), split="train") for i in range(2)]
    points = _record(Collate(defn, "train")(items), "points", PointBatch)
    assert points.links.shape == (2, points.points.shape[1], 0)


def test_missing_field_names_the_split() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate

    defn = loading(fields=["binary"])
    batch = Collate(defn, "train")([defn.prepare(chart(), split="train")])
    message = re.escape(
        "The train split does not load 'boxes'. Its batch holds binary, series_present"
    )
    for held in (batch, batch.to("cpu"), pickle.loads(pickle.dumps(batch))):
        with pytest.raises(KeyError, match=message):
            _ = held.fields["boxes"]
    predict = Collate(defn, "predict")([defn.prepare(chart(), split="predict")])
    with pytest.raises(KeyError, match="predict split does not load 'binary'"):
        _ = predict.fields["binary"]


def test_collate_names_a_chart_without_a_plot_area() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate

    defn = loading(fields=["plot_box"])
    item = defn.prepare(chart(), split="train")
    message = f"Cannot collate chart {item.source.sample_id!r}: plot_box needs"
    with pytest.raises(ValueError, match=re.escape(message)):
        Collate(defn, "train")([item, replace(item, plot_box=None)])


def _mixed_batch(
    fields: list[str] | None = None, options: dict[str, dict[str, object]] | None = None
) -> tuple[Batch, list[Item]]:
    """Collate charts of three sizes, with the series axis padded for some.

    Returns:
        The training batch and the items that it holds.
    """
    from synth_plot.torch import Collate

    defn = loading(
        fields=fields or ["instance", "amodal", "distance", *FIELDS[8:]],
        options=options
        or {
            "instance": {"strides": [1, 4]},
            "distance": {"strides": [1, 4]},
            "amodal": {"strides": [1, 4]},
        },
    )
    items = [
        defn.prepare(chart(index=i, size=size), split="train")
        for i, size in enumerate(SIZES)
    ]
    return Collate(defn, "train")(items), items


def test_batch_index_and_slice_are_views() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Batch
    from synth_plot.torch.collate import BatchFields, Chart, KeypointBatch

    batch, items = _mixed_batch()
    chart1 = batch[1]
    assert isinstance(chart1, Chart)
    full = _dense(batch, "amodal", 4)
    assert chart1.image.data_ptr() == batch.image[1].data_ptr()
    assert chart1.valid.data_ptr() == batch.valid[1].data_ptr()
    amodal = chart1.fields["amodal"]
    assert isinstance(amodal, dict)
    assert amodal[4].target.data_ptr() == full.target[1].data_ptr()
    assert amodal[4].supervised.data_ptr() == full.supervised[1].data_ptr()
    assert amodal[4].target.shape == full.target.shape[1:]
    assert chart1.transform == items[1].transform and chart1.source == items[1].source
    keypoints = chart1.fields["keypoints"]
    assert isinstance(keypoints, KeypointBatch)
    whole = _record(batch, "keypoints", KeypointBatch)
    assert keypoints.keypoints.data_ptr() == whole.keypoints[1].data_ptr()
    coordinates = _record(batch, "coordinates", list)
    assert chart1.fields["coordinates"] is coordinates[1]
    present = chart1.fields["series_present"]
    assert isinstance(present, torch.Tensor)
    assert present.data_ptr() == (
        _record(batch, "series_present", torch.Tensor)[1].data_ptr()
    )
    plot_box = chart1.fields["plot_box"]
    assert isinstance(plot_box, torch.Tensor) and plot_box.shape == (4,)
    assert batch[-1].source == items[2].source
    with pytest.raises(IndexError):
        _ = batch[3]
    part = batch[1:3]
    assert isinstance(part, Batch) and len(part) == 2
    assert isinstance(part.fields, BatchFields) and part.fields.split == "train"
    assert part.image.data_ptr() == batch.image[1].data_ptr()
    assert part.source == batch.source[1:3] and part.transform == batch.transform[1:3]
    assert _record(part, "coordinates", list) == coordinates[1:3]
    assert _dense(part, "amodal", 1).target.data_ptr() == (
        _dense(batch, "amodal", 1).target[1].data_ptr()
    )
    assert list(part.fields) == list(batch.fields)
    assert len(batch[0:0]) == 0
    for view in (batch[1].fields, part.fields):
        with pytest.raises(KeyError, match="train split does not load 'binary'"):
            _ = view["binary"]


def test_series_view_gathers_one_series() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch.collate import PointBatch

    batch, _ = _mixed_batch()
    present = _record(batch, "series_present", torch.Tensor)
    points = _record(batch, "points", PointBatch)
    for row in range(len(batch)):
        views = batch[row].series
        slots = [int(slot) for slot in present[row].nonzero().flatten()]
        assert [view.slot for view in views] == slots and slots
        for series in views:
            row_points = series.fields["points"]
            assert isinstance(row_points, PointBatch)
            assert torch.equal(row_points.points, points.points[row, series.slot])
            assert torch.equal(row_points.valid, points.valid[row, series.slot])
            assert torch.equal(row_points.links, points.links[row, series.slot])
            for name in ("amodal", "distance", "instance"):
                assert (name in series.fields) == (name in SERIES_MAPS)
            for stride in (1, 4):
                amodal = series.fields["amodal"]
                assert isinstance(amodal, dict)
                whole = _dense(batch, "amodal", stride)
                assert amodal[stride].target.data_ptr() == (
                    whole.target[row, series.slot].data_ptr()
                )
                assert amodal[stride].target.shape == whole.target.shape[2:]
            assert (series.keypoints is not None) and (
                series.keypoints.series == series.slot
            ).all()
            assert series.keypoints.present.all()
            inst = _dense(batch, "instance", 1).target[row]
            amodal1 = series.fields["amodal"]
            assert isinstance(amodal1, dict)
            drawn = inst == series.slot + 1
            assert drawn.any() and not (drawn & ~amodal1[1].target).any()


def test_series_view_skips_padded_slots_and_absent_fields() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate

    defn = loading(fields=["amodal"])
    one, three = (
        defn.prepare(chart(f"space.instances=[{count},{count}]"), split="train")
        for count in (1, 3)
    )
    batch = Collate(defn, "train")([one, three])
    assert [view.slot for view in batch[0].series] == [0]
    assert [view.slot for view in batch[1].series] == [0, 1, 2]
    view = batch[1].series[2]
    assert set(view.fields) == {"amodal"} and view.keypoints is None
    empty = Collate(defn, "train")([defn.prepare(empty_chart(), split="train")])
    assert empty[0].series == ()
    predict_defn = loading(fields=["binary"])
    predict = Collate(predict_defn, "predict")(
        [predict_defn.prepare(chart(), split="predict")]
    )
    with pytest.raises(KeyError, match="predict split does not load 'series_present'"):
        _ = predict[0].series
    assert torch.equal(predict[0].image, predict.image[0])


def _assert_dense_crop(
    batch: Batch, crop: Chart, row: int, size: tuple[int, int]
) -> None:
    """Check each dense field of a cropped chart against the batch row."""
    import torch

    for stride in (1, 4):
        cells = (-(-size[0] // stride), -(-size[1] // stride))
        for name in DENSE_CROPPED:
            field = crop.fields[name]
            assert isinstance(field, dict)
            whole = _dense(batch, name, stride)
            tail = field[stride].target.shape
            axes = (-2, -1) if name in SERIES_MAPS else (0, 1)
            assert tuple(tail[axis] for axis in axes) == cells, name
            assert field[stride].supervised.shape == tail, name
            if name in SERIES_MAPS:
                expected = whole.target[row][..., : cells[0], : cells[1]]
            else:
                expected = whole.target[row][: cells[0], : cells[1]]
            assert torch.equal(field[stride].target, expected), name


def test_unpadded_crops_to_the_chart() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch.collate import BatchFields, KeypointBatch

    batch, items = _mixed_batch(
        fields=[*FIELDS, "centerline"],
        options={
            "instance": {"strides": [1, 4]},
            "offset": {"strides": [1, 4]},
            "distance": {"strides": [1, 4]},
            "amodal": {"strides": [1, 4]},
            "landmark_heatmap": {"strides": [1, 4]},
            "centerline": {"strides": [1, 4]},
        },
    )
    _, _, h, w = batch.image.shape
    assert any(item.valid.shape != (h, w) for item in items)
    for row, item in enumerate(items):
        crop = batch[row].unpadded()
        height, width = item.valid.shape
        assert crop.transform.warp.size == (width, height)
        assert crop.image.shape == (3, height, width)
        assert crop.valid.shape == (height, width)
        assert torch.equal(crop.valid, torch.from_numpy(item.valid))
        assert crop.image.data_ptr() == batch.image[row].data_ptr()
        assert isinstance(crop.fields, BatchFields) and crop.fields.split == "train"
        assert list(crop.fields) == list(batch.fields)
        _assert_dense_crop(batch, crop, row, (height, width))
        keypoints = crop.fields["keypoints"]
        assert isinstance(keypoints, KeypointBatch)
        assert torch.equal(
            keypoints.keypoints,
            _record(batch, "keypoints", KeypointBatch).keypoints[row],
        )
        present = crop.fields["series_present"]
        assert isinstance(present, torch.Tensor)
        assert torch.equal(present, _record(batch, "series_present", torch.Tensor)[row])
    series = batch[0].unpadded().series[0]
    amodal = series.fields["amodal"]
    assert isinstance(amodal, dict)
    assert amodal[4].target.shape == (
        -(-items[0].valid.shape[0] // 4),
        -(-items[0].valid.shape[1] // 4),
    )


def test_chart_source_identifies_the_chart() -> None:
    pytest.importorskip("torch")
    batch, items = _mixed_batch()
    for row, item in enumerate(items):
        chart_row = batch[row]
        assert chart_row.source == item.source
        assert chart_row.source.sample_id == item.source.sample_id
        assert chart_row.unpadded().source == item.source
        assert chart_row.unpadded().transform == item.transform


def test_batch_moves_and_pins(monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Callable

    torch = pytest.importorskip("torch")
    from torch.utils.data._utils.pin_memory import pin_memory

    from synth_plot.torch import Batch, Collate

    pin: Callable[[object], object] = pin_memory

    defn = loading(fields=FIELDS)
    batch = Collate(defn, "train")([defn.prepare(chart(), split="train")])
    moved = batch.to("cpu", non_blocking=True)
    assert isinstance(moved, Batch) and len(moved) == 1
    assert (moved.split, moved.transform, moved.source) == (
        batch.split,
        batch.transform,
        batch.source,
    )
    assert list(moved.fields) == list(batch.fields)
    tensors = _tensors(batch)
    assert len(tensors) == len(_tensors(moved))
    for before, after in zip(tensors, _tensors(moved), strict=True):
        assert after.device.type == "cpu" and torch.equal(before, after)
    if torch.cuda.is_available():
        assert all(tensor.is_pinned() for tensor in _tensors(batch.pin_memory()))
        assert all(tensor.is_cuda for tensor in _tensors(batch.to("cuda")))
    pinned: list[object] = []

    def remember(tensor: object) -> object:
        pinned.append(tensor)
        return tensor

    monkeypatch.setattr(torch.Tensor, "pin_memory", remember)
    result = pin(batch)
    assert isinstance(result, Batch)
    assert [id(tensor) for tensor in pinned] == [id(tensor) for tensor in tensors]
    assert [id(tensor) for tensor in _tensors(result)] == [id(t) for t in tensors]


def test_collate_runs_in_a_spawned_worker() -> None:
    from typing import cast

    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader, Dataset

    from synth_plot.config import load_config
    from synth_plot.loading import Item, Prepared
    from synth_plot.torch import Collate, EpochSampler

    config = load_config(settings=("space.sizes=[[192,128]]", "space.quality=[]"))
    charts = synth_plot.Dataset.online(config.generator(seed="torch"), 3)
    defn = loading(fields=["binary", "keypoints", "boxes"])
    data = Prepared(defn, charts, "train")
    collate = Collate(defn, "train")
    sampler = EpochSampler(data, seed="torch", training=False)
    # PyTorch types DataLoader by the Dataset class, not the map-style protocol.
    loader = DataLoader(
        cast(Dataset[Item], data),
        batch_size=3,
        sampler=sampler,
        num_workers=1,
        multiprocessing_context="spawn",
        collate_fn=collate,
    )
    batches: list[Batch] = list(loader)
    (spawned,) = batches
    local = collate([data[index] for index in range(3)])
    assert spawned.source == local.source and spawned.transform == local.transform
    for left, right in zip(_tensors(spawned), _tensors(local), strict=True):
        assert torch.equal(left, right)
    with pytest.raises(KeyError, match="train split does not load 'points'"):
        _ = spawned.fields["points"]


def test_epoch_sampler_partitions_training_and_freezes_evaluation() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import EpochSampler

    first = EpochSampler(range(17), seed="training", rank=0, num_replicas=2)
    second = EpochSampler(range(17), seed="training", rank=1, num_replicas=2)
    before = list(first)
    assert len(before) == len(second) == 9
    assert set(before) | set(second) == set(range(17))
    assert len(set(before).intersection(second)) == 1
    first.set_epoch(5)
    assert list(first) != before
    replica = EpochSampler(range(17), seed="training", rank=0, num_replicas=2)
    replica.set_epoch(5)
    assert list(first) == list(replica)
    evaluation = EpochSampler(range(17), seed="evaluation", training=False)
    evaluation.set_epoch(5)
    assert list(evaluation) == list(range(17))


def test_distributed_training_and_evaluation_batch_counts() -> None:
    """Keep training batches equal and evaluation indices unique."""
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader, TensorDataset

    from synth_plot.torch import EpochSampler

    source = range(5)
    data = TensorDataset(torch.arange(len(source)))
    for drop, length in ((False, 3), (True, 2)):
        samplers = [
            EpochSampler(
                source, seed="ranks", rank=rank, num_replicas=2, drop_last=drop
            )
            for rank in range(2)
        ]
        assert [len(sampler) for sampler in samplers] == [length, length]
        assert [
            len(list(DataLoader(data, sampler=sampler, batch_size=2)))
            for sampler in samplers
        ] == [(length + 1) // 2] * 2
    parts = [
        list(
            EpochSampler(
                source, seed="ranks", rank=rank, num_replicas=7, training=False
            )
        )
        for rank in range(7)
    ]
    assert sorted(index for part in parts for index in part) == list(source)
    with pytest.raises(ValueError, match="each sample exactly once"):
        EpochSampler(source, seed="ranks", training=False, drop_last=True)
    assert not list(EpochSampler([], seed="ranks", rank=1, num_replicas=2))
