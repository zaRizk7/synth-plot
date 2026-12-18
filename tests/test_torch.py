"""Check PyTorch collation, field batches, and distributed epoch sampling."""

from __future__ import annotations

import math
import pickle
import re
import sys
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from loading_support import chart, empty_chart, loading
from msgspec.msgpack import encode as encode_msgpack
from msgspec.structs import replace

import synth_plot
from synth_plot.loading.definition import INK_FIELDS, PATH_FIELDS, SERIES_MAPS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    import torch

    from synth_plot.loading import Loading
    from synth_plot.loading.frames import FrameContext
    from synth_plot.loading.records import FieldMap, Item
    from synth_plot.sample.records import Sample
    from synth_plot.torch import Batch, BoxCoding
    from synth_plot.torch.batch import Chart, FieldTensor
    from synth_plot.torch.loader import Loader
    from synth_plot.torch.types import BatchKeys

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


def _one(batch: Batch, name: str) -> FieldTensor:
    """Return one dense field of a batch whose `strides` is an integer.

    Returns:
        The padded target, supervision, and stride.
    """
    from synth_plot.torch.batch import FieldTensor

    field = batch.fields[name]
    assert isinstance(field, FieldTensor)
    return field


def _level_one(item: Item, name: str) -> FieldMap:
    """Return an item's dense field at stride 1, whether it holds one level or a table.

    Returns:
        The field's `target` and `valid` at stride 1.
    """
    from synth_plot.loading.records import FieldMap

    value = item.maps[name]
    return value if isinstance(value, FieldMap) else value[1]


def _record[T](batch: Batch, name: str, kind: type[T]) -> T:
    """Return one field of a batch that is not dense.

    Returns:
        The field, checked to be of `kind`.
    """
    field = batch.fields[name]
    assert isinstance(field, kind)
    return field


def _online(
    count: int, *settings: str, split: str = "train"
) -> synth_plot.Dataset[Sample]:
    """Build a small online dataset of one split, without quality tiers.

    Returns:
        `count` charts of 192 by 128 pixels unless `settings` change the sizes.
    """
    config = synth_plot.load_config(
        settings=("space.sizes=[[192,128]]", "space.quality=[]", *settings)
    )
    return synth_plot.Dataset.online(config, count, split=split)


def _sized(choose: str) -> Loading:
    """Letterbox binary masks into two sizes chosen by one rule.

    Returns:
        A definition with the sizes 128 by 128 and 160 by 96.
    """
    sizes = [{"width": 128, "height": 128}, {"width": 160, "height": 96}]
    geometry = {"mode": "letterbox", "size": sizes, "choose": choose}
    return loading(fields=["binary"], geometry=geometry)


def _keys(loader: Loader, epoch: int = 0) -> list[BatchKeys]:
    """List the chart and size keys of one epoch without preparing any chart.

    Returns:
        Each batch's chart indices and size indices.
    """
    loader.set_epoch(epoch)
    return list(loader.batch_sampler)


def _tensors(batch: Batch) -> list[torch.Tensor]:
    """List every tensor of a batch in a fixed order.

    Returns:
        The image, `valid`, distinct mask flags, and each field's tensors.
    """
    import torch

    from synth_plot.torch.batch import FieldTensor

    found = [batch.image, batch.valid]
    flags = {
        id(flag): flag
        for levels in batch.mask_instance_valid.values()
        for flag in levels.values()
    }
    found.extend(flags.values())
    for value in batch.fields.values():
        if isinstance(value, torch.Tensor):
            found.append(value)
        elif isinstance(value, FieldTensor):
            found.extend((value.target, value.valid))
        elif isinstance(value, dict):
            for field in value.values():
                found.extend((field.target, field.valid))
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


def test_loader_names_the_missing_torch_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hide torch in this process, as an environment without the extra has it."""
    monkeypatch.setitem(sys.modules, "torch", None)
    for name in [name for name in sys.modules if name.startswith("synth_plot.torch")]:
        monkeypatch.delitem(sys.modules, name)
    data = synth_plot.Dataset.online(synth_plot.Generator("extra"), 1)
    with pytest.raises(ImportError, match=r"synth-plot\[torch\]"):
        loading().loader(data, batch_size=1)


def test_root_package_does_not_reexport_torch_names() -> None:
    """Import the PyTorch names from synth_plot.torch, with or without torch."""
    for name in ("Batch", "TorchDataset", "collate"):
        assert not hasattr(synth_plot, name)


def test_torch_package_drops_the_old_collation() -> None:
    pytest.importorskip("torch")
    import synth_plot.torch as adapter

    for name in ("TorchDataset", "collate_targets", "TargetBatch", "collate"):
        assert not hasattr(adapter, name)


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
    assert not line.valid.any(1)[~blocks.bool()].any()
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


def test_batched_scalar_stride_gives_one_level() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import FieldTensor

    names = ["binary", "amodal", "distance"]
    defn = loading(fields=names, options={name: {"strides": 4} for name in names})
    items = [
        defn.prepare(chart(index=i, size=size), split="train")
        for i, size in enumerate(SIZES)
    ]
    batch = Collate(defn, "train")(items)
    _, _, h, w = batch.image.shape
    for name in names:
        field = _one(batch, name)
        assert field.stride == 4
        assert field.target.shape[-2:] == field.valid.shape[-2:] == (h // 4, w // 4)
    series = batch[0].series[0]
    assert isinstance(series.fields["amodal"], FieldTensor)
    crop = batch[0].unpadded()
    height, width = items[0].valid.shape
    cropped = crop.fields["binary"]
    assert isinstance(cropped, FieldTensor) and cropped.stride == 4
    assert cropped.target.shape == (-(-height // 4), -(-width // 4))
    assert cropped.target.data_ptr() == _one(batch, "binary").target[0].data_ptr()
    assert isinstance(batch[1:3].fields["binary"], FieldTensor)
    moved = _one(batch.to("cpu"), "binary")
    assert moved.stride == 4 and torch.equal(moved.target, _one(batch, "binary").target)


def test_batched_array_strides_give_a_stride_table() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate

    sample = chart(size=(160, 100))
    for strides in ([1, 8], [4], [8, 1]):
        defn = loading(
            fields=["binary", "centerline"],
            options={name: {"strides": strides} for name in ("binary", "centerline")},
        )
        batch = Collate(defn, "train")([defn.prepare(sample, split="train")])
        _, _, h, w = batch.image.shape
        for name in ("binary", "centerline"):
            field = batch.fields[name]
            assert isinstance(field, dict) and list(field) == strides
            for stride, level in field.items():
                assert level.stride == stride
                assert level.target.shape[-2:] == (-(-h // stride), -(-w // stride))
            crop = batch[0].unpadded().fields[name]
            assert isinstance(crop, dict) and list(crop) == strides


def test_scalar_and_array_strides_round_the_canvas_alike() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate

    sample = chart(size=(160, 100))
    for strides in (24, [24]):
        defn = loading(
            fields=["binary"],
            geometry={"pad_multiple": 32},
            options={"binary": {"strides": strides}},
        )
        batch = Collate(defn, "train")([defn.prepare(sample, split="train")])
        assert batch.image.shape[-2:] == (192, 192)


def test_loader_batches_follow_the_stride_type() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch.batch import FieldTensor

    data = _online(2)
    scalar = loading(fields=["binary"], options={"binary": {"strides": 1}})
    table = loading(fields=["binary"], options={"binary": {"strides": [1]}})
    one = next(iter(scalar.loader(data, batch_size=2)))
    both = next(iter(table.loader(data, batch_size=2)))
    assert isinstance(one.fields["binary"], FieldTensor)
    level = both.fields["binary"]
    assert isinstance(level, dict) and list(level) == [1]
    assert level[1].target.shape == one.fields["binary"].target.shape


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
    message = (
        f"Cannot collate chart {items[0].source.sample_id!r}: it was prepared "
        "for the predict split, not the train split"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        Collate(defn, "train")(items)
    with pytest.raises(ValueError, match="empty batch"):
        Collate(defn, "predict")([])


def test_series_axis_pads_to_the_batch_maximum() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import PointBatch

    defn = loading(fields=["amodal", "landmark_heatmap", "points"])
    one, three = (
        defn.prepare(chart(f"space.instances=[{count},{count}]"), split="train")
        for count in (1, 3)
    )
    batch = Collate(defn, "train")([one, three])
    present = _record(batch, "series_present", torch.Tensor)
    assert present.tolist() == [[True, False, False], [True, True, True]]
    amodal = _one(batch, "amodal")
    heatmap = _one(batch, "landmark_heatmap")
    assert amodal.target.shape[:2] == (2, 3)
    assert heatmap.target.shape[:3] == (2, 3, 4)
    assert not amodal.valid[0, 1:].any() and not heatmap.valid[0, 1:].any()
    assert amodal.valid[0, 0].any()
    assert amodal.valid[1].any(dim=(1, 2)).all()
    points = _record(batch, "points", PointBatch)
    assert points.points.shape[:2] == (2, 3) and not points.valid[0, 1:].any()
    assert points.links.shape == (*points.valid.shape[:2], points.valid.shape[2] - 1)
    with pytest.raises(ValueError, match="series slots"):
        Collate(defn, "train")([replace(one, series_present=one.series_present[:0])])


def test_collate_mixes_empty_and_full_charts() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import KeypointBatch

    defn = loading(fields=FIELDS)
    full = defn.prepare(chart(), split="train")
    empty = defn.prepare(empty_chart(), split="train")
    batch = Collate(defn, "train")([empty, full])
    present = _record(batch, "series_present", torch.Tensor)
    assert present.shape == (2, len(full.series_present))
    assert not present[0].any()
    assert not _one(batch, "amodal").valid[0].any()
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
        field = _dense(batch, name, 1) if name == "distance" else _one(batch, name)
        assert field.target.shape == field.valid.shape == shape, name
        assert field.stride == 1, name
        assert field.target.dtype == dtype, name
        assert field.valid.dtype == torch.bool, name
        assert not field.target[~field.valid].any(), name
        for row, item in enumerate(items):
            source = _level_one(item, name)
            region = tuple(slice(size) for size in source.target.shape)
            supervised = torch.from_numpy(source.valid)
            assert torch.equal(field.valid[row][region], supervised), name
            assert int(field.valid[row].sum()) == int(supervised.sum()), name
            kept = np.where(source.valid, source.target, 0)
            np.testing.assert_array_equal(field.target[row][region].numpy(), kept, name)
    assert np.isinf(_level_one(items[0], "distance").target).any()
    distance = _dense(batch, "distance", 4)
    assert distance.target.shape == (2, h // 4, w // 4)
    assert torch.isfinite(distance.target).all()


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
        supervised = _dense(batch, name, 4).valid
        if name in SERIES_MAPS:
            cells = supervised.flatten(1, -3).any(1)
        else:
            cells = supervised.any(-1) if supervised.ndim == 4 else supervised
        assert cells.shape == blocks.shape, name
        assert cells[blocks].any() and not cells[~blocks].any(), name


def test_collate_copies_arrays_shared_with_the_chart() -> None:
    pytest.importorskip("torch")
    from synth_plot.loading.records import FieldMap
    from synth_plot.torch import Collate

    sample = chart()
    defn = loading(fields=["coverage"])
    item = defn.prepare(sample, split="train")
    field = item.maps["coverage"]
    assert isinstance(field, FieldMap)
    coverage = field.target
    assert np.shares_memory(item.image, sample.image)
    assert np.shares_memory(coverage, sample.maps["coverage"])
    batch = Collate(defn, "train")([item])
    for tensor in _tensors(batch):
        for array in (sample.image, sample.maps["coverage"]):
            assert not np.shares_memory(tensor.numpy(), array)


def test_boxes_pad_with_absent_entries() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import BoxBatch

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
    from synth_plot.torch.batch import KeypointBatch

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
    from synth_plot.torch.batch import BoxBatch, PointBatch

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
    from synth_plot.torch.batch import PointBatch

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


def _encoding(name: str, value: object) -> Callable[..., dict[str, object]]:
    """Return a stand-in for `Loading.encode` that swaps one encoded field."""
    from synth_plot.loading import Loading

    real = Loading.encode

    def encode(
        self: Loading, item: Item, *, split: str, canvas: tuple[int, int] | None
    ) -> dict[str, object]:
        return {**real(self, item, split=split, canvas=canvas), name: value}

    return encode


def test_wrong_record_types_name_the_field(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    from synth_plot.loading import Loading
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import BatchFields

    defn = loading(fields=["keypoints", "points", "boxes"])
    item = defn.prepare(chart(), split="train")
    expected = {
        "keypoints": "KeypointRecord",
        "points": "PointRecord",
        "boxes": "BoxRecord",
    }
    for name, kind in expected.items():
        with monkeypatch.context() as patch:
            patch.setattr(Loading, "encode", _encoding(name, np.zeros(2)))
            with pytest.raises(TypeError, match=f"{name} is ndarray, not {kind}"):
                Collate(defn, "train")([item])
    batch = Collate(defn, "train")([item])
    broken = replace(batch[0], fields=BatchFields("train", {"series_present": [1]}))
    with pytest.raises(TypeError, match="series_present is list, not Tensor"):
        _ = broken.series


def test_collate_names_a_chart_without_a_plot_area() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate

    defn = loading(fields=["plot_box"])
    item = defn.prepare(chart(), split="train")
    message = f"Cannot collate chart {item.source.sample_id!r}: plot_box: the chart"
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
    from synth_plot.torch.batch import BatchFields, Chart, KeypointBatch

    batch, items = _mixed_batch()
    chart1 = batch[1]
    assert isinstance(chart1, Chart)
    full = _dense(batch, "amodal", 4)
    assert chart1.image.data_ptr() == batch.image[1].data_ptr()
    assert chart1.valid.data_ptr() == batch.valid[1].data_ptr()
    amodal = chart1.fields["amodal"]
    assert isinstance(amodal, dict)
    assert amodal[4].target.data_ptr() == full.target[1].data_ptr()
    assert amodal[4].valid.data_ptr() == full.valid[1].data_ptr()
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
    from synth_plot.torch.batch import PointBatch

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
            assert field[stride].valid.shape == tail, name
            if name in SERIES_MAPS:
                expected = whole.target[row][..., : cells[0], : cells[1]]
            else:
                expected = whole.target[row][: cells[0], : cells[1]]
            assert torch.equal(field[stride].target, expected), name


def test_unpadded_crops_to_the_chart() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch.batch import BatchFields, KeypointBatch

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


def test_loader_trains_a_tiny_model() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot import Dataset, Loading, load_config

    config = load_config(settings=("space.sizes=[[192,128]]", "space.quality=[]"))
    data = Dataset.online(config, 6, split="train")
    defn = Loading.load(
        table={
            "fields": ["centerline", "boxes"],
            "geometry": {"mode": "letterbox", "size": {"width": 128, "height": 128}},
            "options": {
                "centerline": {"strides": [1, 4]},
                "boxes": {"format": "cxcywh", "frame": "image"},
            },
        }
    )
    batch = next(iter(defn.loader(data, batch_size=3)))
    line = batch.fields["centerline"][4]
    logits = torch.nn.Conv2d(3, 1, 4, stride=4)(batch.image.float() / 255)
    supervised = line.valid.any(1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[:, 0][supervised], line.target.any(1)[supervised].float()
    )
    assert torch.isfinite(loss)
    boxes = batch.fields["boxes"].boxes[batch.fields["boxes"].present]
    assert len(boxes) and bool(((boxes >= 0) & (boxes <= 1)).all())


def test_batch_sizes_are_shared_and_repeatable() -> None:
    from itertools import islice

    pytest.importorskip("torch")
    from synth_plot.loading.geometry import choose_size

    data = _online(16)
    defn = _sized("batch")
    loader = defn.loader(data, batch_size=2)
    first = _keys(loader)
    assert len(first) == len(loader) == 8
    draws = [{size_index for _, size_index in batch} for batch in first]
    assert all(len(sizes) == 1 for sizes in draws)
    assert set.union(*draws) == {0, 1}
    assert _keys(loader) == first
    assert _keys(defn.loader(data, batch_size=2)) == first
    assert [
        {size_index for _, size_index in batch} for batch in _keys(loader, 1)
    ] != draws
    assert _keys(defn.loader(data, batch_size=2, seed="other")) != first
    loader.set_epoch(0)
    for batch, keys in zip(islice(loader, 2), first, strict=False):
        size = defn.geometry.size[
            next(size_index for _, size_index in keys if size_index is not None)
        ]
        assert tuple(batch.image.shape[-2:]) == (size.height, size.width)
        assert [source.index for source in batch.source] == [i for i, _ in keys]
    chart_rule = _sized("chart")
    charts = chart_rule.loader(data, batch_size=2)
    assert {size_index for batch in _keys(charts) for _, size_index in batch} == {None}
    mixed = next(iter(charts))
    for transform, source in zip(mixed.transform, mixed.source, strict=True):
        own = choose_size(chart_rule.geometry, key=source.sample_id)
        size = chart_rule.geometry.size[own]
        assert transform.warp.size == (size.width, size.height)


def test_evaluation_uses_the_first_size_and_no_shuffle() -> None:
    pytest.importorskip("torch")
    data = _online(5, split="validation")
    defn = _sized("batch")
    loader = defn.loader(data, batch_size=2)
    expected = [[(0, 0), (1, 0)], [(2, 0), (3, 0)], [(4, 0)]]
    assert _keys(loader, 3) == expected and len(loader) == 3
    batch = next(iter(loader))
    assert tuple(batch.image.shape[-2:]) == (128, 128)
    assert batch.split == "validation"
    with pytest.raises(ValueError, match="each sample exactly once"):
        defn.loader(data, batch_size=2, drop_last=True)


def test_training_drops_the_last_partial_batch_on_request() -> None:
    pytest.importorskip("torch")
    data = _online(5)
    defn = loading(fields=["binary"])
    for drop, sizes in ((False, [2, 2, 1]), (True, [2, 2])):
        loader = defn.loader(data, batch_size=2, drop_last=drop)
        assert [len(batch) for batch in _keys(loader)] == sizes
        assert len(loader) == len(sizes)
    for drop, sizes in ((False, [2, 1]), (True, [2])):
        for rank in range(2):
            loader = defn.loader(
                data, batch_size=2, drop_last=drop, rank=rank, world_size=2
            )
            assert [len(batch) for batch in _keys(loader)] == sizes
    ahead = defn.loader(data, batch_size=2, workers=1, prefetch_factor=3)
    assert ahead.prefetch_factor == 3


def test_aspect_batches_stay_within_one_group_in_epoch_order() -> None:
    pytest.importorskip("torch")
    from synth_plot.loading.geometry import aspect_group
    from synth_plot.torch import EpochSampler

    data = _online(9, "space.sizes=[[192,128],[128,192],[200,120]]")
    defn = _sized("aspect")
    generator = data.source
    assert isinstance(generator, synth_plot.Generator)
    groups = [
        aspect_group(defn.geometry, generator.spec(index).content.size)
        for index in range(len(data))
    ]
    assert set(groups) == {0, 1}
    loader = defn.loader(data, batch_size=2)
    keys = _keys(loader, 2)
    assert len(keys) == len(loader)
    assert sorted(index for batch in keys for index, _ in batch) == list(range(9))
    order = EpochSampler(data, seed=data.identity)
    order.set_epoch(2)
    epoch = list(order)
    for batch in keys:
        assert {size_index for _, size_index in batch} == {groups[batch[0][0]]}
        assert all(groups[index] == size_index for index, size_index in batch)
    for group in (0, 1):
        mine = [
            index
            for batch in keys
            for index, size_index in batch
            if size_index == group
        ]
        assert mine == [index for index in epoch if groups[index] == group]
    first = next(iter(defn.loader(data, batch_size=2)))
    size = defn.geometry.size[groups[first.source[0].index]]
    assert tuple(first.image.shape[-2:]) == (size.height, size.width)


def test_aspect_batches_drop_and_deal_by_hand() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import EpochSampler, SizedBatchSampler

    defn = _sized("aspect")

    def sizes(index: int) -> tuple[int, int]:
        return (200, 100) if index < 4 else (90, 100)

    def batches(drop: bool, rank: int = 0, replicas: int = 1) -> list[list[int]]:
        order = EpochSampler(
            range(7), seed="hand", rank=rank, num_replicas=replicas, drop_last=drop
        )
        sampler = SizedBatchSampler(
            order,
            batch_size=2,
            loading=defn,
            split="train",
            seed="hand",
            drop_last=drop,
            source_size=sizes,
        )
        keys = list(sampler)
        assert len(keys) == len(sampler)
        for batch in keys:
            assert {size_index for _, size_index in batch} == {
                1 if batch[0][0] < 4 else 0
            }
        return [[index for index, _ in batch] for batch in keys]

    assert sorted(map(len, batches(False))) == [1, 2, 2, 2]
    assert sorted(map(len, batches(True))) == [2, 2, 2]
    assert [len(batches(False, rank, 2)) for rank in range(2)] == [2, 2]
    assert [len(batches(True, rank, 2)) for rank in range(2)] == [1, 1]
    order = EpochSampler(range(3), seed="hand")
    with pytest.raises(ValueError, match="source size"):
        list(
            SizedBatchSampler(
                order,
                batch_size=2,
                loading=defn,
                split="train",
                seed="s",
                drop_last=False,
            )
        )
    with pytest.raises(ValueError, match="positive integer"):
        SizedBatchSampler(
            order, batch_size=0, loading=defn, split="train", seed="s", drop_last=False
        )


def test_distributed_ranks_get_disjoint_charts() -> None:
    pytest.importorskip("torch")
    data = _online(6)
    defn = loading(fields=["binary"])
    parts = [
        _keys(defn.loader(data, batch_size=2, rank=rank, world_size=2))
        for rank in range(2)
    ]
    assert [len(part) for part in parts] == [2, 2]
    first, second = ({index for batch in part for index, _ in batch} for part in parts)
    assert not first & second and first | second == set(range(6))


def test_aspect_ranks_equal_batch_counts_cover_all_one_size_per_batch() -> None:
    pytest.importorskip("torch")
    data = _online(7, "space.sizes=[[192,128],[128,192]]")
    aspect = [
        _keys(_sized("aspect").loader(data, batch_size=2, rank=rank, world_size=2))
        for rank in range(2)
    ]
    assert len(aspect[0]) == len(aspect[1])
    seen = {index for part in aspect for batch in part for index, _ in batch}
    assert seen == set(range(7))
    assert all(
        len({size_index for _, size_index in batch}) == 1 for p in aspect for batch in p
    )


def test_loader_reads_rank_from_torch_distributed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    distributed = torch.distributed
    monkeypatch.setattr(distributed, "is_available", lambda: True)
    monkeypatch.setattr(distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(distributed, "get_world_size", lambda: 2)
    data = _online(6)
    loader = loading(fields=["binary"]).loader(data, batch_size=2)
    order = loader.batch_sampler.order
    assert (order.rank, order.num_replicas, order.seed) == (1, 2, data.identity)
    assert loader.pin_memory == torch.cuda.is_available()
    assert not loader.persistent_workers
    other = loading(fields=["binary"]).loader(data, batch_size=2, rank=0)
    assert (other.batch_sampler.order.rank, other.batch_sampler.order.num_replicas) == (
        0,
        2,
    )


def test_spawned_workers_match_in_process_batches() -> None:
    torch = pytest.importorskip("torch")
    data = _online(4)
    defn = loading(fields=["binary", "keypoints", "boxes"])
    local = list(defn.loader(data, batch_size=2))
    loader = defn.loader(data, batch_size=2, workers=2, multiprocessing_context="spawn")
    assert loader.persistent_workers
    spawned = list(loader)
    del loader
    assert len(spawned) == len(local) == 2
    for left, right in zip(spawned, local, strict=True):
        assert left.source == right.source and left.transform == right.transform
        for one, two in zip(_tensors(left), _tensors(right), strict=True):
            assert torch.equal(one, two)
    with pytest.raises(KeyError, match="train split does not load 'points'"):
        _ = spawned[0].fields["points"]


def test_describe_reports_fingerprints() -> None:
    pytest.importorskip("torch")
    data = _online(3)
    defn = loading(fields=["binary"])
    loader = defn.loader(data, batch_size=2)
    assert loader.describe() == {
        "loading": defn.fingerprint(),
        "dataset": data.identity,
        "split": "train",
        "count": 3,
        "synth_plot": synth_plot.__version__,
    }


def test_box_deltas_match_the_reference_parameterization() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import convert_boxes

    g = torch.tensor([[110.0, 60.0, 40.0, 20.0]])
    p = torch.tensor([[100.0, 50.0, 20.0, 10.0]])
    d = convert_boxes(g, "cxcywh", "dxdydwdh", reference=p)
    torch.testing.assert_close(d, torch.tensor([[0.5, 1.0, math.log(2), math.log(2)]]))
    torch.testing.assert_close(convert_boxes(d, "dxdydwdh", "cxcywh", reference=p), g)
    xyxy = convert_boxes(g, "cxcywh", "xyxy")
    torch.testing.assert_close(xyxy, torch.tensor([[90.0, 50.0, 130.0, 70.0]]))
    reference = convert_boxes(p, "cxcywh", "xyxy")  # (90, 45, 110, 55)
    torch.testing.assert_close(
        convert_boxes(xyxy, "xyxy", "dxdydwdh", reference=reference), d
    )
    torch.testing.assert_close(
        convert_boxes(d, "dxdydwdh", "xyxy", reference=reference), xyxy
    )


_BOX_LAYOUTS: tuple[BoxCoding, ...] = ("xyxy", "xywh", "cxcywh")


def _random_boxes() -> torch.Tensor:
    """Draw a `(2, 3, 4)` float64 batch of corner boxes with a positive size.

    Returns:
        The boxes as left, top, right, bottom.
    """
    import torch

    generator = torch.Generator().manual_seed(0)
    low = torch.rand(2, 3, 2, generator=generator, dtype=torch.float64) * 100
    return torch.cat((low, low + 1 + torch.rand(2, 3, 2, generator=generator)), -1)


@pytest.mark.parametrize("target", _BOX_LAYOUTS)
@pytest.mark.parametrize("source", _BOX_LAYOUTS)
def test_box_formats_round_trip(source: BoxCoding, target: BoxCoding) -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import convert_boxes

    boxes = _random_boxes()
    encoded = convert_boxes(boxes, "xyxy", source)
    converted = convert_boxes(encoded, source, target)
    assert converted.shape == (2, 3, 4)
    assert converted.dtype == torch.float64
    torch.testing.assert_close(convert_boxes(converted, target, "xyxy"), boxes)


@pytest.fixture(scope="module")
def loader_frames() -> Iterator[FrameContext]:
    """Render the chart's frames once for the module's loader encoding cases.

    The context holds frozen records and tuples, so a case cannot write to it.
    The fixture still checks that its encoding is unchanged when the module ends.

    Yields:
        The letterboxed chart's frames, outside a batch.
    """
    pytest.importorskip("torch")
    from loading_support import frame_context

    context = frame_context()
    before = encode_msgpack(context)
    yield context
    assert encode_msgpack(context) == before, "a case changed the shared frames"


@pytest.mark.parametrize("kind", _BOX_LAYOUTS)
def test_box_formats_match_the_loader_encoding(
    kind: BoxCoding, loader_frames: FrameContext
) -> None:
    pytest.importorskip("torch")
    from synth_plot.loading.definition import BoxOptions, option_of
    from synth_plot.loading.frames import encode_boxes
    from synth_plot.torch import convert_boxes

    boxes = _random_boxes()
    options = option_of(
        loading(options={"boxes": {"format": kind, "frame": "pixels"}}).options,
        "boxes",
        BoxOptions,
    )
    expected = encode_boxes(boxes.reshape(-1, 4).numpy(), options, loader_frames)
    got = convert_boxes(boxes, "xyxy", kind).reshape(-1, 4).numpy()
    np.testing.assert_allclose(got, expected, atol=1e-9)


def test_box_conversion_keeps_gradients_and_dtype() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import convert_boxes

    boxes = _random_boxes()
    grad = boxes.clone().requires_grad_()
    (gradient,) = torch.autograd.grad(convert_boxes(grad, "xyxy", "cxcywh").sum(), grad)
    assert gradient.shape == grad.shape
    assert convert_boxes(boxes.float(), "xywh", "xyxy").dtype == torch.float32


def test_box_deltas_need_one_valid_reference() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import convert_boxes

    boxes = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    ref = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    with pytest.raises(ValueError, match="needs a reference"):
        convert_boxes(boxes, "cxcywh", "dxdydwdh")
    with pytest.raises(ValueError, match="needs a reference"):
        convert_boxes(boxes, "dxdydwdh", "xyxy")
    with pytest.raises(ValueError, match="Only dxdydwdh takes"):
        convert_boxes(boxes, "xyxy", "cxcywh", reference=ref)
    with pytest.raises(ValueError, match="both sides"):
        convert_boxes(boxes, "dxdydwdh", "dxdydwdh", reference=ref)


@pytest.mark.parametrize(
    ("kind", "bad"),
    [
        pytest.param("cxcywh", [[1.0, 2.0, 0.0, 4.0]], id="zero-width"),
        pytest.param("cxcywh", [[1.0, 2.0, 3.0, -1.0]], id="negative-height"),
        pytest.param("xyxy", [[1.0, 2.0, 1.0, 4.0]], id="corners-without-width"),
    ],
)
def test_box_deltas_need_a_reference_with_positive_size(
    kind: BoxCoding, bad: list[list[float]]
) -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import convert_boxes

    boxes = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    with pytest.raises(ValueError, match="positive width"):
        convert_boxes(boxes, kind, "dxdydwdh", reference=torch.tensor(bad))


@pytest.mark.parametrize(
    ("side", "argument"),
    [pytest.param(0, "source", id="source"), pytest.param(1, "target", id="target")],
)
def test_unknown_box_formats_name_the_argument(side: int, argument: str) -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import convert_boxes

    boxes = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    unknown = cast("BoxCoding", "cxcy")
    pair: list[BoxCoding] = ["xyxy", "xyxy"]
    pair[side] = unknown
    message = f"Unknown box format 'cxcy' for {argument}. Use one of xyxy, xywh"
    with pytest.raises(ValueError, match=re.escape(message)):
        convert_boxes(boxes, pair[0], pair[1])


def test_box_deltas_broadcast_and_carry_gradients() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import convert_boxes

    boxes = torch.tensor([[[110.0, 60.0, 40.0, 20.0]] * 3] * 2, requires_grad=True)
    reference = torch.tensor([[100.0, 50.0, 20.0, 10.0]] * 3, requires_grad=True)
    deltas = convert_boxes(boxes, "cxcywh", "dxdydwdh", reference=reference)
    assert deltas.shape == (2, 3, 4)
    expected = torch.tensor([0.5, 1.0, math.log(2), math.log(2)])
    torch.testing.assert_close(deltas, expected.expand(2, 3, 4))
    box_grad, reference_grad = torch.autograd.grad(deltas.sum(), (boxes, reference))
    # d/dg of (dx + dy + dw + dh) is (1/pw, 1/ph, 1/gw, 1/gh)
    torch.testing.assert_close(
        box_grad, torch.tensor([0.05, 0.1, 0.025, 0.05]).expand(2, 3, 4)
    )
    assert torch.isfinite(reference_grad).all()


def test_half_precision_boxes_keep_their_width_and_height() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import convert_boxes

    box = torch.tensor([2048.0, 2048.0, 1.0, 1.0], dtype=torch.float16)
    same = convert_boxes(box, "cxcywh", "cxcywh")
    assert same is box
    # The corner round trip gives 2047.5 and 2048.5, which round to 2048.
    xywh = convert_boxes(box, "cxcywh", "xywh")
    assert xywh.dtype == torch.float16 and xywh[2:].tolist() == [1.0, 1.0]
    back = convert_boxes(xywh, "xywh", "cxcywh")
    assert back[2:].tolist() == [1.0, 1.0]
    deltas = convert_boxes(box, "cxcywh", "dxdydwdh", reference=box)
    assert deltas.tolist() == [0.0, 0.0, 0.0, 0.0]
    decoded = convert_boxes(deltas, "dxdydwdh", "cxcywh", reference=box)
    assert decoded.tolist() == box.tolist()


def test_sparse_series_ids_collate_in_their_slots() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import KeypointBatch, PointBatch

    sample = chart()
    defn = loading(fields=["points", "centerline", "landmark_heatmap", "keypoints"])
    full = defn.prepare(sample, split="train")
    sparse = defn.prepare(
        replace(sample, instances=sample.instances[1:]), split="train"
    )
    batch = Collate(defn, "train")([sparse, full])
    present = batch.fields["series_present"]
    assert isinstance(present, torch.Tensor)
    assert present.tolist() == [[False, True, True], [True, True, True]]
    points = batch.fields["points"]
    assert isinstance(points, PointBatch)
    assert not points.valid[0, 0].any()
    assert torch.equal(points.points[0, 1:], points.points[1, 1:])
    for name in ("centerline", "landmark_heatmap"):
        field = _one(batch, name)
        assert not field.valid[0, 0].any()
        assert torch.equal(field.target[0, 1:], field.target[1, 1:])
    keypoints = batch.fields["keypoints"]
    assert isinstance(keypoints, KeypointBatch)
    assert not ((keypoints.series[0] == 0) & keypoints.present[0]).any()
    assert [view.slot for view in batch[0].series] == [1, 2]


def test_collate_rejects_items_of_another_definition() -> None:
    pytest.importorskip("torch")
    from synth_plot import Dataset, Generator, SplitSpace
    from synth_plot.loading import Prepared
    from synth_plot.torch import Collate

    sample = chart()
    one = loading(fields=["amodal"], options={"amodal": {"strides": [1]}})
    both = loading(fields=["amodal"], options={"amodal": {"strides": [1, 8]}})
    item = one.prepare(sample, split="train")
    assert item.definition_fingerprint == one.fingerprint() != both.fingerprint()
    message = (
        f"Cannot collate chart {item.source.sample_id!r}: it was prepared by "
        f"definition {one.fingerprint()}, not {both.fingerprint()}"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        Collate(both, "train")([item])
    space = SplitSpace(sizes=((192, 128),), quality=())
    prepared = Prepared(
        both, Dataset.online(Generator("bind", space=space), 1), "train"
    )
    assert prepared[0].definition_fingerprint == both.fingerprint()
    batch = Collate(both, "train")([prepared[0]])
    amodal = batch.fields["amodal"]
    assert isinstance(amodal, dict) and list(amodal) == [1, 8]


def test_batch_moves_coordinates_in_a_chosen_dtype() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import BoxBatch, KeypointBatch, PointBatch

    defn = loading(fields=["binary", "keypoints", "points", "boxes", "plot_box"])
    batch = Collate(defn, "train")([defn.prepare(chart(), split="train")])
    moved = batch.to("cpu", coordinates=torch.float32)
    keypoints, points, boxes = (moved.fields[name] for name in FIELDS[8:11])
    assert isinstance(keypoints, KeypointBatch) and isinstance(points, PointBatch)
    assert isinstance(boxes, BoxBatch)
    plot_box = moved.fields["plot_box"]
    assert isinstance(plot_box, torch.Tensor)
    for coordinates in (keypoints.keypoints, points.points, boxes.boxes, plot_box):
        assert coordinates.dtype == torch.float32
    kept = [tensor.dtype for tensor in _tensors(batch.to("cpu"))]
    assert kept == [tensor.dtype for tensor in _tensors(batch)]
    assert kept.count(torch.float64) == 4
    for before, after in zip(_tensors(batch), _tensors(moved), strict=True):
        if before.dtype != torch.float64:
            assert after.dtype == before.dtype and torch.equal(before, after)
        else:
            torch.testing.assert_close(after, before.float())
    assert boxes.labels.dtype == torch.int64 and boxes.present.dtype == torch.bool
    assert moved.image.dtype == torch.uint8 and moved.valid.dtype == torch.bool
    with pytest.raises(ValueError, match="coordinates needs a floating dtype"):
        batch.to("cpu", coordinates=torch.int64)


def test_batch_keeps_a_record_subclass_when_selecting_and_casting() -> None:
    torch = pytest.importorskip("torch")
    from msgspec.structs import replace

    from synth_plot.torch import Collate
    from synth_plot.torch.batch import BatchFields, BoxBatch

    class Boxes(BoxBatch):
        """A caller's subclass of the boxes record."""

    defn = loading(fields=["boxes"])
    items = [defn.prepare(chart(index=index), split="train") for index in range(2)]
    batch = Collate(defn, "train")(items)
    subclassed = BatchFields(
        batch.split,
        {**batch.fields, "boxes": Boxes._make(_record(batch, "boxes", BoxBatch))},
    )
    custom = replace(batch, fields=subclassed)
    assert type(custom[0].fields["boxes"]) is Boxes
    assert type(custom[:1].fields["boxes"]) is Boxes
    moved = custom.to("cpu", coordinates=torch.float32)
    boxes = _record(moved, "boxes", Boxes)
    assert type(boxes) is Boxes and boxes.boxes.dtype == torch.float32
    assert boxes.labels.dtype == torch.int64 and boxes.present.dtype == torch.bool


def test_batch_casts_coordinates_again_after_a_cast() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import BoxBatch, KeypointBatch, PointBatch

    names = ["coverage", "keypoints", "points", "boxes", "plot_box"]
    defn = loading(fields=names)
    batch = Collate(defn, "train")([defn.prepare(chart(), split="train")])
    narrow = batch.to("cpu", coordinates=torch.float32)
    wide = narrow.to("cpu", coordinates=torch.float64)
    assert [t.dtype for t in _tensors(wide)] == [t.dtype for t in _tensors(batch)]
    for moved, dtype in ((wide, torch.float64), (narrow.to("cpu"), torch.float32)):
        assert _record(moved, "keypoints", KeypointBatch).keypoints.dtype == dtype
        assert _record(moved, "points", PointBatch).points.dtype == dtype
        assert _record(moved, "boxes", BoxBatch).boxes.dtype == dtype
        assert _record(moved, "plot_box", torch.Tensor).dtype == dtype
        assert _one(moved, "coverage").target.dtype == torch.float32
    half = narrow.to("cpu", coordinates=torch.float16)
    assert _record(half, "boxes", BoxBatch).boxes.dtype == torch.float16
    assert _record(half, "boxes", BoxBatch).labels.dtype == torch.int64


def test_batch_rejects_float64_coordinates_for_mps_before_moving() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate

    defn = loading(fields=["binary", "keypoints", "points", "boxes", "plot_box"])
    batch = Collate(defn, "train")([defn.prepare(chart(), split="train")])
    before = [tensor.clone() for tensor in _tensors(batch)]
    message = "coordinates=torch.float64 is not supported on MPS, which has no float64"
    with pytest.raises(ValueError, match=re.escape(message)) as raised:
        batch.to("mps", coordinates=torch.float64)
    assert "torch.float32 or None" in str(raised.value)
    for tensor, kept in zip(_tensors(batch), before, strict=True):
        assert tensor.device.type == "cpu" and tensor.dtype == kept.dtype
        assert torch.equal(tensor, kept)
    cpu = batch.to("cpu", coordinates=torch.float64)
    assert [t.dtype for t in _tensors(cpu)] == [t.dtype for t in before]


def test_record_batches_move_to_mps() -> None:
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("needs an MPS device")
    from synth_plot.torch.batch import BoxBatch

    data = synth_plot.Dataset.online(
        synth_plot.Generator(
            "mps", space=synth_plot.SplitSpace(sizes=((192, 128),), quality=())
        ),
        2,
    )
    defn = loading(fields=["binary", "keypoints", "points", "boxes", "plot_box"])
    batch = next(iter(defn.loader(data, batch_size=2)))
    moved = batch.to("mps")
    assert all(tensor.device.type == "mps" for tensor in _tensors(moved))
    boxes = moved.fields["boxes"]
    assert isinstance(boxes, BoxBatch) and boxes.boxes.dtype == torch.float32
    host = batch.fields["boxes"]
    assert isinstance(host, BoxBatch)
    torch.testing.assert_close(boxes.boxes.cpu(), host.boxes.float())


def test_online_and_archive_loaders_give_identical_batches(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    space = synth_plot.SplitSpace(sizes=((384, 256), (192, 128)), quality=())
    source = synth_plot.Generator("parity", space=space)
    synth_plot.write_dataset(source, tmp_path / "zip", 6)
    online = synth_plot.Dataset.online(source, 6)
    archive = synth_plot.Dataset.offline(tmp_path / "zip")
    assert online.identity != archive.identity
    sizes = [{"width": 128, "height": 128}, {"width": 160, "height": 96}]
    defn = loading(
        fields=["binary", "centerline", "keypoints", "points", "boxes"],
        geometry={"mode": "letterbox", "size": sizes, "choose": "batch"},
    )
    loaders = [
        defn.loader(data, batch_size=2, seed="shared") for data in (online, archive)
    ]
    keys = _keys(loaders[0])
    assert keys == _keys(loaders[1]) and len(keys) == 3
    assert {size_index for batch in keys for _, size_index in batch} == {0, 1}
    for left, right in zip(*loaders, strict=True):
        assert left.source == right.source and left.transform == right.transform
        assert list(left.fields) == list(right.fields)
        for a, b in zip(_tensors(left), _tensors(right), strict=True):
            assert a.dtype == b.dtype and torch.equal(a, b)


def test_mixed_letterboxed_batch_maps_records_back_to_source() -> None:
    pytest.importorskip("torch")
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import BoxBatch, KeypointBatch, PointBatch

    defn = loading(
        geometry={"mode": "letterbox", "size": {"width": 512, "height": 512}},
        fields=["keypoints", "points", "boxes", "coordinates"],
        options={
            "keypoints": {"frame": "image", "pixel": "centers", "range": "signed"},
            "points": {"frame": "canvas"},
            "boxes": {"frame": "image", "format": "cxcywh"},
        },
    )
    samples = [chart(size=size) for size in ((1437, 808), (384, 256), (256, 384))]
    batch = Collate(defn, "train")(
        [defn.prepare(sample, split="train") for sample in samples]
    )
    assert batch.image.shape[-2:] == (512, 512)
    keypoints, points, boxes = (batch.fields[name] for name in FIELDS[8:11])
    assert isinstance(keypoints, KeypointBatch) and isinstance(points, PointBatch)
    assert isinstance(boxes, BoxBatch)
    for row, sample in enumerate(samples):
        first = sample.paths_for_targets[0]
        # Series 1 starts at its first path point, in source pixels.
        start = (keypoints.series[row] == 0) & (keypoints.kind[row] == 0)
        values = keypoints.keypoints[row][start].numpy()
        _assert_source(defn, batch, row, "keypoints", values, first.path_image[:1])
        # Its first point slot is its first observed point.
        observed = first.observations_data[np.flatnonzero(first.observed)[:1]]
        expected = sample.coordinates.to_image(observed)
        values = points.points[row, 0, :1].numpy()
        _assert_source(defn, batch, row, "points", values, expected)
        # The first box is the axes, which lie inside the chart.
        assert sample.anatomy is not None and bool(boxes.labels[row, 0] == 0)
        values = boxes.boxes[row, :1].numpy()
        expected = np.reshape(sample.anatomy.axes, (-1, 2))
        _assert_source(defn, batch, row, "boxes", values, expected)


def _assert_source(
    defn: Loading,
    batch: Batch,
    row: int,
    name: str,
    values: np.ndarray,
    expected: np.ndarray,
) -> None:
    """Decode one chart's record values to source pixels and compare them."""
    from synth_plot.loading.definition import (
        BoxOptions,
        KeypointOptions,
        PointOptions,
        option_of,
    )
    from synth_plot.loading.frames import FrameContext, decode_boxes, decode_points
    from synth_plot.sample.coordinates import Coordinates

    coordinates = batch[row].fields["coordinates"]
    assert isinstance(coordinates, Coordinates)
    canvas = (batch.image.shape[-1], batch.image.shape[-2])
    transform = batch.transform[row]
    context = FrameContext(transform, None, coordinates, canvas)
    if name == "boxes":
        options = option_of(defn.options, name, BoxOptions)
        decoded = decode_boxes(values, options, context).reshape(-1, 2)
    else:
        kind = KeypointOptions if name == "keypoints" else PointOptions
        decoded = decode_points(values, option_of(defn.options, name, kind), context)
    np.testing.assert_allclose(
        transform.to_source(decoded), expected, atol=1e-6, rtol=0
    )


def test_collation_preserves_compact_mask_instance_validity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from torch import Tensor

    from synth_plot.loading.records import FieldMap
    from synth_plot.torch import Collate
    from synth_plot.torch.batch import FieldTensor

    assert FieldTensor._fields == ("target", "valid", "stride")
    assert FieldMap.__struct_fields__ == ("target", "valid")
    definition = loading(
        fields=["amodal", "centerline", "landmark_heatmap"],
        options={"amodal": {"strides": [1, 8]}, "centerline": {"strides": 8}},
    )
    one, two = (
        definition.prepare(chart(f"space.instances=[{n},{n}]"), split="train")
        for n in (1, 2)
    )
    dense = one.maps["amodal"]
    assert isinstance(dense, dict)
    for field in dense.values():
        field.target[:] = False
    unsupported = replace(two, valid=np.zeros_like(two.valid))
    batch = Collate(definition, "train")([one, unsupported])
    assert set(batch.mask_instance_valid) == {"amodal", "centerline"}
    assert not batch.valid[1].any()
    for level in (1, 8):
        flags = batch.mask_instance_valid["amodal"][level]
        assert flags.dtype == torch.bool
        assert flags.tolist() == [[True, False], [False, False]]
        assert not _dense(batch, "amodal", level).target[0].any()
        assert (
            batch[:1].mask_instance_valid["amodal"][level].data_ptr()
            == flags.data_ptr()
        )
        selected = batch[0]
        assert selected.unpadded().mask_instance_valid["amodal"][level].tolist() == [
            True,
            False,
        ]
        assert batch[:0].mask_instance_valid["amodal"][level].shape == (0, 2)
    assert (
        batch.mask_instance_valid["centerline"][8]
        is batch.mask_instance_valid["amodal"][8]
    )
    assert batch.to("meta").mask_instance_valid["amodal"][8].device.type == "meta"

    def pin(tensor: Tensor) -> Tensor:
        return tensor.clone()

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    pinned = batch.pin_memory().mask_instance_valid["amodal"][8]
    assert torch.equal(pinned, batch.mask_instance_valid["amodal"][8])
    assert pinned.data_ptr() != batch.mask_instance_valid["amodal"][8].data_ptr()
    empty = definition.prepare(empty_chart(), split="train")
    assert Collate(definition, "train")([empty]).mask_instance_valid["amodal"][
        8
    ].shape == (1, 0)
