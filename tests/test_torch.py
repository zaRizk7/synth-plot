"""Check PyTorch datasets, collation, and distributed epoch sampling."""

import importlib.util
import sys
from pathlib import Path

import pytest

import synth_plot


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


def test_pytorch_parallel_loading_and_collation() -> None:
    if importlib.util.find_spec("torch") is None:
        assert not hasattr(synth_plot, "TorchDataset")
        pytest.skip("PyTorch extra is absent")

    from torch.utils.data import DataLoader, DistributedSampler, Sampler

    from synth_plot.torch import TorchDataset, collate

    profile = synth_plot.Profile(fields=False)
    source = synth_plot.Generator("torch", profile=profile)
    data = TorchDataset(synth_plot.Dataset.online(source, 4))
    sampler: Sampler[int] = DistributedSampler(
        data, num_replicas=2, rank=0, shuffle=False
    )
    loader = DataLoader(
        data,
        batch_size=2,
        sampler=sampler,
        num_workers=1,
        multiprocessing_context="spawn",
        collate_fn=collate,
    )
    (batch,) = list(loader)
    assert batch.images.shape[:2] == (2, 3)
    assert [sample.metadata["index"] for sample in batch.samples] == [0, 2]
    for index, (h, w) in enumerate(batch.image_sizes.tolist()):
        assert tuple(batch.samples[index].image.shape) == (h, w, 3)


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


def test_pytorch_loads_indexed_targets_in_spawned_worker(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    from synth_plot.storage.shards.writer import write_shards
    from synth_plot.torch import TorchDataset, collate

    source = synth_plot.Generator(
        "offline-torch", space=synth_plot.SplitSpace(sizes=((192, 128), (224, 160)))
    )
    write_shards(source, tmp_path, 2)
    loader = DataLoader(
        TorchDataset(synth_plot.Dataset.offline(tmp_path)),
        batch_size=2,
        num_workers=1,
        multiprocessing_context="spawn",
        collate_fn=collate,
    )
    (batch,) = list(loader)
    assert batch.images.shape[0] == 2
    for index, item in enumerate(batch.samples):
        assert item.metadata["sample_id"] == source.spec(index).sample_id
        assert item.maps["distance"].shape == item.image.shape[:2]


_TRAINING_FIELDS = ("distance", "offset", "amodal", "panoptic", "instance")


@pytest.fixture
def training_source() -> synth_plot.Generator:
    """Supply the chart used to test supervised collation.

    Returns:
        A small single-series generator with dense and localization targets.
    """
    return synth_plot.Generator(
        "notebook-training",
        space=synth_plot.SplitSpace(sizes=((192, 128),), instances=(1, 1)),
        profile=synth_plot.Profile(targets=(*_TRAINING_FIELDS, "anatomy", "landmark")),
    )


def test_training_collation_matches_indexed_replay(
    tmp_path: Path,
    training_source: synth_plot.Generator,
) -> None:
    """Collate equivalent online and materialized samples through the loader."""
    torch = pytest.importorskip("torch")
    from functools import partial

    from torch.utils.data import DataLoader

    from synth_plot.storage.shards.writer import write_shards
    from synth_plot.torch import TorchDataset, collate_targets

    write_shards(training_source, tmp_path, 1)
    offline = synth_plot.Dataset.offline(tmp_path)
    online = synth_plot.Dataset.online(training_source, 1)
    make_batch = partial(collate_targets, fields=_TRAINING_FIELDS)
    (saved,) = DataLoader(TorchDataset(offline), collate_fn=make_batch)
    (live,) = DataLoader(TorchDataset(online), collate_fn=make_batch)
    for name in _TRAINING_FIELDS:
        assert torch.equal(saved.dense[name], live.dense[name])
        assert torch.equal(saved.supervision[name], live.supervision[name])


def test_training_target_collation_keeps_validity_and_coordinates(
    training_source: synth_plot.Generator,
) -> None:
    """Use padded targets and supervision masks for a finite training step."""
    torch = pytest.importorskip("torch")
    from synth_plot.torch import collate_targets

    second = synth_plot.Generator(
        "notebook-training-wide",
        space=synth_plot.SplitSpace(sizes=((224, 160),), instances=(3, 3)),
        profile=synth_plot.Profile(targets=("amodal",)),
    )
    one, many = training_source[0], second[0]
    landmarks = one.metadata["landmarks"]
    assert isinstance(landmarks, list) and isinstance(landmarks[0], dict)
    landmarks[0]["visible"] = False
    batch = collate_targets([one, many], fields=_TRAINING_FIELDS)
    assert batch.image_sizes.tolist() == [[128, 192], [160, 224]]
    assert batch.image_valid.sum(dim=(1, 2)).tolist() == [128 * 192, 160 * 224]
    assert batch.dense["amodal"].shape == (2, 3, 160, 224)
    assert not batch.supervision["amodal"][0, 1:].any()
    assert batch.dense["panoptic"].dtype == batch.dense["instance"].dtype == torch.int64
    assert (batch.dense["panoptic"] + 1).max() > 0
    assert not batch.supervision["distance"][1].any()
    assert 0 < batch.supervision["distance"][0].sum() < 128 * 192
    assert torch.isfinite(batch.dense["distance"]).all()
    assert batch.keypoint_present[0, 0] and not batch.keypoint_visible[0, 0]
    assert not batch.keypoint_present[1].any()
    assert not batch.box_present[1].any()
    assert one.landmarks is not None and one.anatomy is not None
    torch.testing.assert_close(
        batch.keypoints[0, 0], torch.tensor(one.landmarks[0].image)
    )
    torch.testing.assert_close(batch.boxes[0, 0], torch.tensor(one.anatomy.axes))
    model = torch.nn.Conv2d(3, 1, 1)
    output = model(batch.images.float() / 255).squeeze(1)
    valid = batch.supervision["distance"]
    loss = torch.nn.functional.mse_loss(output[valid], batch.dense["distance"][valid])
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_target_boxes_keep_edges_and_mark_the_image_frame(
    training_source: synth_plot.Generator,
) -> None:
    """Clip boxes to each source image without changing the stored boxes."""
    torch = pytest.importorskip("torch")
    from synth_plot.torch import collate_targets
    from synth_plot.views import Warp, warp_sample

    base = training_source[0]
    crop = warp_sample(base, Warp((1, 1), (30, 0), (192, 128)))
    away = warp_sample(base, Warp((1, 1), (1000, 1000), (192, 128)))
    plain = synth_plot.Generator(
        "no-anatomy",
        space=synth_plot.SplitSpace(sizes=((224, 160),)),
        profile=synth_plot.Profile(targets=("binary",)),
    )[0]
    batch = collate_targets([crop, away, plain])
    assert crop.anatomy is not None and crop.landmarks is not None
    assert plain.anatomy is None and plain.landmarks is None
    assert batch.clipped_boxes.shape == batch.boxes.shape
    assert batch.clipped_boxes.dtype == torch.float32
    assert batch.box_in_frame.shape == batch.box_present.shape
    assert batch.box_in_frame.dtype == torch.bool
    axes = crop.anatomy.axes
    assert axes[0] < 192 < axes[2]
    torch.testing.assert_close(batch.boxes[0, 0], torch.tensor(axes))
    torch.testing.assert_close(
        batch.clipped_boxes[0, 0], torch.tensor((axes[0], axes[1], 192.0, axes[3]))
    )
    for (h, w), boxes, clipped, present, inside in zip(
        batch.image_sizes.tolist(),
        batch.boxes,
        batch.clipped_boxes,
        batch.box_present,
        batch.box_in_frame,
        strict=True,
    ):
        limits = torch.tensor((w, h, w, h), dtype=torch.float32)
        expected = torch.minimum(torch.clamp(boxes, min=0), limits)
        area = (expected[:, 2] > expected[:, 0]) & (expected[:, 3] > expected[:, 1])
        assert torch.equal(inside, present & area)
        torch.testing.assert_close(clipped, torch.where(inside[:, None], expected, 0))
    assert batch.box_in_frame[0, 0]
    assert batch.box_present[1].any() and not batch.box_in_frame[1].any()
    assert not batch.clipped_boxes[1].any()
    assert not batch.box_present[2].any() and not batch.box_in_frame[2].any()
    assert batch.keypoint_present[1].any() and not batch.keypoint_visible[1].any()
    for (h, w), points, visible in zip(
        batch.image_sizes.tolist(), batch.keypoints, batch.keypoint_visible, strict=True
    ):
        x, y = points[visible].T
        assert ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all()
    empty = collate_targets([plain])
    assert empty.boxes.shape == empty.clipped_boxes.shape == (1, 0, 4)
    assert empty.box_present.shape == empty.box_in_frame.shape == (1, 0)


def test_target_batches_use_pytorch_memory_pinning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expose pinned tensors through the data loader's custom batch protocol."""
    from collections.abc import Callable

    torch = pytest.importorskip("torch")
    from torch.utils.data._utils.pin_memory import pin_memory

    from synth_plot.torch import collate, collate_targets

    requested = synth_plot.Profile(targets=("binary",))
    sample = synth_plot.Generator("pinning", profile=requested)[0]
    pin: Callable[[object], object] = pin_memory
    pinned: list[object] = []

    def remember(tensor: object) -> object:
        pinned.append(tensor)
        return tensor

    monkeypatch.setattr(torch.Tensor, "pin_memory", remember)
    batch = collate([sample])
    assert pin(batch) is batch
    assert len(pinned) == 2
    targets = collate_targets([sample], fields=("binary",))
    assert pin(targets) is targets
    for tensor in (
        targets.images,
        targets.image_valid,
        targets.dense["binary"],
        targets.supervision["binary"],
        targets.boxes,
        targets.box_present,
        targets.clipped_boxes,
        targets.box_in_frame,
        targets.keypoints,
        targets.keypoint_present,
        targets.keypoint_visible,
    ):
        assert any(item is tensor for item in pinned)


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
