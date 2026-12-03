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
    assert set(before).isdisjoint(second)
    assert set(before) | set(second) == set(range(17))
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
