import importlib.util
import sys

import pytest

import synth_plot


def test_core_does_not_import_torch() -> None:
    # Check in a separate process because test collection may load other modules.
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

    from torch.utils.data import DataLoader, DistributedSampler

    from synth_plot.torch import TorchDataset, collate

    profile = synth_plot.Profile(fields=False)
    source = synth_plot.Generator("torch", profile=profile)
    data = TorchDataset(synth_plot.Dataset.online(source, 4))
    sampler = DistributedSampler(data, num_replicas=2, rank=0, shuffle=False)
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
