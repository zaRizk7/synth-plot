"""Build a data loader of prepared charts in one call.

`build_loader`, which `Loading.loader` calls, orders the charts with
`EpochSampler`, batches them with `SizedBatchSampler`, prepares them with
`Prepared`, and pads them with `Collate`. The parts stay public for custom
loops.
"""

from __future__ import annotations

from functools import partial
from importlib.metadata import version
from typing import Required, TypedDict, cast

import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as TorchDataset

from ..dataset import Dataset, Generator
from ..loading.definition import Loading
from ..loading.prepare import Item, Prepared
from ..sample.records import Sample
from ..sample.types import JSON
from .collation import Collate
from .sampler import EpochSampler, SizedBatchSampler


class LoaderOptions(TypedDict, total=False):
    """Keyword options of `Loading.loader`, as `build_loader` takes them."""

    batch_size: Required[int]
    workers: int
    seed: str | None
    drop_last: bool
    prefetch_factor: int | None
    pin_memory: bool | None
    rank: int | None
    world_size: int | None
    multiprocessing_context: str | None


class Loader(DataLoader[Item]):
    """`DataLoader` of prepared charts that yields one `Batch` per step.

    Build it with `Loading.loader` or `build_loader`. Iterating it yields
    `Batch` objects. PyTorch types a `DataLoader` by its items, so the type
    checker sees `Any`.

    Attributes:
        prepared: Charts prepared for the dataset's split.
        batch_sampler: Batches of chart and size indices.
    """

    batch_sampler: SizedBatchSampler

    def __init__(
        self,
        prepared: Prepared,
        batches: SizedBatchSampler,
        *,
        workers: int,
        prefetch_factor: int | None,
        pin_memory: bool,
        multiprocessing_context: str | None,
    ) -> None:
        """Load prepared charts in the sampler's batches and pad them with `Collate`.

        Args:
            prepared: Charts prepared for the dataset's split.
            batches: Batches of chart and size indices.
            workers: Worker processes, which persist across epochs.
            prefetch_factor: Batches each worker loads ahead, or None for
                PyTorch's default.
            pin_memory: Pin each batch's tensors.
            multiprocessing_context: Start method of the workers, such as
                `spawn`, or None for PyTorch's default.
        """
        self.prepared = prepared
        # PyTorch types DataLoader by the Dataset class. Prepared meets the
        # map-style protocol without subclassing it, and this is the one cast.
        super().__init__(
            cast(TorchDataset[Item], prepared),
            batch_sampler=batches,
            num_workers=workers,
            collate_fn=Collate(prepared.loading, prepared.split),
            pin_memory=pin_memory,
            multiprocessing_context=multiprocessing_context,
            prefetch_factor=prefetch_factor,
            persistent_workers=workers > 0,
        )

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch before iterating, to shuffle and draw sizes anew.

        Args:
            epoch: Nonnegative epoch number.
        """
        self.batch_sampler.set_epoch(epoch)

    def describe(self) -> dict[str, JSON]:
        """Return the identity of the loaded data, for logging a run.

        Returns:
            The `loading` fingerprint, the `dataset` identity, the `split`,
            the chart `count`, and the `synth_plot` version.
        """
        dataset = self.prepared.dataset
        return {
            "loading": self.prepared.loading.fingerprint(),
            "dataset": dataset.identity,
            "split": self.prepared.split,
            "count": len(dataset),
            "synth_plot": version("synth-plot"),
        }


def build_loader(
    loading: Loading,
    dataset: Dataset[Sample],
    *,
    batch_size: int,
    workers: int = 0,
    seed: str | None = None,
    drop_last: bool = False,
    prefetch_factor: int | None = None,
    pin_memory: bool | None = None,
    rank: int | None = None,
    world_size: int | None = None,
    multiprocessing_context: str | None = None,
) -> Loader:
    """Build a loader of the dataset's split with the definition's fields.

    The loader shuffles only the `train` split. It reads the rank and world
    size from `torch.distributed` when that is initialized.

    Args:
        loading: Loader definition.
        dataset: Charts of one split. Its `split` selects the fields and
            geometry.
        batch_size: Charts per batch.
        workers: Worker processes, which persist across epochs.
        seed: Seed of the chart order and the size draws. None uses
            `dataset.identity`, which differs between a generator and the
            archive written from it.
        drop_last: In training, drop the remainder that does not divide
            across replicas and the batches with fewer than `batch_size`
            charts. An evaluation split raises `ValueError` when it is set.
        prefetch_factor: Batches each worker loads ahead, or None for
            PyTorch's default.
        pin_memory: Pin each batch's tensors. None pins when CUDA is
            available.
        rank: Index of this replica. None reads `torch.distributed`, or 0.
        world_size: Number of replicas. None reads `torch.distributed`, or 1.
        multiprocessing_context: Start method of the workers, such as
            `spawn`, or None for PyTorch's default.

    Returns:
        A loader that yields one `Batch` per step.
    """
    split = dataset.split
    seed = dataset.identity if seed is None else seed
    rank, world_size = _replica(rank, world_size)
    prepared = Prepared(loading, dataset, split)
    order = EpochSampler(
        prepared,
        seed=seed,
        training=split == "train",
        rank=rank,
        num_replicas=world_size,
        drop_last=drop_last,
    )
    batches = SizedBatchSampler(
        order,
        batch_size=batch_size,
        loading=loading,
        split=split,
        seed=seed,
        drop_last=drop_last,
        source_size=partial(source_size, dataset),
    )
    return Loader(
        prepared,
        batches,
        workers=workers,
        prefetch_factor=prefetch_factor,
        pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,
        multiprocessing_context=multiprocessing_context,
    )


def source_size(dataset: Dataset[Sample], index: int) -> tuple[int, int]:
    """Return a chart's width and height before any dataset transform.

    A generator resolves the chart's spec without rendering it. An archive
    reads the chart, and a spec-only archive renders it.

    Args:
        dataset: Charts of one split.
        index: Index of the chart.

    Returns:
        The width and height in pixels.
    """
    source = dataset.source
    if isinstance(source, Generator):
        return source.spec(index).content.size
    height, width = source[index].image.shape[:2]
    return width, height


def _replica(rank: int | None, world_size: int | None) -> tuple[int, int]:
    """Fill the rank and world size from `torch.distributed` when it is initialized.

    Returns:
        The rank and world size, with 0 and 1 outside distributed training.
    """
    distributed = torch.distributed
    if distributed.is_available() and distributed.is_initialized():
        rank = distributed.get_rank() if rank is None else rank
        world_size = distributed.get_world_size() if world_size is None else world_size
    return (0 if rank is None else rank, 1 if world_size is None else world_size)
