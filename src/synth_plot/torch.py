"""Optional PyTorch adapter. Import this module after installing the torch extra.

Wrap the finite dataset with TorchDataset. Use collate to pad images while
retaining ragged targets in sample order.
"""

from collections.abc import Iterator, Sized
from typing import TypeVar

import msgspec

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("Install synth-plot[torch] to use the PyTorch adapter") from exc

from .dataset import Dataset
from .model import Sample
from .sampling.keys import digest

T = TypeVar("T")


class TorchDataset[T](torch.utils.data.Dataset[T]):
    """Expose a synth-plot dataset to PyTorch data loaders.

    Attributes:
        dataset: Finite synth-plot dataset passed to the adapter.
    """

    def __init__(self, dataset: Dataset[T]):
        """Wrap a finite synth-plot dataset for PyTorch.

        Args:
            dataset: Finite synth-plot dataset to adapt.
        """
        self.dataset = dataset

    def __len__(self) -> int:
        """Return the wrapped dataset length.

        Returns:
            The wrapped dataset length.
        """
        return len(self.dataset)

    def __getitem__(self, index: int) -> T:
        """Return a sample from the wrapped dataset.

        Args:
            index: Zero-based sample index.

        Returns:
            A sample from the wrapped dataset.
        """
        return self.dataset[index]


class Batch(msgspec.Struct):
    """Padded image tensor and ordered ragged sample targets.

    Attributes:
        images: Padded uint8 tensor in (sample, channel, height, width) order.
        image_sizes: Original sizes as (height, width) pairs in batch order.
        samples: Unpadded samples and their aligned ragged targets.
    """

    images: torch.Tensor
    image_sizes: torch.Tensor
    samples: list[Sample]


def collate(samples: list[Sample]) -> Batch:
    """Pad images to the batch size and keep ragged targets in sample order.

    Args:
        samples: Samples in the order consumed by the operation.

    Returns:
        A padded batch with the samples' ragged targets in original order.

    Raises:
        ValueError: The input does not include any samples.
    """
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    sizes = [(sample.image.shape[0], sample.image.shape[1]) for sample in samples]
    height = max(size[0] for size in sizes)
    width = max(size[1] for size in sizes)
    images = torch.zeros((len(samples), 3, height, width), dtype=torch.uint8)
    for index, (sample, (h, w)) in enumerate(zip(samples, sizes, strict=True)):
        images[index, :, :h, :w] = torch.tensor(sample.image).permute(2, 0, 1)
    return Batch(images, torch.tensor(sizes, dtype=torch.int64), samples)


class EpochSampler(torch.utils.data.Sampler[int]):
    """Partition stable evaluation indices or shuffle training indices by epoch.

    Attributes:
        count: Number of available sample indices.
        seed: Root seed for deterministic shuffling.
        training: Shuffle on each epoch when true.
        rank: Index of this replica.
        num_replicas: Number of distributed replicas.
        drop_last: Skip indices that would leave unequal replica lengths.
        epoch: Current shuffle epoch.
    """

    def __init__(
        self,
        source: Sized,
        *,
        seed: str,
        training: bool = True,
        rank: int = 0,
        num_replicas: int = 1,
        drop_last: bool = False,
    ) -> None:
        """Configure the epoch order and distribution across replicas.

        Args:
            source: Sized data source that provides the number of sample
                indices.
            seed: Root seed string.
            training: Shuffle from the epoch seed when true.
            rank: Zero-based index of this distributed replica.
            num_replicas: Total number of distributed replicas.
            drop_last: Drop the remainder instead of padding the distributed
                order.

        Raises:
            ValueError: The replica count or rank is invalid.
        """
        if num_replicas < 1 or not 0 <= rank < num_replicas:
            raise ValueError("Rank must identify one of the replicas")
        self.count = len(source)
        self.seed = seed
        self.training = training
        self.rank = rank
        self.num_replicas = num_replicas
        self.drop_last = drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the training epoch before starting the next iterator.

        Args:
            epoch: Nonnegative epoch number used in deterministic ordering.

        Raises:
            ValueError: The epoch is negative.
        """
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Epoch must be a nonnegative integer")
        self.epoch = epoch

    def __len__(self) -> int:
        """Return this replica's sample count for an epoch.

        Returns:
            This replica's sample count for an epoch.
        """
        if self.drop_last:
            return self.count // self.num_replicas
        return max(
            0, (self.count - self.rank + self.num_replicas - 1) // self.num_replicas
        )

    def __iter__(self) -> Iterator[int]:
        """Return this replica's ordered sample indices for the current epoch.

        Returns:
            This replica's ordered sample indices for the current epoch.
        """
        if self.training:
            entropy = int(digest([self.seed, self.epoch, "torch-epoch"])[:16], 16)
            indices = torch.randperm(
                self.count, generator=torch.Generator().manual_seed(entropy)
            ).tolist()
        else:
            indices = list(range(self.count))
        stop = (
            self.count - (self.count % self.num_replicas)
            if self.drop_last
            else self.count
        )
        return iter(indices[self.rank : stop : self.num_replicas])
