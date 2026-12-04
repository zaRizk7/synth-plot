"""Optional PyTorch adapter. Import this module after installing the torch extra.

Wrap the finite dataset with TorchDataset. Use collate to pad images while
retaining ragged targets in sample order. Use collate_targets to batch
supervised tensors explicitly.
"""

from collections.abc import Iterator, Sized
from itertools import cycle, islice

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("Install synth-plot[torch] to use the PyTorch adapter") from exc

from ..dataset import Dataset
from ..utils.digest import identity_digest
from .batch import Batch as Batch
from .batch import collate as collate
from .targets import TargetBatch as TargetBatch
from .targets import collate_targets as collate_targets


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


class EpochSampler(torch.utils.data.Sampler[int]):
    """Partition stable evaluation indices or shuffle training indices by epoch.

    Attributes:
        count: Number of available sample indices.
        seed: Root seed for deterministic shuffling.
        training: Shuffle on each epoch when true.
        rank: Index of this replica.
        num_replicas: Number of distributed replicas.
        drop_last: Truncate training indices to equal replica lengths.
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
            drop_last: Truncate the training order to divide it across replicas.
                The default repeats the prefix for equal lengths. Evaluation
                requires False and assigns each index once.

        Raises:
            ValueError: The replica settings are invalid or evaluation would drop indices.
        """
        if num_replicas < 1 or not 0 <= rank < num_replicas:
            raise ValueError("Rank must identify one of the replicas")
        if drop_last and not training:
            raise ValueError("Evaluation must include each sample exactly once")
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
        if self.training:
            return (self.count + (0 if self.drop_last else self.num_replicas - 1)) // (
                self.num_replicas
            )
        return max(
            0, (self.count - self.rank + self.num_replicas - 1) // self.num_replicas
        )

    def __iter__(self) -> Iterator[int]:
        """Return this replica's ordered sample indices for the current epoch.

        Returns:
            This replica's ordered sample indices for the current epoch.
        """
        if self.training:
            entropy = int(
                identity_digest([self.seed, self.epoch, "torch-epoch"])[:16], 16
            )
            indices = torch.randperm(
                self.count, generator=torch.Generator().manual_seed(entropy)
            ).tolist()
        else:
            indices = list(range(self.count))
        stop = len(self) * self.num_replicas if self.training else self.count
        if stop > self.count:
            indices += list(islice(cycle(indices), stop - self.count))
        return iter(indices[self.rank : stop : self.num_replicas])
