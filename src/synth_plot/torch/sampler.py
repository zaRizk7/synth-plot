"""Order charts for an epoch across distributed replicas, and batch them by size.

`EpochSampler` gives each replica its charts in epoch order.
`SizedBatchSampler` groups that order into batches and gives each chart the
index of its output size.
"""

import math
from collections.abc import Callable, Iterator, Sized
from itertools import cycle, islice

import torch

from ..loading.definition import Geometry, Loading
from ..loading.geometry import aspect_group, choose_size
from ..utils.digest import identity_digest
from .types import BatchKeys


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


class SizedBatchSampler(torch.utils.data.Sampler[BatchKeys]):
    """Batch a replica's epoch order and give each chart its output size index.

    A split with one size gives every chart size 0. With several sizes, the
    geometry's `choose` rule applies. `batch` draws one size per batch from
    the seed, epoch, rank, and batch number. `chart` gives None, and each
    chart draws its own size when it is prepared. `aspect` forms batches
    within each aspect group, in the epoch order of all charts, and deals
    them to the replicas in turn, which keeps the training batch counts equal.

    Attributes:
        order: Epoch order of this replica's charts.
        batch_size: Charts per batch.
        loading: Loader definition.
        split: Split that the charts are prepared for.
        seed: Seed of the size draws.
        drop_last: Drop a batch with fewer than `batch_size` charts.
        source_size: Width and height of a chart by index, before any dataset
            transform. Only `choose = "aspect"` with several sizes reads it.
    """

    def __init__(
        self,
        order: EpochSampler,
        *,
        batch_size: int,
        loading: Loading,
        split: str,
        seed: str,
        drop_last: bool,
        source_size: Callable[[int], tuple[int, int]] | None = None,
    ) -> None:
        """Bind the epoch order to the split's geometry.

        Args:
            order: Epoch order of this replica's charts.
            batch_size: Charts per batch.
            loading: Loader definition.
            split: Split that the charts are prepared for.
            seed: Seed of the size draws.
            drop_last: Drop a batch with fewer than `batch_size` charts.
            source_size: Width and height of a chart by index, before any
                dataset transform. `choose = "aspect"` with several sizes
                needs it.

        Raises:
            ValueError: The batch size is not a positive integer.
        """
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.order = order
        self.batch_size = batch_size
        self.loading = loading
        self.split = split
        self.seed = seed
        self.drop_last = drop_last
        self.source_size = source_size
        self._groups: list[int] | None = None

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch of the chart order and the size draws.

        Args:
            epoch: Nonnegative epoch number.
        """
        self.order.set_epoch(epoch)

    def __len__(self) -> int:
        """Return this replica's number of batches in an epoch.

        Returns:
            The number of batches.
        """
        geometry = self.loading.split_geometry(self.split)
        if _grouped(geometry):
            return len(self._aspect_batches(geometry))
        count, size = len(self.order), self.batch_size
        return count // size if self.drop_last else math.ceil(count / size)

    def __iter__(self) -> Iterator[BatchKeys]:
        """Yield this replica's batches for the current epoch.

        Yields:
            Each batch's chart indices, each with its size index, or None to
            let the chart draw its size.
        """
        geometry = self.loading.split_geometry(self.split)
        if _grouped(geometry):
            for group, batch in self._aspect_batches(geometry):
                yield [(index, group) for index in batch]
            return
        indices = list(self.order)
        for number in range(len(self)):
            size_index = self._size_index(geometry, number)
            batch = indices[number * self.batch_size : (number + 1) * self.batch_size]
            yield [(index, size_index) for index in batch]

    def _size_index(self, geometry: Geometry, number: int) -> int | None:
        """Return the size index of one batch of this replica.

        Args:
            geometry: The split's geometry, which lists the sizes and the
                `choose` rule.
            number: Zero-based number of the batch within this replica's
                epoch, which `batch` draws mix into the seed with the epoch
                and the rank.

        Returns:
            0 for a single size, None for the `chart` rule, or the batch's draw.
        """
        if len(geometry.size) == 1:
            return 0
        if geometry.choose == "chart":
            return None
        key = f"{self.seed}:{self.order.epoch}:{self.order.rank}:{number}"
        return choose_size(geometry, key=key)

    def _aspect_batches(self, geometry: Geometry) -> list[tuple[int, list[int]]]:
        """Form this replica's batches within each aspect group.

        A batch closes when its group holds `batch_size` charts. The partial
        batches follow, unless `drop_last`. In training, the batches are
        truncated or repeated to a multiple of the replica count R, as
        `order.drop_last` says. Replica r takes batches r, r + R, and so on.

        Args:
            geometry: The split's geometry. Its sizes define the aspect groups.

        Returns:
            Each batch's aspect group and chart indices.
        """
        groups = self._chart_groups(geometry)
        order = EpochSampler(
            range(len(groups)), seed=self.order.seed, training=self.order.training
        )
        order.set_epoch(self.order.epoch)
        open_batches: dict[int, list[int]] = {}
        batches: list[tuple[int, list[int]]] = []
        for index in order:
            batch = open_batches.setdefault(groups[index], [])
            batch.append(index)
            if len(batch) == self.batch_size:
                batches.append((groups[index], open_batches.pop(groups[index])))
        if not self.drop_last:
            batches.extend(open_batches.items())
        replicas, rank = self.order.num_replicas, self.order.rank
        if not self.order.training:
            return batches[rank::replicas]
        rounds = len(batches) // replicas
        if not self.order.drop_last and len(batches) % replicas:
            rounds += 1
        return list(islice(cycle(batches), rounds * replicas))[rank::replicas]

    def _chart_groups(self, geometry: Geometry) -> list[int]:
        """Return the aspect group of every chart, reading each source size once.

        Args:
            geometry: The split's geometry. Each chart's `source_size`, as
                width and height, is compared with the aspect ratios of its
                sizes.

        Returns:
            The size index whose aspect ratio is closest to each chart's.

        Raises:
            ValueError: The sampler has no `source_size`.
        """
        if self._groups is None:
            if self.source_size is None:
                raise ValueError(
                    "choose = 'aspect' needs the source size of each chart. "
                    "Pass source_size to SizedBatchSampler"
                )
            self._groups = [
                aspect_group(geometry, self.source_size(index))
                for index in range(self.order.count)
            ]
        return self._groups


def _grouped(geometry: Geometry) -> bool:
    """Return whether batches form within aspect groups.

    Args:
        geometry: The split's geometry.

    Returns:
        True for `choose = "aspect"` with several sizes.
    """
    return geometry.choose == "aspect" and len(geometry.size) > 1
