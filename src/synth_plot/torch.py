"""Optional PyTorch adapter. Import this module after installing the torch extra."""

from collections.abc import Iterator, Sized
from dataclasses import dataclass
from typing import TypeVar

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise ImportError("Install synth-plot[torch] to use the PyTorch adapter") from exc

from .dataset import Dataset
from .model import Sample
from .sampling import digest

T = TypeVar("T")


class TorchDataset[T](torch.utils.data.Dataset[T]):
    def __init__(self, dataset: Dataset[T]):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> T:
        return self.dataset[index]


@dataclass
class Batch:
    images: torch.Tensor
    image_sizes: torch.Tensor
    samples: list[Sample]


def collate(samples: list[Sample]) -> Batch:
    """Pad images to the batch size and keep ragged targets in sample order."""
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
    """Partition stable evaluation indices or shuffle training indices by epoch."""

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
        """Set the training epoch before starting the next iterator."""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Epoch must be a nonnegative integer")
        self.epoch = epoch

    def __len__(self) -> int:
        if self.drop_last:
            return self.count // self.num_replicas
        return max(
            0, (self.count - self.rank + self.num_replicas - 1) // self.num_replicas
        )

    def __iter__(self) -> Iterator[int]:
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
