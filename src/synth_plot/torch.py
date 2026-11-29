"""Optional PyTorch adapter. Import this module after installing the torch extra."""

from dataclasses import dataclass
from typing import TypeVar

import torch

from .dataset import Dataset
from .model import Sample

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
