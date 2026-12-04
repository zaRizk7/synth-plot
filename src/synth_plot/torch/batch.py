"""Image-only PyTorch batches."""

from __future__ import annotations

import torch
from msgspec import Struct

from ..sample.records import Sample
from .types import _Images, _ImageSizes, _Samples


class Batch(Struct):
    """Padded image tensor and ordered ragged sample targets."""

    images: _Images
    image_sizes: _ImageSizes
    samples: _Samples[Sample]

    def pin_memory(self) -> Batch:
        """Pin the image tensors for PyTorch's data loader.

        Returns:
            This batch with pinned tensor storage.
        """
        self.images = self.images.pin_memory()
        self.image_sizes = self.image_sizes.pin_memory()
        return self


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
