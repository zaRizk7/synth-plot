"""Field types for padded PyTorch batches."""

from typing import Annotated

import torch

from ..utils.metadata import describe_field

type _Images = Annotated[
    torch.Tensor,
    describe_field("Padded uint8 tensor in (sample, channel, height, width) order."),
]
type _ImageSizes = Annotated[
    torch.Tensor,
    describe_field("Original sizes as (height, width) pairs in batch order."),
]
type _Samples[T] = Annotated[
    list[T],
    describe_field("Unpadded samples and their aligned ragged targets."),
]
