"""Field types for padded PyTorch batches."""

from typing import Annotated

import torch

from ..sample.types import LandmarkKind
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

type _ImageValid = Annotated[
    torch.Tensor,
    describe_field("Boolean (batch, height, width) mask of original image pixels."),
]
type _Dense = Annotated[
    dict[str, torch.Tensor],
    describe_field("Padded map tensors with their original spatial and channel order."),
]
type _Supervision = Annotated[
    dict[str, torch.Tensor],
    describe_field("Boolean eligibility tensor for each dense target."),
]
type _Boxes = Annotated[
    torch.Tensor,
    describe_field(
        "Float32 (batch, slot, 4) image-edge boxes. Edges can lie outside the image."
    ),
]
type _BoxPresent = Annotated[
    torch.Tensor, describe_field("Boolean (batch, slot) mask of present box records.")
]
type _ClippedBoxes = Annotated[
    torch.Tensor,
    describe_field(
        "Float32 (batch, slot, 4) boxes clipped to each original image. "
        "Zero where the box has no area inside the image."
    ),
]
type _BoxInFrame = Annotated[
    torch.Tensor,
    describe_field(
        "Boolean (batch, slot) mask of present boxes with area inside the image."
    ),
]
type _BoxLabels = Annotated[
    list[list[str]], describe_field("Artist labels in occupied box slot order.")
]
type _Keypoints = Annotated[
    torch.Tensor,
    describe_field("Float32 image-edge keypoints in (batch, slot, 2) order."),
]
type _KeypointPresent = Annotated[
    torch.Tensor,
    describe_field("Boolean (batch, slot) mask of present keypoint records."),
]
type _KeypointVisible = Annotated[
    torch.Tensor, describe_field("Boolean (batch, slot) mask of visible keypoints.")
]
type _KeypointLabels = Annotated[
    list[list[tuple[int, LandmarkKind]]],
    describe_field("One-based series IDs and landmark kinds in occupied slot order."),
]
