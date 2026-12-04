"""Opt-in collation of dense and localization targets."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from ..fields import FIELD_TIERS
from ..fields.paths import nearest_segments
from ..sample.localization import Landmark
from ..sample.records import Profile, Sample
from ..sample.types import Array, Box, LandmarkKind
from . import types as batch_types
from .batch import Batch, collate

_SERIES_MAPS = {
    "amodal",
    "centerline",
    "coverage",
    "geometric_coverage",
    "landmark",
    "landmark_heatmap",
    "multilabel",
    "occluded_coverage",
    "unclipped",
    "visible_coverage",
    "visible_multilabel",
}
_NON_MAP_TARGETS = {"anatomy", "mathematics", "points"}


class TargetBatch(Batch):
    """Padded tensors and masks for a batch of supervised charts.

    Dense tensors keep their sample axis order with a leading batch axis.
    Boolean maps use bool, integer IDs use int64, and floats use float32.
    Invalid and padded entries contain zero. Index with supervision before
    reducing a loss. Localization coordinates are in the original image
    frame. Boxes keep their stored edges. The clipped boxes and in-frame mask
    describe the part of each box inside its original image. The keypoint
    masks distinguish a missing slot from an invisible point. Labels are in
    the same order as the corresponding occupied slots.
    """

    image_valid: batch_types._ImageValid
    dense: batch_types._Dense
    supervision: batch_types._Supervision
    boxes: batch_types._Boxes
    box_present: batch_types._BoxPresent
    clipped_boxes: batch_types._ClippedBoxes
    box_in_frame: batch_types._BoxInFrame
    box_labels: batch_types._BoxLabels
    keypoints: batch_types._Keypoints
    keypoint_present: batch_types._KeypointPresent
    keypoint_visible: batch_types._KeypointVisible
    keypoint_labels: batch_types._KeypointLabels

    def pin_memory(self) -> TargetBatch:
        """Pin all batch tensors for PyTorch's data loader.

        Returns:
            This batch with pinned tensor storage.
        """
        super().pin_memory()
        self.dense = {key: value.pin_memory() for key, value in self.dense.items()}
        self.supervision = {
            key: value.pin_memory() for key, value in self.supervision.items()
        }
        for name in (
            "image_valid",
            "boxes",
            "box_present",
            "clipped_boxes",
            "box_in_frame",
            "keypoints",
            "keypoint_present",
            "keypoint_visible",
        ):
            setattr(self, name, getattr(self, name).pin_memory())
        return self


def _boxes(sample: Sample) -> list[tuple[str, Box]]:
    """Collect present anatomy boxes in stable order.

    Returns:
        Box names and image-edge bounds in sample order.
    """
    anatomy = sample.anatomy
    if anatomy is None:
        return []
    boxes = [("axes", anatomy.axes)]
    boxes.extend((name, record.box) for name, record in anatomy.text.items())
    for axis, ticks in (("x", anatomy.x_ticks), ("y", anatomy.y_ticks)):
        boxes.extend((f"{axis}_tick:{i}", tick.box) for i, tick in enumerate(ticks))
    if anatomy.legend is not None:
        boxes.append(("legend", anatomy.legend.box))
        boxes.extend(
            (f"legend:{entry.instance}", entry.box) for entry in anatomy.legend.entries
        )
    return boxes


def _vector_support(sample: Sample) -> Array:
    """Find pixels with a nearest path for vector supervision.

    Returns:
        Boolean image-grid support for offset and tangent.
    """
    if "distance" in sample.maps:
        return np.isfinite(sample.maps["distance"])
    if "field_instance" in sample.maps:
        return np.not_equal(sample.maps["field_instance"], 0)
    profile = sample.target_profile or Profile()
    distance = nearest_segments(
        sample.paths_for_targets,
        sample.image.shape[:2],
        profile.field_radius,
        requested={"distance"},
    )["distance"]
    return np.asarray(np.isfinite(distance), dtype=bool)


def _affinity_supervision(
    shape: tuple[int, ...], steps: tuple[tuple[int, int], ...]
) -> Array:
    """Identify affinity entries with both pixels inside the source image.

    Returns:
        A mask in row, column, and displacement order.
    """
    h, w, _ = shape
    valid = np.zeros(shape, dtype=bool)
    for channel, (x, y) in enumerate(steps):
        left, right = max(0, -x), min(w, w - x)
        top, bottom = max(0, -y), min(h, h - y)
        if left < right and top < bottom:
            valid[top:bottom, left:right, channel] = True
    return valid


def _affinity_steps(
    inputs: list[tuple[int, Sample, Array]], channels: tuple[int, ...]
) -> tuple[tuple[int, int], ...]:
    """Require the same displacement for each affinity channel in the batch.

    Returns:
        The shared displacement order.
    """
    options = {
        (sample.target_profile or Profile()).affinity_steps for _, sample, _ in inputs
    }
    if len(options) != 1:
        raise ValueError("Batch affinity channels must use the same steps")
    steps = options.pop()
    if channels != (len(steps),):
        raise ValueError("Batch affinity channels must use the same steps")
    return steps


def _map_supervision(
    name: str,
    index: int,
    sample: Sample,
    array: Array,
    support: dict[int, Array],
    steps: tuple[tuple[int, int], ...],
) -> Array:
    """Apply the supervision policy for one source map.

    Returns:
        A mask with the same shape as the source map.
    """
    if name == "affinity":
        return _affinity_supervision(array.shape, steps)
    eligible = np.isfinite(array)
    if name in ("offset", "tangent"):
        if index not in support:
            support[index] = _vector_support(sample)
        eligible &= support[index][..., None]
    if name == "landmark_heatmap":
        eligible &= np.any(array > 0, axis=(-2, -1), keepdims=True)
    return eligible


def _field_batch(
    name: str,
    inputs: list[tuple[int, Sample, Array]],
    count: int,
    shape: tuple[int, int],
    support: dict[int, Array],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad one field to a shared batch layout and dtype.

    Returns:
        The padded values and their Boolean supervision mask.
    """
    series = name in _SERIES_MAPS
    first = inputs[0][2]
    channels = first.shape[1:-2] if series else first.shape[2:]
    layout = (
        (max(len(array) for _, _, array in inputs), *channels, *shape)
        if series
        else (*shape, *channels)
    )
    dtype = {"b": np.bool_, "f": np.float32, "i": np.int64, "u": np.int64}.get(
        first.dtype.kind
    )
    if dtype is None:
        raise ValueError(f"Unsupported dtype for target {name}")
    output = np.zeros((count, *layout), dtype=dtype)
    valid = np.zeros(output.shape, dtype=bool)
    steps = _affinity_steps(inputs, channels) if name == "affinity" else ()
    for i, sample, array in inputs:
        h, w = sample.image.shape[:2]
        expected = (len(array), *channels, h, w) if series else (h, w, *channels)
        if array.shape != expected or array.dtype.kind != first.dtype.kind:
            raise ValueError(f"Incompatible layout or dtype for target {name}")
        key = (
            (i, slice(len(array)), ..., slice(h), slice(w))
            if series
            else (i, slice(h), slice(w))
        )
        eligible = _map_supervision(name, i, sample, array, support, steps)
        output[key] = np.where(eligible, array, 0)
        valid[key] = eligible
    return torch.from_numpy(output), torch.from_numpy(valid)


def _dense(
    samples: list[Sample],
    fields: Sequence[str],
    shape: tuple[int, int],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Collate available maps, sharing vector support across fields.

    Returns:
        Values and equally shaped Boolean supervision masks by field name.
    """
    values: dict[str, torch.Tensor] = {}
    masks: dict[str, torch.Tensor] = {}
    support: dict[int, Array] = {}
    for name in fields:
        inputs = [
            (i, sample, sample.maps[name])
            for i, sample in enumerate(samples)
            if name in sample.maps
        ]
        if inputs:
            values[name], masks[name] = _field_batch(
                name, inputs, len(samples), shape, support
            )
    return values, masks


def _collate_boxes(
    samples: list[Sample],
) -> tuple[torch.Tensor, torch.Tensor, list[list[str]]]:
    """Pad the anatomy boxes while retaining their image frame and labels.

    Returns:
        Boxes, slot presence, and labels.
    """
    rows = [_boxes(sample) for sample in samples]
    boxes = torch.zeros((len(rows), max(map(len, rows)), 4), dtype=torch.float32)
    present = torch.zeros(boxes.shape[:-1], dtype=torch.bool)
    for i, row in enumerate(rows):
        for j, (_, box) in enumerate(row):
            boxes[i, j] = torch.tensor(box, dtype=torch.float32)
            present[i, j] = True
    return boxes, present, [[label for label, _ in row] for row in rows]


def _frame_boxes(
    boxes: torch.Tensor, present: torch.Tensor, sizes: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clip boxes to each original image and mark those with area inside it.

    Args:
        boxes: Padded boxes in left, top, right, bottom order.
        present: Mask of occupied box slots.
        sizes: Original image height and width for each sample.

    Returns:
        Clipped boxes with zero outside the frame, and the in-frame mask.
    """
    heights, widths = sizes.to(torch.float32).unbind(1)
    limits = torch.stack((widths, heights, widths, heights), dim=1)[:, None]
    clipped = torch.minimum(boxes.clamp(min=0), limits)
    inside = (
        present
        & (clipped[..., 2] > clipped[..., 0])
        & (clipped[..., 3] > clipped[..., 1])
    )
    return torch.where(inside[..., None], clipped, 0), inside


def _collate_landmarks(
    samples: list[Sample],
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, list[list[tuple[int, LandmarkKind]]]
]:
    """Pad keypoints, keeping presence distinct from visibility.

    Returns:
        Image coordinates, presence and visibility masks, and landmark labels.
    """
    rows: list[tuple[Landmark, ...]] = [sample.landmarks or () for sample in samples]
    points = torch.zeros((len(rows), max(map(len, rows)), 2), dtype=torch.float32)
    present = torch.zeros(points.shape[:-1], dtype=torch.bool)
    visible = torch.zeros_like(present)
    for i, row in enumerate(rows):
        for j, landmark in enumerate(row):
            points[i, j] = torch.tensor(landmark.image, dtype=torch.float32)
            present[i, j] = True
            visible[i, j] = landmark.visible
    return (
        points,
        present,
        visible,
        [[(point.instance, point.kind) for point in row] for row in rows],
    )


def collate_targets(
    samples: list[Sample], *, fields: Sequence[str] = ()
) -> TargetBatch:
    """Pad images and opt-in maps, boxes and keypoints from each sample.

    Args:
        samples: Ordered samples from an online or materialized dataset.
        fields: Map names to collate. A field absent from all samples is omitted.
            Absent samples for an included field have no valid supervision.
            Boxes and keypoints are collated whenever their records are present.

    Returns:
        A padded batch with original image sizes, samples, and supervision masks.

    Raises:
        ValueError: The batch is empty or a field is invalid.
    """
    unknown = set(fields) - (FIELD_TIERS.keys() - _NON_MAP_TARGETS)
    if unknown:
        raise ValueError(f"Unknown map fields: {', '.join(sorted(unknown))}")
    base = collate(samples)
    shape = (int(base.images.shape[-2]), int(base.images.shape[-1]))
    image_valid = torch.zeros((len(samples), *shape), dtype=torch.bool)
    for i, (h, w) in enumerate(base.image_sizes.tolist()):
        image_valid[i, :h, :w] = True
    boxes, box_present, box_labels = _collate_boxes(samples)
    clipped_boxes, box_in_frame = _frame_boxes(boxes, box_present, base.image_sizes)
    keypoints, keypoint_present, keypoint_visible, keypoint_labels = _collate_landmarks(
        samples
    )
    dense, supervision = _dense(samples, tuple(dict.fromkeys(fields)), shape)
    return TargetBatch(
        base.images,
        base.image_sizes,
        base.samples,
        image_valid,
        dense,
        supervision,
        boxes,
        box_present,
        clipped_boxes,
        box_in_frame,
        box_labels,
        keypoints,
        keypoint_present,
        keypoint_visible,
        keypoint_labels,
    )
