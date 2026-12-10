"""Place a source chart in the output image, warp it, and choose its size."""

from __future__ import annotations

import math
from collections.abc import Collection

import numpy as np
from msgspec import Struct

from ..sample.records import Sample
from ..sample.types import Array, Box, Points
from ..utils.digest import identity_digest
from ..views.transforms import Warp, valid_region, warp_sample
from .definition import Geometry, Size
from .types import _SourceSize, _Warp


class Transform(Struct, frozen=True):
    """Placement of one source chart in the output image. Build it with `place`."""

    warp: _Warp[Warp]
    source: _SourceSize

    def to_output(self, points: Points) -> Points:
        """Map source pixels to output pixels.

        Args:
            points: `(..., 2)` x and y in source pixels.

        Returns:
            The points in output pixels.
        """
        return self.warp.points(points)

    def to_source(self, points: Points) -> Points:
        """Map output pixels to source pixels.

        Args:
            points: `(..., 2)` x and y in output pixels.

        Returns:
            The points in source pixels.
        """
        return self.warp.inverse(self.source).points(points)

    def content(self) -> Box:
        """Return the placed source rectangle in output pixels.

        `place` puts the content on whole output pixels. The edges are rounded
        to remove the rounding error of the scale.

        Returns:
            Whole-pixel edges in left, top, right, bottom order.
        """
        width, height = self.source
        left, top, right, bottom = self.warp.box((0.0, 0.0, width, height))
        return (
            float(round(left)),
            float(round(top)),
            float(round(right)),
            float(round(bottom)),
        )


def place(source: tuple[int, int], size: Size, geometry: Geometry) -> Transform:
    """Place a source chart in one output size by the geometry's mode.

    `none` keeps the chart. `resize` stretches it to the size. `letterbox`
    fits it inside the size with whole-pixel content at the geometry's
    alignment. `shorter_side` scales the shorter side to the size's shorter
    side unless the longer side would exceed the size's longer side, and
    outputs the scaled chart.

    Args:
        source: Source chart width and height in pixels.
        size: Output size.
        geometry: Placement mode and letterbox alignment.

    Returns:
        The source-to-output placement.
    """
    width, height = source
    if geometry.mode == "none":
        return Transform(Warp((1.0, 1.0), (0.0, 0.0), source), source)
    if geometry.mode == "resize":
        scale = (size.width / width, size.height / height)
        return Transform(Warp(scale, (0.0, 0.0), (size.width, size.height)), source)
    if geometry.mode == "letterbox":
        factor = min(size.width / width, size.height / height)
    else:
        factor = min(
            min(size.width, size.height) / min(width, height),
            max(size.width, size.height) / max(width, height),
        )
    content = (max(1, round(width * factor)), max(1, round(height * factor)))
    scale = (content[0] / width, content[1] / height)
    if geometry.mode == "shorter_side":
        return Transform(Warp(scale, (0.0, 0.0), content), source)
    offset = (
        ((size.width - content[0]) // 2, (size.height - content[1]) // 2)
        if geometry.align == "center"
        else (0, 0)
    )
    return Transform(
        Warp(scale, (float(offset[0]), float(offset[1])), (size.width, size.height)),
        source,
    )


def apply_geometry(
    sample: Sample,
    transform: Transform,
    geometry: Geometry,
    *,
    maps: Collection[str],
) -> tuple[Sample, Array]:
    """Warp a chart by a placement and mark the pixels that show the chart.

    An identity placement returns the chart itself. Build `transform` with
    `place`, whose scales are positive and offsets are whole pixels.

    Args:
        sample: Source chart.
        transform: Placement from `place`.
        geometry: Fill color for the pixels outside the chart.
        maps: Names of the maps to resample when the chart is warped. A
            warp drops the other maps; an identity placement keeps them all.

    Returns:
        The warped chart and a boolean `(H, W)` mask that is true where the
        output pixel centre lies inside the placed chart.
    """
    width, height = transform.source
    if transform.warp == Warp((1.0, 1.0), (0.0, 0.0), (width, height)):
        return sample, valid_region(sample)
    warped = warp_sample(
        sample, transform.warp, maps=maps, antialias=True, fill=geometry.fill
    )
    left, top, right, bottom = (int(edge) for edge in transform.content())
    inside = np.zeros(warped.image.shape[:2], dtype=bool)
    inside[top:bottom, left:right] = True
    return warped, valid_region(warped) & inside


def choose_size(geometry: Geometry, *, key: str) -> int:
    """Pick the index of one output size, with the geometry's weights.

    The same key and geometry always give the same index.

    Args:
        geometry: Sizes and their weights.
        key: Text that identifies the draw, such as a chart or batch key.

    Returns:
        Index into `geometry.size`.
    """
    draw = int(identity_digest(["loading.size", key])[:16], 16) / 16**16
    edges = np.cumsum(geometry.weights)
    index = int(np.searchsorted(edges, draw * edges[-1], side="right"))
    return min(index, len(geometry.size) - 1)


def aspect_group(geometry: Geometry, source: tuple[int, int]) -> int:
    """Pick the size whose aspect ratio is closest to the chart's.

    Args:
        geometry: Output sizes.
        source: Source chart width and height in pixels.

    Returns:
        Index into `geometry.size`, by the smallest absolute log ratio of the
        aspect ratios. The first size wins a tie.
    """
    target = math.log(source[0] / source[1])
    gaps = [abs(math.log(size.width / size.height) - target) for size in geometry.size]
    return gaps.index(min(gaps))


def size_for(
    geometry: Geometry,
    *,
    source: tuple[int, int],
    sample_id: str,
    batch_key: str | None,
) -> int:
    """Pick the output size index of one chart by the geometry's `choose` rule.

    `chart` draws by the sample ID. `batch` draws by the batch key, or by the
    sample ID when there is no batch key. `aspect` takes the closest aspect
    ratio.

    Args:
        geometry: Sizes, weights, and the choose rule.
        source: Source chart width and height in pixels.
        sample_id: Identity of the chart.
        batch_key: Key shared by the charts of one batch, or None.

    Returns:
        Index into `geometry.size`.
    """
    if geometry.choose == "aspect":
        return aspect_group(geometry, source)
    if geometry.choose == "batch" and batch_key is not None:
        return choose_size(geometry, key=batch_key)
    return choose_size(geometry, key=sample_id)
