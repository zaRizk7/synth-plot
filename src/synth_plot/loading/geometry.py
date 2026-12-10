"""Place a source chart in the output image."""

from __future__ import annotations

from msgspec import Struct

from ..sample.types import Box, Points
from ..views.transforms import Warp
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
