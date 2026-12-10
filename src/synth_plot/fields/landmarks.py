"""Place landmarks and rasterize their heatmaps.

Use landmark_fields to identify endpoints and extrema. Pass its raster to
landmark_heatmaps to obtain Gaussian responses.
"""

from collections.abc import Set

import numpy as np

from ..sample.records import Instance
from ..sample.types import JSON, Array

LANDMARK_TARGETS = frozenset(("landmark", "landmark_heatmap"))


def update_landmarks(
    instances: list[Instance],
    shape: tuple[int, int],
    requested: Set[str],
    sigma: float,
    maps: dict[str, Array],
    metadata: dict[str, JSON],
    *,
    records: bool = False,
) -> None:
    """Refresh requested landmark outputs from the current path visibility.

    Args:
        instances: Series paths with updated visibility.
        shape: Raster height and width.
        requested: Target names to produce.
        sigma: Heatmap standard deviation in pixels.
        maps: Target arrays to update.
        metadata: Chart metadata to update.
        records: Refresh the metadata records even when no landmark raster is
            requested. No map is added.

    Raises:
        ValueError: An existing landmark map has no retained paths.
    """
    if requested.isdisjoint(LANDMARK_TARGETS) and not records:
        return
    if not instances and not LANDMARK_TARGETS.isdisjoint(maps):
        raise ValueError("Landmark transforms require retained instance paths")
    labels, raster = landmark_fields(instances, shape)
    metadata["landmarks"] = labels
    if "landmark" in requested:
        maps["landmark"] = raster
    if "landmark_heatmap" in requested:
        maps["landmark_heatmap"] = landmark_heatmaps(raster, shape, sigma)


def landmark_fields(
    instances: list[Instance], shape: tuple[int, int]
) -> tuple[list[JSON], np.ndarray]:
    """Mark visible endpoints and global extrema on the pixel grid.

    Args:
        instances: Chart series or the requested number of series.
        shape: Raster height and width, in array order.

    Returns:
        A tuple of landmark records and a raster of landmark class positions.
    """
    height, width = shape
    labels: list[JSON] = []
    raster = np.zeros((len(instances), height, width), dtype=np.uint8)
    for item in instances:
        if not len(item.path_data):
            continue
        ys = item.path_data[:, 1]
        for kind, index, bit in (
            ("start", 0, 1),
            ("end", len(ys) - 1, 2),
            ("minimum", int(np.argmin(ys)), 4),
            ("maximum", int(np.argmax(ys)), 8),
        ):
            x, y = item.path_image[index]
            labels.append(
                {
                    "instance": item.id,
                    "kind": kind,
                    "index": index,
                    "image": [float(x), float(y)],
                    "visible": bool(item.visible[index]),
                }
            )
            if item.visible[index] and 0 <= x < width and 0 <= y < height:
                raster[item.id - 1, int(y), int(x)] |= bit
    return labels, raster


def landmark_heatmaps(raster: Array, shape: tuple[int, int], sigma: float) -> Array:
    """Center each Gaussian on the center of the containing landmark pixel.

    A continuous keypoint can differ from that pixel center by half a pixel
    on each axis. The four channels are start, end, minimum, and maximum.

    Args:
        raster: Landmark class positions used to place heatmap responses.
        shape: Raster height and width, in array order.
        sigma: Gaussian standard deviation in pixels.

    Returns:
        Gaussian heatmaps on the input pixel grid.
    """
    height, width = shape
    heatmaps = np.zeros((len(raster), 4, height, width), dtype=np.float32)
    radius = min(int(np.ceil(3 * sigma)), max(height, width))
    bits = (1, 2, 4, 8)
    for series, layer in enumerate(raster):
        for channel, bit in enumerate(bits):
            for row, col in np.argwhere(layer & bit):
                top, bottom = (
                    max(0, row - radius),
                    min(height, row + radius + 1),
                )
                left, right = max(0, col - radius), min(width, col + radius + 1)
                y, x = np.ogrid[top:bottom, left:right]
                heatmaps[series, channel, top:bottom, left:right] = np.exp(
                    -((x - col) ** 2 + (y - row) ** 2) / (2 * sigma**2)
                )
    return heatmaps
