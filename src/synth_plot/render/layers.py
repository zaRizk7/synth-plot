"""Capture the requested Agg raster layers and spatial paths."""

from collections.abc import Sequence
from copy import copy

import msgspec
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.colors import to_hex

from ..model import JSON, Coordinates, Points
from .artists import SeriesArtists
from .geometry import native_points


class RenderResult(msgspec.Struct):
    image: np.ndarray
    coordinates: Coordinates
    metadata: dict[str, JSON]
    observations: list[Points]
    observations_image: list[Points]
    vertices: list[Points]
    strokes: list[dict[str, JSON]]
    draw_order: tuple[int, ...]
    front: np.ndarray | None = None
    ink: np.ndarray | None = None
    geometric: np.ndarray | None = None
    center: np.ndarray | None = None
    unclipped: np.ndarray | None = None


def raster(artist: Artist, layer: RendererAgg) -> np.ndarray:
    layer.clear()
    artist.draw(layer)
    return np.asarray(layer.buffer_rgba())[:, :, 3].astype(np.float32) / 255


def capture_layers(
    result: RenderResult,
    ax: Axes,
    artists: SeriesArtists,
    occluders: Sequence[Artist],
    dpi: float,
    *,
    centerline: bool,
    unclipped: bool,
    geometric: bool,
) -> None:
    """Rasterize the scene once per requested layer."""
    height, width = result.image.shape[:2]
    original, vertices, lines = artists.original, artists.vertices, artists.lines
    result.observations = original
    result.observations_image = [
        native_points(points, ax.transData, height) for points in original
    ]
    result.vertices = [native_points(path, ax.transData, height) for path in vertices]
    result.strokes = [
        {
            "color": to_hex(line.get_color()),
            "width_pt": line.get_linewidth(),
            "line_style": str(line.get_linestyle()),
            "marker": str(line.get_marker()),
            "opacity": line.get_alpha(),
        }
        for line in lines
    ]
    layer = RendererAgg(width, height, dpi)
    shape = (len(lines), height, width)
    result.ink = np.empty(shape, dtype=np.float32)
    result.front = np.ones((height, width), dtype=np.float32)
    for artist in occluders:
        result.front *= 1 - raster(artist, layer)
    if centerline:
        result.center = np.empty(shape, dtype=bool)
    if unclipped:
        result.unclipped = np.empty(shape, dtype=bool)
    if geometric:
        result.geometric = np.empty(shape, dtype=np.float32)
    for index, line in enumerate(lines):
        result.ink[index] = raster(line, layer)
        if result.geometric is not None:
            proxy = copy(line)
            proxy.set_alpha(1)
            result.geometric[index] = raster(proxy, layer)
        if result.unclipped is not None:
            proxy = copy(line)
            proxy.set_clip_on(False)
            result.unclipped[index] = raster(proxy, layer) > 0
        if result.center is not None:
            proxy = copy(line)
            proxy.set(
                clip_on=True,
                linewidth=72 / dpi,
                linestyle="-",
                alpha=1,
                marker="None",
            )
            result.center[index] = raster(proxy, layer) > 0
