"""Capture the requested Agg raster layers and spatial paths.

Use capture_layers on a drawn figure to obtain the requested masks and paths in
the image coordinate system.
"""

from collections.abc import Sequence
from copy import copy

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.colors import to_hex
from msgspec import Struct

from ..sample.coordinates import Coordinates
from ..sample.types import JSON, Points
from .artists import SeriesArtists
from .geometry import native_points


class RenderResult(Struct):
    """Native geometry, raster image, and optional artist coverage layers.

    Each coverage array is None when that layer was not requested.

    Attributes:
        image: RGB image array in (height, width, channel) order.
        coordinates: Mapping between data and image coordinates.
        metadata: Geometry and artist information captured during rendering.
        observations: Original observations in data coordinates.
        observations_image: Original observation positions in top-left image
            coordinates.
        vertices: Native path vertices in top-left image coordinates.
        strokes: Resolved strokes in series index order.
        draw_order: One-based instance IDs in paint order.
        front: Coverage from foreground artists that occlude the series.
        ink: Per-series coverage from rendered line artists.
        geometric: Per-series continuous path coverage.
        center: Per-series centerline coverage.
        unclipped: Coverage from artists without plot clipping.
    """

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
    """Draw an individual artist on a transparent canvas and return its alpha.

    Args:
        artist: Matplotlib artist to measure or draw.
        layer: Reusable transparent Agg renderer.

    Returns:
        A float coverage array from zero to one.
    """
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
    """Rasterize the scene once per requested layer.

    Args:
        result: Record to update in place with native points and coverage.
        ax: Matplotlib axes for the chart panel.
        artists: Matplotlib artists grouped by series and role.
        occluders: Foreground artists to rasterize for coverage.
        dpi: Dots per inch of the resolved canvas.
        centerline: Capture centerline coverage when true.
        unclipped: Capture original geometry or ink beyond the visible plot when
            true.
        geometric: Capture the continuous geometric coverage layer when true.
    """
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
