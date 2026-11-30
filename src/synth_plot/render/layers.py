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
from .artists import SeriesArtists
from .geometry import native_points
from .types import (
    _Center,
    _Coordinates,
    _DrawOrder,
    _Front,
    _Geometric,
    _Image,
    _Ink,
    _LayersVertices,
    _Metadata,
    _Observations,
    _ObservationsImage,
    _Strokes,
    _Unclipped,
)


class RenderResult(Struct):
    """Native geometry, raster image, and optional artist coverage layers.

    Each coverage array is None when that layer was not requested."""

    image: _Image
    coordinates: _Coordinates[Coordinates]
    metadata: _Metadata
    observations: _Observations
    observations_image: _ObservationsImage
    vertices: _LayersVertices
    strokes: _Strokes
    draw_order: _DrawOrder
    front: _Front = None
    ink: _Ink = None
    geometric: _Geometric = None
    center: _Center = None
    unclipped: _Unclipped = None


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
