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
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.transforms import Bbox
from msgspec import Struct
from numpy.typing import NDArray

from ..sample.coordinates import Coordinates
from ..sample.types import Box, Points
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


def stroke_segments(
    paths: Sequence[tuple[Points, NDArray[np.int64]]],
    shape: tuple[int, int],
    clip: Box,
) -> NDArray[np.bool_]:
    """Draw path segments as solid one pixel Agg lines, one layer per path.

    Path simplification is off, as it is when a chart is rendered.

    Args:
        paths: Pairs of top-left pixel points and the segment index pairs to
            draw. Segments that share an end point join into one run.
        shape: Raster height and width.
        clip: Clip box `(left, top, right, bottom)` in raster pixels.

    Returns:
        Boolean array of shape `(len(paths), h, w)`, true where coverage is
        above zero.
    """
    height, width = shape
    layer = RendererAgg(width, height, 72)
    left, top, right, bottom = clip
    box = Bbox([[left, height - bottom], [right, height - top]])
    lines = np.zeros((len(paths), height, width), dtype=bool)
    for index, (points, edges) in enumerate(paths):
        if not len(edges):
            continue
        path = _segment_path(points, edges, height)
        path.should_simplify = False
        line = PathPatch(
            path,
            facecolor="none",
            edgecolor="black",
            linewidth=1,
            linestyle="-",
            capstyle="projecting",
            joinstyle="round",
            snap=False,
        )
        line.set_clip_box(box)
        line.set_clip_on(True)
        lines[index] = raster(line, layer) > 0
    return lines


def _segment_path(points: Points, edges: NDArray[np.int64], height: int) -> Path:
    """Chain segments into runs, starting a new run where one does not continue.

    Args:
        points: `(N, 2)` x and y pixels with the origin at the top left.
        edges: `(E, 2)` start and stop indices into `points`, one row per
            segment, in drawing order.
        height: Raster height in pixels, which flips y to a bottom origin.

    Returns:
        Display-space path with y up.
    """
    display = points.astype(np.float64)
    display[:, 1] = height - display[:, 1]
    starts, stops = edges[:, 0], edges[:, 1]
    chained = np.concatenate(([False], starts[1:] == stops[:-1]))
    ends = np.cumsum(np.where(chained, 1, 2))
    vertices = np.empty((ends[-1], 2))
    codes = np.empty(len(vertices), dtype=np.uint8)
    vertices[ends - 1] = display[stops]
    codes[ends - 1] = Path.LINETO
    fresh = ends[~chained] - 2
    vertices[fresh] = display[starts[~chained]]
    codes[fresh] = Path.MOVETO
    return Path(vertices, codes)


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
