"""Read native chart geometry from the final Agg drawing.

Call these functions after drawing the chart. They convert Matplotlib's display
coordinates to image coordinates with a top-left origin.
"""

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.collections import Collection
from matplotlib.legend import Legend
from matplotlib.text import Text
from matplotlib.transforms import Transform

from ..sample.coordinates import AxisScale, Coordinates
from ..sample.types import JSON, Points


def _box(artist: Artist, renderer: RendererAgg, height: int) -> list[JSON]:
    """Return one artist's bounding box in top-left image coordinates.

    Args:
        artist: Matplotlib artist to measure or draw.
        renderer: Agg renderer used to measure the native artist geometry.
        height: Image height in pixels.

    Returns:
        One artist's bounding box in top-left image coordinates.
    """
    bounds = artist.get_window_extent(renderer)
    return [
        float(bounds.x0),
        float(height - bounds.y1),
        float(bounds.x1),
        float(height - bounds.y0),
    ]


def native_points(data: Points, transform: Transform, height: int) -> Points:
    """Map data through a native transform and flip the image y axis.

    Args:
        data: Array of data-coordinate (x, y) pairs.
        transform: Mapping or callable applied to the supplied data or sample.
        height: Image height in pixels.

    Returns:
        Transformed pixel positions with the origin at the top left.
    """
    points = transform.transform(data)
    points[:, 1] = height - points[:, 1]
    return points


def coordinates_from_axes(
    x_scale: AxisScale,
    y_scale: AxisScale,
    ax: Axes,
    height: int,
    *,
    precise_logit: bool,
) -> Coordinates:
    """Compute the coordinate mapping from the drawn axes.

    Args:
        x_scale: Transform for the data x axis.
        y_scale: Transform for the data y axis.
        ax: Matplotlib axes for the chart panel.
        height: Image height in pixels.
        precise_logit: Use the stable inverse for logit coordinates.

    Returns:
        The scale and offset mapping into top-left image coordinates.
    """
    display = ax.transData.get_affine().get_matrix()
    return Coordinates(
        x_scale,
        y_scale,
        (float(display[0, 0]), -float(display[1, 1])),
        (float(display[0, 2]), float(height - display[1, 2])),
        (
            float(ax.bbox.x0),
            float(height - ax.bbox.y0),
            float(ax.bbox.x1),
            float(height - ax.bbox.y1),
        ),
        precise_logit,
    )


def _tick(text: Text, location: float, renderer: RendererAgg, height: int) -> JSON:
    """Describe one tick and its text extent.

    Args:
        text: Input text to parse.
        location: Tick position in data coordinates.
        renderer: Agg renderer used to measure the native artist geometry.
        height: Image height in pixels.

    Returns:
        A tick record with the data value, label text, and image bounds.
    """
    return {
        "value": float(location),
        "text": text.get_text(),
        "box": _box(text, renderer, height),
    }


def _anatomy(
    ax: Axes,
    legend: Legend | None,
    annotation: Text | None,
    coordinates: Coordinates,
    renderer: RendererAgg,
    height: int,
    legend_order: tuple[int, ...],
) -> dict[str, JSON]:
    """Collect plot, tick, label, and legend geometry from artists.

    Args:
        ax: Matplotlib axes for the chart panel.
        legend: Rendered legend, if the chart has one.
        annotation: Foreground annotation artist, if present.
        coordinates: Mapping between axis data and image pixels.
        renderer: Agg renderer used to measure the native artist geometry.
        height: Image height in pixels.
        legend_order: Desired legend order as one-based instance IDs.

    Returns:
        Axes, labels, ticks, legend, and annotation geometry in image pixels.
    """
    labels = {
        "title": ax.title,
        "x_label": ax.xaxis.label,
        "y_label": ax.yaxis.label,
        "x_offset": ax.xaxis.offsetText,
        "y_offset": ax.yaxis.offsetText,
    }
    if annotation is not None:
        labels["annotation"] = annotation
    anatomy: dict[str, JSON] = {
        "axes": _box(ax, renderer, height),
        "text": {
            name: {"text": artist.get_text(), "box": _box(artist, renderer, height)}
            for name, artist in labels.items()
            if ax.axison and artist.get_text()
        },
        "x_limits": [float(value) for value in ax.get_xlim()],
        "y_limits": [float(value) for value in ax.get_ylim()],
        "pixel_scale": list(coordinates.scale),
        "pixel_offset": list(coordinates.offset),
    }
    for key, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        lower, upper = sorted(axis.get_view_interval())
        anatomy[f"{key}_ticks"] = [
            _tick(tick.label1, tick.get_loc(), renderer, height)
            for tick in axis.get_major_ticks()
            if ax.axison
            and lower <= tick.get_loc() <= upper
            and tick.label1.get_text()
            and tick.label1.get_visible()
        ]
    if legend is not None:
        anatomy["legend"] = {
            "box": _box(legend, renderer, height),
            "entries": [
                {
                    "text": text.get_text(),
                    "box": _box(text, renderer, height),
                    "instance": index + 1,
                }
                for index, text in zip(legend_order, legend.get_texts(), strict=True)
            ],
        }
    return anatomy


def capture_anatomy(
    ax: Axes,
    legend: Legend | None,
    annotation: Text | None,
    coordinates: Coordinates,
    renderer: RendererAgg,
    height: int,
    legend_indices: tuple[int, ...],
    distractors: list[tuple[str, int, Collection]],
    *,
    include_distractors: bool,
) -> dict[str, JSON]:
    """Capture native label, legend, and distractor geometry.

    Args:
        ax: Matplotlib axes for the chart panel.
        legend: Rendered legend, if the chart has one.
        annotation: Foreground annotation artist, if present.
        coordinates: Mapping between axis data and image pixels.
        renderer: Agg renderer used to measure the native artist geometry.
        height: Image height in pixels.
        legend_indices: Zero-based curve indices in legend display order.
        distractors: Foreground artists that can hide the chart.
        include_distractors: Include the foreground artist bounds when true.

    Returns:
        JSON descriptions of the axes, text, and requested foreground artists.
    """
    chart = _anatomy(
        ax, legend, annotation, coordinates, renderer, height, legend_indices
    )
    if include_distractors:
        chart["distractors"] = [
            {
                "kind": kind,
                "instance": instance,
                "paths_image": [
                    native_points(
                        np.asarray(path.vertices, dtype=float),
                        artist.get_transform(),
                        height,
                    ).tolist()
                    for path in artist.get_paths()
                ],
            }
            for kind, instance, artist in distractors
        ]
    return chart
