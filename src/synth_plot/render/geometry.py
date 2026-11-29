"""Read native chart geometry from the final Agg drawing."""

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.collections import Collection
from matplotlib.legend import Legend
from matplotlib.text import Text
from matplotlib.transforms import Transform

from ..model import JSON, AxisScale, Coordinates, Points


def _box(artist: Artist, renderer: RendererAgg, height: int) -> list[JSON]:
    bounds = artist.get_window_extent(renderer)
    return [
        float(bounds.x0),
        float(height - bounds.y1),
        float(bounds.x1),
        float(height - bounds.y0),
    ]


def native_points(data: Points, transform: Transform, height: int) -> Points:
    points = transform.transform(data)
    points[:, 1] = height - points[:, 1]
    return points


def coordinates_from_axes(
    x_scale: AxisScale, y_scale: AxisScale, ax: Axes, height: int
) -> Coordinates:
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
    )


def _tick(text: Text, location: float, renderer: RendererAgg, height: int) -> JSON:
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
    """Capture native label, legend, and distractor geometry."""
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
