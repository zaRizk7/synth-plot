"""Create chart series, uncertainty artists, and foreground decorations.

Use draw_series to create artists in scene order. Draw legends, annotations, and
foreground occluders from resolved settings.
"""

from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import Collection
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from msgspec import Struct

from ..sample.coordinates import AxisScale
from ..sample.types import Points
from ..sampling import Scene
from ..sampling.curves import Curve
from ..spec.records import Appearance
from .agg import FontProperties


class SeriesArtists(Struct):
    """Matplotlib artists grouped by series and by role.

    Attributes:
        lines: Rendered line artists in series order.
        original: Original observation coordinates in data units.
        vertices: Plotted path vertices in data units, including breaks.
        distractors: Foreground artists such as legends, labels, and occluders.
    """

    lines: list[Line2D]
    original: list[Points]
    vertices: list[Points]
    distractors: list[tuple[str, int, Collection]]


def _line_data(curve: Curve) -> tuple[Points, Points]:
    """Build plotted coordinates with breaks between disconnected observations.

    Args:
        curve: One sampled expression and its observation data.

    Returns:
        A tuple of x and y data values with missing observations marked by NaN.
    """
    observations = np.column_stack((curve.x, curve.values()))
    path = []
    for k, point in enumerate(observations):
        if curve.observed[k]:
            path.append(point)
        if k < len(curve.breaks) and (
            curve.breaks[k] or not curve.observed[k] or not curve.observed[k + 1]
        ):
            path.append([np.nan, np.nan])
    return observations, np.asarray(path, dtype=float)


def _uncertainty(
    values: Points, curve: Curve, scale: AxisScale, paint: Appearance
) -> tuple[Points, Points]:
    """Compute lower and upper uncertainty values for each observation.

    Args:
        values: Values to process in their input order.
        curve: One sampled expression and its observation data.
        scale: Axis scale that constrains valid data values.
        paint: Resolved layout, style, and artist options.

    Returns:
        Lower and upper error distances for each data value.
    """
    lower = np.full(len(values), curve.uncertainty)
    upper = np.full(len(values), curve.uncertainty_upper or curve.uncertainty)
    if scale.kind in ("log", "logit"):
        lower = np.minimum(lower, paint.log_uncertainty_limit * values)
        ceiling = 1 - values if scale.kind == "logit" else values
        upper = np.minimum(upper, paint.log_uncertainty_limit * ceiling)
    return lower, upper


def draw_series(
    ax: Axes,
    scene: Scene,
    paint: Appearance,
    zorders: dict[int, int],
    *,
    vertical: bool,
) -> SeriesArtists:
    """Draw each curve and its uncertainty artists.

    Args:
        ax: Matplotlib axes for the chart panel.
        scene: Chart layout and sampled curves.
        paint: Resolved layout, style, and artist options.
        zorders: Mapping of zero-based series indices to draw orders.
        vertical: Use the vertical-time axis orientation when true.

    Returns:
        The lines and layers of their supporting artists, in series index order.
    """
    lines: list[Line2D] = []
    original: list[Points] = []
    vertices: list[Points] = []
    distractors: list[tuple[str, int, Collection]] = []
    for i, (curve, stroke) in enumerate(zip(scene.curves, paint.strokes, strict=True)):
        data, path = _line_data(curve)
        original.append(data[:, ::-1] if vertical else data)
        vertices.append(path[:, ::-1] if vertical else path)
        if curve.band:
            lower, upper = _uncertainty(path[:, 1], curve, scene.y_scale, paint)
            fill_band = ax.fill_betweenx if vertical else ax.fill_between
            band = fill_band(
                path[:, 0],
                path[:, 1] - lower,
                path[:, 1] + upper,
                alpha=paint.band_alpha,
                color=stroke.color,
                linewidth=0,
                zorder=1,
            )
            distractors.append(("band_edge", i + 1, band))
        if curve.errorbar:
            # Error bars appear only on observed points.
            lower, upper = _uncertainty(data[:, 1], curve, scene.y_scale, paint)
            errors = np.vstack((lower, upper))[:, curve.observed]
            observed_x, observed_y = data[curve.observed].T
            bars = ax.errorbar(
                observed_y if vertical else observed_x,
                observed_x if vertical else observed_y,
                xerr=errors if vertical else None,
                yerr=None if vertical else errors,
                fmt="none",
                color=stroke.color,
                alpha=paint.errorbar_alpha,
                linewidth=paint.errorbar_width,
                errorevery=paint.errorbar_stride,
                capsize=paint.errorbar_cap_size,
                zorder=2,
            )
            distractors.extend(("error_bar", i + 1, artist) for artist in bars.lines[2])
        (line,) = ax.plot(
            *vertices[-1].T,
            color=stroke.color,
            linestyle=stroke.style,
            marker=stroke.marker,
            markersize=stroke.marker_size,
            linewidth=stroke.width,
            alpha=stroke.alpha,
            antialiased=stroke.antialias,
            snap=False,
            label=f"Series {i + 1}",
            zorder=zorders[i],
        )
        lines.append(line)
    return SeriesArtists(lines, original, vertices, distractors)


def draw_legend(
    ax: Axes,
    lines: list[Line2D],
    legend_indices: tuple[int, ...],
    paint: Appearance,
    font_file: Path | None,
    *,
    sparkline: bool,
) -> Legend | None:
    """Draw the legend in the requested order.

    Args:
        ax: Matplotlib axes for the chart panel.
        lines: Line artists in series index order.
        legend_indices: Zero-based curve indices in legend display order.
        paint: Resolved layout, style, and artist options.
        font_file: Explicit Matplotlib font file, if the resolved font needs
            one.
        sparkline: Use the simplified sparkline presentation when true.

    Returns:
        The legend artist, or None if the chart has no legend.
    """
    font_size = paint.font_size
    if paint.legend_location is not None and not sparkline:
        legend = ax.legend(
            handles=[lines[index] for index in legend_indices],
            loc=paint.legend_location,
            fontsize=max(4, font_size - 2),
            facecolor=paint.panel,
            labelcolor=paint.ink,
            framealpha=paint.legend_alpha,
            prop=(
                {"family": paint.font, "size": font_size - 2}
                if font_file is None
                else FontProperties(fname=font_file, size=max(4, font_size - 2))
            ),
        )
        legend.set_zorder(100_000)
        return legend
    return None


def draw_occluder(ax: Axes, paint: Appearance) -> Rectangle | None:
    """Draw the optional foreground rectangle.

    Args:
        ax: Matplotlib axes for the chart panel.
        paint: Resolved layout, style, and artist options.

    Returns:
        The occluder artist, or None if the chart has no occluder.
    """
    if paint.occluder is not None:
        left, bottom, width_fraction, height_fraction = paint.occluder
        rect = Rectangle(
            (left, bottom),
            width_fraction,
            height_fraction,
            color=paint.background,
            alpha=paint.occluder_alpha,
            zorder=100_001,
            transform=ax.transAxes,
        )
        ax.add_patch(rect)
        return rect
    return None


def draw_annotation(
    ax: Axes, paint: Appearance, font_settings: dict[str, Any], *, sparkline: bool
) -> Text | None:
    """Draw the optional foreground label.

    Args:
        ax: Matplotlib axes for the chart panel.
        paint: Resolved layout, style, and artist options.
        font_settings: Matplotlib keyword arguments for the label font.
        sparkline: Use the simplified sparkline presentation when true.

    Returns:
        The label artist, or None if the chart has no foreground label.
    """
    font_size = paint.font_size
    if paint.annotation is not None and not sparkline:
        annotation = ax.text(
            *paint.annotation_position,
            paint.annotation,
            transform=ax.transAxes,
            fontsize=max(4, font_size - 2),
            color=paint.ink,
            zorder=100_002,
        )
        annotation.set(**font_settings)
        return annotation
    return None
