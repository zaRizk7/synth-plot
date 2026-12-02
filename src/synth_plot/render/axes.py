"""Set axis scales, limits, labels, and chart framing.

Set scales and limits before drawing. Use draw_fitted to account for text
outside the image.
"""

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import AutoLocator

from ..sample.coordinates import AxisScale
from ..spec.records import Appearance
from .agg import FigureCanvasAgg, FontProperties


class _OpenUnitLocator(AutoLocator):
    """Keep distinct logit limits inside the open unit interval."""

    def nonsingular(self, v0: float, v1: float) -> tuple[float, float]:
        """Keep valid input limits when their logit coordinates are distinct.

        Args:
            v0: First proposed data limit.
            v1: Second proposed data limit.

        Returns:
            Validated limits in ascending order.
        """
        low, high = sorted((v0, v1))
        if 0 < low < high < 1:
            return low, high
        return super().nonsingular(v0, v1)


def set_scales(
    ax: Axes, x_scale: AxisScale, y_scale: AxisScale, *, precise_logit: bool
) -> None:
    """Use the selected Matplotlib or native axis scale.

    Args:
        ax: Matplotlib axes for the chart panel.
        x_scale: Transform for the data x axis.
        y_scale: Transform for the data y axis.
        precise_logit: Use stable logit transforms and open-domain limits.
    """
    for name, scale in (("x", x_scale), ("y", y_scale)):
        setter = getattr(ax, f"set_{name}scale")
        if scale.kind == "date":
            getattr(ax, f"{name}axis_date")()
        elif scale.kind in ("linear", "log"):
            setter(scale.kind)
        elif scale.kind == "symlog":
            setter("symlog", linthresh=scale.linthresh)
        else:
            inverse = partial(scale.inverse, precise_logit=precise_logit)
            setter("function", functions=(scale.forward, inverse))
            if scale.kind == "logit":
                if precise_logit:
                    getattr(ax, f"{name}axis").set_major_locator(_OpenUnitLocator())
                # Error bars query the affine transform before final limits.
                getattr(ax, f"set_{name}lim")(
                    np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)
                )


def style_axes(
    ax: Axes,
    paint: Appearance,
    *,
    vertical: bool,
    sparkline: bool,
    font_file: Path | None,
    font_settings: dict[str, Any],
) -> None:
    """Apply the frame, grid, and text settings.

    Args:
        ax: Matplotlib axes for the chart panel.
        paint: Resolved layout, style, and artist options.
        vertical: Use the vertical-time axis orientation when true.
        sparkline: Use the simplified sparkline presentation when true.
        font_file: Explicit Matplotlib font file, if the resolved font needs
            one.
        font_settings: Matplotlib keyword arguments for the label font.
    """
    font_size = paint.font_size
    title, x_quantity, x_unit, y_quantity, y_unit = paint.axis_labels(vertical=vertical)
    x_label = x_quantity if x_unit == "1" else f"{x_quantity} ({x_unit})"
    y_label = y_quantity if y_unit == "1" else f"{y_quantity} ({y_unit})"
    for label in (ax.set_title(title), ax.set_xlabel(x_label), ax.set_ylabel(y_label)):
        label.set(**font_settings, fontsize=font_size, color=paint.ink)
    ax.tick_params(colors=paint.ink, labelsize=max(4, font_size - 1), direction="out")
    if font_file is not None:
        tick_font = FontProperties(fname=font_file, size=max(4, font_size - 1))
        for axis in (ax.xaxis, ax.yaxis):
            for label in (*axis.get_ticklabels(), axis.get_offset_text()):
                label.set_fontproperties(tick_font)
    for spine in ax.spines.values():
        spine.set_color(paint.ink)
    if not paint.frame:
        ax.spines[["top", "right"]].set_visible(False)
    if paint.grid_axis != "none":
        ax.grid(
            axis=paint.grid_axis,
            linewidth=paint.grid_width,
            color=paint.grid_color,
            linestyle=paint.grid_style,
        )
    if sparkline:
        ax.set_axis_off()
    ax.set_axisbelow(True)


def set_limits(
    ax: Axes,
    x_scale: AxisScale,
    y_scale: AxisScale,
    x_limits: tuple[float, float] | None,
    *,
    vertical: bool,
    reverse_x: bool,
    reverse_y: bool,
    precise_logit: bool,
) -> None:
    """Set domain-aware bounds and apply clipping and axis reversal.

    Args:
        ax: Matplotlib axes for the chart panel.
        x_scale: Transform for the data x axis.
        y_scale: Transform for the data y axis.
        x_limits: Lower and upper x data limits before reversal.
        vertical: Use the vertical-time axis orientation when true.
        reverse_x: Reverse the x data axis when true.
        reverse_y: Reverse the y data axis when true.
        precise_logit: Use the stable inverse for logit coordinates.
    """
    # A function scale has no domain-aware autoscaling. The inverse of exp
    # requires positive input even when Matplotlib adds a margin.
    for name, scale, limits in (
        ("x", x_scale, ax.dataLim.intervalx),
        ("y", y_scale, ax.dataLim.intervaly),
    ):
        if scale.kind == "logit":
            low, high = scale.forward(np.asarray(limits))
            margin = 0.05 * (high - low) if high != low else 0.1
            bounds = scale.inverse(
                np.array([low - margin, high + margin]), precise_logit=precise_logit
            )
            if precise_logit:
                bounds[0] = min(bounds[0], limits[0])
                bounds[1] = max(bounds[1], limits[1])
                if bounds[0] == bounds[1]:
                    bounds[0] = max(
                        np.nextafter(bounds[0], 0.0), np.nextafter(0.0, 1.0)
                    )
                    bounds[1] = min(
                        np.nextafter(bounds[1], 1.0), np.nextafter(1.0, 0.0)
                    )
            getattr(ax, f"set_{name}lim")(*bounds)
        elif scale.kind == "exponential":
            low, high = scale.forward(np.asarray(limits))
            margin = max(0.05 * (high - low), 0.01 * low)
            bounds = scale.inverse(
                np.array([max(low / 2, low - margin), high + margin])
            )
            getattr(ax, f"set_{name}lim")(*bounds)
    if x_limits is not None:
        limit_time = ax.set_ylim if vertical else ax.set_xlim
        limit_time(*x_limits)
    if reverse_x:
        ax.invert_xaxis()
    if reverse_y:
        ax.invert_yaxis()


def draw_fitted(canvas: FigureCanvasAgg, ax: Axes, width: int, height: int) -> None:
    """Draw the canvas and fit text inside the image.

    Args:
        canvas: Agg canvas that owns the chart.
        ax: Matplotlib axes for the chart panel.
        width: Image width in pixels.
        height: Image height in pixels.
    """
    canvas.draw()
    pixels = ax.get_tightbbox(canvas.get_renderer())
    if pixels is None:
        return
    padding = 3.0
    left = max(0.0, padding - pixels.x0) / width
    bottom = max(0.0, padding - pixels.y0) / height
    right = max(0.0, pixels.x1 - width + padding) / width
    top = max(0.0, pixels.y1 - height + padding) / height
    if left or bottom or right or top:
        panel = ax.get_position()
        if panel.width - left - right >= 0.20 and panel.height - bottom - top >= 0.20:
            ax.set_position(
                (
                    panel.x0 + left,
                    panel.y0 + bottom,
                    panel.width - left - right,
                    panel.height - bottom - top,
                )
            )
            canvas.draw()
