"""Axis scales and conversions between chart coordinate systems."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from msgspec import Struct, to_builtins
from msgspec.structs import replace

from .types import (
    _X,
    _Y,
    AxisKind,
    Box,
    ImagePoint,
    Points,
    ScaleKnots,
    ScalePower,
    SymLogThreshold,
    _Offset,
    _PlotBounds,
    _Scale,
)


class AxisScale(Struct, frozen=True):
    """An invertible axis transform for sampling, rendering, and replay."""

    kind: AxisKind = "linear"
    knots: ScaleKnots = ()
    linthresh: SymLogThreshold = 0.2
    power: ScalePower = 1.5

    def __post_init__(self) -> None:
        """Validate the transform parameters and monotonic custom knots.

        Raises:
            ValueError: The scale kind, numeric parameters, or custom knots are
                invalid.
        """
        if self.kind not in (
            "linear",
            "log",
            "exponential",
            "symlog",
            "custom",
            "logit",
            "power",
            "date",
        ):
            raise ValueError("Unknown scale")
        if not np.isfinite(self.linthresh) or self.linthresh <= 0:
            raise ValueError("linthresh must be positive and finite")
        if not 0.1 <= self.power <= 8:
            raise ValueError("power must be between 0.1 and 8")
        if self.kind == "custom":
            knots = np.asarray(self.knots)
            if (
                knots.ndim != 2
                or knots.shape[1] != 2
                or len(knots) < 2
                or not np.all(np.isfinite(knots))
                or not np.all(np.diff(knots, axis=0) > 0)
            ):
                raise ValueError("Custom scale knots must increase on both axes")

    def _custom(self, values: Points, inverse: bool) -> Points:
        """Return coordinates interpolated through the custom scale knots.

        Args:
            values: Values to process in their input order.
            inverse: Swap the input and output axes of the interpolation when
                true.

        Returns:
            Coordinates interpolated through the custom scale knots.
        """
        knots = np.asarray(self.knots, dtype=float)
        x, y = knots.T[::-1] if inverse else knots.T
        low = y[0] + (values - x[0]) * (y[1] - y[0]) / (x[1] - x[0])
        high = y[-1] + (values - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])
        return np.asarray(
            np.where(
                values < x[0],
                low,
                np.where(values > x[-1], high, np.interp(values, x, y)),
            ),
            dtype=np.float64,
        )

    def forward(self, values: Points) -> Points:
        """Return axis coordinates for the supplied data values.

        Args:
            values: Values to process in their input order.

        Returns:
            Axis coordinates for the supplied data values.
        """
        if self.kind == "power":
            return np.sign(values) * np.abs(values) ** self.power
        if self.kind == "logit":
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log(values / (1 - values))
        if self.kind == "log":
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log10(values)
        if self.kind == "exponential":
            return np.exp(values)
        if self.kind == "symlog":
            ratio = np.abs(values) / self.linthresh
            linear = 10 / 9
            return (
                np.sign(values)
                * self.linthresh
                * np.where(
                    ratio <= 1, ratio * linear, linear + np.log10(np.maximum(ratio, 1))
                )
            )
        if self.kind == "custom":
            return self._custom(values, False)
        return values

    def inverse(self, values: Points) -> Points:
        """Return data values for the supplied axis coordinates.

        Args:
            values: Values to process in their input order.

        Returns:
            Data values for the supplied axis coordinates.
        """
        if self.kind == "power":
            return np.sign(values) * np.abs(values) ** (1 / self.power)
        if self.kind == "logit":
            stable = np.exp(-np.logaddexp(0, -values))
            interior = np.clip(stable, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
            return np.where(np.isfinite(values), interior, stable)
        if self.kind == "log":
            return 10.0**values
        if self.kind == "exponential":
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.log(values)
        if self.kind == "symlog":
            ratio = np.abs(values) / self.linthresh
            linear = 10 / 9
            return (
                np.sign(values)
                * self.linthresh
                * np.where(
                    ratio <= linear,
                    ratio / linear,
                    10.0 ** np.maximum(ratio - linear, 0),
                )
            )
        if self.kind == "custom":
            return self._custom(values, True)
        return values


class Coordinates(Struct, frozen=True):
    """Pixel edge coordinates with image origin at the top left."""

    x: _X[AxisScale]
    y: _Y[AxisScale]
    scale: _Scale
    offset: _Offset
    plot_bounds: _PlotBounds = None

    def settings(self) -> dict[str, Any]:
        """Return the coordinate fields in public image-edge order.

        Returns:
            The coordinate fields, including any plot bounds.
        """
        fields: dict[str, Any] = to_builtins(self)
        return fields

    def to_plot_area(self, data: Points) -> Points:
        """Map data to the unit plot area with a bottom-left origin.

        Args:
            data: Data-coordinate (x, y) pairs.

        Returns:
            The points normalized to the unit plot area.

        Raises:
            ValueError: This chart has no stored plot bounds.
        """
        if self.plot_bounds is None:
            raise ValueError("This chart has no stored plot bounds")
        origin, extent = plot_origin_extent(self.plot_bounds, y_direction="up")
        return (self.to_image(data) - origin) / extent

    def from_plot_area(self, plot: Points) -> Points:
        """Map unit plot-area coordinates back to data coordinates.

        Args:
            plot: Coordinates in the unit plot area.

        Returns:
            The corresponding signed values in data coordinates.

        Raises:
            ValueError: This chart has no stored plot bounds.
        """
        if self.plot_bounds is None:
            raise ValueError("This chart has no stored plot bounds")
        origin, extent = plot_origin_extent(self.plot_bounds, y_direction="up")
        return self.to_data(plot * extent + origin)

    def to_centered(self, data: Points) -> Points:
        """Map data to plot-area coordinates with the origin at the center.

        Args:
            data: Data-coordinate (x, y) pairs.

        Returns:
            The normalized points with zero at the panel center.
        """
        return self.to_plot_area(data) - 0.5

    def to_image(self, data: Points) -> Points:
        """Return top-left image coordinates for data points.

        Args:
            data: Data-coordinate (x, y) pairs.

        Returns:
            Top-left image coordinates for data points.
        """
        scaled = np.column_stack(
            (self.x.forward(data[:, 0]), self.y.forward(data[:, 1]))
        )
        return scaled * self.scale + self.offset

    def to_data(self, image: Points) -> Points:
        """Return data coordinates for top-left image points.

        Args:
            image: Top-left image-coordinate (x, y) pairs.

        Returns:
            Data coordinates for top-left image points.
        """
        scaled = (image - self.offset) / self.scale
        return np.column_stack(
            (
                self.x.inverse(scaled[:, 0]),
                self.y.inverse(scaled[:, 1]),
            )
        )


def plot_origin_extent(
    plot_bounds: Box, *, y_direction: Literal["up", "down"]
) -> tuple[ImagePoint, ImagePoint]:
    """Return the plot-area origin and signed extent in top-left image pixels.

    A plot-area value is `(pixels - origin) / extent` with the `up` extent. It
    computes only the y subtraction that `y_direction` selects, because the two
    differ in the sign of a zero and each warns on its own overflow.

    Args:
        plot_bounds: Plot area edges in left, top, right, bottom order.
        y_direction: `up` measures the y extent from the bottom edge to the top
            edge, as `top - bottom`, which is negative on a usual chart. `down`
            measures it from the top edge to the bottom edge, as
            `bottom - top`.

    Returns:
        The bottom-left origin `(left, bottom)` and the signed extent
        `(right - left, y)` with the y extent in `y_direction`.
    """
    left, top, right, bottom = plot_bounds
    y = top - bottom if y_direction == "up" else bottom - top
    return (left, bottom), (right - left, y)


def swap_archive_plot_bounds(coordinates: Coordinates) -> Coordinates:
    """Convert between public box order and the existing archive order.

    The two formats exchange the top and bottom entries. The same
    operation converts in either direction.

    Args:
        coordinates: Frame in archive order or public box order.

    Returns:
        The frame in the other order.
    """
    if coordinates.plot_bounds is None:
        return coordinates
    left, first_y, right, second_y = coordinates.plot_bounds
    return replace(coordinates, plot_bounds=(left, second_y, right, first_y))
