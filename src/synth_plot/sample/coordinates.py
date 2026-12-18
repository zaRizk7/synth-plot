"""Axis scales and conversions between chart coordinate systems."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from msgspec import Struct, to_builtins
from msgspec.structs import replace

from ..utils.types import Array, ArrayNamespace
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
        if self.kind == "custom":
            return self._custom(values, False)
        with np.errstate(divide="ignore", invalid="ignore"):
            scaled: Points = self.forward_array(np, values)
        return scaled

    def forward_array(self, xp: Any, values: Any) -> Any:
        """Apply the axis scale in the namespace of the values.

        Args:
            xp: Namespace of the values, such as NumPy or the Torch namespace.
            values: Data values in that namespace.

        Returns:
            Scaled values with the original shape, dtype, and device.
        """
        if self.kind == "power":
            return xp.sign(values) * xp.abs(values) ** self.power
        if self.kind == "logit":
            return xp.log(values / (1 - values))
        if self.kind == "log":
            return xp.log10(values)
        if self.kind == "exponential":
            return xp.exp(values)
        if self.kind == "symlog":
            ratio = xp.abs(values) / self.linthresh
            linear = 10 / 9
            return (
                xp.sign(values)
                * self.linthresh
                * xp.where(
                    ratio <= 1,
                    ratio * linear,
                    linear + xp.log10(xp.clip(ratio, 1, None)),
                )
            )
        if self.kind == "custom":
            return self._custom_array(xp, values)
        return values

    def _custom_array(
        self, xp: ArrayNamespace, values: Array, *, inverse: bool = False
    ) -> Array:
        """Interpolate at custom knots and extrapolate with the end segments.

        Args:
            xp: Namespace of the values.
            values: Floating-point data values, or axis coordinates when
                `inverse` is true.
            inverse: Map axis coordinates back to data values.

        Returns:
            Scaled values with the original shape, dtype, and device.
        """
        input_knots, output_knots = zip(*self.knots, strict=True)
        if inverse:
            input_knots, output_knots = output_knots, input_knots
        x = xp.asarray(input_knots, dtype=values.dtype, device=values.device)
        y = xp.asarray(output_knots, dtype=values.dtype, device=values.device)
        flat = xp.reshape(values, (-1,), copy=True)
        right = xp.clip(xp.searchsorted(x, flat, side="right"), 1, len(self.knots) - 1)
        left = right - 1
        x0, x1 = xp.take(x, left, axis=0), xp.take(x, right, axis=0)
        y0, y1 = xp.take(y, left, axis=0), xp.take(y, right, axis=0)
        scaled = y0 + (flat - x0) * (y1 - y0) / (x1 - x0)
        return xp.reshape(scaled, values.shape)

    def inverse(self, values: Points) -> Points:
        """Return data values for the supplied axis coordinates.

        Args:
            values: Values to process in their input order.

        Returns:
            Data values for the supplied axis coordinates.
        """
        if self.kind == "custom":
            return self._custom(values, True)
        data: Points = self.inverse_array(np, values, bounds_dtype=np.float64)
        return data

    def inverse_array(
        self, xp: Any, values: Any, *, bounds_dtype: object = None
    ) -> Any:
        """Invert the axis scale in the namespace of the values.

        Args:
            xp: Namespace of the values, such as NumPy or the Torch namespace.
            values: Axis coordinates in that namespace.
            bounds_dtype: Dtype of the open logit bounds. None uses the dtype
                of the logit result.

        Returns:
            Data values with the original shape and device.
        """
        if self.kind == "power":
            return xp.sign(values) * xp.abs(values) ** (1 / self.power)
        if self.kind == "logit":
            stable = xp.exp(-xp.logaddexp(xp.zeros_like(values), -values))
            zero = xp.zeros_like(stable, dtype=bounds_dtype)
            one = xp.ones_like(stable, dtype=bounds_dtype)
            interior = xp.clip(stable, xp.nextafter(zero, one), xp.nextafter(one, zero))
            return xp.where(xp.isfinite(values), interior, stable)
        if self.kind == "log":
            return 10.0**values
        if self.kind == "exponential":
            with np.errstate(divide="ignore", invalid="ignore"):
                return xp.log(values)
        if self.kind == "symlog":
            ratio = xp.abs(values) / self.linthresh
            linear = 10 / 9
            return (
                xp.sign(values)
                * self.linthresh
                * xp.where(
                    ratio <= linear,
                    ratio / linear,
                    10.0 ** xp.clip(ratio - linear, 0, None),
                )
            )
        if self.kind == "custom":
            return self._custom_array(xp, values, inverse=True)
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

    def to_image_array(self, xp: ArrayNamespace, data: Array) -> Array:
        """Map `(..., 2)` array points from data units to image pixel edges.

        Args:
            xp: Namespace of the points.
            data: Data-coordinate (x, y) pairs.

        Returns:
            Top-left image coordinates with the original dtype and device.
        """
        scaled = xp.stack(
            (
                self.x.forward_array(xp, data[..., 0]),
                self.y.forward_array(xp, data[..., 1]),
            ),
            axis=-1,
        )
        return affine_points(xp, scaled, self.scale, self.offset)

    def to_data_array(self, xp: ArrayNamespace, image: Array) -> Array:
        """Map `(..., 2)` array points from image pixel edges to data units.

        Returns:
            Data coordinates with the original dtype and device.
        """
        scale = xp.asarray(self.scale, dtype=image.dtype, device=image.device)
        offset = xp.asarray(self.offset, dtype=image.dtype, device=image.device)
        scaled = (image - offset) / scale
        return xp.stack(
            (
                self.x.inverse_array(xp, scaled[..., 0]),
                self.y.inverse_array(xp, scaled[..., 1]),
            ),
            axis=-1,
        )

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


def affine_points(
    xp: ArrayNamespace, points: Array, scale: ImagePoint, offset: ImagePoint
) -> Array:
    """Scale and translate `(..., 2)` point arrays along each axis.

    Args:
        xp: Namespace of the points.
        points: Floating-point x and y.
        scale: Scale for x and y.
        offset: Offset for x and y.

    Returns:
        The mapped points with the original shape, dtype, and device.
    """
    gain = xp.asarray(scale, dtype=points.dtype, device=points.device)
    shift = xp.asarray(offset, dtype=points.dtype, device=points.device)
    return points * gain + shift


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
