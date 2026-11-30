"""Axis scales and conversions between chart coordinate systems."""

from __future__ import annotations

from typing import Annotated, Any, Literal, cast

import numpy as np
from msgspec import UNSET, Meta, Struct, StructMeta, to_builtins

from .types import Points

_AXIS_DEFAULTS: dict[str, Any] = {
    "kind": "linear",
    "knots": (),
    "linthresh": 0.2,
    "power": 1.5,
}
type AxisKind = Annotated[
    Literal[
        "linear", "log", "exponential", "symlog", "custom", "logit", "power", "date"
    ],
    Meta(extra_json_schema={"default": _AXIS_DEFAULTS["kind"]}),
]
type ScaleKnots = Annotated[
    tuple[tuple[float, float], ...],
    Meta(extra_json_schema={"default": _AXIS_DEFAULTS["knots"]}),
]
type SymLogThreshold = Annotated[
    float, Meta(extra_json_schema={"default": _AXIS_DEFAULTS["linthresh"]})
]
type ScalePower = Annotated[
    float, Meta(extra_json_schema={"default": _AXIS_DEFAULTS["power"]})
]


class _AxisScaleMeta(StructMeta):
    """Fill legacy fields during direct construction and keep decoder behavior."""

    def __call__(cls, *args: Any, **kwargs: Any) -> AxisScale:
        # Direct construction wrote all fields in the original spec encoder.
        """Construct a scale and supply omitted legacy defaults.

        Args:
            *args: Positional arguments passed to the underlying command or
                constructor.
            **kwargs: Keyword arguments for the underlying constructor.

        Returns:
            The constructed scale with the legacy direct-call default values.
        """
        for name in tuple(_AXIS_DEFAULTS)[len(args) :]:
            kwargs.setdefault(name, _AXIS_DEFAULTS[name])
        return cast(AxisScale, super().__call__(*args, **kwargs))


class AxisScale(Struct, frozen=True, metaclass=_AxisScaleMeta):
    # The published sample schema has no class description for this record.
    # An invertible axis transform for sampling, rendering, and replay.
    #
    # Attributes:
    #     kind: Name of the axis transform.
    #     knots: Pairs of increasing input and output coordinates for a custom scale.
    #     linthresh: Extent of the linear region for the symmetric log scale.
    #     power: Exponent for the power scale.

    # Decoders leave absent fields unset to retain the archived encoding.

    kind: AxisKind = cast(Any, UNSET)
    knots: ScaleKnots = cast(Any, UNSET)
    linthresh: SymLogThreshold = cast(Any, UNSET)
    power: ScalePower = cast(Any, UNSET)

    def __getattribute__(self, name: str) -> Any:
        """Return the effective value of an archived scale field.

        Args:
            name: Attribute name. Absent legacy wire fields use their effective
                defaults.

        Returns:
            The effective value of an archived scale field.
        """
        value = super().__getattribute__(name)
        return _AXIS_DEFAULTS[name] if value is UNSET else value

    def settings(self) -> dict[str, Any]:
        """Return every effective value for config and annotation records.

        Returns:
            Every effective value for config and annotation records.
        """
        return {name: getattr(self, name) for name in _AXIS_DEFAULTS}

    def __eq__(self, other: object) -> bool:
        """Compare scales by their effective transform settings.

        Args:
            other: Another instance for the comparison or accumulation.

        Returns:
            Whether the transforms agree, or NotImplemented for another type.
        """
        if not isinstance(other, AxisScale):
            return NotImplemented
        return self.settings() == other.settings()

    def __hash__(self) -> int:
        """Hash the effective transform settings.

        Returns:
            The hash of the effective scale settings.
        """
        return hash(tuple(self.settings().values()))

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
            return (1 + np.tanh(values / 2)) / 2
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
    """Pixel edge coordinates with image origin at the top left.

    Attributes:
        x: Scale for x data coordinates.
        y: Scale for y data coordinates.
        scale: Signed pixel scales for the transformed x and y axes.
        offset: Pixel offsets added after scaling the transformed axes.
        plot_bounds: Plot edges in left, bottom, right, top order. None if unavailable.
    """

    x: AxisScale
    y: AxisScale
    scale: tuple[float, float]
    offset: tuple[float, float]
    plot_bounds: tuple[float, float, float, float] | None = None

    def settings(self) -> dict[str, Any]:
        """Return the full coordinate record used in stored annotations.

        Returns:
            The full coordinate record used in stored annotations.
        """
        fields: dict[str, Any] = to_builtins(self)
        fields["x"] = self.x.settings()
        fields["y"] = self.y.settings()
        return fields

    def to_plot_area(self, data: Points) -> Points:
        """Map data to the unit plot area. The first axis limits map to zero.

        Args:
            data: Data-coordinate (x, y) pairs.

        Returns:
            The points normalized to the unit plot area.

        Raises:
            ValueError: This chart has no stored plot bounds.
        """
        if self.plot_bounds is None:
            raise ValueError("This chart has no stored plot bounds")
        left, bottom, right, top = self.plot_bounds
        return (self.to_image(data) - (left, bottom)) / (right - left, top - bottom)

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
        left, bottom, right, top = self.plot_bounds
        return self.to_data(plot * (right - left, top - bottom) + (left, bottom))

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
            (self.x.inverse(scaled[:, 0]), self.y.inverse(scaled[:, 1]))
        )
