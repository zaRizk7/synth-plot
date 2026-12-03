"""Conditional paint settings for finite datasets."""

from math import isfinite

from msgspec import Struct, field

from . import types as field_types


class AppearanceRule(Struct, frozen=True, forbid_unknown_fields=True):
    """Override individual paint settings when all label conditions match."""

    when: field_types._LabelConditions = field(default_factory=dict)
    width_pt: field_types._SharedWidth = None
    alpha: field_types._SharedAlpha = None
    blur_px: field_types._DatasetBlur = None
    style_weights: field_types._StyleWeights = None
    markers: field_types._OptionalPaintOptions = None
    marker_styles: field_types._OptionalPaintOptions = None
    marker_probability: field_types._MarkerProbability = None
    no_marker_probability: field_types._MarkerProbability = None
    palette: field_types._OptionalPaintOptions = None
    distinct_colors: field_types._Distinct = None
    distinct_pairs: field_types._Distinct = None

    def __post_init__(self) -> None:
        """Validate the bounds and the available drawing options."""
        for name, bounds, lower, upper in (
            ("width_pt", self.width_pt, 0, float("inf")),
            ("alpha", self.alpha, 0, 1),
            ("blur_px", self.blur_px, 0, float("inf")),
        ):
            if bounds is not None:
                low, high = bounds
                if not (
                    lower <= low <= high <= upper
                    and isfinite(high)
                    and (name != "width_pt" or low > 0)
                ):
                    raise ValueError(f"Invalid dataset appearance bounds for {name}")
        for probability in (self.marker_probability, self.no_marker_probability):
            if probability is not None and not 0 <= probability <= 1:
                raise ValueError("Dataset marker rates must be between zero and one")
        if self.style_weights is not None and (
            not self.style_weights
            or any(weight <= 0 for weight in self.style_weights.values())
        ):
            raise ValueError("Dataset style weights must be positive")
        if self.markers == () or self.palette == ():
            raise ValueError("Dataset markers and palette must be nonempty")
        from ..render.agg import validate_paint

        validate_paint(self.palette, self.style_weights, self.markers)
        try:
            validate_paint(None, self.marker_styles, None)
        except ValueError as exc:
            raise ValueError(f"Invalid marker_styles value: {exc}") from exc
