"""Settings for a bounded search for measured curve overlap."""

from math import isfinite
from typing import Literal

from msgspec import Struct, field

from .types import _LabelConditions

MAX_ATTEMPTS = 64


class OverlapBand(Struct, frozen=True, forbid_unknown_fields=True):
    """One acceptable combination of proximity and intersection regions."""

    score: tuple[float, float] = (0, 1)
    min_regions: int = 0
    max_regions: int | None = None
    min_regions_per_pair: float = 0

    def __post_init__(self) -> None:
        """Reject unordered or non-finite bounds."""
        if not 0 <= self.score[0] <= self.score[1] <= 1:
            raise ValueError("Overlap score bounds must be ordered in [0, 1]")
        if (
            self.min_regions < 0
            or (self.max_regions is not None and self.max_regions < self.min_regions)
            or not 0 <= self.min_regions_per_pair < float("inf")
        ):
            raise ValueError("Invalid overlap region bounds")


class Placement(Struct, frozen=True, forbid_unknown_fields=True):
    """Optional affine steering in linear response-axis data units."""

    span: tuple[float, float]
    spacing: float = 0
    center: tuple[float, float] = (0, 0)
    second_offset: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Check response bounds before candidate construction."""
        if not 0 < self.span[0] <= self.span[1] < float("inf"):
            raise ValueError("Overlap placement span must be positive and ordered")
        for low, high in (self.center, self.second_offset or (0, 0)):
            if not isfinite(low) or not isfinite(high) or low > high:
                raise ValueError("Overlap placement offsets must be finite and ordered")
        if not isfinite(self.spacing):
            raise ValueError("Overlap placement spacing must be finite")


class OverlapRule(Struct, frozen=True, forbid_unknown_fields=True):
    """Pick a measurement rule by its dataset labels."""

    name: str
    bands: tuple[OverlapBand, ...]
    when: _LabelConditions = field(default_factory=dict)
    placement: Placement | None = None

    def __post_init__(self) -> None:
        """Require a report name and at least one accepted band."""
        if not self.name or not self.bands:
            raise ValueError("Overlap rules require a name and at least one band")


class OverlapSettings(Struct, frozen=True, forbid_unknown_fields=True):
    """Pixel-space measurement and search budget for finite generation."""

    rules: tuple[OverlapRule, ...]
    attempts: int = 1
    on_miss: Literal["error", "keep"] = "error"
    proximity_px: float = 2
    step_px: float = 0.25
    region_penalty: float = 0.1

    def __post_init__(self) -> None:
        """Require bounded measurement steps and an explicit valid policy."""
        if not self.rules or len({rule.name for rule in self.rules}) != len(self.rules):
            raise ValueError("Overlap rule names must be nonempty and unique")
        if not 1 <= self.attempts <= MAX_ATTEMPTS:
            raise ValueError(f"Overlap attempts must be between 1 and {MAX_ATTEMPTS}")
        if not 1 / 64 <= self.step_px <= 1:
            raise ValueError("Overlap step_px must be between 1/64 and 1 pixel")
        if not 0 <= self.proximity_px < float("inf"):
            raise ValueError("Overlap proximity_px must be nonnegative and finite")
        if not 0 < self.region_penalty < float("inf"):
            raise ValueError("Overlap region_penalty must be positive and finite")
