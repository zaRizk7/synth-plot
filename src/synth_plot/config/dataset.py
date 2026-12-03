"""Settings for finite dataset allocation."""

from fractions import Fraction
from functools import lru_cache
from math import isfinite

from msgspec import Struct, field
from msgspec.msgpack import decode

from ..sampling.keys import SampleKey
from ..utils.serialization import deterministic_msgpack
from . import types as field_types
from .appearance import AppearanceRule
from .overlap import OverlapSettings
from .settings import SplitSpace


class Quota(Struct, frozen=True, forbid_unknown_fields=True):
    """Assign one named attribute to eligible dataset indices."""

    name: field_types._QuotaName
    weights: field_types._QuotaWeights
    when: field_types._LabelConditions = field(default_factory=dict)
    fraction: field_types._QuotaFraction = None
    basis: field_types._LabelConditions = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not self.name
            or not self.weights
            or any(
                not name or type(weight) is not int or weight <= 0
                for name, weight in self.weights.items()
            )
        ):
            raise ValueError("Quota names, labels, and positive weights are required")
        if self.fraction is None:
            if self.basis:
                raise ValueError("Quota basis requires a fraction")
        elif not isfinite(self.fraction) or not 0 <= self.fraction <= 1:
            raise ValueError("Quota fraction must be between zero and one")


class Preset(Struct, frozen=True, forbid_unknown_fields=True):
    """Weighted overlay for the effective sampling space."""

    weight: field_types._PresetWeight
    space: field_types._PresetSpace = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Require a positive draw weight and use the common font registry."""
        if type(self.weight) is not int or self.weight <= 0:
            raise ValueError("Dataset preset weights must be positive integers")
        drawing = self.space.get("drawing")
        if isinstance(drawing, dict) and "font_files" in drawing:
            raise ValueError(
                "Register preset fonts in the common or split drawing table"
            )


class DatasetSettings(Struct, frozen=True, forbid_unknown_fields=True):
    """Count and ordered attribute quotas for an indexed dataset."""

    count: field_types._DatasetCount
    quotas: field_types._DatasetQuotas[Quota] = ()
    presets: field_types._DatasetPresets[Preset] = field(default_factory=dict)
    appearance: field_types._AppearanceRules[AppearanceRule] = ()
    overlap: OverlapSettings | None = None

    def __post_init__(self) -> None:
        if type(self.count) is not int or self.count < 0:
            raise ValueError("dataset count must be a nonnegative integer")
        if "" in self.presets:
            raise ValueError("Dataset preset names must be nonempty")
        previous: dict[str, set[str]] = {}
        for quota in self.quotas:
            if quota.name in previous or quota.name == "preset":
                raise ValueError(f"Duplicate or reserved dataset quota {quota.name!r}")
            _validate_conditions(quota.name, quota.when, previous)
            _validate_conditions(quota.name, quota.basis, previous)
            previous[quota.name] = set(quota.weights) | {""}
        if self.presets:
            previous["preset"] = set(self.presets)
        for index, rule in enumerate(self.appearance):
            _validate_conditions(f"appearance[{index}]", rule.when, previous)
        if self.overlap is not None:
            for overlap_rule in self.overlap.rules:
                _validate_conditions(overlap_rule.name, overlap_rule.when, previous)

    def validate_space(self, space: SplitSpace) -> None:
        """Check that each assigned curve count can use the sampling space."""
        for quota in self.quotas:
            if quota.name != "instances":
                continue
            permitted = {
                str(count)
                for count in range(space.instances[0], space.instances[1] + 1)
            }
            if not quota.weights.keys() <= permitted:
                raise ValueError(
                    "Dataset instances quota must use counts in space.instances"
                )
            if space.scene_case in ("crossing", "overlap") and "1" in quota.weights:
                raise ValueError("This scene case requires at least two instances")
            if any(draw.name == "instances" for draw in space.draws) or any(
                name == "instances"
                for choice in space.choices
                for name, _ in choice.values
            ):
                raise ValueError(
                    "Dataset instances quota conflicts with an instances selector"
                )


@lru_cache(maxsize=8)
def decode_dataset_snapshot(encoded: bytes) -> DatasetSettings:
    """Return the internal settings for a canonical generator snapshot."""
    return decode(encoded, type=DatasetSettings)


def _validate_conditions(
    name: str, condition: field_types._LabelConditions, labels: dict[str, set[str]]
) -> None:
    """Reject references to unknown attributes and labels."""
    for key, allowed in condition.items():
        if not allowed or key not in labels or not set(allowed) <= labels[key]:
            raise ValueError(f"Dataset {name!r} has invalid condition on {key!r}")


def matches_labels(
    assignment: dict[str, str], condition: dict[str, tuple[str, ...]]
) -> bool:
    """Return whether all assigned labels match the condition."""
    return all(assignment.get(name, "") in labels for name, labels in condition.items())


def apportion(count: int, weights: dict[str, int]) -> dict[str, int]:
    """Return exact integer shares, breaking remainder ties by label."""
    total = sum(weights.values())
    shares = {label: divmod(count * weight, total) for label, weight in weights.items()}
    missing = count - sum(share for share, _ in shares.values())
    priority = sorted(shares, key=lambda label: (-shares[label][1], label))
    extra = set(priority[:missing])
    return {label: shares[label][0] + (label in extra) for label in sorted(shares)}


def allocate(dataset: DatasetSettings, key: SampleKey) -> tuple[dict[str, str], ...]:
    """Return per-index quota assignments for the given seed and split."""
    if not dataset.quotas:
        return ()
    return _allocate(deterministic_msgpack(dataset.quotas), dataset.count, key)


@lru_cache(maxsize=2)
def _allocate(encoded: bytes, count: int, key: SampleKey) -> tuple[dict[str, str], ...]:
    """Reuse the allocation when a spawned worker receives another index."""
    quotas = decode(encoded, type=tuple[Quota, ...])
    rows: tuple[dict[str, str], ...] = tuple({} for _ in range(count))
    for quota in quotas:
        eligible = [
            index for index, row in enumerate(rows) if matches_labels(row, quota.when)
        ]
        count = len(eligible)
        if quota.fraction is not None:
            basis = sum(matches_labels(row, quota.basis) for row in rows)
            count = int(basis * Fraction(str(quota.fraction)) + Fraction(1, 2))
        if count > len(eligible):
            raise ValueError(
                f"Quota {quota.name!r} requires {count} assignments for {len(eligible)} eligible indices"
            )
        rng = key.rng("dataset", "quota", quota.name)
        rng.shuffle(eligible)
        offset = 0
        for label, share in apportion(count, quota.weights).items():
            for index in eligible[offset : offset + share]:
                rows[index][quota.name] = label
            offset += share
    return rows
