"""Define release reservations and check specification capacity.

Expand split selectors into materialized reservations and check candidate keys
before rendering a manifest.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING

from msgspec import Struct, convert
from msgspec.json import decode as decode_json
from msgspec.json import encode as encode_json
from msgspec.structs import replace

from ..config.settings import FAMILIES, OPERATORS, STYLES, SplitSpace, space_settings
from ..sample.types import JSON
from ..utils.digest import identity_digest
from ..utils.resources import bundled_toml
from .types import (
    ComplexityLevels,
    EvaluationVersion,
    _Axes,
    _Buckets,
    _Count,
    _Far,
    _FarCases,
    _Name,
    _Near,
    _NearCases,
    _Quotas,
    _Salt,
    _Severity,
    _Split,
    _Variant,
)

if TYPE_CHECKING:
    from ..config.records import Config
    from ..dataset import Generator
    from ..spec.records import SampleSpec


class AxisVariant(Struct, frozen=True):
    """Near and far overrides for one evaluation shift axis."""

    near: _Near
    far: _Far
    near_cases: _NearCases = ()
    far_cases: _FarCases = ()


class ReleaseDefinition(Struct, frozen=True):
    """Packaged quotas, shift cases, and provenance reservation settings."""

    salt: _Salt
    buckets: _Buckets
    quotas: _Quotas
    variant: _Variant[AxisVariant]
    version: EvaluationVersion
    complexity_levels: ComplexityLevels


@cache
def definition() -> ReleaseDefinition:
    """Load the quota and shift definitions packaged with the generator.

    Returns:
        The frozen release's quotas and shift definitions.
    """
    return convert(
        bundled_toml("configs/default/evaluation.toml"), type=ReleaseDefinition
    )


class Subset(Struct, frozen=True):
    """One evaluation namespace with a quota and shift settings."""

    name: _Name
    split: _Split
    count: _Count
    axes: _Axes
    severity: _Severity = None

    def for_index(self, index: int) -> Subset:
        """Choose two or three shift axes in the mixed namespace.

        Args:
            index: Zero-based sample index.

        Returns:
            The reservation at this index with its applicable axes.
        """
        if self.name == "test/ood/mixed" and index % 2:
            return replace(self, axes=self.axes[:-1])
        return self

    def metadata(self) -> dict[str, JSON]:
        """Return the evaluation tags for this subset.

        Returns:
            The evaluation tags for this subset.
        """
        return {
            "distribution": "ood" if self.axes else "id",
            "ood_axes": list(self.axes),
            "ood_severity": self.severity,
            "holdout_rules": [
                f"{axis}/{self.severity or 'near'}" for axis in self.axes
            ],
            "selection_allowed": self.split != "test",
        }


@cache
def release_subsets() -> tuple[Subset, ...]:
    """Return the frozen 20,000-chart quota table, excluding aggregate aliases.

    Returns:
        The frozen 20,000-chart quota table, excluding aggregate aliases.
    """
    release = definition()
    subsets = [
        Subset(f"{split}/id", split, release.quotas[f"{split}/id"], ())
        for split in ("train", "validation", "test")
    ]
    for axis in release.variant:
        subsets.append(
            Subset(
                f"validation/ood/{axis}",
                "validation",
                release.quotas["validation_axis"],
                (axis,),
                "near",
            )
        )
        subsets.extend(
            Subset(
                f"test/ood/{axis}/{severity}",
                "test",
                release.quotas["test_axis_severity"],
                (axis,),
                severity,
            )
            for severity in ("near", "far")
        )
    subsets.append(
        Subset(
            "test/ood/mixed",
            "test",
            release.quotas["test/ood/mixed"],
            ("content", "appearance", "structure"),
            "far",
        )
    )
    return tuple(subsets)


def get_subset(split: str, name: str) -> Subset:
    """Find a materialized namespace in one split.

    Args:
        split: Name of the generation or evaluation split.
        name: Relative or fully qualified name of the reservation.

    Returns:
        The named reservation within the supplied split.

    Raises:
        ValueError: The supplied split does not contain the named subset.
    """
    full_name = name if name.startswith(f"{split}/") else f"{split}/{name}"
    for subset in release_subsets():
        if subset.name == full_name and subset.split == split:
            return subset
    raise ValueError(f"Unknown evaluation subset {name!r} for split {split!r}")


def subset_space(space: SplitSpace, subset: Subset, index: int = 0) -> SplitSpace:
    """Apply the frozen evaluation reservation to a configurable space.

    Args:
        space: Sampling and drawing settings for the split.
        subset: Named evaluation reservation or selector.
        index: Zero-based sample index.

    Returns:
        The effective split with that reservation's overrides.
    """
    from ..config.loader import decode_space, merge_tables

    release = definition()
    bounds = {"train": (0, 70), "validation": (70, 80), "test": (80, 100)}
    bucket_low, bucket_high = bounds[subset.split]
    options = decode_json(encode_json(space_settings(space)))
    options["provenance"] = [bucket_low, bucket_high, release.buckets]
    options["provenance_salt"] = release.salt
    axes = subset.for_index(index).axes
    for axis in axes:
        variant = release.variant[axis]
        override = variant.far if subset.severity == "far" else variant.near
        options = merge_tables(options, override, subset.name)
        cases = variant.far_cases if subset.severity == "far" else variant.near_cases
        if cases:
            options = merge_tables(options, cases[index % len(cases)], subset.name)

    for axis, field, all_values, baseline in (
        ("appearance", "styles", STYLES, ("matplotlib",)),
        ("content", "families", FAMILIES, ("linear",)),
        ("composition", "operators", OPERATORS, ("sum",)),
    ):
        variant = release.variant[axis]
        reserved = {
            value
            for settings in (variant.near, variant.far)
            if isinstance(values := settings.get(field), list)
            for value in values
            if isinstance(value, str)
        }
        allowed = tuple(value for value in options[field] if value not in reserved)
        forbidden = reserved
        if axis in axes:
            allowed = tuple(options[field])
            forbidden = set(all_values) - set(allowed)
            options.setdefault("require", []).append({field: list(allowed)})
        options[field] = list(allowed or baseline)
        if forbidden:
            options.setdefault("exclude", []).append({field: sorted(forbidden)})
    if "parameter" not in axes:
        options.setdefault("exclude", []).append(
            {"parameters": [["linear", 0, 1.33, 1.6]]}
        )
    if "structure" not in axes:
        options["reverse_x"] = options["reverse_y"] = False
        options["presentation"] = "standard"
        allowed_scales = [
            scale
            for scale in options["x_scales"]
            if scale.get("kind", "linear") not in ("date", "power")
        ]
        options["x_scales"] = allowed_scales or [{"kind": "linear"}]
    return decode_space(options, subset.name)


def _structure_matches(
    spec: SampleSpec, case: dict[str, object], *, require_all: bool
) -> bool:
    """Check realized values against the distinguished settings of a structure case.

    Args:
        spec: Resolved sample.
        case: Configured structure override.
        require_all: Require the complete case. Otherwise detect any reserved feature.

    Returns:
        Whether the complete case or any reserved feature matched.
    """
    content = spec.content
    matches = []
    for name, value in case.items():
        if name == "reverse_x":
            matches.append(content.reverse_x == value)
        elif name == "reverse_y":
            matches.append(content.reverse_y == value)
        elif name == "presentation":
            matches.append(content.presentation == value)
        elif name == "sizes" and isinstance(value, list):
            matches.append(list(content.size) in value)
        elif name == "instances" and isinstance(value, list):
            low, high = value
            matches.append(low <= len(content.curves) <= high)
        elif name == "x_scales" or (name == "y_scales" and require_all):
            scale = content.x_scale if name == "x_scales" else content.y_scale
            if isinstance(value, list):
                matches.append(
                    any(
                        isinstance(item, dict)
                        and item.get("kind", "linear") == scale.kind
                        for item in value
                    )
                )
    return all(matches) if require_all else any(matches)


def reservation_matches(spec: SampleSpec, subset: Subset) -> bool:
    """Verify realized structure and difficulty at a reserved sample address.

    Args:
        spec: Candidate after the selector and scene constraints have been applied.
        subset: Evaluation namespace for the candidate.

    Returns:
        Whether the realized chart meets the reservation.
    """
    from ..sampling.complexity import difficulty

    release = definition()
    axes = subset.for_index(spec.index).axes
    structure = release.variant["structure"]
    if "structure" in axes:
        cases = (
            structure.far_cases if subset.severity == "far" else structure.near_cases
        )
        if cases and not _structure_matches(
            spec, cases[spec.index % len(cases)], require_all=True
        ):
            return False
    elif any(
        _structure_matches(spec, case, require_all=False)
        for case in (*structure.near_cases, *structure.far_cases)
    ):
        return False

    level = release.complexity_levels.get(subset.split)
    if level is None:
        return True
    reserved = difficulty(spec)["level"] == level
    return reserved == ("complexity" in axes)


def subset_selection(selectors: Sequence[str]) -> tuple[Subset, ...]:
    """Expand selectors such as test/ood into their independent namespaces.

    Args:
        selectors: Evaluation namespace selectors in the requested order.

    Returns:
        Materialized namespaces in their configured order.

    Raises:
        ValueError: A selector does not identify an evaluation namespace.
    """
    available = release_subsets()
    for selector in selectors:
        if not any(
            item.name == selector or item.name.startswith(f"{selector}/")
            for item in available
        ):
            raise ValueError(f"Unknown manifest selector {selector!r}")
    return tuple(
        item
        for item in available
        if not selectors
        or any(
            item.name == name or item.name.startswith(f"{name}/") for name in selectors
        )
    )


def planned_sources(
    config: Config, selectors: Sequence[str], limit: int | None
) -> list[tuple[Subset, Generator, int]]:
    """Return each selected subset, its generator, and its effective quota.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        selectors: Evaluation namespace selectors in the requested order.
        limit: Maximum number of items to process. Where optional, omit for all
            items.

    Returns:
        Each selected subset, its generator, and its effective quota.

    Raises:
        ValueError: The selected quota or limit is invalid.
    """
    if limit is not None and limit < 0:
        raise ValueError("Manifest limit must be nonnegative")
    active = []
    for subset in subset_selection(selectors):
        requested = config.quotas.get(subset.name, subset.count)
        count = requested if limit is None else min(requested, limit)
        if count:
            active.append(
                (
                    subset,
                    config.generator(split=subset.split, subset=subset.name),
                    count,
                )
            )
    return active


def check_capacity(
    config: Config,
    *,
    selectors: Sequence[str] = (),
    limit: int | None = None,
) -> dict[str, JSON]:
    """Resolve requested keys and check provenance capacity before rendering.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        selectors: Evaluation namespace selectors in the requested order.
        limit: Maximum number of items to process. Where optional, omit for all
            items.

    Returns:
        Counts and duplicate diagnostics per quota namespace.

    Raises:
        ValueError: A reserved provenance group is duplicated across splits.
    """
    ownership: dict[str, str] = {}
    report: dict[str, JSON] = {}
    for subset, source, count in planned_sources(config, selectors, limit):
        groups = set()
        cases = Counter[str]()
        for index in range(count):
            spec = source.spec(index)
            keys = sorted(
                identity_digest(curve.expression.metadata())
                for curve in spec.content.curves
            )
            for key in keys:
                previous = ownership.setdefault(key, subset.split)
                if previous != subset.split:
                    raise ValueError(
                        f"Provenance group appears in {previous} and {subset.split}"
                    )
            groups.add(identity_digest(keys))
            cases[spec.content.presentation] += 1
        report[subset.name] = {
            "samples": count,
            "scene_groups": len(groups),
            "presentations": dict(cases),
        }
    return report
