"""Define release reservations and check specification capacity.

Expand split selectors into materialized reservations and check candidate keys
before rendering a manifest.
"""

from __future__ import annotations

import tomllib
from collections import Counter
from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING

from msgspec import Struct, convert
from msgspec.json import decode as decode_json
from msgspec.json import encode as encode_json
from msgspec.structs import replace

from ..config.defaults import resource
from ..config.settings import SplitSpace, space_settings
from ..sample.types import JSON
from ..sampling.keys import digest

if TYPE_CHECKING:
    from ..config.records import Config
    from ..dataset import Generator


class AxisVariant(Struct, frozen=True):
    """Near and far overrides for one evaluation shift axis.

    Attributes:
        near: Settings applied to the near severity of this shift.
        far: Settings applied to the far severity of this shift.
        near_cases: Additional overrides cycled through the near reservation.
        far_cases: Additional overrides cycled through the far reservation.
    """

    near: dict[str, object]
    far: dict[str, object]
    near_cases: tuple[dict[str, object], ...] = ()
    far_cases: tuple[dict[str, object], ...] = ()


class ReleaseDefinition(Struct, frozen=True):
    """Packaged quotas, shift cases, and provenance reservation settings.

    Attributes:
        salt: Stable salt used to separate provenance groups.
        buckets: Number of buckets in the provenance hash partition.
        quotas: Explicit sample count overrides keyed by subset.
        variant: Shift overrides keyed by evaluation axis.
    """

    salt: str
    buckets: int
    quotas: dict[str, int]
    variant: dict[str, AxisVariant]


@cache
def definition() -> ReleaseDefinition:
    """Load the quota and shift definitions packaged with the generator.

    Returns:
        The frozen release's quotas and shift definitions.
    """
    payload = resource("configs/default/evaluation.toml")
    return convert(tomllib.loads(payload.read_text()), type=ReleaseDefinition)


class Subset(Struct, frozen=True):
    """One evaluation namespace with a quota and shift settings.

    Attributes:
        name: Fully qualified evaluation namespace.
        split: Parent split name.
        count: Default sample quota for the namespace.
        axes: Shift axes that define the evaluation condition.
        severity: Shift distance, either near or far. None for an unshifted subset.
    """

    name: str
    split: str
    count: int
    axes: tuple[str, ...]
    severity: str | None = None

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
    if not subset.axes:
        options["styles"] = [
            style for style in space.styles if style not in ("dark", "plotly")
        ] or ["matplotlib"]
        options.setdefault("exclude", []).append(
            {"parameters": [["linear", 0, 1.33, 1.6]]}
        )
        options["operators"] = [op for op in space.operators if op != "compose"] or [
            "sum"
        ]
    for axis in subset.for_index(index).axes:
        variant = release.variant[axis]
        override = variant.far if subset.severity == "far" else variant.near
        options = merge_tables(options, override, subset.name)
        cases = variant.far_cases if subset.severity == "far" else variant.near_cases
        if cases:
            options = merge_tables(options, cases[index % len(cases)], subset.name)
    return decode_space(options, subset.name)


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
                digest(curve.expression.metadata()) for curve in spec.content.curves
            )
            for key in keys:
                previous = ownership.setdefault(key, subset.split)
                if previous != subset.split:
                    raise ValueError(
                        f"Provenance group appears in {previous} and {subset.split}"
                    )
            groups.add(digest(keys))
            cases[spec.content.presentation] += 1
        report[subset.name] = {
            "samples": count,
            "scene_groups": len(groups),
            "presentations": dict(cases),
        }
    return report
