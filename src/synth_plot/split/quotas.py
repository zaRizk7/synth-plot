"""Define release reservations and check specification capacity."""

from __future__ import annotations

import tomllib
from collections import Counter
from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING

import msgspec

from ..defaults import resource
from ..model import JSON, SplitSpace, space_settings
from ..sampling.keys import digest

if TYPE_CHECKING:
    from ..config import Config
    from ..dataset import Generator


class AxisVariant(msgspec.Struct, frozen=True):
    near: dict[str, object]
    far: dict[str, object]
    near_cases: tuple[dict[str, object], ...] = ()
    far_cases: tuple[dict[str, object], ...] = ()


class ReleaseDefinition(msgspec.Struct, frozen=True):
    salt: str
    buckets: int
    quotas: dict[str, int]
    variant: dict[str, AxisVariant]


@cache
def definition() -> ReleaseDefinition:
    """Load the quota and shift definitions packaged with the generator."""
    payload = resource("configs/default/evaluation.toml")
    return msgspec.convert(tomllib.loads(payload.read_text()), type=ReleaseDefinition)


class Subset(msgspec.Struct, frozen=True):
    name: str
    split: str
    count: int
    axes: tuple[str, ...]
    severity: str | None = None

    def for_index(self, index: int) -> Subset:
        """Choose two or three shift axes in the mixed namespace."""
        if self.name == "test/ood/mixed" and index % 2:
            return msgspec.structs.replace(self, axes=self.axes[:-1])
        return self

    def metadata(self) -> dict[str, JSON]:
        """Return the evaluation tags for this subset."""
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
    """Return the frozen 20,000-chart quota table, excluding aggregate aliases."""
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
    """Find a materialized namespace in one split."""
    full_name = name if name.startswith(f"{split}/") else f"{split}/{name}"
    for subset in release_subsets():
        if subset.name == full_name and subset.split == split:
            return subset
    raise ValueError(f"Unknown evaluation subset {name!r} for split {split!r}")


def subset_space(space: SplitSpace, subset: Subset, index: int = 0) -> SplitSpace:
    """Apply the frozen evaluation reservation to a configurable space."""
    from ..config import decode_space, merge_tables

    release = definition()
    bounds = {"train": (0, 70), "validation": (70, 80), "test": (80, 100)}
    bucket_low, bucket_high = bounds[subset.split]
    options = msgspec.json.decode(msgspec.json.encode(space_settings(space)))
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
    """Expand selectors such as test/ood into their independent namespaces."""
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
    """Resolve requested keys and check provenance capacity before rendering."""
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
