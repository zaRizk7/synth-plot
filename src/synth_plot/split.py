"""Evaluation subset definitions, sample manifests, and distribution audits."""

from __future__ import annotations

import hashlib
import math
import os
import tomllib
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import msgspec
import numpy as np
from PIL import Image

from .defaults import resource
from .model import JSON, Sample, SplitSpace, space_settings
from .sampling import digest
from .spec import SampleSpec, canonical_bytes, make_sample

if TYPE_CHECKING:
    from .config import Config
    from .dataset import Generator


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


@dataclass(frozen=True)
class Subset:
    name: str
    split: str
    count: int
    axes: tuple[str, ...]
    severity: str | None = None

    def for_index(self, index: int) -> Subset:
        """Choose two or three shift axes in the mixed namespace."""
        if self.name == "test/ood/mixed" and index % 2:
            return replace(self, axes=self.axes[:-1])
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
    from .config import decode_space, merge_tables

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


def group_keys(spec: SampleSpec) -> dict[str, str]:
    """Identify expression structure, normalized function shape, and chart layout."""
    grid = np.linspace(0.0, 1.0, 33)
    signatures = []
    structures = []
    for curve in spec.content.curves:
        structures.append(curve.expression.structure())
        response = curve.expression.evaluate(grid)
        span = max(float(np.ptp(response)), 1e-12)
        shape = np.round((response - response.min()) / span, 2)
        signatures.append(shape.tolist())
    return {
        "expression_structure": digest(sorted(structures)),
        "normalized_function": digest(sorted(signatures)),
        "scene_template": digest(
            [
                spec.content.x_scale.kind,
                spec.content.y_scale.kind,
                spec.content.reverse_x,
                spec.content.reverse_y,
                spec.appearance.style,
                len(spec.content.curves),
            ]
        ),
    }


class ReferenceRow(msgspec.Struct, frozen=True):
    categories: tuple[str, ...]
    numbers: tuple[float, ...]


class TrainingReference(msgspec.Struct, frozen=True):
    version: int
    seed: str
    spec_hashes: tuple[str, ...]
    rows: tuple[ReferenceRow, ...]


def reference_row(spec: SampleSpec) -> ReferenceRow:
    """Describe content, appearance, and structure for reference distances."""
    from .complexity import components, score

    content = spec.content
    families = sorted(
        {
            node.name
            for curve in content.curves
            for node in curve.expression.nodes()
            if not node.children
        }
    )
    template = sorted({curve.expression.structure() for curve in content.curves})
    categories = (
        ",".join(families),
        ",".join(template),
        spec.appearance.style,
        content.x_scale.kind,
        content.y_scale.kind,
        content.presentation,
        f"{content.reverse_x}/{content.reverse_y}",
    )
    width, height = content.size
    return ReferenceRow(
        categories,
        (float(len(content.curves)), math.log(width / height), score(components(spec))),
    )


@cache
def training_reference() -> TrainingReference:
    """Load the frozen training feature rows."""
    path = resource("assets/references/evaluation-reference.json")
    return msgspec.json.decode(path.read_bytes(), type=TrainingReference)


def training_distance(spec: SampleSpec) -> float:
    """Measure the closest mixed-feature distance to the frozen training pool."""
    reference = training_reference()
    row = reference_row(spec)
    values = np.asarray([item.numbers for item in reference.rows])
    spans = np.maximum(np.ptp(values, axis=0), 1e-9)
    numeric = np.minimum(np.abs(values - row.numbers) / spans, 1).sum(axis=1)
    categories = np.asarray(
        [
            sum(a != b for a, b in zip(item.categories, row.categories, strict=True))
            for item in reference.rows
        ]
    )
    return float(
        np.min(numeric + categories) / (len(row.numbers) + len(row.categories))
    )


def association(left: Sequence[str], right: Sequence[str]) -> float:
    """Return Cramér's V for two categorical observations."""
    if len(left) != len(right):
        raise ValueError("Categorical observations must have equal lengths")
    rows, cols = Counter(left), Counter(right)
    degrees = min(len(rows), len(cols)) - 1
    if degrees <= 0:
        return 0.0
    cells = Counter(zip(left, right, strict=True))
    chi_square = 0.0
    for a, row in rows.items():
        for b, col in cols.items():
            expected = row * col / len(left)
            chi_square += (cells[a, b] - expected) ** 2 / expected
    return math.sqrt(chi_square / (len(left) * degrees))


class ManifestSample(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    split: str
    subset: str
    index: int
    config_hash: str
    sample_id: str
    schema_version: str
    semantics_version: str
    spec_digest: str
    image_digest: str
    annotation_digest: str
    provenance: str
    geometry: str
    groups: dict[str, str]
    features: dict[str, str]
    perceptual_hash: int
    shortcuts: dict[str, float] = msgspec.field(default_factory=dict)


class Manifest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    root_seed: str
    selectors: tuple[str, ...]
    samples: tuple[ManifestSample, ...]
    merkle_root: str
    parent_hash: str | None = None


def _merkle(records: Sequence[ManifestSample]) -> str:
    leaves = [hashlib.sha256(canonical_bytes(record)).digest() for record in records]
    while len(leaves) > 1:
        if len(leaves) % 2:
            leaves.append(leaves[-1])
        leaves = [
            hashlib.sha256(leaves[index] + leaves[index + 1]).digest()
            for index in range(0, len(leaves), 2)
        ]
    return leaves[0].hex() if leaves else hashlib.sha256(b"").hexdigest()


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


def shortcuts(sample: Sample) -> dict[str, float]:
    """Measure color, darkest-pixel, and legend-count baselines."""
    result: dict[str, float] = {}
    if "binary" in sample.maps:
        truth = sample.maps["binary"]
        rgb = sample.image.astype(np.int16)
        gap = np.ptp(rgb, axis=-1)
        brightness = rgb.sum(axis=-1)
        for name, prediction in (
            ("color_iou", gap > 40),
            ("darkest_iou", brightness < np.quantile(brightness, 0.04)),
        ):
            union = int(np.count_nonzero(truth | prediction))
            result[name] = (
                float(np.count_nonzero(truth & prediction) / union) if union else 1.0
            )
    chart = sample.metadata.get("anatomy")
    legend = chart.get("legend") if isinstance(chart, dict) else None
    if isinstance(legend, dict) and isinstance(entries := legend.get("entries"), list):
        result["legend_count_error"] = float(abs(len(entries) - len(sample.instances)))
    return result


def _planned_sources(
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
    for subset, source, count in _planned_sources(config, selectors, limit):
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


def _record_sample(source: Generator, index: int) -> ManifestSample:
    if source.subset is None:
        raise ValueError("Manifest samples require a named subset")
    spec = source.spec(index)
    sample = make_sample(
        spec, profile=source.profile, font_assets=source.space.drawing.font_files
    )
    array_digest = hashlib.sha256(
        canonical_bytes([sample.metadata, asdict(sample.coordinates)])
    )
    for name, array in sorted(sample.maps.items()):
        array_digest.update(canonical_bytes((name, array.shape, array.dtype.str)))
        array_digest.update(array.tobytes())
    for item in sample.instances:
        array_digest.update(canonical_bytes([item.id, item.attributes]))
        for array in (
            item.observations_data,
            item.path_image,
            item.edges,
            item.visible,
        ):
            array_digest.update(array.tobytes())
    grid = np.asarray(Image.fromarray(sample.image).convert("L").resize((9, 8)))
    difference = np.packbits(grid[:, 1:] > grid[:, :-1]).tobytes()
    provenance = sample.metadata["provenance"]
    geometry = sample.metadata["geometry"]
    if not isinstance(provenance, str) or not isinstance(geometry, str):
        raise ValueError(f"Invalid provenance or geometry for {source.subset}[{index}]")
    return ManifestSample(
        source.split,
        source.subset,
        index,
        spec.config_hash,
        spec.sample_id,
        spec.schema_version,
        spec.semantics_version,
        hashlib.sha256(spec.encode()).hexdigest(),
        hashlib.sha256(sample.image.tobytes()).hexdigest(),
        array_digest.hexdigest(),
        provenance,
        geometry,
        group_keys(spec),
        {
            "content": spec.content.curves[0].expression.name,
            "appearance": spec.appearance.style,
            "annotation": "points" if source.profile.points else "other",
            "distribution": str(sample.metadata.get("distribution", "")),
            "ood_distance": str(sample.metadata.get("ood_distance", "")),
            "selection_allowed": str(sample.metadata.get("selection_allowed", "")),
        },
        int.from_bytes(difference, "big"),
        shortcuts(sample),
    )


def build_manifest(
    config: Config,
    output: Path,
    *,
    selectors: Sequence[str] = (),
    limit: int | None = None,
) -> Manifest:
    """Render, fingerprint, and write a new manifest for selected prefixes."""
    records = [
        _record_sample(source, index)
        for _, source, count in _planned_sources(config, selectors, limit)
        for index in range(count)
    ]
    result = Manifest(config.seed, tuple(selectors), tuple(records), _merkle(records))
    return _write_manifest(output, result)


def _write_manifest(output: Path, manifest: Manifest) -> Manifest:
    with NamedTemporaryFile(dir=output.parent, delete=False) as writer:
        temporary = Path(writer.name)
        try:
            writer.write(
                msgspec.json.format(msgspec.json.encode(manifest), indent=2) + b"\n"
            )
            writer.close()
            verify_manifest(temporary)
            os.link(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    return manifest


def verify_manifest(path: Path, *, config: Config | None = None) -> Manifest:
    """Validate a manifest's typed payload, hash tree, and sample keys."""
    result = msgspec.json.decode(path.read_bytes(), type=Manifest)
    if _merkle(result.samples) != result.merkle_root:
        raise ValueError("Manifest digest does not match its sample records")
    keys: set[tuple[str, int]] = set()
    ids: set[str] = set()
    for sample in result.samples:
        subset = get_subset(sample.split, sample.subset)
        key = (subset.name, sample.index)
        if key in keys or sample.sample_id in ids or sample.index < 0:
            raise ValueError(f"Invalid or repeated manifest key {key}")
        keys.add(key)
        ids.add(sample.sample_id)
    if config is not None:
        if config.seed != result.root_seed:
            raise ValueError(
                "Manifest root seed does not match the verification config"
            )
        sources = {
            item.name: config.generator(split=item.split, subset=item.name)
            for item in subset_selection(result.selectors)
        }
        for sample in result.samples:
            if (
                sample.subset not in sources
                or _record_sample(sources[sample.subset], sample.index) != sample
            ):
                raise ValueError(
                    f"Manifest sample does not match {sample.subset}[{sample.index}]"
                )
    return result


def select_manifest(source: Path, output: Path, selectors: Sequence[str]) -> Manifest:
    """Write a verified subset with a parent manifest hash."""
    parent = verify_manifest(source)
    selected = {item.name for item in subset_selection(selectors)}
    records = tuple(item for item in parent.samples if item.subset in selected)
    result = Manifest(
        parent.root_seed,
        tuple(selectors),
        records,
        _merkle(records),
        parent.merkle_root,
    )
    return _write_manifest(output, result)


def audit_manifest(manifest: Manifest) -> dict[str, JSON]:
    """Measure cross-split repeats and appearance/content association."""
    duplicates: list[JSON] = []
    neighbors: dict[tuple[int, int], dict[tuple[str, int], str]] = {}
    observed: set[tuple[str, str]] = set()
    index: dict[tuple[str, str], str] = {}
    for row in manifest.samples:
        for kind, value in (
            ("spec", row.spec_digest),
            ("geometry", row.geometry),
            ("image", row.image_digest),
            *row.groups.items(),
        ):
            split = index.setdefault((kind, value), row.split)
            if split != row.split:
                duplicates.append(
                    {
                        "kind": kind,
                        "first_split": split,
                        "split": row.split,
                        "key": value,
                    }
                )
        for band in range(5):
            # At most four differing bits leave at least one identical band.
            bits = (row.perceptual_hash >> (13 * band)) & ((1 << 13) - 1)
            candidates = neighbors.setdefault((band, bits), {})
            for (split, fingerprint), identifier in candidates.items():
                pair = (identifier, row.sample_id)
                if (
                    split != row.split
                    and pair not in observed
                    and (fingerprint ^ row.perceptual_hash).bit_count() <= 4
                ):
                    duplicates.append(
                        {
                            "kind": "perceptual",
                            "first_split": split,
                            "split": row.split,
                            "key": row.sample_id,
                        }
                    )
                    observed.add(pair)
            candidates.setdefault((row.split, row.perceptual_hash), row.sample_id)
    baseline_names = {name for row in manifest.samples for name in row.shortcuts}
    baselines: dict[str, JSON] = {
        name: float(
            np.mean(
                [
                    row.shortcuts[name]
                    for row in manifest.samples
                    if name in row.shortcuts
                ]
            )
        )
        for name in sorted(baseline_names)
    }
    cells = Counter(
        (row.features["content"], row.features["appearance"])
        for row in manifest.samples
    )
    return {
        "duplicates": duplicates,
        "shortcut_baselines": baselines,
        "joint_cells": {f"{a}/{b}": count for (a, b), count in sorted(cells.items())},
        "appearance_content_association": association(
            [row.features["content"] for row in manifest.samples],
            [row.features["appearance"] for row in manifest.samples],
        ),
    }
