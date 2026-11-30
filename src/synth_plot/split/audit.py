"""Audit manifest distributions and simple image shortcuts.

Use audit_manifest after collecting sample fingerprints and appearance features
in a manifest.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..fields.masks import mask_iou
from ..sample.records import Sample
from ..sample.types import JSON

if TYPE_CHECKING:
    from .manifest import Manifest


def association(left: Sequence[str], right: Sequence[str]) -> float:
    """Return Cramér's V for two categorical observations.

    Args:
        left: First input to the comparison.
        right: Second input to the comparison.

    Returns:
        Cramér's V for two categorical observations.

    Raises:
        ValueError: The two categorical sequences have unequal lengths.
    """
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


def shortcuts(sample: Sample) -> dict[str, float]:
    """Measure color, darkest-pixel, and legend-count baselines.

    Args:
        sample: Chart image and its aligned annotations.

    Returns:
        A dictionary with the score of each shortcut baseline.
    """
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
            result[name] = mask_iou(truth, prediction)
    chart = sample.metadata.get("anatomy")
    legend = chart.get("legend") if isinstance(chart, dict) else None
    if isinstance(legend, dict) and isinstance(entries := legend.get("entries"), list):
        series = sample.metadata.get("curve_provenance")
        if isinstance(series, list):
            result["legend_count_error"] = float(abs(len(entries) - len(series)))
        elif sample.instances:
            result["legend_count_error"] = float(
                abs(len(entries) - len(sample.instances))
            )
    return result


def audit_manifest(manifest: Manifest) -> dict[str, JSON]:
    """Measure cross-split repeats and appearance/content association.

    Args:
        manifest: Typed sample manifest or shard archive metadata.

    Returns:
        A JSON report of repeats and categorized associations.
    """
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
