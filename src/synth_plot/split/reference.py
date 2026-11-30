"""Describe chart provenance and distance to the frozen training set.

Use training_distance to score a spec relative to the fixed training feature
rows bundled with the package.
"""

import math
from functools import cache

import numpy as np
from msgspec import Struct
from msgspec.json import decode as decode_json

from ..spec.records import SampleSpec
from ..utils.digest import identity_digest
from ..utils.resources import resource
from .types import _Categories, _Numbers, _Rows, _Seed, _SpecHashes, _Version


def group_keys(spec: SampleSpec) -> dict[str, str]:
    """Identify expression structure, normalized function shape, and chart layout.

    Args:
        spec: Resolved specification for one chart.

    Returns:
        Stable hashes for expression structure, function shape, and chart
        layout.
    """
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
        "expression_structure": identity_digest(sorted(structures)),
        "normalized_function": identity_digest(sorted(signatures)),
        "scene_template": identity_digest(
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


class ReferenceRow(Struct, frozen=True):
    """Features for one sample in the frozen training comparison pool."""

    categories: _Categories
    numbers: _Numbers


class TrainingReference(Struct, frozen=True):
    """Feature rows and categorical vocabularies for training comparisons."""

    version: _Version
    seed: _Seed
    spec_hashes: _SpecHashes
    rows: _Rows[ReferenceRow]


def reference_row(spec: SampleSpec) -> ReferenceRow:
    """Describe content, appearance, and structure for reference distances.

    Args:
        spec: Resolved specification for one chart.

    Returns:
        Numeric and categorical comparison features for the supplied chart.
    """
    from ..sampling.complexity import components, score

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
    """Load the frozen training feature rows.

    Returns:
        The versioned training comparison table held in the package.
    """
    path = resource("assets/references/evaluation-reference.json")
    return decode_json(path.read_bytes(), type=TrainingReference)


def training_distance(spec: SampleSpec) -> float:
    """Measure the closest mixed-feature distance to the frozen training pool.

    Args:
        spec: Resolved specification for one chart.

    Returns:
        The minimum distance to a row in the frozen comparison table.
    """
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
