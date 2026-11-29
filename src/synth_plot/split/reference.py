"""Describe chart provenance and distance to the frozen training set."""

import math
from functools import cache

import msgspec
import numpy as np

from ..defaults import resource
from ..sampling.keys import digest
from ..spec import SampleSpec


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
    from ..complexity import components, score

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
