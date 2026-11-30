"""Validate and apply selection and holdout rules.

Validate selection rules before drawing. Apply recursive holdouts to the
expression nodes of the completed candidate scene.
"""

from __future__ import annotations

from itertools import groupby
from typing import TYPE_CHECKING

import numpy as np
from msgspec.structs import replace

from ..config.settings import EXPRESSION_PARAMETERS, Holdout, SplitSpace
from ..utils.digest import identity_digest
from .draws import draw_value, ordered_draws
from .keys import SampleKey

if TYPE_CHECKING:
    from . import Scene


def matches(rule: Holdout, scene: Scene) -> bool:
    """Return whether the scene meets every criterion of a holdout rule.

    Args:
        rule: Holdout predicate, with its conditions combined by logical AND.
        scene: Chart layout and sampled curves.

    Returns:
        Whether the scene meets every criterion of a holdout rule.
    """
    nodes = [node for curve in scene.curves for node in curve.expression.nodes()]
    families = {node.name for node in nodes if not node.children}
    operators = {node.name for node in nodes if node.children}
    return (
        (not rule.styles or scene.style in rule.styles)
        and (not rule.families or bool(families.intersection(rule.families)))
        and (not rule.operators or bool(operators.intersection(rule.operators)))
        and (
            not rule.sampling
            or any(curve.sampling in rule.sampling for curve in scene.curves)
        )
        and (
            rule.complexity is None
            or rule.complexity[0] <= scene.complexity <= rule.complexity[1]
        )
        and (
            not rule.compositions
            or any(node.structure() in rule.compositions for node in nodes)
        )
        and all(
            any(
                node.name == family
                and 0 <= index < len(node.parameters)
                and low <= node.parameters[index] <= high
                for node in nodes
            )
            for family, index, low, high in rule.parameters
        )
    )


def _choice_options(space: SplitSpace) -> dict[str, tuple[str, ...]]:
    """List the valid option strings for each configurable draw.

    Args:
        space: Sampling and drawing settings for the split.

    Returns:
        Allowed strings keyed by selector name.
    """
    return {
        "style": space.styles,
        "family": space.families,
        "operator": space.operators,
        "sampling": space.sampling,
        "x_scale": tuple(scale.kind for scale in space.x_scales),
        "y_scale": tuple(scale.kind for scale in space.y_scales),
        "instances": tuple(map(str, range(space.instances[0], space.instances[1] + 1))),
        "observations": tuple(
            map(str, range(space.observations[0], space.observations[1] + 1))
        ),
        "depth": tuple(map(str, range(space.depth[0], space.depth[1] + 1))),
        "size": tuple(f"{w}x{h}" for w, h in space.sizes),
    }


def validate_rules(space: SplitSpace) -> None:
    """Reject invalid holdout parameters and unsupported selection rules.

    Args:
        space: Sampling and drawing settings for the split.

    Raises:
        ValueError: A holdout, draw, condition, assignment, or weight is
            invalid.
    """
    for rule in (*space.require, *space.exclude):
        for family, index, low, high in rule.parameters:
            if not (
                0 <= index < len(EXPRESSION_PARAMETERS.get(family, ()))
                and np.isfinite(low)
                and np.isfinite(high)
                and low <= high
            ):
                raise ValueError(f"Invalid parameter holdout for {family}[{index}]")
    if not space.choices and not space.draws:
        return
    options = _choice_options(space)
    for node in ordered_draws(space.draws):
        if node.name not in options or any(
            value not in options[node.name] for value in node.options
        ):
            raise ValueError(f"Invalid configured draw {node.name}")
    for choice in space.choices:
        if not np.isfinite(choice.probability) or choice.probability <= 0:
            raise ValueError("Choice weights must be positive and finite")
        for key, value in (*choice.when, *choice.values):
            if key not in options or value not in options[key]:
                raise ValueError(f"Invalid sampling choice {key}={value}")


def draw_selectors(
    key: SampleKey,
    path: tuple[str | int, ...],
    space: SplitSpace,
) -> dict[str, str]:
    """Return the resolved categorical selectors for a candidate.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        path: Scene address used to derive the selector streams.
        space: Sampling and drawing settings for the split.

    Returns:
        The resolved categorical selectors for a candidate.

    Raises:
        ValueError: A conditional draw produces a value outside its allowed
            options.
    """
    values = {"style": str(key.rng(*path, "style").choice(space.styles))}
    scales = {
        "x_scale": space.x_scales,
        "y_scale": space.y_scales,
    }
    for name, options in scales.items():
        values[name] = options[int(key.rng(*path, name).integers(len(options)))].kind
    if space.draws:
        allowed = _choice_options(space)
        for node in ordered_draws(space.draws):
            if all(values.get(name) == value for name, value in node.when.items()):
                value = draw_value(
                    node, values, key.rng(*path, "configured", node.name)
                )
                if value not in allowed[node.name]:
                    raise ValueError(
                        f"Configured draw {node.name} produced unsupported value {value!r}"
                    )
                values[node.name] = value
    used: dict[str, int] = {}
    for when, group in groupby(space.choices, key=lambda choice: choice.when):
        if all(values.get(key) == value for key, value in when):
            choices = tuple(group)
            group_id = identity_digest(
                [
                    when,
                    sorted({name for choice in choices for name, _ in choice.values}),
                ]
            )
            occurrence = used.get(group_id, 0)
            used[group_id] = occurrence + 1
            rng = key.rng(*path, "choice", group_id, occurrence)
            weights = np.asarray(
                [choice.probability for choice in choices], dtype=float
            )
            weights /= weights.max()
            values.update(
                choices[int(rng.choice(len(choices), p=weights / weights.sum()))].values
            )
    return values


def prune(space: SplitSpace) -> SplitSpace:
    """Remove fully excluded options when no conditional draws depend on them.

    Args:
        space: Sampling and drawing settings for the split.

    Returns:
        A split space with unconditional exclusions applied.

    Raises:
        ValueError: A holdout excludes every choice for a setting.
    """
    if space.choices or space.draws:
        return space
    changes: dict[str, tuple[str, ...]] = {}
    for field in ("styles", "families", "operators", "sampling"):
        removed: set[str] = set()
        for rule in space.exclude:
            values = getattr(rule, field)
            if values and rule == Holdout(**{field: values}):
                removed.update(values)
        if removed:
            options = tuple(
                value for value in getattr(space, field) if value not in removed
            )
            if not options:
                raise ValueError(f"Holdout excludes every {field} choice")
            changes[field] = options
    if not changes:
        return space
    return replace(
        space,
        styles=changes.get("styles", space.styles),
        families=changes.get("families", space.families),
        operators=changes.get("operators", space.operators),
        sampling=changes.get("sampling", space.sampling),
    )
