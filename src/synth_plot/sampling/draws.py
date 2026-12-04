"""Resolve configured draws and their dependencies.

Validate draws before sampling. Supply a named random stream to evaluate each
draw independently.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from graphlib import CycleError, TopologicalSorter

from numpy.random import Generator as Random

from ..config.settings import Draw

_BASE_NODES = ("style", "x_scale", "y_scale")
_ARGUMENT_COUNTS = {
    "uniform": 2,
    "log_uniform": 2,
    "normal": 2,
    "truncated_normal": 4,
    "beta": 4,
    "mixture": 3,
    "grammar": 0,
}


def ordered_draws(
    draws: tuple[Draw, ...], *, assigned_instances: bool = False
) -> tuple[Draw, ...]:
    """Validate names, references, and the order required by configured draws.

    Args:
        draws: Named draw records and their declared dependencies.
        assigned_instances: Permit a condition on the finite instance quota.

    Returns:
        Draws in dependency order, retaining the input order where possible.

    Raises:
        ValueError: A draw has invalid settings, dependencies, or a duplicate
            name.
    """
    nodes = {item.name: item for item in draws}
    if len(nodes) != len(draws):
        raise ValueError("Configured draw names must be unique")
    graph: dict[str, tuple[str, ...]] = {}
    for node in draws:
        required = {
            value.removeprefix("$")
            for value in node.arguments
            if isinstance(value, str)
        }
        required.update(node.when)
        allowed = set(_BASE_NODES)
        if assigned_instances and "instances" in node.when:
            allowed.add("instances")
        if unknown := required - nodes.keys() - allowed:
            raise ValueError(
                f"Unknown draw references for {node.name}: {sorted(unknown)}"
            )
        expected = _ARGUMENT_COUNTS[node.kind]
        if len(node.arguments) != expected or (
            node.kind == "grammar" and not node.options
        ):
            raise ValueError(f"Invalid arguments for draw {node.name}")
        if any(
            isinstance(value, str) and not value.startswith("$")
            for value in node.arguments
        ):
            raise ValueError(f"Invalid draw reference for {node.name}")
        graph[node.name] = tuple(sorted(required & nodes.keys()))
    try:
        order = tuple(TopologicalSorter(graph).static_order())
    except CycleError as exc:
        raise ValueError("Configured draw dependency cycle") from exc
    return tuple(nodes[name] for name in order)


def _draw_numeric(node: Draw, args: list[float], rng: Random) -> float:
    """Sample from the configured numeric distribution.

    Returns:
        A raw draw before conversion to an option string.
    """
    if node.kind == "uniform":
        value = float(rng.uniform(args[0], args[1]))
    elif node.kind == "log_uniform":
        value = math.exp(float(rng.uniform(math.log(args[0]), math.log(args[1]))))
    elif node.kind == "normal":
        value = float(rng.normal(args[0], args[1]))
    elif node.kind == "truncated_normal":
        center, deviation, low, high = args
        for sample in rng.normal(center, deviation, 64):
            if low <= sample <= high:
                value = float(sample)
                break
        else:
            raise ValueError(f"Draw {node.name} found no value inside its bounds")
    elif node.kind == "beta":
        a, b, low, high = args
        value = low + (high - low) * float(rng.beta(a, b))
    else:
        first, second, probability = args
        if not 0 <= probability <= 1:
            raise ValueError(
                f"Draw {node.name} requires a probability from zero to one"
            )
        value = first if rng.random() < probability else second
    return value


def draw_value(node: Draw, values: Mapping[str, str], rng: Random) -> str:
    """Evaluate one finite categorical or numeric draw.

    Args:
        node: Draw record to evaluate.
        values: Values to process in their input order.
        rng: Random generator reserved for this configured draw.

    Returns:
        The selected option encoded as a string.

    Raises:
        ValueError: The supported distribution cannot produce a finite result.
    """
    if node.kind == "grammar":
        return str(rng.choice(node.options))
    try:
        args = [
            float(values[arg[1:]]) if isinstance(arg, str) else arg
            for arg in node.arguments
        ]
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"Draw {node.name} requires an active numeric reference"
        ) from exc
    if not all(math.isfinite(item) for item in args):
        raise ValueError(f"Draw {node.name} requires finite parameters")
    return str(round(_draw_numeric(node, args, rng)))
