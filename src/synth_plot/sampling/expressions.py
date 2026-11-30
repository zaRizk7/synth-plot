"""Represent, evaluate, inspect, and sample curve expression trees.

Sample a new tree from the split's parameter bounds or evaluate one from stored
parameters. Parameter names and order also identify the named draws.
"""

from __future__ import annotations

from math import isfinite
from typing import Annotated, cast

import numpy as np
from msgspec import Meta, Struct

from ..config.settings import (
    EXPRESSION_DERIVATIVE_STEP,
    EXPRESSION_PARAMETERS,
    OPERATORS,
    SplitSpace,
)
from ..sample.types import JSON, Points
from .expression_functions import DERIVATIVES, EVALUATORS
from .keys import SampleKey

type ExpressionName = Annotated[
    str, Meta(extra={"description": "Leaf family or operator."})
]
type ExpressionParameters = Annotated[
    tuple[float, ...],
    Meta(extra={"description": "Values in the leaf family's parameter order."}),
]
type ExpressionChildren = Annotated[
    tuple[Expression, ...],
    Meta(extra={"description": "Operator operands in evaluation order."}),
]


class Expression(Struct, frozen=True):
    # The published sample schema has no class description for this record.
    # An expression tree with ordered numeric parameters at each leaf.
    #
    # Attributes:
    #     name: Primitive family or binary operator name.
    #     parameters: Ordered numeric parameters that define the expression.
    #     children: Child expression nodes in operand order.

    name: ExpressionName
    parameters: ExpressionParameters = ()
    children: ExpressionChildren = ()

    def __post_init__(self) -> None:
        """Validate node names and arity before evaluation or replay.

        Raises:
            ValueError: The node name or its operand or parameter count is invalid.
        """
        if self.name in OPERATORS:
            if self.parameters or len(self.children) != 2:
                raise ValueError(
                    f"{self.name!r} expression requires two children and no parameters"
                )
        elif self.name in EXPRESSION_PARAMETERS:
            # Stored stochastic expressions can contain any number of phases.
            if self.children or (
                self.name != "stochastic"
                and len(self.parameters) != len(EXPRESSION_PARAMETERS[self.name])
            ):
                raise ValueError(
                    f"{self.name!r} expression has invalid parameters or children"
                )
        else:
            raise ValueError(f"Unknown expression {self.name!r}")

    def nodes(self) -> tuple[Expression, ...]:
        """Return this node and its descendants in preorder.

        Returns:
            This node and its descendants in preorder.
        """
        return (self, *(node for child in self.children for node in child.nodes()))

    def tags(self) -> tuple[set[str], set[str]]:
        """Return a tuple of leaf-family names and operator names.

        Returns:
            A pair of sets containing leaf family names and operator names, in
            that order.
        """
        nodes = self.nodes()
        return (
            {node.name for node in nodes if not node.children},
            {node.name for node in nodes if node.children},
        )

    def structure(self) -> str:
        """Return the ordered tree structure without numeric parameters.

        Returns:
            The ordered tree structure without numeric parameters.
        """
        if self.children:
            return (
                f"{self.name}({','.join(child.structure() for child in self.children)})"
            )
        return self.name

    def metadata(self) -> dict[str, JSON]:
        """Return a JSON tree with parameter names and values.

        Returns:
            A JSON tree with parameter names and values.
        """
        return {
            "name": self.name,
            "parameters": list(self.parameters),
            "parameter_names": list(EXPRESSION_PARAMETERS.get(self.name, ())),
            "children": [child.metadata() for child in self.children],
        }

    def derivative(self, x: Points) -> Points:
        """Evaluate an analytic derivative where available.

        Args:
            x: Array of x positions.

        Returns:
            The slope of the expression at each supplied x position.
        """
        if function := DERIVATIVES.get(self.name):
            return function(x, self.parameters)
        step = EXPRESSION_DERIVATIVE_STEP
        return (self.evaluate(x + step) - self.evaluate(x - step)) / (2 * step)

    def analysis(
        self,
        *,
        domain: tuple[float, float] = (0.0, 1.0),
        resolution: int = 1025,
        legacy: bool = False,
    ) -> dict[str, JSON]:
        """Estimate features over an interval in normalized expression coordinates.

        Args:
            domain: Increasing x bounds in expression coordinates.
            resolution: Requested number of search points, including both endpoints.
                The analysis uses each representable position once.
            legacy: Apply the original feature detection used by stored specs.

        Returns:
            The search interval, symbolic forms, and estimated feature positions
            in expression coordinates. Known asymptotes may lie outside the
            search interval.

        Raises:
            ValueError: The domain or resolution cannot form a finite search grid.
        """
        low, high = domain
        if not isfinite(low) or not 0 < high - low < float("inf"):
            raise ValueError("Analysis domain requires increasing finite bounds")
        if type(resolution) is not int or resolution < 2:
            raise ValueError("Analysis resolution must be an integer of at least two")
        grid = np.linspace(low, high, resolution)
        if not legacy:
            grid = np.unique(grid)
        branches: list[Points] = []
        pole = self.parameters[0] if self.name == "reciprocal" else None
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            values = self.evaluate(grid, branches, track_poles=not legacy)
            if legacy or self.name in DERIVATIVES:
                derivative = self.derivative(grid)
            else:
                step = EXPRESSION_DERIVATIVE_STEP
                stencil = np.stack((grid - step, grid + step))
                stencil_branches: list[Points] = []
                lower, upper = self.evaluate(
                    stencil, stencil_branches, track_poles=True
                )
                derivative = (upper - lower) / (2 * step)
                for center, (left, right) in zip(
                    branches, stencil_branches, strict=True
                ):
                    derivative[(left != center) | (right != center)] = np.nan
        continuous = np.ones(grid.size - 1, dtype=bool)
        for branch in branches:
            continuous &= np.diff(branch) == 0
        return {
            "derivative_method": "analytic"
            if self.name in DERIVATIVES
            else "central_difference",
            "discontinuities": grid[1:][~continuous].tolist(),
            "asymptotes": [pole] if pole is not None else [],
            "domain": [low, high],
            "infix": self.notation(),
            "latex": self.notation(latex=True),
            "roots": _feature_positions(
                grid, values, continuous, legacy=legacy, roots=True
            ),
            "extrema": _feature_positions(
                grid, derivative, continuous, legacy=legacy, roots=False
            ),
        }

    def notation(self, *, latex: bool = False) -> str:
        """Return an expression with explicit family names and parameters.

        Args:
            latex: Use LaTeX notation when true.

        Returns:
            An expression with explicit family names and parameters.
        """
        if self.children:
            first, second = (child.notation(latex=latex) for child in self.children)
            if self.name == "compose":
                symbol = r"\circ" if latex else "∘"
            elif self.name == "product":
                symbol = r"\cdot" if latex else "*"
            else:
                return f"({first} + {second}) / 2"
            return f"({first} {symbol} {second})"
        params = ", ".join(format(value, ".6g") for value in self.parameters)
        name = rf"\operatorname{{{self.name}}}" if latex else self.name
        return f"{name}(x, {params})"

    def evaluate(
        self,
        x: Points,
        branches: list[Points] | None = None,
        *,
        track_poles: bool = False,
    ) -> Points:
        """Evaluate the expression and record discontinuous branches when requested.

        Args:
            x: Array of x positions.
            branches: Optional list to which discontinuous branch labels are
                appended.
            track_poles: Include the side of each reciprocal pole in the labels.

        Returns:
            The latent response at each normalized x position.
        """
        if self.children:
            left, right = self.children
            first = left.evaluate(x, branches, track_poles=track_poles)
            if self.name == "compose":
                return right.evaluate(
                    0.5 + 0.48 * np.tanh(first), branches, track_poles=track_poles
                )
            second = right.evaluate(x, branches, track_poles=track_poles)
            if self.name == "sum":
                return (first + second) / 2
            return first * second
        if track_poles and branches is not None and self.name == "reciprocal":
            (pole,) = self.parameters
            branches.append(np.sign(x - pole))
        return EVALUATORS[self.name](x, self.parameters, branches)


def _feature_positions(
    grid: Points, values: Points, continuous: np.ndarray, *, legacy: bool, roots: bool
) -> list[JSON]:
    """Locate sampled or bracketed zeros on continuous intervals.

    Args:
        grid: Ordered expression x coordinates.
        values: Expression or derivative values at those coordinates.
        continuous: One connectivity flag per adjacent pair.
        legacy: Preserve the original sample-spec interpolation.
        roots: Include isolated sampled zeros without a sign change when true.

    Returns:
        Estimated feature positions in increasing x order.
    """
    left, right = values[:-1], values[1:]
    previous, middle, following = values[:-2], values[1:-1], values[2:]
    if legacy:
        changes = continuous & (left * right < 0)
        brackets = grid[:-1][changes] - left[changes] * np.diff(grid)[changes] / (
            right[changes] - left[changes]
        )
        exact = grid[1:-1][
            (middle == 0)
            & (previous * following < 0)
            & continuous[:-1]
            & continuous[1:]
        ]
        return cast(list[JSON], np.sort(np.concatenate((brackets, exact))).tolist())

    valid = continuous & np.isfinite(left) & np.isfinite(right)
    changes = valid & (((left < 0) & (right > 0)) | ((left > 0) & (right < 0)))
    first, second = np.abs(left[changes]), np.abs(right[changes])
    scale = np.maximum(first, second)
    first, second = first / scale, second / scale
    brackets = grid[:-1][changes] + (first / (first + second)) * np.diff(grid)[changes]
    crossing = ((previous < 0) & (following > 0)) | ((previous > 0) & (following < 0))
    isolated = (previous != 0) & (following != 0) if roots else crossing
    exact = grid[1:-1][(middle == 0) & isolated & valid[:-1] & valid[1:]]
    endpoints = []
    if roots:
        if valid[0] and values[0] == 0 and values[1] != 0:
            endpoints.append(grid[0])
        if valid[-1] and values[-1] == 0 and values[-2] != 0:
            endpoints.append(grid[-1])
    return cast(
        list[JSON], np.sort(np.concatenate((brackets, exact, endpoints))).tolist()
    )


def sample_expression(
    key: SampleKey,
    path: tuple[str | int, ...],
    depth: int,
    space: SplitSpace,
    family: str | None,
    operator: str | None,
) -> Expression:
    """Return an expression from the random streams at the specified tree path.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        path: Ordered name components of this expression node's random streams.
        depth: Remaining permitted composition depth.
        space: Sampling and drawing settings for the split.
        family: Force this supported leaf family when supplied.
        operator: Force this binary operator when supplied.

    Returns:
        A leaf with sampled parameters, or an operator with two child
        expressions.
    """
    if depth:
        name = operator or str(key.rng(*path, "operator").choice(space.operators))
        left = sample_expression(key, (*path, "left"), depth - 1, space, family, None)
        right_depth = int(key.rng(*path, "right-depth").integers(depth))
        right = sample_expression(key, (*path, "right"), right_depth, space, None, None)
        return Expression(name, children=(left, right))
    name = family or str(key.rng(*path, "family").choice(space.families))
    return Expression(
        name,
        tuple(
            float(
                key.rng(*path, parameter).uniform(
                    *space.distributions.parameters[name][parameter]
                )
            )
            for parameter in EXPRESSION_PARAMETERS[name]
        ),
    )
