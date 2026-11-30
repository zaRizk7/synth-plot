"""Represent, evaluate, inspect, and sample curve expression trees.

Sample a new tree from the split's parameter bounds or evaluate one from stored
parameters. Parameter names and order also identify the named draws.
"""

from __future__ import annotations

import msgspec
import numpy as np

from ..model import (
    EXPRESSION_DERIVATIVE_STEP,
    EXPRESSION_PARAMETERS,
    JSON,
    Points,
    SplitSpace,
)
from .keys import SampleKey


# Msgspec uses the class docstring as a published schema description.
# An expression tree with ordered numeric parameters at each leaf.
#
# Attributes:
#     name: Name used to identify the record.
#     parameters: Ordered numeric parameters that define the expression.
#     children: Child expression nodes in operand order.
class Expression(msgspec.Struct, frozen=True):
    name: str
    parameters: tuple[float, ...] = ()
    children: tuple[Expression, ...] = ()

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
        if self.name == "linear":
            return np.full_like(x, 2 * self.parameters[0])
        if self.name == "quadratic":
            amplitude, center = self.parameters
            return 8 * amplitude * (x - center)
        step = EXPRESSION_DERIVATIVE_STEP
        return (self.evaluate(x + step) - self.evaluate(x - step)) / (2 * step)

    def analysis(self) -> dict[str, JSON]:
        """Estimate roots and extrema on the normalized interval [0, 1].

        Returns:
            Domain, symbolic forms, and estimated feature positions.
        """
        grid = np.linspace(0, 1, 1025)
        branches: list[Points] = []
        values = self.evaluate(grid, branches)
        derivative = self.derivative(grid)
        regular = np.ones(len(grid) - 1, dtype=bool)
        for branch in branches:
            regular &= np.diff(branch) == 0
        results: dict[str, JSON] = {
            "derivative_method": "analytic"
            if self.name in ("linear", "quadratic")
            else "central_difference",
            "discontinuities": grid[1:][~regular].tolist(),
            "asymptotes": [self.parameters[0]] if self.name == "reciprocal" else [],
            "domain": [0.0, 1.0],
            "infix": self.notation(),
            "latex": self.notation(latex=True),
        }
        for name, samples in (("roots", values), ("extrema", derivative)):
            first, second = samples[:-1], samples[1:]
            changes = regular & (first * second < 0)
            roots = grid[:-1][changes] - first[changes] * np.diff(grid)[changes] / (
                second[changes] - first[changes]
            )
            exact = grid[1:-1][
                (samples[1:-1] == 0)
                & (samples[:-2] * samples[2:] < 0)
                & regular[:-1]
                & regular[1:]
            ]
            results[name] = np.sort(np.concatenate((roots, exact))).tolist()
        return results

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

    def evaluate(self, x: Points, branches: list[Points] | None = None) -> Points:
        """Evaluate the expression and record discontinuous branches when requested.

        Args:
            x: Array of x positions.
            branches: Optional list to which discontinuous branch labels are
                appended.

        Returns:
            The latent response at each normalized x position.

        Raises:
            ValueError: A node uses an unknown expression family.
        """
        if self.children:
            left, right = self.children
            first = left.evaluate(x, branches)
            if self.name == "compose":
                return right.evaluate(0.5 + 0.48 * np.tanh(first), branches)
            second = right.evaluate(x, branches)
            if self.name == "sum":
                return (first + second) / 2
            return first * second
        p = self.parameters
        match self.name:
            case "linear":
                return p[0] * (2 * x - 1)
            case "quadratic":
                return p[0] * (2 * x - 2 * p[1]) ** 2 - 0.4
            case "exponential":
                return np.asarray(
                    np.expm1(p[0] * (x - 0.5)) / np.expm1(p[0] / 2), dtype=np.float64
                )
            case "sigmoid":
                return np.tanh(6 * p[0] * (x - p[1]))
            case "spectral":
                return np.sin(2 * np.pi * p[0] * x + p[1]) + 0.25 * np.cos(
                    5 * np.pi * x
                )
            case "step":
                side = (x >= p[0]).astype(float)
                if branches is not None:
                    branches.append(side)
                return 1.4 * side - 0.7 + 0.2 * x
            case "peak":
                return 1.4 * np.exp(-0.5 * ((x - p[1]) / (0.025 * p[0])) ** 2) - 0.4
            case "stochastic":
                phases = np.asarray(p)
                frequencies = np.arange(1, len(phases) + 1)
                return np.asarray(
                    np.sum(
                        np.sin(2 * np.pi * x[..., None] * frequencies + phases)
                        / frequencies,
                        axis=-1,
                    )
                    / 1.8,
                    dtype=np.float64,
                )
            case "damped":
                return np.exp(-p[1] * x) * np.sin(2 * np.pi * p[0] * x)
            case "sawtooth":
                cycles = p[0] * x
                phase = np.floor(cycles)
                if branches is not None:
                    branches.append(phase)
                return 2 * (cycles - phase) - 1
            case "reciprocal":
                return 0.2 / (x - p[0])
            case "growth":
                return 1 / (1 + np.exp(-5 * p[0] * (x - p[1])))
            case "chaotic":
                states = [p[1]]
                for _ in range(63):
                    states.append(p[0] * states[-1] * (1 - states[-1]))
                return 2 * np.interp(x, np.linspace(0, 1, len(states)), states) - 1
            case _:
                raise ValueError(f"Unknown expression {self.name!r}")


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
