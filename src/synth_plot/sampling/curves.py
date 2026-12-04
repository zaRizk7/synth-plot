"""Build observed curves from sampled expressions and observation settings.

Use sample_curve with a dedicated curve address. Its latent response and
measured observations are available independently.
"""

import numpy as np
from msgspec import Struct

from ..config.settings import EXPRESSION_DERIVATIVE_STEP, SplitSpace
from ..sample.coordinates import AxisScale
from ..sample.types import Points
from ..utils.digest import identity_digest
from .expressions import Expression, sample_expression
from .keys import SampleKey
from .observations import SampleRejection, choose_grid, observation_effects
from .types import (
    _X,
    LatentExpression,
    _Amplitude,
    _Band,
    _Breaks,
    _Domain,
    _Errorbar,
    _Gap,
    _Noise,
    _Observed,
    _Offset,
    _Sampling,
    _Uncertainty,
    _UncertaintyUpper,
)


class Curve(Struct):
    """A latent expression and the positions and effects of its observations."""

    expression: LatentExpression[Expression]
    sampling: _Sampling
    x: _X
    amplitude: _Amplitude
    offset: _Offset
    observed: _Observed
    breaks: _Breaks
    gap: _Gap
    uncertainty: _Uncertainty
    errorbar: _Errorbar
    band: _Band
    domain: _Domain
    noise: _Noise = None
    uncertainty_upper: _UncertaintyUpper = None

    def values(self) -> Points:
        """Return the values supplied to the plotted observations.

        Returns:
            The values supplied to the plotted observations.
        """
        values = self.evaluate(self.x)
        return values if self.noise is None else values + self.noise

    def normalize(self, x: Points) -> Points:
        """Map data x positions to the normalized expression domain.

        Add positive zero to preserve the observation bytes of stored specs.

        Args:
            x: Array of x positions.

        Returns:
            Normalized positions, with the domain endpoints at zero and one.
        """
        low, high = self.domain
        return (x - low + 0.0) / (high - low)

    def evaluate(self, x: Points) -> Points:
        """Return latent y values without measurement noise.

        Args:
            x: Array of x positions.

        Returns:
            Latent y values without measurement noise.
        """
        return self.offset + self.amplitude * self.expression.evaluate(
            self.normalize(x)
        )

    def derivatives(self) -> list[float | None]:
        """Measure slope in data units at each observed x position.

        Returns:
            Slopes, with None at discontinuities or non-finite values.
        """
        width = self.domain[1] - self.domain[0]
        step = EXPRESSION_DERIVATIVE_STEP
        lower: list[Points] = []
        upper: list[Points] = []
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            normalized = self.normalize(self.x)
            right = self.expression.evaluate(normalized + step, upper, track_poles=True)
            left = self.expression.evaluate(normalized - step, lower, track_poles=True)
            values = (right - left) * self.amplitude / (2 * step) / width
        valid = np.isfinite(values)
        for left_branch, right_branch in zip(lower, upper, strict=True):
            valid &= left_branch == right_branch
        return [
            float(value) if ok else None
            for value, ok in zip(values, valid, strict=True)
        ]

    def provenance(self) -> str:
        """Return the digest of the expression and its parameters.

        Returns:
            The digest of the expression and its parameters.
        """
        return identity_digest(self.expression.metadata())

    def geometry(self) -> str:
        """Return the digest of observed positions and retained path edges.

        Returns:
            The digest of observed positions and retained path edges.
        """
        observations = np.round(np.column_stack((self.x, self.values())), 12)
        edges = ~self.breaks & self.observed[:-1] & self.observed[1:]
        return identity_digest(
            [
                observations[self.observed].tolist(),
                (np.cumsum(self.observed)[:-1][edges] - 1).tolist(),
            ]
        )


def _expression_and_grid(
    key: SampleKey,
    path: tuple[str | int, ...],
    space: SplitSpace,
    selectors: dict[str, str],
    source: Curve | None,
    grid: tuple[Points, str] | None,
) -> tuple[Expression, Points, str]:
    """Select the latent expression and grid from the curve's random streams.

    Returns:
        The expression, observation positions, and sampling mode.

    Raises:
        SampleRejection: A newly sampled expression exceeds the node limit.
    """
    depth = int(
        selectors.get(
            "depth",
            key.rng(*path, "depth").integers(space.depth[0], space.depth[1] + 1),
        )
    )
    expression = sample_expression(
        key,
        (*path, "expression"),
        depth,
        space,
        selectors.get("family"),
        selectors.get("operator"),
    )
    case = space.scene_case
    if case == "crossing":
        expression = Expression("linear", (1.0,))
    if case in ("narrow_peak", "aliased_peak"):
        expression = Expression("peak", (0.35, 0.5))
    if len(expression.nodes()) > space.node_budget and source is None:
        raise SampleRejection("node budget")
    x, mode = choose_grid(key, path, space, selectors, expression, source, grid)
    return (expression if source is None else source.expression), x, mode


def _constrain_response(
    y_scale: AxisScale, response: Points, amplitude: float, offset: float
) -> tuple[float, float, float]:
    """Fit the latent response to the domain of its data-axis scale.

    Returns:
        Adjusted amplitude, offset, and normalization of the response.
    """
    response_scale = max(1, float(np.max(np.abs(response))))
    if y_scale.kind == "logit":
        amplitude = float(
            np.copysign(
                min(abs(amplitude), 0.41 / response_scale),
                amplitude,
            )
        )
        offset = 0.5
    elif y_scale.kind == "exponential":
        amplitude = min(amplitude, 6 / response_scale)
        offset = float(np.clip(offset, -2, 2))
    elif y_scale.kind == "log":
        amplitude = min(amplitude, 1e5 / response_scale)
        offset = max(offset, 0.08 - float(np.min(amplitude * response)))
    return amplitude, offset, response_scale


def _sample_response_transform(
    key: SampleKey,
    path: tuple[str | int, ...],
    space: SplitSpace,
    source: Curve | None,
    series: int,
) -> tuple[float, float]:
    """Draw amplitude and offset, then apply the scene constraints.

    Returns:
        Amplitude and offset before constraining the response to the axis scale.
    """
    case = space.scene_case
    distributions = space.distributions
    amplitude = float(key.rng(*path, "amplitude").uniform(*distributions.amplitude))
    offset = float(key.rng(*path, "offset").normal(*distributions.offset))
    if source is not None:
        amplitude, offset = source.amplitude, source.offset
    if case == "crossing":
        amplitude, offset = (1.0 if series % 2 == 0 else -1.0), 0.0
    return amplitude, offset


def _evaluate_observation_response(
    expression: Expression, x: Points, domain: tuple[float, float]
) -> tuple[Points, Points, list[Points]]:
    """Evaluate a sampled expression and track branch breaks at observations.

    Returns:
        Normalized positions, expression values, and branch markers.

    Raises:
        SampleRejection: The expression produces a non-finite response.
    """
    low, high = domain
    u = (x - low) / (high - low)
    branches: list[Points] = []
    response = expression.evaluate(u, branches)
    if not np.all(np.isfinite(response)):
        raise SampleRejection("non-finite response")
    return u, response, branches


def sample_curve(
    key: SampleKey,
    path: tuple[str | int, ...],
    space: SplitSpace,
    selectors: dict[str, str],
    y_scale: AxisScale,
    source: Curve | None,
    *,
    series: int,
    grid: tuple[Points, str] | None = None,
) -> Curve:
    """Return a curve with a sampled expression, positions, and observation effects.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        path: Ordered name components of this curve's random streams.
        space: Sampling and drawing settings for the split.
        selectors: Resolved overrides for depth, family, operator, and
            observation settings.
        y_scale: Transform for the data y axis.
        source: Existing curve to reuse for an overlap, if supplied.
        series: Zero-based series index in the chart.
        grid: Optional shared x positions and sampling mode.

    Returns:
        A curve with a sampled expression, positions, and observation effects.

    Raises:
        SampleRejection: The expression violates the node limit or produces
            non-finite data.
    """
    expression, x, mode = _expression_and_grid(
        key, path, space, selectors, source, grid
    )
    amplitude, offset = _sample_response_transform(key, path, space, source, series)
    u, response, branches = _evaluate_observation_response(
        expression, x, space.observation_domain
    )
    amplitude, offset, response_scale = _constrain_response(
        y_scale, response, amplitude, offset
    )
    observed, breaks, gap, noise = observation_effects(
        key,
        path,
        space,
        y_scale,
        u,
        branches,
        offset + amplitude * response,
        np.abs(response) / response_scale,
    )
    uncertainty = float(
        key.rng(*path, "uncertainty").uniform(*space.distributions.uncertainty)
    )
    return Curve(
        expression,
        mode,
        x,
        amplitude,
        offset,
        observed,
        breaks,
        gap,
        uncertainty,
        key.rng(*path, "errorbar").random() < space.errorbar_rate,
        key.rng(*path, "band").random() < space.band_rate,
        space.observation_domain,
        noise,
        uncertainty * space.observation.uncertainty_asymmetry
        if space.observation.uncertainty_asymmetry != 1
        else None,
    )
