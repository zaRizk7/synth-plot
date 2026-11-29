"""Build observed curves from sampled expressions and observation settings."""

import msgspec
import numpy as np

from ..model import AxisScale, Points, SplitSpace
from .expressions import Expression, sample_expression
from .keys import SampleKey, digest
from .observations import SampleRejection, choose_grid, observation_effects


class Curve(msgspec.Struct):
    expression: Expression
    sampling: str
    x: Points
    amplitude: float
    offset: float
    observed: np.ndarray[tuple[int], np.dtype[np.bool_]]
    breaks: np.ndarray[tuple[int], np.dtype[np.bool_]]
    gap: tuple[float, float] | None
    uncertainty: float
    errorbar: bool
    band: bool
    domain: tuple[float, float]
    noise: Points | None = None
    uncertainty_upper: float | None = None

    def values(self) -> Points:
        """Return the values supplied to the plotted observations."""
        values = self.evaluate(self.x)
        return values if self.noise is None else values + self.noise

    def normalize(self, x: Points, delta: float = 0.0) -> Points:
        low, high = self.domain
        return (x - low + delta) / (high - low)

    def evaluate(self, x: Points) -> Points:
        return self.offset + self.amplitude * self.expression.evaluate(
            self.normalize(x)
        )

    def provenance(self) -> str:
        return digest(self.expression.metadata())

    def geometry(self) -> str:
        observations = np.round(np.column_stack((self.x, self.values())), 12)
        edges = ~self.breaks & self.observed[:-1] & self.observed[1:]
        return digest(
            [
                observations[self.observed].tolist(),
                (np.cumsum(self.observed)[:-1][edges] - 1).tolist(),
            ]
        )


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
    low, high = space.observation_domain
    distributions = space.distributions
    amplitude = float(key.rng(*path, "amplitude").uniform(*distributions.amplitude))
    offset = float(key.rng(*path, "offset").normal(*distributions.offset))
    if source is not None:
        expression, amplitude, offset = (
            source.expression,
            source.amplitude,
            source.offset,
        )
    if case == "crossing":
        amplitude, offset = (1.0 if series % 2 == 0 else -1.0), 0.0
    u = (x - low) / (high - low)
    branches: list[Points] = []
    response = expression.evaluate(u, branches)
    if not np.all(np.isfinite(response)):
        raise SampleRejection("non-finite response")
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
        # Keep exp(y) finite and keep enough precision for its pixel-to-data inverse.
        amplitude = min(amplitude, 6 / response_scale)
        offset = float(np.clip(offset, -2, 2))
    elif y_scale.kind == "log":
        amplitude = min(amplitude, 1e5 / response_scale)
        offset = max(offset, 0.08 - float(np.min(amplitude * response)))
    latent = offset + amplitude * response
    observed, breaks, gap, noise = observation_effects(
        key,
        path,
        space,
        y_scale,
        u,
        branches,
        latent,
        np.abs(response) / response_scale,
    )
    opts = space.observation
    uncertainty = float(
        key.rng(*path, "uncertainty").uniform(*distributions.uncertainty)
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
        uncertainty * opts.uncertainty_asymmetry
        if opts.uncertainty_asymmetry != 1
        else None,
    )
