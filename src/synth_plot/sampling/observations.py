"""Select observation grids, gaps, and measurement noise.

Use choose_grid for the x positions and observation_effects to determine which
positions stay visible and which receive noise.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.random import Generator as Random

from ..config.settings import SamplingDistributions, SplitSpace
from ..sample.coordinates import AxisScale
from ..sample.types import Points
from .expressions import Expression
from .keys import SampleKey

if TYPE_CHECKING:
    from .curves import Curve


class SampleRejection(ValueError):
    """A sampled candidate violates a generation constraint."""


def _observations(
    rng: Random,
    count: int,
    sampling: str,
    expression: Expression,
    distributions: SamplingDistributions,
) -> Points:
    """Return sorted positions including the endpoints of the unit domain.

    Args:
        rng: Random generator for the interior observation positions.
        count: Number of samples or observations to process.
        sampling: Name of the observation grid mode.
        expression: Latent expression used to place adaptive observations.
        distributions: Validated distribution settings for observation draws.

    Returns:
        Sorted positions including the endpoints of the unit domain.
    """
    if sampling == "jittered":
        interior = (
            np.arange(1, count - 1) + rng.uniform(*distributions.jitter, count - 2)
        ) / (count - 1)
    elif sampling == "irregular":
        interior = rng.uniform(0, 1, count - 2)
    elif sampling == "clustered":
        centers = rng.uniform(
            *distributions.cluster_centers, distributions.cluster_count
        )
        interior = np.clip(
            rng.choice(centers, count - 2)
            + rng.normal(0, distributions.cluster_std, count - 2),
            1e-6,
            1 - 1e-6,
        )
        interior = np.unique(interior)
        interior = np.concatenate(
            (interior, rng.uniform(0, 1, count - 2 - len(interior)))
        )
    elif sampling == "adaptive":
        grid = np.linspace(0, 1, 1025)
        weights = distributions.adaptive_baseline + np.abs(
            np.diff(expression.evaluate(grid))
        )
        cumulative = np.concatenate(([0.0], np.cumsum(weights)))
        return np.interp(np.linspace(0, cumulative[-1], count), cumulative, grid)
    else:
        return np.linspace(0, 1, count)
    return np.concatenate(([0.0], np.sort(interior), [1.0]))


def choose_grid(
    key: SampleKey,
    path: tuple[str | int, ...],
    space: SplitSpace,
    selectors: dict[str, str],
    expression: Expression,
    source: Curve | None,
    grid: tuple[Points, str] | None,
) -> tuple[Points, str]:
    """Choose observation positions or use an existing series grid.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        path: Curve address used to derive the grid streams.
        space: Sampling and drawing settings for the split.
        selectors: Resolved observation count and mode overrides.
        expression: Latent expression used to place adaptive observations.
        source: Existing curve whose positions and mode to reuse, if supplied.
        grid: Optional shared x positions and sampling mode.

    Returns:
        A tuple of x data coordinates and the effective grid mode.
    """
    case = space.scene_case
    mode = selectors.get("sampling") or str(
        key.rng(*path, "sampling").choice(space.sampling)
    )
    length = int(
        selectors.get(
            "observations",
            key.rng(*path, "count").integers(
                space.observations[0], space.observations[1] + 1
            ),
        )
    )
    u = _observations(
        key.rng(*path, "grid"), length, mode, expression, space.distributions
    )
    if case == "aliased_peak":
        u = np.linspace(0, 1, length + length % 2)
        length = len(u)
    if case == "narrow_peak" and length > 2:
        u[np.argmin(np.abs(u[1:-1] - 0.5)) + 1] = 0.5
    low, high = space.observation_domain
    if source is not None:
        mode = source.sampling
        x = source.x.copy()
    else:
        x = np.geomspace(low, high, length) if mode == "log" else low + (high - low) * u
    if grid is not None:
        x, mode = grid
    return x, mode


def observation_effects(
    key: SampleKey,
    path: tuple[str | int, ...],
    space: SplitSpace,
    scale: AxisScale,
    u: Points,
    branches: list[Points],
    latent: Points,
    normalized: Points,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float] | None, Points | None]:
    """Select observed points, path breaks, and optional noise.

    Args:
        key: Sample seed and index used to derive deterministic streams.
        path: Curve address used to derive the observation effect streams.
        space: Sampling and drawing settings for the split.
        scale: Axis scale that constrains valid data values.
        u: Observation positions normalized to the unit interval.
        branches: Optional list to which discontinuous branch labels are
            appended.
        latent: Latent y response before adding observation noise.
        normalized: Normalized response magnitude at each observation.

    Returns:
        A tuple of observed flags, path breaks, optional normalized gap, and
        noise.

    Raises:
        SampleRejection: The generated measurement noise is non-finite.
    """
    length = len(u)
    breaks = np.zeros(length - 1, dtype=bool)
    for branch in branches:
        breaks |= np.diff(branch) != 0
    opts = space.observation
    rate = np.clip(space.missing_rate * (1 + opts.dropout_bias * normalized), 0, 1)
    observed = key.rng(*path, "observed").random(length) >= rate
    observed[[0, -1]] = True
    gap = None
    if key.rng(*path, "has-gap").random() < space.missing_rate:
        distributions = space.distributions
        start = float(key.rng(*path, "gap-start").uniform(*distributions.gap_start))
        gap = (
            start,
            start
            + float(key.rng(*path, "gap-length").uniform(*distributions.gap_length)),
        )
        observed &= (u < gap[0]) | (u > gap[1])
        breaks |= (u[:-1] < gap[1]) & (u[1:] > gap[0])
    noise = None
    if opts.noise_std or opts.outlier_rate:
        noise = key.rng(*path, "observation-noise").normal(
            0, opts.noise_std * (1 + opts.heteroscedasticity * normalized), length
        )
        if opts.outlier_rate:
            outliers = key.rng(*path, "outliers").random(length) < opts.outlier_rate
            noise[outliers] += opts.outlier_scale * key.rng(
                *path, "outlier-values"
            ).standard_t(3, int(outliers.sum()))
        if scale.kind == "log":
            noise = np.maximum(noise, 1e-6 - latent)
        if scale.kind == "logit":
            noise = np.clip(latent + noise, 1e-5, 1 - 1e-5) - latent
        if not np.all(np.isfinite(noise)):
            raise SampleRejection("non-finite observation noise")
    return observed, breaks, gap, noise
