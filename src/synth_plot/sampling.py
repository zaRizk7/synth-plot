"""Index-based scene sampling and recursive expressions."""

from __future__ import annotations

import hashlib
import json
from itertools import groupby

import msgspec
import numpy as np
from numpy.random import Generator as Random

from .draws import draw_value, ordered_draws
from .model import JSON, AxisScale, Holdout, Points, QualityTier, SplitSpace

# Ordered parameter names and uniform bounds for the expression schema.
PARAMETERS = {
    "linear": (("slope_factor", 0.5, 1.6),),
    "quadratic": (("amplitude", 0.5, 1.6), ("center", 0.2, 0.8)),
    "exponential": (("rate", 0.7, 3.5),),
    "sigmoid": (("slope_factor", 0.7, 3.5), ("center", 0.2, 0.8)),
    "spectral": (("frequency", 0.7, 3.5), ("phase", 0, 2 * np.pi)),
    "step": (("threshold", 0.2, 0.8),),
    "peak": (("width_factor", 0.7, 3.5), ("center", 0.2, 0.8)),
    "stochastic": tuple((f"phase_{index}", 0, 2 * np.pi) for index in range(1, 9)),
    "chaotic": (("rate", 3.85, 3.99), ("initial_state", 0.2, 0.8)),
    "damped": (("frequency", 1.0, 5.0), ("decay", 0.3, 3.0)),
    "sawtooth": (("frequency", 1.0, 4.0),),
    "reciprocal": (("pole", 1.05, 1.5),),
    "growth": (("rate", 0.5, 3.5), ("midpoint", 0.2, 0.8)),
}


def digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.blake2b(
        payload.encode(), digest_size=20, person=b"synth-plot-v1"
    ).hexdigest()


class SampleKey(msgspec.Struct, frozen=True):
    seed: str
    split: str
    index: int
    subset: str | None = None
    attempt: int = 0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.index, int)
            or isinstance(self.index, bool)
            or self.index < 0
        ):
            raise IndexError(self.index)

    def entropy(self, *path: str | int) -> str:
        if self.attempt:
            path = ("reservation", self.attempt, *path)
        payload = json.dumps((self.seed, self.split, self.subset, self.index, path))
        return hashlib.blake2b(
            payload.encode(), digest_size=16, person=b"synth-plot-node"
        ).hexdigest()

    def rng(self, *path: str | int) -> Random:
        return Random(np.random.PCG64DXSM(int(self.entropy(*path), 16)))


class Expression(msgspec.Struct, frozen=True):
    name: str
    parameters: tuple[float, ...] = ()
    children: tuple[Expression, ...] = ()

    def nodes(self) -> tuple[Expression, ...]:
        return (self, *(node for child in self.children for node in child.nodes()))

    def tags(self) -> tuple[set[str], set[str]]:
        nodes = self.nodes()
        return (
            {node.name for node in nodes if not node.children},
            {node.name for node in nodes if node.children},
        )

    def structure(self) -> str:
        if self.children:
            return (
                f"{self.name}({','.join(child.structure() for child in self.children)})"
            )
        return self.name

    def metadata(self) -> dict[str, JSON]:
        return {
            "name": self.name,
            "parameters": list(self.parameters),
            "parameter_names": [name for name, _, _ in PARAMETERS.get(self.name, ())],
            "children": [child.metadata() for child in self.children],
        }

    def derivative(self, x: Points) -> Points:
        """Evaluate an analytic derivative where available."""
        if self.name == "linear":
            return np.full_like(x, 2 * self.parameters[0])
        if self.name == "quadratic":
            amplitude, center = self.parameters
            return 8 * amplitude * (x - center)
        return (self.evaluate(x + 1e-5) - self.evaluate(x - 1e-5)) / 2e-5

    def analysis(self) -> dict[str, JSON]:
        """Estimate roots and extrema on the normalized interval [0, 1]."""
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
        """Return an expression with explicit family names and parameters."""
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


class Scene(msgspec.Struct):
    style: str
    size: tuple[int, int]
    x_scale: AxisScale
    y_scale: AxisScale
    curves: list[Curve]
    complexity: int
    provenance: str
    geometry: str
    quality: QualityTier | None = None
    rejections: tuple[tuple[str, int], ...] = ()
    draw_trace: tuple[tuple[str, str], ...] = ()


class SampleRejection(ValueError):
    """A sampled candidate violates a generation constraint."""


def _expression(
    key: SampleKey,
    path: tuple[str | int, ...],
    depth: int,
    space: SplitSpace,
    family: str | None,
    operator: str | None,
) -> Expression:
    if depth:
        name = operator or str(key.rng(*path, "operator").choice(space.operators))
        left = _expression(key, (*path, "left"), depth - 1, space, family, None)
        right_depth = int(key.rng(*path, "right-depth").integers(depth))
        right = _expression(key, (*path, "right"), right_depth, space, None, None)
        return Expression(name, children=(left, right))
    name = family or str(key.rng(*path, "family").choice(space.families))
    return Expression(
        name,
        tuple(
            float(key.rng(*path, parameter).uniform(low, high))
            for parameter, low, high in PARAMETERS[name]
        ),
    )


def _observations(
    rng: Random, count: int, sampling: str, expression: Expression
) -> Points:
    if sampling == "jittered":
        interior = (np.arange(1, count - 1) + rng.uniform(-0.45, 0.45, count - 2)) / (
            count - 1
        )
    elif sampling == "irregular":
        interior = rng.uniform(0, 1, count - 2)
    elif sampling == "clustered":
        centers = rng.uniform(0.1, 0.9, 3)
        interior = np.clip(
            rng.choice(centers, count - 2) + rng.normal(0, 0.06, count - 2),
            1e-6,
            1 - 1e-6,
        )
        interior = np.unique(interior)
        interior = np.concatenate(
            (interior, rng.uniform(0, 1, count - 2 - len(interior)))
        )
    elif sampling == "adaptive":
        grid = np.linspace(0, 1, 1025)
        weights = 0.08 + np.abs(np.diff(expression.evaluate(grid)))
        cumulative = np.concatenate(([0.0], np.cumsum(weights)))
        return np.interp(np.linspace(0, cumulative[-1], count), cumulative, grid)
    else:
        return np.linspace(0, 1, count)
    return np.concatenate(([0.0], np.sort(interior), [1.0]))


def _match(rule: Holdout, scene: Scene) -> bool:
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
    for rule in (*space.require, *space.exclude):
        for family, index, low, high in rule.parameters:
            if not (
                0 <= index < len(PARAMETERS.get(family, ()))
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


def _selectors(
    key: SampleKey,
    path: tuple[str | int, ...],
    space: SplitSpace,
) -> dict[str, str]:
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
            group_id = digest(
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


def _sample_curve(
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
    expression = _expression(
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
    u = _observations(key.rng(*path, "grid"), length, mode, expression)
    if case == "aliased_peak":
        u = np.linspace(0, 1, length + length % 2)
        length = len(u)
    if case == "narrow_peak" and length > 2:
        u[np.argmin(np.abs(u[1:-1] - 0.5)) + 1] = 0.5
    low, high = space.observation_domain
    amplitude, offset = (
        float(key.rng(*path, "amplitude").uniform(0.35, 1.35)),
        float(key.rng(*path, "offset").normal(0, 0.42)),
    )
    if source is not None:
        expression, amplitude, offset = (
            source.expression,
            source.amplitude,
            source.offset,
        )
        mode = source.sampling
        x = source.x.copy()
        length = len(x)
    else:
        x = np.geomspace(low, high, length) if mode == "log" else low + (high - low) * u
    if grid is not None:
        x, mode = grid
        length = len(x)
    if case == "crossing":
        amplitude, offset = (1.0 if series % 2 == 0 else -1.0), 0.0
    u = (x - low) / (high - low)
    branches: list[Points] = []
    response = expression.evaluate(u, branches)
    if not np.all(np.isfinite(response)):
        raise SampleRejection("non-finite response")
    if y_scale.kind == "logit":
        amplitude = float(
            np.copysign(
                min(abs(amplitude), 0.41 / max(1, float(np.max(np.abs(response))))),
                amplitude,
            )
        )
        offset = 0.5
    elif y_scale.kind == "exponential":
        # Keep exp(y) finite and keep enough precision for its pixel-to-data inverse.
        amplitude = min(amplitude, 6 / max(1, float(np.max(np.abs(response)))))
        offset = float(np.clip(offset, -2, 2))
    elif y_scale.kind == "log":
        amplitude = min(amplitude, 1e5 / max(1, float(np.max(np.abs(response)))))
        offset = max(offset, 0.08 - float(np.min(amplitude * response)))
    breaks = np.zeros(length - 1, dtype=bool)
    for branch in branches:
        breaks |= np.diff(branch) != 0
    opts = space.observation
    latent = offset + amplitude * response
    normalized = np.abs(response) / max(1, float(np.max(np.abs(response))))
    rate = np.clip(space.missing_rate * (1 + opts.dropout_bias * normalized), 0, 1)
    observed = key.rng(*path, "observed").random(length) >= rate
    observed[[0, -1]] = True
    gap = None
    if key.rng(*path, "has-gap").random() < space.missing_rate:
        start = float(key.rng(*path, "gap-start").uniform(0.24, 0.65))
        gap = (start, start + float(key.rng(*path, "gap-length").uniform(0.04, 0.15)))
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
        if y_scale.kind == "log":
            noise = np.maximum(noise, 1e-6 - latent)
        if y_scale.kind == "logit":
            noise = np.clip(latent + noise, 1e-5, 1 - 1e-5) - latent
        if not np.all(np.isfinite(noise)):
            raise SampleRejection("non-finite observation noise")
    uncertainty = float(key.rng(*path, "uncertainty").uniform(0.015, 0.09))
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


def _prune(space: SplitSpace) -> SplitSpace:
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
    return msgspec.structs.replace(
        space,
        styles=changes.get("styles", space.styles),
        families=changes.get("families", space.families),
        operators=changes.get("operators", space.operators),
        sampling=changes.get("sampling", space.sampling),
    )


def sample_scene(key: SampleKey, space: SplitSpace) -> Scene:
    space = _prune(space)
    rejected: dict[str, int] = {}
    quality = None
    quality_size: tuple[int, int] | None = None
    if space.quality and space.sizes == SplitSpace().sizes:
        weights = np.asarray([tier.weight for tier in space.quality])
        weights /= weights.max()
        quality = space.quality[
            int(
                key.rng("quality", "tier").choice(
                    len(weights), p=weights / weights.sum()
                )
            )
        ]
        max_side = quality.long_side[1]
        wide, high = space.aspect_ratios[
            int(key.rng("quality", "aspect").integers(len(space.aspect_ratios)))
        ]
        if quality.name == "high":
            max_side = min(max_side, 1080 * max(wide, high) // min(wide, high))
        extent = int(
            key.rng("quality", "pixels").integers(
                quality.long_side[0], max(quality.long_side[0], max_side) + 1
            )
        )
        other = round(extent * min(wide, high) / max(wide, high))
        quality_size = (extent, other) if wide >= high else (other, extent)
    for attempt in range(space.attempts):
        path = (
            ("scene", attempt)
            if space.require
            or space.exclude
            or space.provenance
            or space.node_budget < 511
            else ("scene",)
        )
        selectors = _selectors(key, path, space)
        style = selectors["style"]
        size = next(
            (
                size
                for size in space.sizes
                if f"{size[0]}x{size[1]}" == selectors.get("size")
            ),
            quality_size
            or space.sizes[int(key.rng(*path, "size").integers(len(space.sizes)))],
        )
        x_scales = [s for s in space.x_scales if s.kind == selectors["x_scale"]]
        y_scales = [s for s in space.y_scales if s.kind == selectors["y_scale"]]
        x_scale = x_scales[
            int(key.rng(*path, "x-scale-variant").integers(len(x_scales)))
        ]
        y_scale = y_scales[
            int(key.rng(*path, "y-scale-variant").integers(len(y_scales)))
        ]
        curves: list[Curve] = []
        count = int(
            selectors.get(
                "instances",
                key.rng(*path, "count").integers(
                    space.instances[0], space.instances[1] + 1
                ),
            )
        )
        if space.scene_case in ("crossing", "overlap"):
            count = max(2, count)
        for index in range(count):
            curve_path = (*path, "curve", index)
            source = (
                curves[
                    int(key.rng(*curve_path, "overlap-source").integers(len(curves)))
                ]
                if curves
                and space.scene_case not in ("crossing", "narrow_peak", "aliased_peak")
                and (
                    space.scene_case == "overlap"
                    or key.rng(*curve_path, "overlap").random() < space.overlap_rate
                )
                else None
            )
            for retry in range(space.attempts):
                retryable = space.provenance is not None or space.node_budget < 511
                draw_path = (*curve_path, retry) if retryable else curve_path
                try:
                    curve = _sample_curve(
                        key,
                        draw_path,
                        space,
                        selectors,
                        y_scale,
                        source,
                        series=index,
                        grid=(curves[0].x, curves[0].sampling)
                        if curves and space.observation.shared_grid
                        else None,
                    )
                except SampleRejection as exc:
                    reason = str(exc)
                    rejected[reason] = rejected.get(reason, 0) + 1
                    if not retryable:
                        raise
                    continue
                if space.provenance is None:
                    break
                lower, upper, buckets = space.provenance
                identity = curve.provenance()
                if space.provenance_salt:
                    identity = digest([space.provenance_salt, identity])
                if lower <= int(identity, 16) % buckets < upper:
                    break
                rejected["provenance"] = rejected.get("provenance", 0) + 1
            else:
                break
            curves.append(curve)
        if len(curves) != count:
            continue
        scene = build_scene(style, size, x_scale, y_scale, curves)
        if any(_match(rule, scene) for rule in space.exclude):
            rejected["excluded rule"] = rejected.get("excluded rule", 0) + 1
            continue
        if all(_match(rule, scene) for rule in space.require):
            scene.quality = quality if size == quality_size else None
            scene.rejections = tuple(sorted(rejected.items()))
            if space.draws or space.choices:
                scene.draw_trace = tuple(sorted(selectors.items()))
            return scene
        rejected["required rule"] = rejected.get("required rule", 0) + 1
    raise ValueError(
        f"Could not sample {key.split}[{key.index}] in {space.attempts} attempts: {rejected}"
    )


def build_scene(
    style: str,
    size: tuple[int, int],
    x_scale: AxisScale,
    y_scale: AxisScale,
    curves: list[Curve],
) -> Scene:
    return Scene(
        style,
        size,
        x_scale,
        y_scale,
        curves,
        max(len(curve.expression.nodes()) for curve in curves),
        digest(sorted(curve.provenance() for curve in curves)),
        digest(sorted(curve.geometry() for curve in curves)),
    )
