"""Measure robustness across paired chart views and severity levels."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from itertools import combinations
from math import factorial
from typing import TYPE_CHECKING

import numpy as np
from msgspec import Struct, convert, field
from PIL import Image

from ..sample.records import Profile, Sample
from ..sample.types import JSON
from ..sampling.keys import SampleKey
from ..utils.workers import ordered_spawn
from ..views.corruptions import Catalog, ReportSettings, Step, catalog, view_pair
from ..views.transforms import Warp, warp_sample
from ..views.types import Kind
from . import dense
from .types import (
    _Conditions,
    _Consistency,
    _Deltas,
    _Destroyed,
    _Flips,
    _Pairs,
    _Relative,
    _ScenarioGroups,
)

if TYPE_CHECKING:
    from ..dataset import Generator


def darkest_score(sample: Sample) -> float:
    """Score a simple image-only foreground prediction.

    Returns:
        Intersection over union between thresholded dark pixels and foreground.

    Raises:
        ValueError: The sample has no binary foreground target.
    """
    if "binary" not in sample.maps:
        raise ValueError("Foreground scoring requires the binary target")
    gray = np.asarray(Image.fromarray(sample.image).convert("L"))
    return dense.foreground_iou(sample.maps["binary"], gray < np.quantile(gray, 0.05))


def similarity(base: Sample, candidate: Sample) -> float:
    """Measure structural similarity using the metrics extra.

    Args:
        base: Sample whose image defines the comparison grid.
        candidate: Sample to resize to the base dimensions for comparison.

    Returns:
        The structural similarity score. A score of one means identical images.

    Raises:
        ImportError: The optional scikit-image package is unavailable.
        ValueError: The base image is less than three pixels wide or high.
    """
    return dense.structural_similarity_score(base.image, candidate.image)


def below_evidence_floor(
    candidate: Sample,
    *,
    base_visible: int,
    ssim: float,
    image_floor: float,
    visibility_floor: float,
) -> bool:
    """Check whether a view keeps too little image and path evidence.

    Args:
        candidate: View with the corrupted image and paths.
        base_visible: Visible path point count in the clean chart.
        ssim: Structural similarity between the clean and corrupted images.
        image_floor: Minimum structural similarity.
        visibility_floor: Minimum ratio of visible points to the clean count.

    Returns:
        True if the view falls below either applicable threshold.
    """
    return ssim < image_floor or (
        base_visible > 0
        and _visible_points(candidate) / base_visible < visibility_floor
    )


def score_change(base: float, candidate: float) -> tuple[float, float | None, int]:
    """Compare two scores and check whether the decision at 0.5 changes.

    Args:
        base: Score for the clean chart.
        candidate: Score for the corrupted chart.

    Returns:
        The score delta, the relative score, and a decision flip count of zero
        or one. The relative score is candidate divided by a positive base. It
        is one for two zero scores and None for other cases.
    """
    relative = None
    if base > 0:
        relative = candidate / base
    elif candidate == 0:
        relative = 1.0
    return candidate - base, relative, int((base >= 0.5) != (candidate >= 0.5))


def _paired(values: list[float], *, seed: str, name: str, draws: int) -> list[JSON]:
    """Estimate a 95 percent interval for a paired mean by resampling.

    Args:
        values: Paired score differences in sample order.
        seed: Root seed string.
        name: Condition name used to derive its bootstrap stream.
        draws: Number of bootstrap resamples.

    Returns:
        The lower and upper interval bounds, or an empty list for no values.
    """
    if not values:
        return []
    rng = SampleKey(seed, "evaluation", 0).rng("bootstrap", name)
    means = [float(rng.choice(values, size=len(values)).mean()) for _ in range(draws)]
    return [float(value) for value in np.quantile(means, [0.025, 0.975])]


class _ConditionStats(Struct):
    """Paired scores and diagnostics accumulated for one condition."""

    pairs: _Pairs = field(default_factory=list)
    relative: _Relative = field(default_factory=dict)
    deltas: _Deltas = field(default_factory=list)
    consistency: _Consistency = field(default_factory=list)
    flips: _Flips = 0
    destroyed: _Destroyed = 0

    def extend(self, other: _ConditionStats) -> None:
        """Append another condition's scores in sample order.

        Args:
            other: Another instance for the comparison or accumulation.
        """
        self.pairs.extend(other.pairs)
        self.relative.update(other.relative)
        self.deltas.extend(other.deltas)
        self.consistency.extend(other.consistency)
        self.flips += other.flips
        self.destroyed += other.destroyed


def _report_conditions(
    settings: Catalog, *, severity_curves: bool, interactions: bool, scenarios: bool
) -> tuple[list[Kind], _Conditions[Step], _ScenarioGroups]:
    """Select clean, single-factor, and requested combined conditions.

    Args:
        settings: Ordered dotted key=value overrides applied after the files.
        severity_curves: Evaluate every severity for the selected families when
            true.
        interactions: Include two-factor corruption interactions when true.
        scenarios: Include named capture scenarios when requested.

    Returns:
        Selected families, ordered condition definitions, and scenario groups.
    """
    family_names: list[Kind] = [
        name for name, family in settings.family.items() if family.split == "test"
    ]
    conditions: dict[str, tuple[Step, ...]] = {}
    if severity_curves:
        conditions.update(
            {
                f"{name}/{level}": (Step(name, level),)
                for name in family_names
                for level in range(1, 6)
            }
        )
    if interactions:
        for left, right in combinations(family_names, 2):
            conditions[f"{left}+{right}"] = (Step(left, 3), Step(right, 3))
            conditions[f"{right}+{left}"] = (Step(right, 3), Step(left, 3))
            for family_name in (left, right):
                conditions[f"{family_name}/3"] = (Step(family_name, 3),)
    scenario_subsets = {}
    if scenarios:
        for name, families in settings.scenarios.items():
            subsets = {}
            for size in range(1, len(families) + 1):
                for members in combinations(range(len(families)), size):
                    key = f"{name}/" + "+".join(str(index) for index in members)
                    subsets[members] = key
                    conditions[key] = tuple(
                        Step(families[index], 3) for index in members
                    )
            scenario_subsets[name] = subsets
    return family_names, conditions, scenario_subsets


def _visible_points(sample: Sample) -> int:
    """Count eligible path points across all plotted series.

    Returns:
        The number of visible path points.
    """
    return sum(int(np.count_nonzero(item.visible)) for item in sample.paths_for_targets)


def _warp_consistency(base: Sample, derived: Sample, profile: Profile) -> float | None:
    """Compare the binary masks after mapping a derived view back to its base.

    Returns:
        Mask agreement, or None if unavailable.
    """
    value = derived.metadata.get("warp")
    if isinstance(value, dict) and "binary" in base.maps and "binary" in derived.maps:
        warp = convert(value, type=Warp)
        old_size = (base.image.shape[1], base.image.shape[0])
        restored = warp_sample(derived, warp.inverse(old_size), profile=profile)
        return dense.foreground_iou(base.maps["binary"], restored.maps["binary"])
    return None


def _measure_sample(
    index: int,
    *,
    source: Generator,
    conditions: _Conditions[Step],
    settings: ReportSettings,
    score: Callable[[Sample], float],
    measure_similarity: Callable[[Sample, Sample], float],
) -> dict[str, _ConditionStats]:
    """Collect paired measurements for the selected conditions on one sample.

    Args:
        index: Zero-based sample index.
        source: Generator for the paired evaluation prefix.
        conditions: Conditions keyed by their ordered corruption specification.
        settings: Ordered dotted key=value overrides applied after the files.
        score: A callable that returns a scalar score for a sample.
        measure_similarity: Include structural image similarity when true.

    Returns:
        Measurements keyed by condition.

    Raises:
        ValueError: The base sample has no string sample ID.
    """
    base = source.sample(index, retain_paths=True)
    results = {name: _ConditionStats() for name in conditions}
    identifier = base.metadata.get("sample_id")
    if not isinstance(identifier, str):
        raise ValueError("Robustness measurements require a sample ID")
    initial = score(base)
    visible = _visible_points(base)
    for name, steps in conditions.items():
        _, derived = view_pair(base, steps, profile=source.profile)
        ssim = measure_similarity(base, derived)
        final = score(derived)
        weak = below_evidence_floor(
            derived,
            base_visible=visible,
            ssim=ssim,
            image_floor=settings.image_floor,
            visibility_floor=settings.visibility_floor,
        )
        stats = results[name]
        stats.pairs.append(
            {
                "sample_id": identifier,
                "view_id": derived.metadata["sample_id"],
                "image_digest": derived.metadata["image_digest"],
                "ssim": ssim,
                "base_score": initial,
                "view_score": final,
                "evidence_floor": bool(weak),
            }
        )
        if weak:
            stats.destroyed += 1
            continue
        delta, relative, flip = score_change(initial, final)
        stats.deltas.append(delta)
        if relative is not None:
            stats.relative[identifier] = relative
        stats.flips += flip
        if (
            len(steps) == 1
            and (consistency := _warp_consistency(base, derived, source.profile))
            is not None
        ):
            stats.consistency.append(consistency)
    return results


def _summarize_conditions(
    results: dict[str, _ConditionStats],
    conditions: _Conditions[Step],
    settings: ReportSettings,
    *,
    seed: str,
) -> tuple[dict[str, JSON], dict[str, float]]:
    """Aggregate paired measurements and compute per-condition means.

    Args:
        results: Per-condition measurements in sample order.
        conditions: Conditions keyed by their ordered corruption specification.
        settings: Ordered dotted key=value overrides applied after the files.
        seed: Root seed string.

    Returns:
        A tuple of condition reports and mean scores by condition.
    """
    summaries: dict[str, JSON] = {}
    means: dict[str, float] = {}
    for name, stats in results.items():
        values = list(stats.relative.values())
        relative = float(np.mean(values)) if values else None
        if relative is not None:
            means[name] = relative
        ordered: list[JSON] = [
            {"kind": step.kind, "severity": step.severity} for step in conditions[name]
        ]
        summaries[name] = {
            "ordered_settings": ordered,
            "relative_score": relative,
            "relative_degradation": None if relative is None else 1 - relative,
            "worst_10_percent": float(
                np.mean(sorted(values)[: max(1, len(values) // 10)])
            )
            if values
            else None,
            "paired_confidence_interval": _paired(
                stats.deltas,
                seed=seed,
                name=name,
                draws=settings.bootstrap_draws,
            ),
            "evidence_floor_count": stats.destroyed,
            "flip_rate": stats.flips / len(stats.deltas) if stats.deltas else None,
            "inverse_warp_consistency": float(np.mean(stats.consistency))
            if stats.consistency
            else None,
            "pairs": stats.pairs,
        }
    return summaries, means


def _matched_means(
    results: dict[str, _ConditionStats], names: tuple[str, ...]
) -> tuple[list[float], int]:
    """Calculate condition means on the same eligible sample IDs.

    Returns:
        Condition means and the number of IDs that entered every mean.
    """
    scores = [results[name].relative for name in names]
    ids = [
        identifier
        for identifier in scores[0]
        if all(identifier in row for row in scores[1:])
    ]
    if not ids:
        return [], 0
    return [
        float(np.mean([row[identifier] for identifier in ids])) for row in scores
    ], len(ids)


def _scenario_stress(
    catalog_settings: Catalog,
    scenario_subsets: _ScenarioGroups,
    results: dict[str, _ConditionStats],
) -> dict[str, JSON]:
    """Summarize stress by named capture scenario.

    Args:
        catalog_settings: Image and visibility criteria from the evaluation protocol.
        scenario_subsets: Named capture scenarios and their ordered conditions.
        results: Eligible per-sample scores for each condition.

    Returns:
        Aggregated results keyed by capture scenario.
    """
    stress: dict[str, JSON] = {}
    for scenario, groups in scenario_subsets.items():
        nodes = catalog_settings.scenarios[scenario]
        n = len(nodes)
        baseline = 1.0
        names = tuple(groups.values())
        values, count = _matched_means(results, names)
        if not count:
            stress[scenario] = {
                "shapley": None,
                "relative_stress": None,
                "pair_count": 0,
            }
            continue
        means = dict(zip(names, values, strict=True))
        attribution: dict[str, JSON] = {}
        for index, family in enumerate(nodes):
            result = 0.0
            for others in ((), *groups):
                if index in others:
                    continue
                enlarged = tuple(sorted((*others, index)))
                starting = means[groups[others]] if others else baseline
                weight = (
                    factorial(len(others))
                    * factorial(n - len(others) - 1)
                    / factorial(n)
                )
                result += weight * (means[groups[enlarged]] - starting)
            attribution[family] = result
        stress[scenario] = {
            "pair_count": count,
            "shapley": attribution,
            "relative_stress": [
                float(
                    np.mean(
                        [
                            means[key]
                            for nodes, key in groups.items()
                            if len(nodes) == size
                        ]
                    )
                )
                for size in range(1, n + 1)
            ],
        }
    return stress


def _pairwise_interactions(
    family_names: list[Kind], results: dict[str, _ConditionStats]
) -> dict[str, JSON]:
    """Report combined effects relative to the individual effects.

    Args:
        family_names: Corruption families included in the report.
        results: Eligible per-sample scores for each condition.

    Returns:
        Interaction estimates for eligible family pairs.
    """
    pairwise: dict[str, JSON] = {}
    for left, right in combinations(family_names, 2):
        required = (f"{left}+{right}", f"{right}+{left}", f"{left}/3", f"{right}/3")
        order, order_count = _matched_means(results, required[:2])
        combined, combined_count = _matched_means(results, (required[0], *required[2:]))
        if not order_count and not combined_count:
            continue
        independent = combined[1] * combined[2] if combined else None
        pairwise[f"{left}+{right}"] = {
            "independent": independent,
            "interaction": None if independent is None else combined[0] - independent,
            "order_difference": order[0] - order[1] if order else None,
            "order_pair_count": order_count,
            "interaction_pair_count": combined_count,
        }
    return pairwise


def _severity_areas(
    family_names: list[Kind], results: dict[str, _ConditionStats]
) -> dict[str, float]:
    """Summarize severity curves by their area.

    Args:
        family_names: Corruption families included in the report.
        results: Eligible per-sample scores for each condition.

    Returns:
        Areas keyed by corruption family.
    """
    areas: dict[str, float] = {}
    for family_name in family_names:
        names = tuple(f"{family_name}/{level}" for level in range(1, 6))
        values, count = _matched_means(results, names)
        if count:
            areas[family_name] = float(np.trapezoid([1.0, *values], dx=0.2))
    return areas


def robustness_report(
    source: Generator,
    *,
    count: int = 500,
    score: Callable[[Sample], float] = darkest_score,
    measure_similarity: Callable[[Sample, Sample], float] = similarity,
    interactions: bool = False,
    scenarios: bool = False,
    severity_curves: bool = True,
    workers: int = 1,
) -> dict[str, JSON]:
    """Measure ordered paired views from a fixed evaluation prefix.

    Args:
        source: Generator for the fixed evaluation prefix.
        count: Number of samples or observations to process.
        score: A callable that returns a scalar score for a sample.
        measure_similarity: Include structural image similarity when true.
        interactions: Include two-factor corruption interactions when true.
        scenarios: Include named capture scenarios when requested.
        severity_curves: Evaluate every severity for the selected families when
            true.
        workers: Number of worker processes. Use one for serial execution.

    Returns:
        Per-condition paired measurements and aggregate stress metrics.

    Raises:
        ValueError: The sample count or worker count is invalid.
    """
    if count < 1:
        raise ValueError("Evaluation count must be positive")
    settings = catalog()
    families, conditions, groups = _report_conditions(
        settings,
        severity_curves=severity_curves,
        interactions=interactions,
        scenarios=scenarios,
    )
    results = {name: _ConditionStats() for name in conditions}
    measure = partial(
        _measure_sample,
        source=source,
        conditions=conditions,
        settings=settings.report,
        score=score,
        measure_similarity=measure_similarity,
    )
    for measurements in ordered_spawn(measure, range(count), workers):
        for name, stats in measurements.items():
            results[name].extend(stats)
    summaries, means = _summarize_conditions(
        results, conditions, settings.report, seed=source.seed
    )
    areas = _severity_areas(families, results) if severity_curves else {}
    pairwise = _pairwise_interactions(families, results) if interactions else {}
    stress = _scenario_stress(settings, groups, results)
    return {
        "count": count,
        "protocol_version": settings.version,
        "split": source.split,
        "subset": source.subset,
        "conditions": summaries,
        "area_under_severity_curve": dict(areas),
        "worst_family": min(areas, key=areas.__getitem__) if areas else None,
        "worst_condition": min(means, key=means.__getitem__) if means else None,
        "pairwise": pairwise,
        "scenarios": stress,
    }
