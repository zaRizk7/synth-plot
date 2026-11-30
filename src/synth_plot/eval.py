"""Measure chart predictions and run paired corruption experiments.

Use evaluate_sample for per-chart predictions and robustness_report for paired
measurements on indexed samples.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from itertools import combinations
from math import factorial
from typing import TYPE_CHECKING

import msgspec
import numpy as np
from PIL import Image

from .fields.masks import mask_iou
from .model import JSON, Array, Points, Sample
from .sampling.keys import SampleKey
from .views import (
    Catalogue,
    Kind,
    ReportSettings,
    Step,
    Warp,
    catalogue,
    view_pair,
    warp_sample,
)
from .workers import ordered_spawn

if TYPE_CHECKING:
    from .dataset import Generator


type _Conditions = dict[str, tuple[Step, ...]]
type _ScenarioGroups = dict[str, dict[tuple[int, ...], str]]


def mask_matches(
    truth: Array, prediction: Array, *, minimum_iou: float = 0.5, optimal: bool = False
) -> list[tuple[int, int, float]]:
    """Match each true and predicted instance at most once.

    Args:
        truth: Ground truth for the comparison.
        prediction: Predicted counterpart to the ground truth.
        minimum_iou: Minimum intersection over union for matching masks.
        optimal: Use the SciPy assignment solver when true.

    Returns:
        Tuples of (ground truth ID, predicted ID, intersection over union).

    Raises:
        ValueError: The masks do not align or the threshold is outside the valid
            range.
        ImportError: Optimal matching was requested without SciPy.
    """
    if (
        truth.ndim != 3
        or prediction.ndim != 3
        or truth.shape[1:] != prediction.shape[1:]
    ):
        raise ValueError("Instance masks must have matching height and width")
    if not 0 < minimum_iou <= 1:
        raise ValueError("Minimum IoU must be greater than zero and at most one")
    true = truth.astype(bool)
    predicted = prediction.astype(bool)
    scores = np.zeros((len(true), len(predicted)))
    for row, left in enumerate(true):
        for col, right in enumerate(predicted):
            if left.any() and right.any():
                scores[row, col] = mask_iou(left, right)
    if optimal:
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError as exc:
            raise ImportError(
                "Install synth-plot[science] for Hungarian matching"
            ) from exc
        valid = scores >= minimum_iou
        order = zip(
            *linear_sum_assignment(
                scores + valid * (max(scores.shape) + 1), maximize=True
            ),
            strict=True,
        )
        return [(int(i), int(j), float(scores[i, j])) for i, j in order if valid[i, j]]
    accepted = []
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    ranked = sorted(
        (
            (float(scores[i, j]), int(i), int(j))
            for i, j in np.argwhere(scores >= minimum_iou)
        ),
        reverse=True,
    )
    for value, row, col in ranked:
        if row not in used_rows and col not in used_cols:
            accepted.append((row, col, value))
            used_rows.add(row)
            used_cols.add(col)
    return accepted


def evaluate_masks(
    truth: Array, prediction: Array, *, minimum_iou: float = 0.5, optimal: bool = False
) -> dict[str, float]:
    """Report instance precision, recall and matched mask intersection over union.

    Args:
        truth: Ground truth for the comparison.
        prediction: Predicted counterpart to the ground truth.
        minimum_iou: Minimum intersection over union for matching masks.
        optimal: Use the SciPy assignment solver when true.

    Returns:
        A dictionary of instance precision, recall, and mean matched overlap.
    """
    matches = mask_matches(truth, prediction, minimum_iou=minimum_iou, optimal=optimal)
    return {
        "instance_precision": len(matches) / len(prediction)
        if len(prediction)
        else float(not len(truth)),
        "instance_recall": len(matches) / len(truth)
        if len(truth)
        else float(not len(prediction)),
        "mask_iou": float(np.mean([match[2] for match in matches])) if matches else 0.0,
    }


def _curve_distance(first: Points, second: Points) -> float:
    """Measure the mean symmetric nearest-point distance between paths.

    Args:
        first: Image-coordinate points on the first path.
        second: Image-coordinate points on the second path.

    Returns:
        A path distance in image pixels.
    """

    def nearest(source: Points, target: Points) -> float:
        """Return the mean distance from source points to their closest targets.

        Returns:
            The mean distance from source points to their closest targets.
        """
        total = 0.0
        for start in range(0, len(source), 128):
            delta = source[start : start + 128, None, :] - target[None, :, :]
            total += float(np.sqrt(np.min(np.sum(delta**2, axis=-1), axis=1)).sum())
        return total / len(source)

    return (nearest(first, second) + nearest(second, first)) / 2


def evaluate_sample(
    truth: Sample, prediction: Sample, *, optimal: bool = False
) -> dict[str, JSON]:
    """Compare matching masks, centerlines, point paths, landmarks and axes.

    Args:
        truth: Ground truth for the comparison.
        prediction: Predicted counterpart to the ground truth.
        optimal: Use the SciPy assignment solver when true.

    Returns:
        A JSON dictionary of metrics for the available chart targets.
    """
    true_masks = truth.maps["amodal"]
    predicted_masks = prediction.maps["amodal"]
    matches = mask_matches(true_masks, predicted_masks, optimal=optimal)
    metrics: dict[str, JSON] = {}
    metrics.update(evaluate_masks(true_masks, predicted_masks, optimal=optimal))
    if "centerline" in truth.maps and "centerline" in prediction.maps:
        metrics["centerline_iou"] = mask_iou(
            truth.maps["centerline"].any(axis=0),
            prediction.maps["centerline"].any(axis=0),
        )
    curves = [
        _curve_distance(
            truth.instances[i].path_image, prediction.instances[j].path_image
        )
        for i, j, _ in matches
        if i < len(truth.instances)
        and j < len(prediction.instances)
        and len(truth.instances[i].path_image)
        and len(prediction.instances[j].path_image)
    ]
    metrics["curve_error_px"] = float(np.mean(curves)) if curves else None
    data = [
        item.observations_data
        for item in truth.instances
        if len(item.observations_data)
    ]
    if data:
        combined = np.concatenate(data)
        axis_error = np.linalg.norm(
            truth.to_image(combined) - prediction.to_image(combined), axis=1
        )
        metrics["axis_error_px"] = (
            float(axis_error.mean()) if np.isfinite(axis_error).all() else None
        )
    metrics["subset"] = truth.metadata.get("subset")
    landmarks = []
    for sample in (truth, prediction):
        points: dict[tuple[object, object], Array] = {}
        raw = sample.metadata.get("landmarks")
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, dict) and item.get("visible"):
                    xyz = item.get("image")
                    if isinstance(xyz, list):
                        points[str(item.get("instance")), str(item.get("kind"))] = (
                            np.asarray(xyz, dtype=float)
                        )
        landmarks.append(points)
    errors = [
        float(np.linalg.norm(point - other))
        for i, j, _ in matches
        for (series, kind), point in landmarks[0].items()
        if series == str(i + 1)
        and (other := landmarks[1].get((str(j + 1), kind))) is not None
    ]
    metrics["landmark_error_px"] = float(np.mean(errors)) if errors else None
    return metrics


def darkest_score(sample: Sample) -> float:
    """Score a simple image-only foreground prediction.

    Args:
        sample: Chart image and its aligned annotations.

    Returns:
        Intersection over union between thresholded dark pixels and foreground.
    """
    gray = np.asarray(Image.fromarray(sample.image).convert("L"))
    return mask_iou(gray < np.quantile(gray, 0.05), sample.maps["binary"])


def similarity(base: Sample, candidate: Sample) -> float:
    """Measure structural similarity using the science extra.

    Args:
        base: Sample whose image defines the comparison grid.
        candidate: Sample to resize to the base dimensions for comparison.

    Returns:
        The structural similarity score. A score of one means identical images.

    Raises:
        ImportError: The optional scikit-image package is unavailable.
        ValueError: The base image is less than three pixels wide or high.
    """
    try:
        from skimage.metrics import structural_similarity
    except ImportError as exc:
        raise ImportError(
            "Install synth-plot[science] to measure corruption similarity"
        ) from exc
    image = Image.fromarray(candidate.image)
    if base.image.shape != candidate.image.shape:
        image = image.resize(
            (base.image.shape[1], base.image.shape[0]), Image.Resampling.BILINEAR
        )
    window = min(7, *base.image.shape[:2])
    if window % 2 == 0:
        window -= 1
    if window < 3:
        raise ValueError("SSIM needs an image at least three pixels wide and high")
    result = structural_similarity(
        base.image,
        np.asarray(image),
        channel_axis=2,
        data_range=255,
        win_size=window,
    )
    return float(result[0] if isinstance(result, tuple) else result)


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


class _ConditionStats(msgspec.Struct):
    """Paired scores and diagnostics accumulated for one condition.

    Attributes:
        pairs: Ordered paired measurement records.
        relative: Scores relative to each sample's clean score.
        deltas: Paired score differences from the clean chart.
        consistency: Per-sample structural similarity values where measured.
        flips: Count of paired decisions that changed.
        destroyed: Number of views that failed the visibility floor.
    """

    pairs: list[JSON] = msgspec.field(default_factory=list)
    relative: list[float] = msgspec.field(default_factory=list)
    deltas: list[float] = msgspec.field(default_factory=list)
    consistency: list[float] = msgspec.field(default_factory=list)
    flips: int = 0
    destroyed: int = 0

    def extend(self, other: _ConditionStats) -> None:
        """Append another condition's scores in sample order.

        Args:
            other: Another instance for the comparison or accumulation.
        """
        self.pairs.extend(other.pairs)
        self.relative.extend(other.relative)
        self.deltas.extend(other.deltas)
        self.consistency.extend(other.consistency)
        self.flips += other.flips
        self.destroyed += other.destroyed


def _report_conditions(
    settings: Catalogue, *, severity_curves: bool, interactions: bool, scenarios: bool
) -> tuple[list[Kind], _Conditions, _ScenarioGroups]:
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


def _measure_sample(
    index: int,
    *,
    source: Generator,
    conditions: _Conditions,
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
    """
    profile = source.profile
    base = source[index]
    results = {name: _ConditionStats() for name in conditions}
    initial = score(base)
    visible = sum(np.count_nonzero(item.visible) for item in base.instances)
    for name, steps in conditions.items():
        _, derived = view_pair(base, steps, profile=profile)
        ssim = measure_similarity(base, derived)
        final = score(derived)
        remaining = sum(np.count_nonzero(item.visible) for item in derived.instances)
        weak = ssim < settings.image_floor or (
            visible and remaining / visible < settings.visibility_floor
        )
        stats = results[name]
        stats.pairs.append(
            {
                "sample_id": base.metadata["sample_id"],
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
        stats.deltas.append(final - initial)
        if initial > 0:
            stats.relative.append(final / initial)
        elif final == 0:
            stats.relative.append(1.0)
        stats.flips += int((initial >= 0.5) != (final >= 0.5))
        value = derived.metadata.get("warp")
        if isinstance(value, dict) and len(steps) == 1:
            warp = msgspec.convert(value, type=Warp)
            old_size = (base.image.shape[1], base.image.shape[0])
            restored = warp_sample(derived, warp.inverse(old_size), profile=profile)
            stats.consistency.append(
                mask_iou(base.maps["binary"], restored.maps["binary"])
            )
    return results


def _summarize_conditions(
    results: dict[str, _ConditionStats],
    conditions: _Conditions,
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
        values = stats.relative
        means[name] = float(np.mean(values)) if values else 0.0
        ordered: list[JSON] = [
            {"kind": step.kind, "severity": step.severity} for step in conditions[name]
        ]
        summaries[name] = {
            "ordered_settings": ordered,
            "relative_score": means[name],
            "relative_degradation": 1 - means[name],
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


def _scenario_stress(
    catalogue_settings: Catalogue,
    scenario_subsets: _ScenarioGroups,
    means: dict[str, float],
) -> dict[str, JSON]:
    """Summarize stress by named capture scenario.

    Args:
        catalogue_settings: Image and visibility criteria from the evaluation
            protocol.
        scenario_subsets: Named capture scenarios and their ordered conditions.
        means: Mean score by condition.

    Returns:
        Aggregated results keyed by capture scenario.
    """
    stress: dict[str, JSON] = {}
    for scenario, groups in scenario_subsets.items():
        nodes = catalogue_settings.scenarios[scenario]
        n = len(nodes)
        baseline = 1.0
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
    family_names: list[Kind], means: dict[str, float]
) -> dict[str, JSON]:
    """Report combined effects relative to the individual effects.

    Args:
        family_names: Corruption families included in the report.
        means: Mean score by condition.

    Returns:
        Interaction estimates for eligible family pairs.
    """
    pairwise: dict[str, JSON] = {}
    for left, right in combinations(family_names, 2):
        first, second = means[f"{left}+{right}"], means[f"{right}+{left}"]
        independent = means[f"{left}/3"] * means[f"{right}/3"]
        pairwise[f"{left}+{right}"] = {
            "independent": independent,
            "interaction": first - independent,
            "order_difference": first - second,
        }
    return pairwise


def _severity_areas(
    family_names: list[Kind], means: dict[str, float]
) -> dict[str, float]:
    """Summarize severity curves by their area.

    Args:
        family_names: Corruption families included in the report.
        means: Mean score by condition.

    Returns:
        Areas keyed by corruption family.
    """
    areas: dict[str, float] = {}
    for family_name in family_names:
        values = [1.0, *(means[f"{family_name}/{level}"] for level in range(1, 6))]
        areas[family_name] = float(np.trapezoid(values, dx=0.2))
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
    settings = catalogue()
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
    areas = _severity_areas(families, means) if severity_curves else {}
    pairwise = _pairwise_interactions(families, means) if interactions else {}
    stress = _scenario_stress(settings, groups, means)
    return {
        "count": count,
        "split": source.split,
        "subset": source.subset,
        "conditions": summaries,
        "area_under_severity_curve": dict(areas),
        "worst_family": min(areas, key=areas.__getitem__) if areas else None,
        "worst_condition": min(means, key=means.__getitem__) if means else None,
        "pairwise": pairwise,
        "scenarios": stress,
    }
