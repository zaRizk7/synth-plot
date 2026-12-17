"""Assemble reports for the available chart targets."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..sample.records import Sample
from ..sample.types import JSON, Array, Points
from ..utils.assignment.types import Match
from . import axes, curves, dense, keypoints
from .matching import localization_pairs, mask_matches
from .types import _SeriesPairs


def _summarize_matches(
    matches: list[Match], true_count: int, predicted_count: int
) -> dict[str, float]:
    """Calculate instance metrics from a completed one-to-one assignment.

    Args:
        matches: Assigned pairs with their IoU scores.
        true_count: Number of ground-truth masks.
        predicted_count: Number of predicted masks.

    Returns:
        Instance precision, recall, and mean matched overlap.
    """
    return {
        "instance_precision": len(matches) / predicted_count
        if predicted_count
        else float(not true_count),
        "instance_recall": len(matches) / true_count
        if true_count
        else float(not predicted_count),
        "mask_iou": float(np.mean([match[2] for match in matches])) if matches else 0.0,
    }


def evaluate_masks(
    truth: Array, prediction: Array, *, minimum_iou: float = 0.5, optimal: bool = False
) -> dict[str, float]:
    """Report instance precision, recall and matched mask intersection over union.

    Args:
        truth: Ground-truth masks with one plane per instance.
        prediction: Predicted masks on the same grid.
        minimum_iou: Minimum intersection over union for matching masks.
        optimal: Use the SciPy assignment solver when true.

    Returns:
        A dictionary of instance precision, recall, and mean matched overlap.
    """
    matches = mask_matches(truth, prediction, minimum_iou=minimum_iou, optimal=optimal)
    return _summarize_matches(matches, len(truth), len(prediction))


def curve_error(truth: Sample, prediction: Sample, pairs: _SeriesPairs) -> float | None:
    """Measure path distance for matched series.

    Returns:
        Mean symmetric path distance in pixels, or None without matched paths.
    """
    paths = {
        item.id: item.path_image for item in truth.instances if len(item.path_image)
    }
    other_paths = {
        item.id: item.path_image
        for item in prediction.instances
        if len(item.path_image)
    }
    distances = [
        curves.curve_distance(paths[i], other_paths[j])
        for i, j in pairs
        if i in paths and j in other_paths
    ]
    return float(np.mean(distances)) if distances else None


def landmark_error(
    truth: Sample, prediction: Sample, pairs: _SeriesPairs
) -> float | None:
    """Measure distance between visible landmarks of the same kind.

    Returns:
        Mean landmark distance in pixels, or None without matched landmarks.
    """
    other_points = {
        (point.instance, point.kind): point.image
        for point in prediction.landmarks or ()
        if point.visible
    }
    targets = dict(pairs)
    distances = [
        keypoints.landmark_distance(point.image, other)
        for point in truth.landmarks or ()
        if point.visible
        and point.instance in targets
        and (other := other_points.get((targets[point.instance], point.kind)))
        is not None
    ]
    return float(np.mean(distances)) if distances else None


def axis_error(
    truth: Sample, prediction: Sample, observations: Sequence[Points]
) -> float | None:
    """Compare where both axis transforms map the same data points.

    Args:
        truth: Chart with the ground-truth axis transform.
        prediction: Chart with the predicted axis transform.
        observations: Nonempty arrays of observed points in data coordinates.

    Returns:
        Mean distance in pixels, or None for a nonfinite result.
    """
    combined = np.concatenate(observations)
    score = axes.axis_projection_error(
        truth.to_image(combined), prediction.to_image(combined)
    )
    return None if score is None or isinstance(score, dict | list) else float(score)


def evaluate_sample(
    truth: Sample,
    prediction: Sample,
    *,
    optimal: bool = False,
    series_matches: Sequence[tuple[int, int]] | None = None,
) -> dict[str, JSON]:
    """Compare matching masks, centerlines, point paths, landmarks and axes.

    Args:
        truth: Ground truth for the comparison.
        prediction: Predicted counterpart to the ground truth.
        optimal: Use the SciPy assignment solver when true.
        series_matches: Optional one-to-one pairs of one-based series IDs for
            localization. Otherwise, use amodal mask matches, or shared IDs
            when both samples have the same identity and no amodal pair.

    Returns:
        A JSON dictionary of metrics for the available chart targets.

    Raises:
        ValueError: Compared masks use different grids or series matches are invalid.
    """
    true_masks = truth.maps.get("amodal")
    predicted_masks = prediction.maps.get("amodal")
    metrics: dict[str, JSON] = {}
    matches: list[Match] = []
    if true_masks is not None and predicted_masks is not None:
        matches = mask_matches(true_masks, predicted_masks, optimal=optimal)
        metrics.update(
            _summarize_matches(matches, len(true_masks), len(predicted_masks))
        )
    else:
        metrics.update(instance_precision=None, instance_recall=None, mask_iou=None)
        if "binary" in truth.maps and "binary" in prediction.maps:
            metrics["foreground_iou"] = dense.foreground_iou(
                truth.maps["binary"], prediction.maps["binary"]
            )
    if "centerline" in truth.maps and "centerline" in prediction.maps:
        metrics["centerline_iou"] = dense.centerline_iou(
            truth.maps["centerline"], prediction.maps["centerline"]
        )
    pairs = localization_pairs(truth, prediction, matches, series_matches)
    metrics["curve_error_px"] = curve_error(truth, prediction, pairs)
    metrics["landmark_error_px"] = landmark_error(truth, prediction, pairs)
    observations = [
        item.observations_data
        for item in truth.instances
        if len(item.observations_data)
    ]
    if observations:
        metrics["axis_error_px"] = axis_error(truth, prediction, observations)
    metrics["subset"] = truth.metadata.get("subset")
    return metrics
