"""Measure chart segmentation, curve recovery, and view similarity."""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..fields.masks import mask_iou
from ..sample.records import Sample
from ..sample.types import JSON, Array, Points
from ..utils.assignment import assign_pairs
from ..utils.assignment.types import Match


def mask_matches(
    truth: Array, prediction: Array, *, minimum_iou: float = 0.5, optimal: bool = False
) -> list[Match]:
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
    return assign_pairs(scores, scores >= minimum_iou, optimal=optimal)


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
    return _summarize_matches(matches, len(truth), len(prediction))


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

    Raises:
        ValueError: Compared masks use different pixel grids.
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
            metrics["foreground_iou"] = mask_iou(
                truth.maps["binary"], prediction.maps["binary"]
            )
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

    Raises:
        ValueError: The sample has no binary foreground target.
    """
    if "binary" not in sample.maps:
        raise ValueError("Foreground scoring requires the binary target")
    gray = np.asarray(Image.fromarray(sample.image).convert("L"))
    return mask_iou(gray < np.quantile(gray, 0.05), sample.maps["binary"])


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
    try:
        from skimage.metrics import structural_similarity
    except ImportError as exc:
        raise ImportError(
            "Install synth-plot[metrics] to measure corruption similarity"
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
