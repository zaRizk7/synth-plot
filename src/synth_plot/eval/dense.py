"""Score dense fields and aligned images."""

import numpy as np
from PIL import Image

from ..sample.types import Array
from ..utils import masks


def mask_iou_score(y_true: Array, y_pred: Array) -> float:
    """Measure the intersection over union of two Boolean masks.

    Returns:
        The overlap score. Two empty masks give a score of one.
    """
    return masks.mask_iou(y_true, y_pred)


def centerline_iou(truth: Array, prediction: Array) -> float:
    """Compare the union of the centerlines on each chart.

    Args:
        truth: Ground-truth centerline masks with one plane per series.
        prediction: Predicted centerline masks with one plane per series.

    Returns:
        Intersection over union on the shared pixel grid.
    """
    return mask_iou_score(truth.any(axis=0), prediction.any(axis=0))


def structural_similarity_score(y_true: Array, y_pred: Array) -> float:
    """Measure structural similarity using the metrics extra.

    Args:
        y_true: Ground-truth RGB image of shape (H, W, 3) with values 0 to 255.
        y_pred: Predicted RGB image. It is resized to the ground-truth grid.

    Returns:
        The structural similarity score. A score of one means identical images.

    Raises:
        ImportError: The optional scikit-image package is unavailable.
        ValueError: The ground-truth image is less than three pixels wide or high.
    """
    try:
        from skimage.metrics import structural_similarity
    except ImportError as exc:
        raise ImportError(
            "Install synth-plot[metrics] to measure corruption similarity"
        ) from exc
    image = Image.fromarray(y_pred)
    if y_true.shape != y_pred.shape:
        image = image.resize(
            (y_true.shape[1], y_true.shape[0]), Image.Resampling.BILINEAR
        )
    window = min(7, *y_true.shape[:2])
    if window % 2 == 0:
        window -= 1
    if window < 3:
        raise ValueError("SSIM needs an image at least three pixels wide and high")
    result = structural_similarity(
        y_true,
        np.asarray(image),
        channel_axis=2,
        data_range=255,
        win_size=window,
    )
    return float(result[0] if isinstance(result, tuple) else result)
