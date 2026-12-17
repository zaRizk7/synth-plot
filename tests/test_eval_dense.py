"""Check dense scores on source grids and aligned fields."""

from math import inf, nextafter, pi, sqrt

import numpy as np
import pytest

from synth_plot.utils.types import Array, MetricResult


def _value(score: MetricResult[Array]) -> float:
    """Read an expected scalar for a comparison."""
    assert score is not None and not isinstance(score, (list, dict))
    return float(score)


def test_dense_overlap_per_class_has_hand_values() -> None:
    from synth_plot.eval.dense import mask_dice_score, mask_iou_score

    left = np.array([[7, 7, 7, 0]])
    right = np.array([[7, 7, 0, 7]])
    assert mask_iou_score(left, right, label_average=None) == {7: 0.5}
    assert mask_dice_score(left, right, label_average=None) == {7: 2 / 3}
    assert mask_iou_score(left == 0, left == -1) == 0
    assert mask_iou_score(left == -1, left == -1) == 1
    assert (
        mask_iou_score(left == 7, right == 7, valid=np.zeros_like(left, bool)) is None
    )


def test_label_average_modes() -> None:
    from synth_plot.eval.dense import mask_iou_score

    left = np.array([[7, 0, 21, 21, 21, 21]], dtype=np.uint8)
    right = np.array([[7, 7, 21, 21, 21, 21]], dtype=np.uint8)
    assert mask_iou_score(left, right) == 3 / 4
    assert mask_iou_score(left, right, label_average="micro") == 5 / 6
    assert mask_iou_score(left, right, label_average="weighted") == 9 / 10
    grids = mask_iou_score(left, right, selected_labels=(21, 7), label_average=None)
    planes = mask_iou_score(
        np.stack((left == 7, left == 21)),
        np.stack((right == 7, right == 21)),
        selected_labels=(21, 7),
        label_average=None,
        plane_labels=(7, 21),
    )
    for scores in (grids, planes):
        assert isinstance(scores, dict)
        assert list(scores.items()) == [(21, 1.0), (7, 0.5)]
    assert mask_iou_score(left, right, selected_labels=(263,)) is None


def test_one_pixel_shift_keeps_tolerance_f_and_loses_iou() -> None:
    from synth_plot.eval.dense import (
        boundary_f1_score,
        cldice_score,
        mask_iou_score,
        tolerance_f1_score,
        tolerance_precision_score,
        tolerance_recall_score,
    )

    left = np.zeros((7, 7), dtype=bool)
    right = left.copy()
    left[1:6, 3] = right[1:6, 4] = True
    assert tolerance_f1_score(left, right, tolerance=2) == 1
    assert mask_iou_score(left, right) == 0
    assert boundary_f1_score(left, right, tolerance=1) == 1
    assert boundary_f1_score(left, right, tolerance=nextafter(1, 0)) == 0
    left[3, 1:6] = True
    right = left.copy()
    right[3, 4:] = False
    assert cldice_score(left, right) == pytest.approx(7 / 8)
    a = np.zeros((4, 4), dtype=bool)
    a[0, 0] = True
    b = np.zeros_like(a)
    b[1, 1] = b[3, 3] = True
    assert tolerance_f1_score(a, b, tolerance=nextafter(sqrt(2), 0)) == 0
    assert tolerance_precision_score(a, b, tolerance=sqrt(2)) == 0.5
    assert tolerance_recall_score(a, b, tolerance=sqrt(2)) == 1


def test_mask_matching_reuses_mask_areas_and_shared_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from synth_plot.eval.dense import match_mask_instances
    from synth_plot.utils import masks

    left = np.zeros((3, 5, 5), dtype=bool)
    left[1, 1, 1] = left[2, 4, 4] = True
    right = left[::-1].copy()
    valid = np.ones((5, 5), dtype=bool)
    areas: list[tuple[int, ...]] = []
    count = masks.mask_area

    def track(mask: Array) -> int:
        areas.append(mask.shape)
        return count(mask)

    monkeypatch.setattr(masks, "mask_area", track)
    matches = match_mask_instances(left, right, valid=valid, tolerance=0, min_f=1)
    assert sorted(matches) == [(0, 2, 1.0), (1, 1, 1.0), (2, 0, 1.0)]
    assert areas == [(5, 5)] * 7  # shared support plus one area per mask
    assert match_mask_instances(left[:0], right, tolerance=0, min_f=1) == []


def test_panoptic_reports_recognition_and_segmentation() -> None:
    from synth_plot.eval.dense import (
        panoptic_quality_score,
        recognition_quality_score,
        segmentation_quality_score,
    )

    left = np.zeros((2, 7, 7), dtype=bool)
    left[0, :, 1] = left[1, :, 4] = True
    right = left.copy()
    right[1, :, 4] = False
    right[1, :, 6] = True
    assert recognition_quality_score(left, right, tolerance=1, min_f=0.5) == 1 / 2
    assert segmentation_quality_score(left, right, tolerance=1, min_f=0.5) == 1
    assert panoptic_quality_score(left, right, tolerance=1, min_f=0.5) == 1 / 2
    shifted = np.roll(left, 1, axis=2)
    assert recognition_quality_score(left, shifted, tolerance=1, min_f=0.5) == 1
    assert segmentation_quality_score(left, shifted, tolerance=1, min_f=0.5) == 0
    assert (
        segmentation_quality_score(
            left, right, tolerance=0, min_f=1, instance_valid=np.array([False, True])
        )
        is None
    )


def test_field_errors_ignore_invalid_entries() -> None:
    from synth_plot.eval.dense import (
        mean_absolute_error,
        tangent_angle_error,
        vector_endpoint_error,
    )

    valid = np.array([True, False])
    assert (
        _value(mean_absolute_error(np.array([1, inf]), np.array([3, inf]), valid=valid))
        == 2
    )
    a = np.array([[0, 0], [inf, inf]])
    b = np.array([[3, 4], [inf, inf]])
    assert _value(vector_endpoint_error(a, b, valid=valid)) == 5
    assert _value(vector_endpoint_error(a, b, valid=valid, p=1)) == 7
    assert _value(vector_endpoint_error(a, b, valid=valid, p=inf)) == 4
    with pytest.raises(ValueError, match="p"):
        vector_endpoint_error(a, b, valid=valid, p=0.5)
    a[0] = (1, 0)
    b[0] = (0, 1)
    assert _value(tangent_angle_error(a, b, valid=valid)) == pi / 2
    assert _value(tangent_angle_error(a, -a, valid=valid)) == pi
    assert tangent_angle_error(np.zeros((1, 2)), a[:1]) is None


def test_ranked_pixel_and_affinity_scores_have_hand_values() -> None:
    from synth_plot.eval.dense import binary_average_precision_score, brier_score_loss

    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.7, inf])
    valid = np.array([True, True, True, False])
    assert _value(
        binary_average_precision_score(y, scores, valid=valid)
    ) == pytest.approx(5 / 6)
    assert _value(binary_average_precision_score(y[:2], np.array([0.5, 0.5]))) == 1 / 2
    assert binary_average_precision_score(y[1:2], scores[1:2]) is None
    assert _value(brier_score_loss(y[:2], np.array([0.75, 0.25]))) == 1 / 16
    assert binary_average_precision_score(
        (y[:2], y[2:3]),
        (scores[:2], scores[2:3]),
        batch_axis=0,
        batch_reduction="combine_then_score",
    ) == pytest.approx(5 / 6)
