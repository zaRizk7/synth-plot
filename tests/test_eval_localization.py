"""Check localization scores through their public metric functions."""

from typing import Any

import numpy as np
import pytest
from loading_support import chart, loading
from msgspec.structs import replace


def test_box_ap_matches_ranked_fixture() -> None:
    from synth_plot.eval.boxes import (
        box_average_precision_score,
        box_average_recall_score,
    )
    from synth_plot.eval.inputs import BoxPrediction

    truth = BoxPrediction(
        np.array([[0.0, 0.0, 2.0, 2.0], [4.0, 0.0, 6.0, 2.0]]), labels=np.array([1, 1])
    )
    prediction = BoxPrediction(
        np.array([[0.0, 0.0, 2.0, 2.0], [10.0, 0.0, 12.0, 2.0], [4.0, 0.0, 6.0, 2.0]]),
        labels=np.array([1, 1, 1]),
        scores=np.array([0.9, 0.8, 0.7]),
    )
    assert box_average_precision_score(
        truth, prediction, iou_threshold=0.5
    ) == pytest.approx(253 / 303)
    assert box_average_recall_score(truth, prediction, iou_threshold=0.5) == 1
    assert (
        box_average_recall_score(truth, prediction, iou_threshold=0.5, max_detections=2)
        == 0.5
    )


def test_regression_label_average_uses_eligible_truth_kinds() -> None:
    from synth_plot.eval.boxes import box_center_error

    truth = np.array([[0.0, 0.0, 1.0, 1.0]] * 5)
    prediction = truth + np.array(
        [[1.0, 0.0, 1.0, 0.0]] * 3 + [[4.0, 0.0, 4.0, 0.0], [99.0, 0.0, 99.0, 0.0]]
    )
    labels = np.array([1, 1, 1, 2, 2])
    valid = np.array([True, True, True, True, False])
    values = box_center_error(
        truth, prediction, truth_labels=labels, valid=valid, label_average=None
    )
    assert isinstance(values, dict)
    assert values[1] is not None and values[2] is not None
    assert float(values[1]) == 1 and float(values[2]) == 4
    assert box_center_error(
        truth, prediction, truth_labels=labels, valid=valid, label_average="macro"
    ) == pytest.approx(2.5)
    assert box_center_error(
        truth, prediction, truth_labels=labels, valid=valid, label_average="micro"
    ) == pytest.approx(1.75)
    assert box_center_error(
        truth, prediction, truth_labels=labels, valid=valid, label_average="weighted"
    ) == pytest.approx(1.75)


def test_keypoints_match_only_equal_kind_and_series() -> None:
    from synth_plot.eval.inputs import KeypointPrediction
    from synth_plot.eval.keypoints import (
        keypoint_mean_distance,
        keypoint_recall_score,
        pck_score,
    )

    truth = KeypointPrediction(
        np.array([[0.0, 0.0], [5.0, 0.0]]),
        kind=np.array([1, 2]),
        series=np.array([0, 1]),
    )
    pred = KeypointPrediction(
        np.array([[1.0, 0.0], [5.0, 0.0]]),
        kind=np.array([1, 2]),
        series=np.array([2, 0]),
    )
    pairs = [(0, 2), (1, 3)]
    assert keypoint_mean_distance(
        truth, pred, series_pairs=pairs, max_distance=2
    ) == pytest.approx(1)
    assert keypoint_recall_score(
        truth, pred, series_pairs=pairs, max_distance=2
    ) == pytest.approx(0.5)
    assert (
        pck_score(
            truth,
            pred,
            series_pairs=pairs,
            plot_box=np.array([0.0, 0.0, 6.0, 8.0]),
            fraction=0.09,
        )
        == 0
    )
    assert pck_score(
        truth,
        pred,
        series_pairs=pairs,
        plot_box=np.array([0.0, 0.0, 6.0, 8.0]),
        fraction=0.1,
    ) == pytest.approx(0.5)


def test_legend_association_uses_matched_series() -> None:
    from synth_plot.eval.boxes import (
        box_average_precision_score,
        legend_association_accuracy_score,
    )
    from synth_plot.eval.inputs import BoxPrediction

    truth = BoxPrediction(
        np.array([[0.0, 0.0, 2.0, 2.0], [4.0, 0.0, 6.0, 2.0]]),
        labels=np.array([1, 1]),
        series=np.array([0, 1]),
    )
    prediction = BoxPrediction(
        np.array([[4.0, 0.0, 6.0, 2.0], [0.0, 0.0, 2.0, 2.0]]),
        labels=np.array([1, 1]),
        series=np.array([7, 2]),
        scores=np.array([0.9, 0.8]),
    )
    assert box_average_precision_score(truth, prediction, iou_threshold=0.5) == 1
    assert (
        legend_association_accuracy_score(
            truth, prediction, series_pairs=[(0, 2), (1, 3)], iou_threshold=0.5
        )
        == 0.5
    )
    assert (
        legend_association_accuracy_score(
            truth,
            BoxPrediction(
                truth.boxes,
                labels=truth.labels,
                series=np.array([2, 7]),
                scores=np.array([0.9, 0.8]),
            ),
            series_pairs=[(0, 2), (1, 3)],
            iou_threshold=0.5,
        )
        == 0.5
    )
    assert (
        legend_association_accuracy_score(
            BoxPrediction(truth.boxes, labels=truth.labels),
            prediction,
            series_pairs=[],
            iou_threshold=0.5,
        )
        is None
    )


def test_oracle_legend_association_uses_true_boxes() -> None:
    from synth_plot.eval.boxes import legend_association_accuracy_score
    from synth_plot.eval.inputs import BoxPrediction

    boxes = np.array([[0.0, 0.0, 2.0, 2.0], [4.0, 0.0, 6.0, 2.0]])
    truth = BoxPrediction(boxes, labels=np.array([1, 1]), series=np.array([0, 1]))
    oracle = replace(truth, series=np.array([2, 7]))
    assert legend_association_accuracy_score(
        truth, oracle, series_pairs=[(0, 2), (1, 3)], iou_threshold=0.5
    ) == pytest.approx(0.5)


def test_legend_sample_truth_can_be_unavailable() -> None:
    from synth_plot.eval.boxes import (
        box_average_precision_score,
        legend_association_accuracy_score,
    )
    from synth_plot.eval.inputs import BoxPrediction
    from synth_plot.loading.definition import BOX_CLASSES
    from synth_plot.loading.records import box_record

    sample = chart("space.drawing.legend_rate=1.0")
    assert sample.anatomy is not None and sample.anatomy.legend is not None
    entry = BOX_CLASSES.index("legend_entry")
    handle = BOX_CLASSES.index("legend_sample")
    record = box_record(sample.anatomy, BOX_CLASSES, (0, 0, 384, 256), clip=False)
    entries = record.labels == entry
    assert entries.any() and not (record.labels == handle).any()
    truth = BoxPrediction(record.boxes, labels=record.labels, series=record.series)
    prediction = BoxPrediction(
        record.boxes[entries],
        labels=np.full(entries.sum(), handle),
        series=record.series[entries],
        scores=np.ones(entries.sum()),
    )
    assert (
        box_average_precision_score(
            truth, prediction, iou_threshold=0.5, selected_labels=[handle]
        )
        is None
    )
    assert (
        legend_association_accuracy_score(
            truth,
            prediction,
            series_pairs=[],
            iou_threshold=0.5,
            selected_labels=[handle],
        )
        is None
    )


def test_box_ranking_runs_once_per_chart_and_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from synth_plot.eval import Evaluator, matching
    from synth_plot.eval.boxes import box_average_precision_score, box_rankings
    from synth_plot.eval.inputs import BoxPrediction, ChartPrediction, CurvePrediction

    truth = BoxPrediction(
        np.array([[0.0, 0.0, 2.0, 2.0], [4.0, 0.0, 6.0, 2.0]]), labels=np.array([1, 2])
    )
    prediction = replace(truth, scores=np.array([0.9, 0.8]))
    calls = []
    owner = matching.rank_detections

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return owner(*args, **kwargs)

    monkeypatch.setattr(matching, "rank_detections", counted)
    assert box_average_precision_score(truth, prediction) == 1
    assert len(calls) == 2
    # The evaluator ranks all its thresholds with one call of the box owner.
    calls.clear()
    assert len(box_rankings(truth, prediction, iou_thresholds=(0.5, 0.75))) == 2
    assert len(calls) == 2
    # Every box score of an evaluator chart reads that one ranking.
    source = chart("space.instances=[2,2]", "space.drawing.legend_rate=1")
    definition = loading(
        fields=["boxes", "points"],
        options={"boxes": {"classes": ["legend_entry", "axes"]}},
    )
    item = definition.prepare(source, split="train", index=0)
    assert item.boxes is not None and item.points is not None
    detected = BoxPrediction(
        item.boxes.boxes[item.boxes.present],
        labels=item.boxes.labels[item.boxes.present],
        series=item.boxes.series[item.boxes.present],
        scores=np.ones(int(item.boxes.present.sum())),
    )
    paths = CurvePrediction(
        item.points.points, valid=item.points.valid, links=item.points.links
    )
    calls.clear()
    evaluator = Evaluator(definition, source=[source])
    evaluator.update(item, ChartPrediction(item.source, curves=paths, boxes=detected))
    assert len(calls) == 2
    scores = evaluator.report().charts[0].scores
    assert scores["boxes/legend_association_accuracy"] == 1


def test_keypoints_are_matched_once_per_chart(monkeypatch: pytest.MonkeyPatch) -> None:
    from synth_plot.eval import Evaluator, keypoints
    from synth_plot.eval.inputs import ChartPrediction, KeypointPrediction

    truth = KeypointPrediction(np.array([[0.0, 0.0], [5.0, 0.0]]))
    calls = []
    owner = keypoints.match_keypoints

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return owner(*args, **kwargs)

    monkeypatch.setattr(keypoints, "match_keypoints", counted)
    for metric, options in (
        (keypoints.keypoint_precision_score, {"max_distance": 1}),
        (keypoints.keypoint_recall_score, {"max_distance": 1}),
        (keypoints.keypoint_mean_distance, {"max_distance": 1}),
        (keypoints.pck_score, {"plot_box": np.array([0.0, 0.0, 6.0, 8.0])}),
    ):
        calls.clear()
        metric(truth, truth, **options)
        assert len(calls) == 1

    # The evaluator gives one matching to all four keypoint scores.
    source = chart("space.instances=[2,2]")
    definition = loading(fields=["keypoints"])
    item = definition.prepare(source, split="train", index=0)
    assert item.keypoints is not None
    record = KeypointPrediction(
        item.keypoints.keypoints,
        kind=item.keypoints.kind,
        series=item.keypoints.series,
        visible=item.keypoints.visible,
    )
    calls.clear()
    evaluator = Evaluator(definition, source=[source])
    evaluator.update(item, ChartPrediction(item.source, keypoints=record))
    assert len(calls) == 1
    assert evaluator.report().charts[0].scores["keypoints/pck"] == 1
