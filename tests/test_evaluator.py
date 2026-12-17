"""Check the evaluator through placed charts and public prediction records."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from loading_support import chart, loading
from msgspec.structs import replace

from synth_plot.eval import (
    EvaluationReport,
    Evaluator,
    InstanceLossBatch,
    inputs,
    map_predictions,
    metrics_settings,
)
from synth_plot.eval.curves import chamfer_distance
from synth_plot.eval.dense import mask_iou_score
from synth_plot.losses import soft_dice_loss
from synth_plot.utils.types import Array, BatchReduction

if TYPE_CHECKING:
    from synth_plot.loading import Item, Loading
    from synth_plot.sample.records import Sample


def _definition(*names: str, strides: int | list[int] = 1) -> Loading:
    return loading(
        fields=list(names),
        options={name: {"strides": strides} for name in names if name != "points"},
    )


def _sample(coverage: np.ndarray, index: int = 0) -> Sample:
    source = chart(
        f"space.instances=[{len(coverage)},{len(coverage)}]", index=index, size=(96, 96)
    )
    return replace(
        source,
        instances=source.instances[: len(coverage)],
        target_paths=None,
        maps={"coverage": coverage, "visible_coverage": coverage},
        metadata={
            **source.metadata,
            "curve_provenance": [{}] * len(coverage),
            "draw_order": list(range(1, len(coverage) + 1)),
        },
    )


def _prepare(definition: Loading, source: Sample, index: int = 0) -> Item:
    return definition.prepare(source, split="train", index=index)


def test_encoded_truth_scores_perfectly_across_supported_options() -> None:

    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate

    source = chart()
    for geometry in ("none", "letterbox", "resize", "shorter_side"):
        for frame in (
            "pixels",
            "source_pixels",
            "image",
            "canvas",
            "plot_area",
            "centered",
        ):
            definition = loading(
                fields=["plot_box"],
                geometry={"mode": geometry},
                options={"plot_box": {"frame": frame, "format": "cxcywh"}},
            )
            batch = Collate(definition, "train")([_prepare(definition, source)])
            evaluator = Evaluator(definition, source=[source])
            truth = batch.fields["plot_box"]
            assert isinstance(truth, torch.Tensor)
            evaluator.update(batch, {"plot_box": truth})
            row = evaluator.report().charts[0]
            assert row.scores["plot_box/iou"] == pytest.approx(1)
            assert row.scores["plot_box/corner_error_px"] == pytest.approx(0, abs=1e-6)

    mask = np.zeros((1, 96, 96), dtype=np.float32)
    mask[:, :8, :8] = 1
    source = _sample(mask)
    definition = _definition("binary", strides=[1, 8])
    item = _prepare(definition, source)
    levels = item.maps["binary"]
    assert isinstance(levels, dict)
    dense = {
        stride: inputs.DensePrediction(field.target, (96, 96), stride=stride)
        for stride, field in levels.items()
    }
    evaluator = Evaluator(definition, source=[source])
    evaluator.update(item, inputs.ChartPrediction(item.source, {"binary": dense}))
    scores = evaluator.report().charts[0].scores
    assert scores["binary@1/iou"] == scores["binary@8/iou"] == 1


def test_reference_ceiling_has_each_target_and_stride_and_reports_failures() -> None:

    definition = _definition("coverage", "centerline", strides=[1, 8])
    generated = chart("space.instances=[1,1]")
    source = replace(
        generated, metadata={**generated.metadata, "presentation": "vertical_time"}
    )
    item = _prepare(definition, source)
    shape = item.transform.warp.size
    dense: dict[
        str,
        inputs.DensePrediction[np.ndarray]
        | dict[int, inputs.DensePrediction[np.ndarray]],
    ] = {}
    for name, levels in item.maps.items():
        assert isinstance(levels, dict)
        dense[name] = {
            stride: inputs.DensePrediction(
                field.target,
                shape,
                item.series_present,
                stride,
                layout="spatial_last",
            )
            for stride, field in levels.items()
        }
    evaluator = Evaluator(definition, source=[source])
    evaluator.update(item, inputs.ChartPrediction(item.source, dense))
    report = evaluator.report()
    assert isinstance(report, EvaluationReport)
    references = report.charts[0].references
    assert {(row.target, row.stride) for row in references} == {
        ("coverage", 1),
        ("coverage", 8),
        ("centerline", 1),
        ("centerline", 8),
    }
    for row in references:
        assert row.version == 1
        assert row.ceiling_failures and row.prediction_failures
        assert {failure.reason for failure in row.ceiling_failures} == {"vertical_time"}
        assert row.ceiling["chamfer_px"] is None


def test_rows_carry_source_generator_labels() -> None:

    source = chart("space.occlusion_rate=1", "space.drawing.markers=['o']")
    definition = _definition("binary")
    item = _prepare(definition, source)
    evaluator = Evaluator(definition, source=[source])
    evaluator.update(item, inputs.ChartPrediction(item.source))
    row = evaluator.report().charts[0]
    assert row.source == item.source
    assert row.labels["series_count"] == len(source.paths_for_targets)
    assert row.labels["quality"] == source.metadata["quality"]
    relationships = source.metadata["relationships"]
    assert isinstance(relationships, list)
    assert row.labels["crossings"] == sum(
        count
        for link in relationships
        if isinstance(link, dict)
        and link.get("kind") == "crosses"
        and isinstance(count := link.get("count"), int)
    )
    assert row.labels["occlusion"] is True
    assert row.labels["markers"] is True
    assert source.anatomy is not None
    assert row.labels["legend"] == (source.anatomy.legend is not None)
    assert row.observations


def _binary_chart(row: int, sizes: tuple[int, int]) -> tuple[Sample, np.ndarray]:
    mask = np.zeros((1, 96, 96), dtype=np.float32)
    mask[0, 0, : sizes[0]] = 1
    prediction = np.zeros((96, 96), dtype=bool)
    prediction[0, : sizes[1]] = True
    return _sample(mask, row), prediction


def _binary_records(
    definition: Loading, rows: list[tuple[Sample, np.ndarray]]
) -> tuple[list[Item], list[inputs.ChartPrediction[np.ndarray]]]:
    items = [_prepare(definition, source, i) for i, (source, _) in enumerate(rows)]
    records = [
        inputs.ChartPrediction(
            item.source, {"binary": inputs.DensePrediction(values, (96, 96))}
        )
        for item, (_, values) in zip(items, rows, strict=True)
    ]
    return items, records


def test_seeded_bootstrap_repeats_exactly() -> None:

    definition = _definition("binary")
    rows = [_binary_chart(0, (1, 1)), _binary_chart(1, (3, 2))]
    items, records = _binary_records(definition, rows)
    left = Evaluator(definition, source=[row[0] for row in rows], seed="interval")
    right = Evaluator(definition, source=[row[0] for row in rows], seed="interval")
    left.update(items, records)
    right.update(items[0], records[0])
    one = right.report().summaries[0].metrics["binary@1/iou"]
    assert one.interval == (1, 1)
    right.update(items[1], records[1])
    score = left.report().summaries[0].metrics["binary@1/iou"]
    assert score.value == pytest.approx(5 / 6)
    assert score.interval == pytest.approx((2 / 3, 1))
    assert left.report() == right.report()


def test_instance_rows_keep_chart_ids_matches_and_losses() -> None:

    mask = np.zeros((3, 96, 96), dtype=np.float32)
    mask[0, 0, :2] = 1
    mask[1, 20, :2] = 1
    mask[2, 30, :2] = 1
    source = [_sample(mask, i) for i in range(2)]
    definition = _definition("coverage")
    items = [_prepare(definition, sample, i) for i, sample in enumerate(source)]
    settings = replace(metrics_settings(), panoptic_min_f=0.5)
    values = np.zeros((4, 96, 96), dtype=np.float32)
    values[0] = mask[1]
    values[1, 0, 0] = 1
    values[2, 45, 0] = 1
    presence = np.array([True, True, True, False])
    predictions = [
        inputs.ChartPrediction(
            item.source,
            {"coverage": inputs.DensePrediction(values, (96, 96), presence)},
        )
        for item in items
    ]
    terms = {
        "coverage": {
            "criterion": InstanceLossBatch([0.25, 0.0], [(0, 0, 0), (1, 0, 0)])
        }
    }
    retained = Evaluator(
        definition, source=source, settings=settings, keep_instances=True
    )
    compact = Evaluator(definition, source=source, settings=settings)
    for evaluator in (retained, compact):
        evaluator.update(items, predictions, instance_losses=terms)
    report = retained.report()
    assert report.summaries == compact.report().summaries
    rows = [row for row in report.instances if row.target == "coverage@1"]
    assert {row.status for row in rows} == {"matched", "missed", "extra", "unscored"}
    matched = [
        row
        for row in rows
        if row.status == "matched" and row.truth_id == 1 and row.policy != "training"
    ]
    assert [row.source for row in matched] == [item.source for item in items]
    assert [row.prediction_id for row in matched] == [2, 2]
    assert [row.scores["iou"] for row in matched] == [0.5, 0.5]
    assert any(
        row.policy == "training"
        and row.truth_id == row.prediction_id == 1
        and row.losses.get("criterion") == 0.25
        for row in rows
    )


def test_mapper_records_scores_and_registered_losses() -> None:

    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate

    truth = np.zeros((1, 96, 96), dtype=np.float32)
    truth[0, 0, 0] = 1
    source = _sample(truth)
    definition = _definition("binary")
    item = _prepare(definition, source)
    batch = Collate(definition, "train")([item])
    values = torch.zeros((1, 96, 96))
    values[0, 0, :2] = 0.5
    values.requires_grad_()
    evaluator = Evaluator(
        definition,
        source=[source],
        mapper=lambda batch, output: inputs.map_predictions(
            definition, batch, {"binary": output}
        ),
        losses={"binary": {"dice": soft_dice_loss}},
        keep_instances=True,
    )
    evaluator.update(batch, values)
    row = evaluator.report().charts[0]
    assert row.scores["binary@1/iou"] == 0.5
    assert row.scores["binary@1/eval/dice"] == 0.5
    instance = evaluator.report().instances[0]
    assert instance.source == item.source
    assert instance.losses["dice"] == 0.5

    item = definition.prepare(source, split="predict", index=0)
    record = inputs.ChartPrediction(
        item.source, {"binary": inputs.DensePrediction(values[0], (96, 96))}
    )
    evaluator = Evaluator(
        definition, source=[source], losses={"binary": {"dice": soft_dice_loss}}
    )
    evaluator.update(item, record)
    assert evaluator.report().charts[0].scores["binary@1/eval/dice"] is None


def test_grouped_metrics_combine_their_own_contributions() -> None:

    definition = _definition("binary")
    rows = [_binary_chart(0, (1, 1)), _binary_chart(1, (3, 2))]
    items, records = _binary_records(definition, rows)
    sources = [row[0] for row in rows]
    combined_metrics = ("binary@1/iou",)
    packed = Evaluator(definition, source=sources, combined_metrics=combined_metrics)
    split = Evaluator(
        definition,
        source=sources,
        combined_metrics=combined_metrics,
        keep_instances=True,
    )
    packed.update(items, records)
    for item, record in zip(items, records, strict=True):
        split.update(item, record)
    mean = packed.report(group_by=("split",)).summaries[0]
    assert mean.metrics["binary@1/iou"].value == pytest.approx(5 / 6)
    combined = packed.report(group_by=("split",), batch_reduction="combine_then_score")
    assert combined.summaries[0].metrics["binary@1/iou"].value == 0.75
    assert (
        combined.summaries
        == split.report(
            group_by=("split",), batch_reduction="combine_then_score"
        ).summaries
    )


def test_instance_mean_uses_eligible_counts_across_charts() -> None:

    definition = _definition("coverage")
    mask = np.zeros((3, 96, 96), dtype=np.float32)
    mask[:, 0, :2] = 1
    sources = [_sample(mask, i) for i in range(2)]
    items = [_prepare(definition, source, i) for i, source in enumerate(sources)]
    predictions = [
        inputs.ChartPrediction(
            item.source,
            {
                "coverage": inputs.DensePrediction(
                    mask, (96, 96), present=np.array([True, True, i == 1])
                )
            },
        )
        for i, item in enumerate(items)
    ]
    terms = InstanceLossBatch(
        [0.0, 0.6, 100.0, 0.6, 0.7, 0.7],
        [(0, 0, 0), (0, 1, 1), (0, 2, 2), (1, 0, 0), (1, 1, 1), (1, 2, 2)],
    )
    evaluator = Evaluator(definition, source=sources)
    evaluator.update(items, predictions, instance_losses={"coverage": {"loss": terms}})
    key = "coverage@1/train/loss"
    for reduction, expected in (("batchmean", 1.3), ("instance_mean", 0.52)):
        summary = (
            evaluator.report(batch_reduction=cast("BatchReduction", reduction))
            .summaries[0]
            .metrics[key]
        )
        assert summary.value == pytest.approx(expected)
        assert summary.terms == 5


def test_label_average_and_batch_reduction_order() -> None:

    definition = _definition("instance")
    actual = np.array([[1, 1, 2, 2, 2, 2], [1, 1, 1, 2, 0, 0]])
    predicted = np.array([[1, 0, 2, 2, 2, 2], [1, 1, 1, 0, 0, 0]])
    truth_grids = np.pad(actual[:, None, :], ((0, 0), (0, 95), (0, 90)))
    predictions = np.pad(predicted[:, None, :], ((0, 0), (0, 95), (0, 90)))
    sources = [
        _sample(np.stack([grid == 1, grid == 2]).astype(np.float32), i)
        for i, grid in enumerate(truth_grids)
    ]
    items = [_prepare(definition, source, i) for i, source in enumerate(sources)]
    records = [
        inputs.ChartPrediction(
            item.source, {"instance": inputs.DensePrediction(grid, (96, 96))}
        )
        for item, grid in zip(items, predictions, strict=True)
    ]
    key = "instance@1/iou"
    evaluator = Evaluator(definition, source=sources, combined_metrics=(key,))
    evaluator.update(items, records)
    report = evaluator.report()
    assert [row.scores[key] for row in report.charts] == [3 / 4, 1 / 2]
    assert report.summaries[0].metrics[key].value == 5 / 8
    for label_average in ("macro", "micro", "weighted"):
        for reduction in ("mean", "combine_then_score"):
            summary = (
                evaluator.report(batch_reduction=reduction, label_average=label_average)
                .summaries[0]
                .metrics[key]
                .value
            )
            direct = mask_iou_score(
                truth_grids,
                predictions,
                batch_axis=0,
                batch_reduction=reduction,
                label_average=label_average,
            )
            assert summary == pytest.approx(direct)
    assert evaluator.report(batch_reduction="combine_then_score").summaries[0].metrics[
        key
    ].value == pytest.approx(4 / 5)
    paths = np.zeros((2, 1, 2))
    shifted = np.array([[[0.0, 1.0]], [[2.0, 0.0]]])
    assert chamfer_distance(paths, shifted, batch_axis=0) == pytest.approx(
        np.mean(
            [
                float(cast("Array", chamfer_distance(a, b)))
                for a, b in zip(paths, shifted, strict=True)
            ]
        )
    )


def test_torch_batch_requires_its_loader_definition() -> None:

    torch = pytest.importorskip("torch")
    from synth_plot.torch import Collate

    source = chart("space.instances=[1,1]")
    pixels = loading(fields=["plot_box"], options={"plot_box": {"frame": "pixels"}})
    image = loading(fields=["plot_box"], options={"plot_box": {"frame": "image"}})
    batch = Collate(pixels, "train")([_prepare(pixels, source)]).to("cpu")[:]
    truth = batch.fields["plot_box"]
    assert isinstance(truth, torch.Tensor)
    chosen = {"plot_box": truth}
    records = map_predictions(pixels, batch, chosen)
    correct = Evaluator(pixels, source=[source])
    correct.update(batch, chosen)
    assert correct.report().charts[0].scores["plot_box/iou"] == 1

    wrong = Evaluator(image, source=[source])
    with pytest.raises(ValueError, match="loader definition"):
        map_predictions(image, batch, chosen)
    with pytest.raises(ValueError, match="loader definition"):
        wrong.update(batch, chosen)
    with pytest.raises(ValueError, match="loader definition"):
        wrong.update(batch, records)
    with pytest.raises(ValueError, match="loader definition"):
        wrong.update(batch[:0], ())
    assert not wrong.report().charts
