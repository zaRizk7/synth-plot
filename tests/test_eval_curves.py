"""Check direct curve quality, chart-local matching, and differentiable costs."""

from typing import Any

import numpy as np
import pytest
from loading_support import chart, loading

from synth_plot.eval import Evaluator, curves
from synth_plot.eval.dense import vector_endpoint_error
from synth_plot.eval.inputs import ChartPrediction, CurvePrediction
from synth_plot.utils import geometry, types


def _scalar(value: Any) -> float:
    return float(value)


@pytest.fixture(params=["numpy", "cpu", "mps", "cuda"])
def backend(request: pytest.FixtureRequest) -> Any:
    if request.param == "numpy":
        return np.asarray
    torch = pytest.importorskip("torch")
    if request.param == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return lambda data: torch.tensor(data, device=request.param)


def test_chamfer_composes_pairwise_scores(
    backend: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    matrix = backend([[1.0, 5.0, 3.0], [4.0, 0.0, 2.0]])
    left, right = backend([0, 1]), backend([0, 1, 2])
    sizes = []

    def cost(a: Any, b: Any) -> Any:
        sizes.append((len(a), len(b)))
        return matrix[a[:, None], b[None, :]]

    def reverse(a: Any, b: Any) -> Any:
        return cost(a, b) + 2

    for block in (128, 2, 1):
        monkeypatch.setattr(geometry, "_BLOCK", block)
        sizes.clear()
        assert _scalar(geometry.chamfer(cost)(left, right)) == 0.75
        assert _scalar(geometry.chamfer(cost, maximize=True)(left, right)) == 4.25
        assert (
            _scalar(geometry.chamfer(cost, reverse_pairwise=reverse)(left, right))
            == 1.75
        )
        assert geometry.chamfer(cost)(left[:0], right) is None
        assert geometry.chamfer(cost)(left, right[:0]) is None
        assert max(max(pair) for pair in sizes) <= block
        assert _scalar(geometry.chamfer(cost)(left[:1], right[:1])) == 1


def test_chamfer_can_wrap_a_differentiable_loss(backend: Any) -> None:
    def squared(a: Any, b: Any) -> Any:
        return (a[:, None] - b[None, :]) ** 2

    prediction = backend([1.0, 4.0])
    if hasattr(prediction, "requires_grad_"):
        prediction.requires_grad_()
    loss: Any = geometry.chamfer(squared)(backend([0.0, 3.0]), prediction)
    assert float(loss.detach() if hasattr(loss, "detach") else loss) == 1
    if hasattr(loss, "backward"):
        assert loss.device == prediction.device
        loss.backward()
        assert bool((prediction.grad == backend([1.0, 1.0])).all())


def test_chamfer_accepts_smooth_l1_cost(backend: Any) -> None:
    def smooth(a: Any, b: Any, *, beta: float) -> types.Array:
        xp, left, right = types.aligned_arrays(a, b)
        delta = xp.abs(left[:, None, :] - right[None, :, :])
        return xp.sum(
            xp.where(
                delta < beta,
                delta**2 / (2 * beta),
                delta - xp.ones_like(delta, dtype=delta.dtype) * (beta / 2),
            ),
            axis=-1,
        )

    prediction = backend([[0.5, 2.0]])
    if hasattr(prediction, "requires_grad_"):
        prediction.requires_grad_()
    loss: Any = geometry.chamfer(smooth)(backend([[0.0, 0.0]]), prediction, beta=1.0)
    assert float(loss.detach() if hasattr(loss, "detach") else loss) == 1.625
    if hasattr(loss, "backward"):
        loss.backward()
        assert bool((prediction.grad == backend([[0.5, 1.0]])).all())


def test_one_pixel_shift_has_chamfer_one_and_hd95_one(backend: Any) -> None:
    x = np.arange(65, dtype=np.float32)
    truth = backend(np.column_stack((x, np.zeros_like(x))))
    prediction = backend([[0.0, 1.0], [64.0, 1.0]])
    for metric in (curves.chamfer_distance, curves.hausdorff_distance):
        score = metric(
            truth,
            prediction,
            truth_links=backend([True] * 64),
            prediction_links=backend([True]),
        )
        assert _scalar(score) == pytest.approx(1, abs=1e-6)


def test_missing_series_reduces_recall_without_changing_quality(backend: Any) -> None:
    truth = backend([[[0.0, float(y)], [64.0, float(y)]] for y in range(4)])
    prediction = CurvePrediction(truth, present=backend([True, False, True, True]))
    complete = curves.match_series(truth, truth, max_distance=0.5)
    pairs = curves.match_series(truth, prediction, max_distance=0.5)
    assert [score for _, _, score in pairs] == [score for _, _, score in complete[:3]]
    assert pairs == [
        (3, 3, 0),
        (2, 2, 0),
        (0, 0, 0),
    ]
    assert curves.series_precision_score(truth, prediction, max_distance=0.5) == 1
    assert curves.series_recall_score(truth, prediction, max_distance=0.5) == 0.75
    assert curves.series_f1_score(truth, prediction, max_distance=0.5) == pytest.approx(
        6 / 7
    )
    assert curves.series_count_accuracy_score(truth, prediction) == 0
    assert curves.series_count_error(truth, prediction) == 1


def test_ranked_series_uses_geometry_and_confidence(backend: Any) -> None:
    truth = backend([[[0.0, 0.0]], [[4.0, 0.0]]])
    prediction = CurvePrediction(
        backend([[[4.0, 0.0]], [[0.0, 0.0]], [[0.5, 0.0]]]),
        scores=backend([0.5, 0.8, 0.9]),
    )
    assert curves.series_average_precision_score(
        truth, prediction, max_distance=0.5
    ) == pytest.approx(253 / 303, abs=1e-12)
    assert curves.series_average_precision_score(truth, truth, max_distance=0) is None


def test_function_errors_ignore_sampling_density_and_keep_gaps(backend: Any) -> None:
    x = np.array([10, 8, 6, 6, 2, 1, 0, -2], dtype=np.float32)
    truth = backend([[0.0, 0.0], [8.0, 16.0]])
    prediction = backend(np.column_stack((x, 2 * x)))
    kwargs = dict(
        truth_links=backend([True]),
        prediction_links=backend([True, True, True, False, True, True, True]),
    )
    assert _scalar(curves.curve_y_mean_absolute_error(truth, prediction, **kwargs)) == 0
    assert (
        _scalar(curves.curve_domain_coverage_score(truth, prediction, **kwargs)) == 0.5
    )
    assert (
        _scalar(curves.curve_domain_overextension_score(truth, prediction, **kwargs))
        == 0.5
    )
    with pytest.raises(ValueError, match="same x"):
        curves.curve_y_mean_absolute_error(truth, backend([[0.0, 0.0], [0.0, 1.0]]))
    # Neither truth vertex is inside prediction support. The lines cross.
    assert (
        _scalar(
            curves.curve_y_mean_absolute_error(
                truth,
                backend([[2.0, 8.0], [6.0, 8.0]]),
                truth_links=backend([True]),
                prediction_links=backend([True]),
            )
        )
        == 2
    )


def test_break_matching_uses_curve_distance_and_counts_once(backend: Any) -> None:
    # The last gap is close to the first in the image, far along the path.
    points = backend(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [20.0, 0.0],
            [20.0, 1.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ]
    )
    for metric in (
        curves.break_precision_score,
        curves.break_recall_score,
        curves.break_f1_score,
    ):
        assert (
            metric(
                points,
                points,
                truth_links=backend([False, True, True, True, True, False]),
                prediction_links=backend([False, False, True, True, True, True]),
                tolerance=1,
            )
            == 0.5
        )


def test_point_set_distances_accept_lp(backend: Any) -> None:
    truth, prediction = backend([[0.0, 0.0]]), backend([[3.0, 4.0]])
    distance = geometry.chamfer(geometry.pairwise_distances)
    for metric in (
        curves.chamfer_distance,
        curves.hausdorff_distance,
        vector_endpoint_error,
        distance,
    ):
        for p, expected in [
            (1.0, 7.0),
            (2.0, 5.0),
            (float("inf"), 4.0),
            (1.5, (3**1.5 + 4**1.5) ** (2 / 3)),
        ]:
            assert _scalar(metric(truth, prediction, p=p)) == pytest.approx(
                expected, abs=1e-6
            )
        for invalid in (0.5, float("nan"), -float("inf")):
            with pytest.raises(ValueError, match="p"):
                metric(truth, prediction, p=invalid)
    for metric in (curves.chamfer_distance, curves.hausdorff_distance):
        with pytest.raises(ValueError, match="Euclidean"):
            metric(
                truth,
                backend([[0.0, 0.0], [1.0, 1.0]]),
                p=1,
                prediction_links=backend([True]),
            )


def test_hausdorff_percentile_changes_directed_distance(backend: Any) -> None:
    truth, prediction = backend([[0.0, 0.0]]), backend([[0.0, 0.0], [4.0, 0.0]])
    metric = curves.hausdorff_distance
    for percentile, value in [(0.0, 0.0), (50.0, 2.0), (None, 3.8), (100.0, 4.0)]:
        assert _scalar(
            metric(truth, prediction, percentile=percentile)
        ) == pytest.approx(value, abs=1e-6)
    for invalid in (-1, 101, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="percentile"):
            metric(truth, prediction, percentile=invalid)
    assert metric(truth[:0], prediction) is None
    assert curves.chamfer_distance(truth, prediction[:0]) is None


def test_chamfer_keeps_link_gaps_open(backend: Any) -> None:
    center = backend([[1.0, 0.0]])
    endpoints = backend([[0.0, 0.0], [2.0, 0.0]])
    assert (
        _scalar(
            curves.chamfer_distance(center, endpoints, prediction_links=backend([True]))
        )
        == 0.5
    )
    assert (
        _scalar(
            curves.chamfer_distance(
                center, endpoints, prediction_links=backend([False])
            )
        )
        == 1
    )
    assert (
        _scalar(
            curves.chamfer_distance(
                center,
                backend([[0.0, 0.0], [0.0, 0.0]]),
                prediction_links=backend([True]),
            )
        )
        == 1
    )


def test_connected_geometry_across_blocks_has_finite_gradients(backend: Any) -> None:
    x = np.arange(131, dtype=np.float32)
    truth = backend(np.column_stack((x, 0 * x)))
    prediction = backend(np.column_stack((x, 0 * x + 1)))
    links = backend([True] * 130)
    if hasattr(prediction, "requires_grad_"):
        prediction.requires_grad_()
    distance: Any = curves.chamfer_distance(
        truth, prediction, truth_links=links, prediction_links=links
    )
    assert distance.item() == 1
    if hasattr(distance, "backward"):
        distance.backward()
        assert prediction.grad.device == prediction.device
        assert bool(prediction.grad.isfinite().all())
        assert prediction.grad[:, 1].sum().item() == pytest.approx(1, abs=1e-6)


def test_chamfer_and_hausdorff_keep_the_prediction_graph(backend: Any) -> None:
    truth = backend([[0.0, 0.0]])
    for metric in (curves.chamfer_distance, curves.hausdorff_distance):
        prediction = backend([[3.0, 4.0]])
        if hasattr(prediction, "requires_grad_"):
            prediction.requires_grad_()
        value: Any = metric(truth, prediction)
        assert value.item() == 5
        if hasattr(value, "backward"):
            assert value.device == prediction.device
            value.backward()
            assert bool(((prediction.grad - backend([[0.6, 0.8]])).abs() < 1e-6).all())


def test_series_distances_are_computed_once_per_pair(
    backend: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth = backend([[[0.0, 0.0], [1.0, 0.0]], [[0.0, 4.0], [1.0, 4.0]]])
    prediction = CurvePrediction(
        backend([[[0.0, float(y)], [1.0, float(y)]] for y in (0, 4, 8)]),
        scores=backend([0.9, 0.8, 0.7]),
    )
    calls = []
    owner = geometry.nearest_scores

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return owner(*args, **kwargs)

    monkeypatch.setattr(geometry, "nearest_scores", counted)
    for metric in (curves.series_average_precision_score, curves.series_f1_score):
        calls.clear()
        metric(truth, prediction)
        assert len(calls) == 6

    # The evaluator reads every series and path score from one evidence.
    source = chart("space.instances=[2,2]")
    definition = loading(fields=["points"])
    item = definition.prepare(source, split="train", index=0)
    assert item.points is not None
    record = CurvePrediction(
        backend(item.points.points.astype(np.float32)),
        valid=backend(item.points.valid),
        links=backend(item.points.links),
        scores=backend(np.ones(2, dtype=np.float32)),
    )
    measure = curves.series_evidence
    evidence = []

    def recorded(*args: Any) -> Any:
        evidence.append(measure(*args))
        return evidence[-1]

    monkeypatch.setattr(curves, "series_evidence", recorded)
    calls.clear()
    evaluator = Evaluator(definition, source=[source])
    evaluator.update(item, ChartPrediction(item.source, curves=record))
    matched = len(evidence[0].matches())
    assert len(evidence) == 1
    assert matched == 2
    # Four source pairs, then one plot-area distance for each matched pair.
    assert len(calls) == 4 + matched
