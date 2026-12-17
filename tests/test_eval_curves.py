"""Check direct curve quality, chart-local matching, and differentiable costs."""

from typing import Any

import numpy as np
import pytest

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
