"""Check differentiable losses on NumPy and optional PyTorch arrays."""

from typing import Any

import numpy as np
import pytest


def test_soft_dice_uses_prepared_instance_validity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from synth_plot import losses
    from synth_plot.utils import masks

    y = np.array([[[[1, 0]], [[0, 0]]]])
    prediction = np.full(y.shape, 0.5)
    valid = np.array([[[[True, False]], [[False, False]]]])
    expected = losses.soft_dice_loss(y, prediction, valid=valid)

    def reject_scan(*args: object, **kwargs: object) -> None:
        raise AssertionError("Compact validity must skip the spatial support scan")

    monkeypatch.setattr(masks, "instance_support", reject_scan)
    actual = losses.soft_dice_loss(
        y, prediction, valid=valid, instance_valid=np.array([[True, False]])
    )
    assert actual == expected == pytest.approx(1 / 3)


def test_soft_dice_batchmean_uses_supported_masks() -> None:
    from synth_plot.losses import soft_dice_loss

    y = np.ones((2, 2, 1, 1))
    prediction = np.full_like(y, 0.5)
    present = np.array([[True, False], [True, True]])
    assert soft_dice_loss(y, prediction, instance_valid=present) == pytest.approx(0.5)
    assert soft_dice_loss(
        y, prediction, instance_valid=present, reduction="instance_mean"
    ) == pytest.approx(1 / 3)
    terms = soft_dice_loss(y, prediction, instance_valid=present, reduction="none")
    assert isinstance(terms, np.ndarray)
    np.testing.assert_allclose(terms, [[1 / 3, 0], [1 / 3, 1 / 3]])
    assert float(soft_dice_loss(np.zeros((2, 2)), np.zeros((2, 2)))) == 0
    assert soft_dice_loss(y[0], prediction[0]) == pytest.approx(2 / 3)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_soft_dice_preserves_gradients_and_device(device: str) -> None:
    torch = pytest.importorskip("torch")
    from torch import Tensor

    from synth_plot.losses import soft_dice_loss

    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    truth = torch.tensor([[1, 0]], device=device)
    prediction = torch.full((1, 2), 0.5, device=device, requires_grad=True)
    loss = soft_dice_loss(truth, prediction)
    assert isinstance(loss, Tensor)
    assert loss.device == prediction.device
    assert float(loss.detach()) == float(
        soft_dice_loss(np.array([[1, 0]]), np.full((1, 2), 0.5))
    )
    loss.backward()
    torch.testing.assert_close(
        prediction.grad, torch.tensor([[-0.75, 0.25]], device=device)
    )

    absent = torch.zeros_like(truth, dtype=torch.bool)
    prediction.grad = None
    empty = soft_dice_loss(truth, prediction, valid=absent, reduction="instance_mean")
    assert isinstance(empty, Tensor)
    assert empty.device == prediction.device
    assert float(empty.detach()) == 0
    empty.backward()
    torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))


@pytest.mark.parametrize("backend", ["numpy", "cpu", "mps"])
def test_giou_shares_box_geometry_and_preserves_gradients(backend: str) -> None:
    from synth_plot.losses import generalized_box_iou_loss

    truth: Any = np.array(
        [[[0, 0, 2, 2], [0, 0, 1, 1], [0, 0, 0, 0]]], dtype=np.float32
    )
    prediction: Any = np.array(
        [[[3, 0, 5, 2], [1, 0, 2, 1], [0, 0, 0, 0]]], dtype=np.float32
    )
    valid: Any = np.array([[True, True, False]])
    if backend != "numpy":
        torch = pytest.importorskip("torch")
        if backend == "mps" and not torch.backends.mps.is_available():
            pytest.skip("MPS is unavailable")
        truth, prediction, valid = (
            torch.as_tensor(array, device=backend)
            for array in (truth, prediction, valid)
        )
        prediction.requires_grad_()

    terms: Any = generalized_box_iou_loss(
        truth, prediction, valid=valid, reduction="none"
    )
    assert terms.device == prediction.device
    assert terms[0].tolist() == pytest.approx([1.2, 1.0, 0.0], abs=1e-6)
    loss: Any = generalized_box_iou_loss(truth, prediction, valid=valid)
    assert loss.tolist() == pytest.approx(2.2, abs=1e-6)
    mean: Any = generalized_box_iou_loss(
        truth, prediction, valid=valid, reduction="instance_mean"
    )
    assert mean.tolist() == pytest.approx(1.1, abs=1e-6)
    empty: Any = generalized_box_iou_loss(truth, prediction, valid=valid & ~valid)
    assert empty.tolist() == 0

    if backend != "numpy":
        loss.backward()
        assert prediction.grad is not None
        assert bool(torch.isfinite(prediction.grad).all())
        assert bool(prediction.grad[0, 0].any())
        assert not bool(prediction.grad[0, 2].any())
        prediction.grad = None
        empty.backward()
        torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))
