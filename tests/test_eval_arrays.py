"""Check shared array operations through NumPy and the optional torch adapter."""

from collections.abc import Iterator
from contextlib import contextmanager
from math import log
from unittest.mock import patch

import numpy as np
import pytest

from synth_plot.loading.definition import BoxOptions, option_of
from synth_plot.loading.frames import decode_boxes, encode_boxes
from synth_plot.utils.assignment import assign_greedy

_CORNERS = (6.0, 18.0, 14.0, 22.0)
_CENTER = (10.0, 20.0, 8.0, 4.0)
_REFERENCE = (8.0, 16.0, 4.0, 2.0)
_DELTAS = (0.5, 2.0, log(2), log(2))


@pytest.fixture(params=("cpu", "cuda", "mps"))
def device(request: pytest.FixtureRequest) -> str:
    """Select CPU or an available accelerator for a torch case.

    Returns:
        The name of an available device.
    """
    torch = pytest.importorskip("torch")
    name = str(request.param)
    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    return name


@contextmanager
def _no_tensor_conversion(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Reject conversion methods while the operation runs.

    Yields:
        While conversion methods on torch tensors are blocked.
    """
    torch = pytest.importorskip("torch")

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("The operation converted a torch tensor")

    with monkeypatch.context() as options:
        for method in ("__array__", "numpy", "cpu", "tolist"):
            options.setattr(torch.Tensor, method, fail)
        yield


def test_box_layout_uses_one_owner() -> None:
    from loading_support import frame_context, loading

    from synth_plot.utils import boxes

    definition = loading(options={"boxes": {"frame": "pixels", "format": "cxcywh"}})
    options = option_of(definition.options, "boxes", BoxOptions)
    context = frame_context()
    corners = np.array(_CORNERS, dtype=np.int32)
    with patch.object(boxes, "convert_boxes", wraps=boxes.convert_boxes) as convert:
        encoded = encode_boxes(corners, options, context)
        decoded = decode_boxes(encoded.astype(np.int32), options, context)
    assert [call.args[1:] for call in convert.call_args_list] == [
        ("xyxy", "cxcywh"),
        ("cxcywh", "xyxy"),
    ]
    assert all(call.args[0].dtype == np.float64 for call in convert.call_args_list)
    np.testing.assert_array_equal(encoded, _CENTER)
    np.testing.assert_array_equal(decoded, _CORNERS)


def test_box_imports_share_the_same_function() -> None:
    pytest.importorskip("torch")

    from synth_plot.torch import convert_boxes
    from synth_plot.torch.boxes import convert_boxes as torch_convert_boxes
    from synth_plot.utils.boxes import convert_boxes as shared_convert_boxes

    assert convert_boxes is torch_convert_boxes is shared_convert_boxes


@pytest.mark.parametrize("dtype", (np.float16, np.float32, np.float64))
def test_box_conversion_numpy_matches_hand_values[
    F: (np.float16, np.float32, np.float64)
](
    dtype: type[F],
) -> None:
    from synth_plot.utils.boxes import convert_boxes

    boxes = np.array([[_CENTER], [_CENTER]], dtype=dtype)
    reference = np.array([_REFERENCE, _REFERENCE], dtype=dtype)
    corners = convert_boxes(boxes, "cxcywh", "xyxy")
    deltas = convert_boxes(boxes, "cxcywh", "dxdydwdh", reference=reference)
    tolerance = float(np.finfo(dtype).eps)
    assert corners.shape == (2, 1, 4) and corners.dtype == dtype
    assert deltas.shape == (2, 2, 4) and deltas.dtype == dtype
    np.testing.assert_array_equal(corners, np.broadcast_to(_CORNERS, corners.shape))
    np.testing.assert_allclose(
        deltas, np.broadcast_to(_DELTAS, deltas.shape), rtol=tolerance, atol=0.0
    )
    decoded = convert_boxes(deltas, "dxdydwdh", "cxcywh", reference=reference)
    np.testing.assert_allclose(
        decoded,
        np.broadcast_to(_CENTER, decoded.shape),
        rtol=tolerance,
        atol=0.0,
    )


def test_box_conversion_torch_keeps_device_dtype_and_gradient(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from synth_plot.torch import BoxCoding, convert_boxes
    from synth_plot.utils.types import BoxCoding as SharedBoxCoding

    assert BoxCoding is SharedBoxCoding
    center = torch.tensor(
        _CENTER, device=device, dtype=torch.float32, requires_grad=True
    )
    reference = torch.tensor(_REFERENCE, device=device, requires_grad=True)
    with _no_tensor_conversion(monkeypatch):
        deltas = convert_boxes(center, "cxcywh", "dxdydwdh", reference=reference)
        (gradient,) = torch.autograd.grad(deltas.sum(), center)
        corners = convert_boxes(center, "cxcywh", "xyxy")
    for result, expected in (
        (deltas, _DELTAS),
        (corners, _CORNERS),
        (gradient, (0.25, 0.5, 0.125, 0.25)),
    ):
        assert result.device == center.device and result.dtype == center.dtype
        torch.testing.assert_close(result, center.new_tensor(expected))


def test_greedy_assignment_keeps_scores_and_tie_order(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    scores = np.array([[np.nan, -0.25, -0.25], [0.5, -0.25, -0.25]], np.float16)
    eligible = np.array([[False, True, True], [False, True, True]])
    expected = [(1, 2, -0.25), (0, 1, -0.25)]
    assert assign_greedy(scores, eligible) == expected
    tensor = torch.tensor(scores, device=device)
    mask = torch.tensor(eligible, device=device)
    with _no_tensor_conversion(monkeypatch):
        assert assign_greedy(tensor, mask) == expected


def test_torch_box_conversion_keeps_integer_corner_sizes(device: str) -> None:
    import torch

    from synth_plot.torch import convert_boxes

    boxes = torch.tensor([6, 18, 14, 22], device=device)
    sizes = convert_boxes(boxes, "xyxy", "xywh")
    torch.testing.assert_close(sizes, boxes.new_tensor([6, 18, 8, 4]))
    centers = convert_boxes(boxes, "xyxy", "cxcywh")
    torch.testing.assert_close(
        centers, torch.tensor([10.0, 20.0, 8.0, 4.0], device=device)
    )


def test_greedy_assignment_accepts_integer_and_boolean_scores() -> None:
    expected = [(1, 1, 1.0), (0, 0, 1.0)]
    for dtype in (np.int32, np.bool_):
        assert assign_greedy(np.array([[1, 0], [0, 1]], dtype=dtype)) == expected


def test_array_operations_validate_inputs() -> None:
    from synth_plot.utils.boxes import convert_boxes

    boxes = np.array(_CENTER)
    with pytest.raises(ValueError, match="last dimension.*4"):
        convert_boxes(boxes[:3], "cxcywh", "xyxy")
    with pytest.raises(TypeError, match="real-valued"):
        convert_boxes(boxes.astype(np.complex64), "cxcywh", "xyxy")
    with pytest.raises(TypeError, match="real or Boolean"):
        assign_greedy(np.ones((2, 2), dtype=np.complex64))
    scores = np.array([[0.5, np.nan]])
    with pytest.raises(ValueError, match="Boolean eligibility matrix"):
        assign_greedy(scores, np.ones_like(scores))
    with pytest.raises(ValueError, match="scores must be finite"):
        assign_greedy(scores)


def test_array_operations_reject_mixed_namespaces() -> None:
    torch = pytest.importorskip("torch")
    from synth_plot.utils.boxes import convert_boxes

    with pytest.raises(TypeError, match="namespace"):
        convert_boxes(
            np.array(_CENTER), "cxcywh", "dxdydwdh", reference=torch.tensor(_REFERENCE)
        )
    with pytest.raises(TypeError, match="namespace"):
        assign_greedy(np.array([[1.0]]), torch.tensor([[True]]))


def test_loss_terms_reduce_over_the_chart_count() -> None:
    from synth_plot.utils.statistics import reduce_loss_terms
    from synth_plot.utils.types import array_of

    xp, terms = array_of(np.array([1.0, 3.0]))
    _, eligible = array_of(np.array([True, False]))
    loss = reduce_loss_terms(xp, terms, eligible, chart_count=2, reduction="batchmean")
    assert float(loss) == 0.5
