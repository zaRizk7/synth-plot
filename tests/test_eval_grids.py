"""Check dense predictions against the original source pixel grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from loading_support import loading

from synth_plot.eval.dense import mask_iou_score
from synth_plot.eval.inputs import DensePrediction, dense_to_source
from synth_plot.loading.definition import Size
from synth_plot.loading.frames import FrameContext
from synth_plot.loading.geometry import Transform, place
from synth_plot.loading.maps import downsample
from synth_plot.sample.coordinates import AxisScale, Coordinates
from synth_plot.views.transforms import Warp

if TYPE_CHECKING:
    from torch import Tensor


@pytest.fixture(params=("numpy", "cpu", "mps", "cuda"))
def backend(request: pytest.FixtureRequest) -> str:
    """Select NumPy or an available Torch device.

    Returns:
        The backend or device name used by the fixture.
    """
    name = str(request.param)
    if name != "numpy":
        torch = pytest.importorskip("torch")
        if name == "mps" and not torch.backends.mps.is_available():
            pytest.skip("MPS is unavailable")
        if name == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")
    return name


def _context(
    transform: Transform, canvas: tuple[int, int] | None = None
) -> FrameContext:
    """Return a frame context for a hand-built placement."""
    axis = AxisScale()
    coordinates = Coordinates(axis, axis, (1.0, 1.0), (0.0, 0.0))
    return FrameContext(
        transform, None, transform.warp.coordinates(coordinates), canvas
    )


def _identity(size: tuple[int, int]) -> FrameContext:
    """Return a context with no change in pixel coordinates."""
    return _context(Transform(Warp((1.0, 1.0), (0.0, 0.0), size), size))


def _project(
    record: DensePrediction[np.ndarray], context: FrameContext, backend: str
) -> np.ndarray:
    """Project on the selected backend and return the result for assertions."""
    width, height = context.transform.source
    if backend == "numpy":
        return dense_to_source(record, context, (height, width))
    torch = pytest.importorskip("torch")
    values: Tensor = torch.tensor(record.values, device=backend)
    flags = record.present
    present: bool | Tensor = (
        flags if isinstance(flags, bool) else torch.tensor(flags, device=backend)
    )
    native = DensePrediction(
        values, record.canvas, present, record.stride, record.threshold, record.layout
    )
    result = dense_to_source(native, context, (height, width))
    assert result.dtype == values.dtype and result.device == values.device
    return result.cpu().numpy()


def test_stride_one_and_eight_use_the_same_truth(backend: str) -> None:
    truth = np.zeros((16, 24), dtype=bool)
    truth[:8, 8:16] = True
    context = _identity((24, 16))

    for stride in (1, 8):
        level = downsample(truth, stride, reduce="any")
        predicted = _project(
            DensePrediction(level, (24, 16), stride=stride), context, backend
        )
        np.testing.assert_array_equal(predicted, truth, strict=True)
        assert mask_iou_score(truth, predicted) == 1.0


def test_lossy_stride_keeps_thin_source_truth(backend: str) -> None:
    truth = np.zeros((16, 24), dtype=bool)
    truth[3, :] = True
    context = _identity((24, 16))
    exact = _project(DensePrediction(truth, (24, 16)), context, backend)
    level = downsample(truth, 8, reduce="any")
    coarse = _project(DensePrediction(level, (24, 16), stride=8), context, backend)

    assert truth.sum() == 24
    assert mask_iou_score(truth, exact) == 1.0
    assert mask_iou_score(truth, coarse) == 1 / 8


@pytest.mark.parametrize("padded", (False, True))
def test_dense_map_back_uses_stride_for_odd_size_and_padding(
    backend: str, *, padded: bool
) -> None:
    transform = place(
        (5, 3), Size(11, 13), loading(geometry={"mode": "letterbox"}).geometry
    )
    assert transform.content() == (0, 3, 11, 10)
    context = _context(transform, (17, 17))
    level = np.arange(1, 13, dtype=np.int16).reshape(4, 3)
    if padded:
        level = np.pad(level, ((0, 1), (0, 2)), constant_values=99)
    canvas = (17, 17) if padded else transform.warp.size
    expected = np.array(
        [[4, 4, 5, 5, 6], [4, 4, 5, 5, 6], [7, 7, 8, 8, 9]], dtype=np.int16
    )
    predicted = _project(DensePrediction(level, canvas, stride=4), context, backend)
    np.testing.assert_array_equal(predicted, expected, strict=True)


def test_reflected_grid_keeps_float64_boundary_choice(backend: str) -> None:
    offset = float(np.nextafter(25.5, 0.0))
    warp = Warp((1.0, -1.0), (0.0, offset), (3, 32))
    context = _context(Transform(warp, (3, 3)))
    assert np.floor(warp.points(np.array([[0.5, 1.5]]))[0, 1] / 8) == 2
    assert np.floor((np.float32(offset) - np.float32(1.5)) / 8) == 3

    rows = np.array([[11], [12], [13], [14]], dtype=np.int64)
    expected = np.array([[14, 14, 14], [13, 13, 13], [13, 13, 13]], dtype=np.int64)
    predicted = _project(DensePrediction(rows, (3, 32), stride=8), context, backend)
    np.testing.assert_array_equal(predicted, expected, strict=True)
