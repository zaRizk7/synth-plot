"""Load packaged defaults for direct evaluation metrics."""

from functools import cache

from msgspec import Struct, convert

from ..utils.resources import bundled_toml
from . import types


class MetricsSettings(Struct, frozen=True, forbid_unknown_fields=True):
    """Packaged defaults for evaluation metrics."""

    hausdorff_percentile: types._HausdorffPercentile
    thin_tolerance: types._ThinTolerance
    panoptic_tolerance: types._PanopticTolerance
    panoptic_min_f: types._PanopticMinF
    series_max_distance: types._SeriesDistance
    keypoint_diagonal_fraction: types._KeypointFraction
    break_tolerance: types._BreakTolerance
    tick_tolerance: types._TickTolerance
    reference_threshold: types._ReferenceThreshold
    box_iou_thresholds: types._BoxIoUThresholds
    bootstrap_draws: types._BootstrapDraws


@cache
def metrics_settings() -> MetricsSettings:
    """Load the packaged metric defaults.

    Returns:
        The immutable metric settings.
    """
    return convert(bundled_toml("configs/default/metrics.toml"), type=MetricsSettings)
