"""Load packaged defaults for direct evaluation metrics."""

from functools import cache

from msgspec import Struct, convert

from ..utils.resources import bundled_toml
from . import types


class MetricsSettings(Struct, frozen=True, forbid_unknown_fields=True):
    """Packaged defaults for evaluation metrics."""

    reference_threshold: types._ReferenceThreshold


@cache
def metrics_settings() -> MetricsSettings:
    """Load the packaged metric defaults.

    Returns:
        The immutable metric settings.
    """
    return convert(bundled_toml("configs/default/metrics.toml"), type=MetricsSettings)
