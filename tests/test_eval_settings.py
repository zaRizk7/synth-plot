"""Check packaged evaluation settings and their direct use."""

import numpy as np
import pytest


def test_metrics_defaults_load_from_the_installed_resource() -> None:
    from synth_plot.eval import metrics_settings
    from synth_plot.utils.resources import bundled_toml

    settings = metrics_settings()
    assert settings.hausdorff_percentile == 95
    resource = bundled_toml("configs/default/metrics.toml")
    assert resource["hausdorff_percentile"] == 95
    assert settings.series_max_distance == settings.thin_tolerance == 2
    assert settings.panoptic_tolerance == settings.tick_tolerance == 2
    assert settings.panoptic_min_f == 0.75
    assert settings.keypoint_diagonal_fraction == 0.02
    assert settings.break_tolerance == 3
    assert settings.reference_threshold == 0.5
    assert settings.box_iou_thresholds == tuple(i / 100 for i in range(50, 100, 5))
    assert resource["reference_threshold"] == settings.reference_threshold


@pytest.mark.parametrize(
    ("target", "stride", "limit"),
    [
        ("coverage", 1, 1.5),
        ("coverage", 8, 4),
        ("centerline", 1, 1.5),
        ("centerline", 8, 6),
    ],
)
def test_reference_defaults_hold_for_calibration_fixtures(
    target: str, stride: int, limit: float
) -> None:
    from synth_plot.config import load_config
    from synth_plot.eval import (
        REFERENCE_VERSION,
        ChartPrediction,
        DensePrediction,
        metrics,
        metrics_settings,
        reference_curves,
        to_source,
    )
    from synth_plot.loading import Loading

    config = load_config(
        settings=(
            "space.sizes=[[192,128]]",
            "space.quality=[]",
            'space.x_scales=[{kind="linear"}]',
            'space.y_scales=[{kind="linear"}]',
        )
    )
    sample = config.generator(seed="stage-1c-calibration")[0]
    loader = Loading.load(
        table={
            "fields": ["coverage", "centerline", "keypoints", "points"],
            "options": {
                "coverage": {"strides": [1, 8]},
                "centerline": {"strides": [1, 8]},
            },
        }
    )
    item = loader.prepare(sample, split="train", index=0)
    levels = item.maps[target]
    assert isinstance(levels, dict)
    native = DensePrediction(
        levels[stride].target,
        (192, 128),
        present=item.series_present,
        stride=stride,
        layout="spatial_last",
    )
    assert native.threshold == metrics_settings().reference_threshold
    prediction = ChartPrediction(
        item.source, {target: native}, transform=item.transform
    )
    result = reference_curves(
        sample,
        to_source(sample, prediction),
        target=target,
        stride=stride,
        truth_ceiling=True,
    )
    assert result.version == REFERENCE_VERSION == 1
    truth = next(path for path in sample.paths_for_targets if path.id == 1)
    truth_links = np.zeros(len(truth.path_image) - 1, dtype=bool)
    edges = truth.edges
    truth_links[edges[edges[:, 1] == edges[:, 0] + 1, 0]] = True
    recovered = result.curves
    assert recovered.valid is not None and recovered.links is not None
    count = int(recovered.valid[0].sum())
    distance = metrics.chamfer_distance(
        truth.path_image,
        recovered.points[0, :count],
        truth_links=truth_links,
        prediction_links=recovered.links[0, : count - 1],
    )
    assert distance is not None and not isinstance(distance, (dict, list))
    assert 0 <= float(distance) < limit
