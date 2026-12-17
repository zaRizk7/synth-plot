"""Check packaged evaluation settings and their direct use."""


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
