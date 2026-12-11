# Views and corruptions

Start with `warp_sample` for geometry or `view_pair` for paired corruptions. Check image and annotation alignment, retained paths, and view identity. Read the configured corruption protocol with `catalog()`. Check that the composed warp maps from `base_sample_id` and matched stochastic steps share draws. `warp_sample` takes `maps=`, `antialias=` and `fill=`. An antialiased warp needs positive scales, whole-pixel offsets, and a whole number of at least one pixel for the source size times each scale, so its content rectangle is exact, and it raises a `ValueError` naming the axis and printing the computed size otherwise, as `test_antialiased_warp_needs_whole_pixel_content` and `test_antialiased_warp_needs_content_of_at_least_one_pixel` check. Every placement from `loading.geometry.place` passes, as `test_placement_with_an_inexact_factor_keeps_whole_pixel_content` checks. `warp_sample` records the first chart's size in `metadata["warp"]["source"]` and composes onto a recorded warp. It also records each step's affine and output size in `metadata["warp"]["steps"]`, and `view_pair` records its steps the same way. `valid_region` resamples a plane of ones at the recorded source size through each recorded step with the image's own bilinear sampling (`_bilinear`) and a fill of zero, and marks a pixel valid when no fill reached it. Antialiased steps are replayed with the same bilinear sampling, their content rectangle is exact because it has whole pixels, and only the filter support inside it can differ next to fill that an earlier step left. A crop followed by a pad back marks only the kept pixels, as `test_crop_then_pad_marks_only_kept_pixels_valid` checks through `Loading.prepare`. A fractional chain loses the weight that an intermediate fill takes, as `test_valid_region_requires_the_composed_warp_to_stay_inside` and `test_valid_region_marks_chart_weight_lost_to_intermediate_fill` check. A crop that leaves only fill in the image leaves no valid pixel, as `test_valid_region_follows_the_resampled_image` and `test_prepare_supervises_no_pixel_of_a_chart_cropped_away` check. The composed affine stays the coordinate transform. Map only the anatomy, landmark, and relationship geometry that synth-plot writes, and copy caller metadata unchanged. Follow metrics into `eval/`.

| Module | Responsibility |
| --- | --- |
| [`views/__init__.py`](../../../../../src/synth_plot/views/__init__.py) | Public imports for views operations and records. |
| [`views/corruptions.py`](../../../../../src/synth_plot/views/corruptions.py) | Build paired views with configured corruptions and counterfactuals. |
| [`views/transforms.py`](../../../../../src/synth_plot/views/transforms.py) | Warp sample images and their geometry together. `chain_document` records a warp chain for `warp_sample` and `view_pair`. |
| [`views/types.py`](../../../../../src/synth_plot/views/types.py) | Field types for chart warps and corruptions. |

Focused checks: [`tests/test_views.py`](../../../../../tests/test_views.py).

```related-files
[views]
prefixes = ["src/synth_plot/views/"]
files = [
    "configs/default/corruptions.toml",
    "notebooks/04-evaluation-and-robustness.ipynb",
    "tests/test_views.py",
    "tools/calibrate_corruptions.py",
    "src/synth_plot/eval/robustness.py",
    "src/synth_plot/sample/localization.py",
]
```
