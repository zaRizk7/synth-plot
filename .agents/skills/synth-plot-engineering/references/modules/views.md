# Views and corruptions

Start with `warp_sample` for geometry or `view_pair` for paired corruptions. Check image and annotation alignment, retained paths, and view identity. Read the configured corruption protocol with `catalog()`. Check that the composed warp maps from `base_sample_id` and matched stochastic steps share draws. Map only the anatomy, landmark, and relationship geometry that synth-plot writes, and copy caller metadata unchanged. Follow metrics into `eval/`.

## Warp records

`transforms.py` owns the warp and its record.

- `Warp.coordinates` places a chart coordinate frame and its plot bounds. `warp_sample` and the prediction mapping in `eval.inputs` use it.
- Nearest sampling uses `utils.grids.gather_nearest`. Supply indices on the source grid and a Boolean support mask.
- `warp_sample` takes `maps=`, `antialias=` and `fill=`. It records the first chart's size in `metadata["warp"]["source"]` and composes onto a recorded warp. It also records each step's affine and output size in `metadata["warp"]["steps"]`, and `view_pair` records its steps the same way. The composed affine stays the coordinate transform.
- `Warp` stays a pure affine, and `chain_document` takes each step with its flag. `_recorded_steps` decodes the affines as `list[Warp]` and the flags as `_StepFlag` records from `views/types.py`, both with msgspec, so a steps container that is not an array, a malformed step, or an invalid affine raises `msgspec.ValidationError` with the step's path, as `test_a_malformed_recorded_chain_raises_a_validation_error` and `test_a_recorded_step_with_an_invalid_affine_names_its_path` check, and a record without steps is one bilinear step, as `test_a_record_without_steps_replays_as_one_bilinear_step` checks. `_step_document` owns one step's document for the record and the hash.
- An antialiased step records `"antialias": true` beside its affine, and a step without the key is bilinear. So a chain without antialiasing keeps its earlier document and `sample_id`.
- The flag also enters the hash of a warped chart's `sample_id`, because changing the sampler can change pixels. An antialiased warp and a bilinear warp of one affine get different IDs, even when the pixels match, as they do for an identity warp. `Loading.prepare` records the source chart's ID, so item IDs do not change, and no other source reads the placed chart's `sample_id`.
- An antialiased warp needs positive scales, whole-pixel offsets, and a source size times each scale within `1e-6` of a whole number of at least one pixel, which it rounds to, so its content rectangle is exact. It raises a `ValueError` naming the axis and printing the computed size with `repr` otherwise. Every placement from `loading.geometry.place` passes.

## Valid region

`valid_region` marks the pixels that show the chart.

- It resamples a plane of ones at the recorded source size through each recorded step with the sampler that the image used there and a fill of zero. `_sampled` picks `_bilinear`, or `_resized` into the content rectangle with the bilinear filter.
- A pixel is valid when its replayed chart weight is at least `1 - 1e-6`, so a fill contribution below one millionth is ignored. The cutoff `_FULL_WEIGHT` is a float64, because comparing the float32 plane with a Python float would round the cutoff to float32 and keep a weight just below it.
- A crop followed by a pad back marks only the kept pixels, and a fractional chain loses the weight that an intermediate fill takes. A crop that leaves only fill in the image leaves no valid pixel, even after an antialiased resize.

| Module | Responsibility |
| --- | --- |
| [`views/__init__.py`](../../../../../src/synth_plot/views/__init__.py) | Public imports for views operations and records. |
| [`views/corruptions.py`](../../../../../src/synth_plot/views/corruptions.py) | Build paired views with configured corruptions and counterfactuals. |
| [`views/transforms.py`](../../../../../src/synth_plot/views/transforms.py) | Warp sample images and their geometry together. `chain_document` records a warp chain for `warp_sample` and `view_pair`. |
| [`views/types.py`](../../../../../src/synth_plot/views/types.py) | Field types for chart warps and corruptions. |

Focused checks: [`tests/test_views.py`](../../../../../tests/test_views.py).

- Warp records: `test_bilinear_chains_keep_their_record_and_sample_id` and `test_the_antialias_flag_enters_the_sample_id`.
- Antialiased content: `test_antialiased_warp_needs_whole_pixel_content`, `test_antialiased_warp_needs_content_of_at_least_one_pixel`, and `test_placement_with_an_inexact_factor_keeps_whole_pixel_content`.
- Valid region: `test_valid_region_does_not_round_the_cutoff_to_float32`, `test_prepare_drops_a_column_whose_weight_is_just_below_the_cutoff`, `test_crop_then_pad_marks_only_kept_pixels_valid` through `Loading.prepare`, `test_valid_region_requires_the_composed_warp_to_stay_inside`, `test_valid_region_marks_chart_weight_lost_to_intermediate_fill`, `test_valid_region_follows_the_resampled_image`, `test_valid_region_follows_an_antialiased_resize_of_a_chained_chart`, and `test_prepare_supervises_no_pixel_of_a_chart_resized_to_fill`.

```related-files
[views]
prefixes = ["src/synth_plot/views/"]
files = [
    "configs/default/corruptions.toml",
    "notebooks/04-evaluation-and-robustness.ipynb",
    "src/synth_plot/utils/grids.py",
    "tests/test_eval_grids.py",
    "tests/test_eval_inputs.py",
    "tests/test_views.py",
    "tools/calibrate_corruptions.py",
    "src/synth_plot/eval/robustness.py",
    "src/synth_plot/sample/localization.py",
]
```
