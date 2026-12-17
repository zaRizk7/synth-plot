# Usage guide

[Quick start](../README.md#start) · [Python notebooks](../notebooks/README.md)

## Configure generation

Create `plots.toml` with the [quick start](../README.md#start). Use
`config show` to see effective settings or `config export OUTPUT.json`
to save them.

Repeat `--config` to apply TOML or JSON overlays in order. Tables merge.
Arrays replace earlier arrays. Use `replace = true` to clear inherited
overrides in a table. Apply one-off overrides with `--set KEY=VALUE`.
In Python, pass the same file paths to `synth_plot.config.load_config`.

| Setting | Controls |
| --- | --- |
| `space.sizes` | Image sizes as `[width, height]` in pixels. |
| `space.drawing` | Layout, fonts, and stroke settings. Stroke width uses points. |
| `space.observation_domain` | Observation bounds in data units. |
| `space.distributions.parameters.<family>.<parameter>` | Uniform bounds for a parameter. Equal bounds fix its value. |
| `space.scene_case` | Structured scenes such as crossings and narrow peaks. |
| `profile.targets` | Targets to return by name. |
| `splits.<name>` | Overrides for a named split. |

Use `require` and `exclude` to hold out combinations of styles, families,
or expression properties. All criteria in one rule must match. Use
disjoint `provenance = [start, stop, total]` ranges to isolate expression
trees across splits. The upper bound is exclusive.

## Configure a finite dataset

Use a checkout that includes finite dataset support. In its repository root,
run `uv sync --locked` and activate the environment with
`source .venv/bin/activate`. The quick start's pinned revision predates this
feature.

Save this as `dataset.toml`. It assigns four charts one curve and three
charts two curves.

```toml
seed = "example"

[dataset]
count = 7

[[dataset.quotas]]
name = "instances"
weights = { "1" = 1, "2" = 1 }
```

Run `synth-plot generate data/finite --config dataset.toml`. In Python,
call `load_config("dataset.toml").generator()` and pass it to
`Dataset.online(generator)`. Pass the config itself with `split="validation"`
to build that split's generator. `Dataset.split` and `Dataset.identity` name
the split and the configuration digest. Each split has its own identity, and
an archive's identity is its stored digest, which differs from the identity
of the generator that wrote it. Read the labels with
`generator.assignment(index)`.

| Rule | Behavior |
| --- | --- |
| Count | An explicit `--count` must match `dataset.count`. To change the count, use `--set dataset.count=VALUE` and a new archive directory. |
| Quotas | Use positive integer weights. The largest fractional remainders get the extra slots. Ties go to the first label in ascending order. |
| Conditions | Put dependencies first. Use `when = { quota = ["label"] }` for eligible indices. An empty label matches an unassigned index. |
| Partial quotas | Use `fraction` for a share, and `basis` to limit what counts toward that share. Ties round up. The requested share must fit the eligible pool. |
| Curve count | Keep `instances` labels within `space.instances`. Give either the quota or a choice or draw control of this setting. |

### Presets and appearance

Append weighted presets and appearance rules to `dataset.toml`.

```toml
[dataset.presets.compact]
weight = 3
space = { sizes = [[320, 240]] }

[dataset.presets.wide]
weight = 1
space = { sizes = [[640, 240]] }

[[dataset.appearance]]
width_pt = [1.0, 2.0]

[[dataset.appearance]]
when = { preset = ["wide"], instances = ["2"] }
style_weights = { "-" = 2, "--" = 1 }
markers = ["o", "x"]
marker_styles = ["-"]
marker_probability = 0.25
blur_px = [0.4, 0.8]
```

One preset applies per chart. The selected name becomes the `preset` label.
Use `path` to load a preset's `[space]` from a separate file. Resolve the path
from the defining overlay's directory, or the current directory for `--set`.
Inline settings override the preset file.

Later matching appearance rules override earlier fields. Width, opacity,
and marker suppression apply per chart. Line style and marker draws apply
per curve. Use `distinct_colors` or `distinct_pairs` to select without
replacement. The palette or pair pool must cover the curve count. Colors
that differ only by opacity in the palette count as one line color.
With `distinct_pairs`, each available pair has the same chance of selection.
The pair pool controls markers in this mode, independently of the marker
probabilities and style filter. Use `"None"` as a marker to include pairs
without a marker.

### Measure overlap

Run `uv sync --locked --extra metrics` from the repository root.
The first matching rule applies to charts with at least two curves.

```toml
[dataset.overlap]
attempts = 4
on_miss = "keep"
proximity_px = 2.0
step_px = 0.25

[[dataset.overlap.rules]]
name = "separated"
when = { instances = ["2"] }
bands = [{ score = [0, 0.1], max_regions = 0 }]
```

The score is the mean fraction of each curve's pixel footprint near another
curve. Regions count intersections for each pair. The measurement uses
solid paths before styling effects and occlusion. A candidate must satisfy
all bounds in at least one band.

Optional response placement requires a linear response axis and a space
without holdouts. A chart with one curve skips placement.

Use `on_miss = "error"` to stop or `"keep"` to save the closest candidate.
Check `generator.dataset_result(index)` for the score, selected attempt, and
status. The archive stores the selected spec for replay.

## Read and write archives

| `generate --format` | Contents |
| --- | --- |
| `zip` (default) | Image, target arrays, and metadata per sample. |
| `shard` | Indexed tar files with images and typed records. Set `--shard-size` to group samples. |
| `spec` | Specs and profiles. The reader renders them on demand. |

Pass the directory containing `manifest.json` to `Dataset.offline()`. This
reader expects a synth-plot archive. Use an image loader for loose images
or class folders.

Resume a write with the same configuration and an equal or larger count.
A finite dataset requires the same total. The writer checks existing
samples and repairs corrupt entries. Generate a new archive if its schema
version is from an older package. Spec-only archives require their original
renderer environment. The [archive history](../schemas/archives.md) lists each
storage version. ZIP and indexed archives store `coordinates.plot_bounds`
in `(left, bottom, right, top)` order. The readers return the public
`(left, top, right, bottom)` order. Swap the second and fourth values when
you read the stored records directly.
Use `synth-plot audit ARCHIVE` to check a completed archive.

Pass a `transform` to either dataset constructor to modify each `Sample`.
Keep pixels, coordinates, and targets aligned. Use an importable callable
with multiprocessing. Guard parallel `write_dataset` calls with
`if __name__ == "__main__":` in scripts.

## Sample geometry and targets

| Field | Contents |
| --- | --- |
| `image` | Eight-bit RGB array with shape `(height, width, 3)`. |
| `instances` | Observations, rendered paths, and path edges. Paths can contain gaps. |
| `coordinates` | Transforms between data, image, and plot coordinates. |
| `metadata` | Identity, provenance, and chart elements. |
| `maps` | Pixel-aligned masks and geometric targets. |

Use `sample.to_image()` and `sample.to_data()` with `(N, 2)` arrays.
The top-left pixel center is `(0.5, 0.5)`. Read `coordinates.plot_bounds`
as `(left, top, right, bottom)` in image pixels. Normalized plot coordinates
start at the bottom left and increase upward.
Use `sample.coordinates.to_centered()` for a plot-centered origin.

Use `Profile(targets=("binary", "distance"))` to request specific maps.
`binary` marks visible curve ink. `amodal` includes occluded curve pixels.
`coverage` and `visible_coverage` store per-series opacity before and after
foreground occlusion. Dense fields such as `distance` and `offset` use the
nearest eligible path segment within `field_radius` pixels.
A `centerline` redrawn from the stored paths at identity differs from the
stored map in at most 15 pixels of the default test chart, where Agg shades
a pixel faintly.

Read `sample.anatomy` and `sample.landmarks` for typed localization.
Each returns `None` when the target is absent. Anatomy has boxes in
`(left, top, right, bottom)` order. Keypoints have `(x, y)` coordinates.
Both use continuous pixel edges from the top left. Boxes can extend
beyond the canvas. A landmark record can be present while invisible.
The heatmap peak is at the center of the containing pixel. It can
differ from the continuous position by up to half a pixel on each axis.
The heatmap channels are start, end, minimum, and maximum.

## Train with padded targets

Install the `torch` extra. Describe the targets in a loader definition, then
build a PyTorch loader of one split in one call.

```python
from synth_plot import Dataset, Loading, load_config

config = load_config("plots.toml")
charts = Dataset.online(config, 64, split="train")  # or Dataset.offline("data/train")
loading = Loading.load(
    table={
        "fields": ["centerline", "boxes"],
        "geometry": {"mode": "letterbox", "size": {"width": 512, "height": 512}},
        "options": {"centerline": {"strides": [1, 8]}},
    }
)


def train() -> None:
    loader = loading.loader(charts, batch_size=8, workers=4)
    for epoch in range(10):
        loader.set_epoch(epoch)
        for batch in loader:
            images = batch.image.float() / 255  # N × 3 × H × W
            line = batch.fields["centerline"][8]  # stride 8: .target, .valid
            boxes = batch.fields["boxes"]  # .boxes, .labels, .present


if __name__ == "__main__":
    train()
```

Workers start in fresh processes on macOS, which import the script again,
so start the loop under `if __name__ == "__main__":`.

`Loading.loader` returns a `Loader`, a `DataLoader` subclass that yields one
`Batch` per step. The dataset's `split` selects the fields and the geometry.

- Only the `train` split shuffles. Other splits keep index order and use the
  first geometry size, unless `[splits.<name>.geometry]` sets their sizes.
- Call `loader.set_epoch(epoch)` before each pass. It sets the epoch of the
  order and of the size draws.
- `seed` seeds the order and the size draws. It defaults to
  `dataset.identity`. A generator and the archive written from it have
  different identities, so by default they order and size their batches
  differently. Their charts and targets are identical. Pass the same `seed`
  to batch them alike.
- The loader reads `rank` and `world_size` from `torch.distributed` when it
  is initialized, and uses 0 and 1 otherwise. Pass either to override it.
- With `workers > 0`, the workers persist across epochs. Use
  `multiprocessing_context="spawn"` to start them in fresh processes.
- `pin_memory` defaults to `torch.cuda.is_available()`.
- `drop_last=True` drops, in training, the charts that do not divide across
  the replicas and the batches with fewer than `batch_size` charts. With
  `choose = "aspect"` and several geometry sizes, charts form batches by
  aspect group first. Then it drops each group's partial batch and the
  batches that do not divide across the replicas. With one size, the ordinary
  replica order applies. Without it, the partial batches stay, and training
  repeats the first batches so that every replica gets the same count. An
  evaluation split raises `ValueError`, because it loads each chart once.
- `loader.describe()` returns the run identity to log: `loading`, the
  definition's fingerprint; `dataset`, the dataset's identity; `split`;
  `count`, the number of charts; and `synth_plot`, the package version.

`Loading.options` and `Loading.splits` are read-only after construction.
Editing an entry of either raises `TypeError`, and reassigning the attribute
raises `AttributeError`, because the definition is frozen. Load a new
definition to change them.
A `Loading` holds dicts, so it is unhashable. Do not use it as a cache or
dict key. Use `loading.fingerprint()` instead.

### Geometry modes

`geometry.mode` places each chart in its output size. Every mode pads the
batch canvas to `pad_multiple` with `fill`.

| `mode` | Placement | Reads `size` | Reads `align` |
| --- | --- | --- | --- |
| `none` (default) | Keeps the chart at its own size. | No | No |
| `resize` | Stretches the chart to the size. | Yes | No |
| `letterbox` | Fits the chart inside the size and fills the borders with `fill`. | Yes | Yes |
| `shorter_side` | Scales the shorter side to the size's shorter side, unless the longer side would exceed the size's longer side. The output is the scaled chart. | Yes | No |

`none` ignores `size` and `align` without a warning, so every chart keeps its
own size. `choose` does not change that placement, but the loader still groups
batches by aspect ratio when `choose = "aspect"` and the geometry lists several
sizes. List one size to avoid the grouping.

### Output sizes

With several geometry sizes, `geometry.choose` sets how charts get them. The
loader draws only from the split's own sizes, `loading.split_geometry(split)`.

| `choose` | Behavior |
| --- | --- |
| `batch` (default) | One size per batch, drawn from the seed, epoch, rank, and batch number. The same seed and epoch repeat the sizes. |
| `chart` | Each chart keeps one size, drawn from its sample ID. Batches mix sizes and pad to the largest. |
| `aspect` | Each chart joins the size whose aspect ratio is closest to its own. Batches form within each group, in epoch order. In training, the replicas take the batches in turn, so they get equal batch counts. |

`aspect` needs every chart's source size before it prepares any chart. The
loader reads them once, on the first pass or `len(loader)`. A generator
resolves each chart's spec without rendering it. An archive reads each chart
once, and a spec-only archive renders each chart once. A dataset `transform`
that resizes charts is not seen.

### Targets

The loader derives every field from the stored chart geometry and never
reads a stored target map. It checks each chart first. A missing input
raises an error that names the field, the missing data, and the profile
setting that stores it.

| Target | Stored in a chart | Derived by the loader |
| --- | --- | --- |
| Ink maps: `binary`, `semantic`, `instance`, `panoptic`, `amodal`, `multilabel`, `visible_multilabel`, `coverage`, `visible_coverage`, `occluded_coverage`, `soft`, `ambiguous` | `sample.maps`, when the profile requests them | From `coverage` and `visible_coverage` (`profile.masks = true`), at any stride |
| Path maps: `centerline`, `distance`, `offset`, `tangent`, `field_instance`, `affinity`, `landmark_heatmap` | `sample.maps`, when the profile requests them | From the series paths (`profile.fields` or `profile.points`), at any stride |
| `keypoints` | `sample.landmarks` | From the series paths, with no raster |
| `points` | Observations in `instances` | From the series paths |
| `boxes` | `sample.anatomy` | From the anatomy (`profile.anatomy = true`) |
| `plot_box`, `coordinates` | `sample.coordinates` | From the chart coordinates |
| `series_present` | No | In every split that loads fields. The slot count comes from `coverage`, else the series paths, else the curve provenance that every chart stores, so an anatomy-only chart loads `boxes` and `plot_box` |
| `geometric_coverage`, `unclipped`, `landmark` | `sample.maps`, when the profile requests them | Not yet. Use `keypoints` or `landmark_heatmap` for landmarks |
| The `legend` field: legend entries with their line-sample boxes and series slots | Not yet | Not yet. The `legend` box class is in `boxes` |

Requesting a field that the loader cannot derive raises an error that lists
the supported fields. The box class `legend_sample` is in the vocabulary,
but charts do not store a legend line-sample box yet, so it yields no boxes.

### Coordinate options

The record fields `keypoints`, `points`, `boxes`, and `plot_box` take
coordinate options under `[options.<name>]`.

| Frame | Meaning |
| --- | --- |
| `pixels` | Output image pixels, with the origin at the top left. |
| `source_pixels` | Pixels of the source chart, before placement. |
| `image` | Normalized by the chart's own region in the output, without letterbox borders or batch padding. With `edges`, the region's edges are the endpoints. With `centers`, it counts the source chart's pixel centers: the centers of its first and last pixels, mapped into the output, are the endpoints. The endpoints are 0 and 1 for `range = "unit"` and -1 and 1 for `range = "signed"`. |
| `canvas` | Normalized by the padded batch canvas. It depends on the other charts in the batch. |
| `plot_area` | 0 to 1 over the axes box, with the origin at the bottom left and y up. |
| `centered` | -0.5 to 0.5 around the center of the axes box, with y up. |
| `data` | Data units. Points and keypoints only. |

- `range`: `unit` for 0 to 1, or `signed` for -1 to 1. In the `centered`
  frame, `unit` is -0.5 to 0.5. Only the normalized frames `image`, `canvas`,
  `plot_area`, and `centered` take `signed`.
- `pixel`: `edges` counts from pixel edges. The top-left pixel center is at
  0.5 pixels, and a normalized frame spans the image from edge to edge.
  `centers` counts from pixel centers. The top-left pixel center is at 0,
  and a normalized frame spans from the first to the last pixel center, as
  `grid_sample` does with `align_corners=True`. Only `pixels`,
  `source_pixels`, `image`, and `canvas` take `centers`.
- `format` (`boxes` and `plot_box`) sets the four values of a box. Each axis
  is ordered in the selected frame first, so a lower value comes before an
  upper value on both axes.

  | `format` | Values |
  | --- | --- |
  | `xyxy` | Lower x, lower y, upper x, upper y |
  | `xywh` | Lower x, lower y, width, height |
  | `cxcywh` | Center x, center y, width, height |

  The lower-valued corner is the top left in the `pixels`, `source_pixels`,
  `image`, and `canvas` frames, where y grows downward. In `plot_area` and
  `centered`, y grows upward, so it is the bottom left.
- `boxes` also takes `classes`, an ordered subset of the class vocabulary
  whose positions are the labels, and `clip`, which clips boxes to the
  placed chart. `points` also takes `count`, `links`, and `source`.

```python
loading = Loading.load(
    table={
        "fields": ["boxes", "points"],
        "options": {
            "boxes": {"format": "cxcywh", "frame": "image"},
            "points": {"frame": "canvas", "pixel": "centers"},
        },
    }
)
```

### Batches

The batch canvas is the largest chart, rounded up to a common multiple of
`geometry.pad_multiple` and the largest requested stride. Each chart sits at
the top left. Padding goes on the bottom and right, takes the `fill` color,
and is never supervised. `batch.valid` marks the pixels that show a chart.
`batch.transform` holds each placement, and `batch.source` holds the split,
index, and `sample_id` that reload a chart. `batch.fields` holds only the
fields that the split loads, then `series_present`, and a missing field
raises a `KeyError` that names the split. A `predict` batch has no
fields. Use `batch.to(device)` to move every tensor.

The record coordinates (`keypoints`, `points`, `boxes`, and `plot_box`) are
float64 in the collated batch. `batch.to(device, coordinates=...)` sets their
dtype:

- `coordinates=None`, the default, keeps their dtype: float64 after collation,
  or float32 on MPS, which has no float64.
- A floating dtype such as `torch.float32` casts the keypoints, points, boxes,
  and `plot_box` by field kind, not by their current dtype. A batch cast to
  float32 casts back to float64 with `coordinates=torch.float64`.
- `torch.float64` for an MPS device raises `ValueError` before any tensor
  moves.

Float32 keeps about 1e-4 px at 1024 px. Images, masks, dense fields, labels,
and the other integer tensors keep their dtypes. Check coordinates against the
source on the float64 host batch.

Select from a batch without copying. `batch[i]` is chart `i` with the same
field access and no leading `N` axis, and `batch[a:b]` keeps the axis, like
tensor slicing. Both are views of the batch tensors, also on a device. A chart
keeps the padded canvas size, and `chart.unpadded()` crops its images and each
dense stride to the chart's own `ceil(h / s) × ceil(w / s)` cells. Records are
not cropped, so keypoints, points, and boxes in the `canvas` frame stay
relative to the batch canvas. `chart.source` gives the split, index, and
`sample_id` that reload the chart, and `chart.fields` raises the same
`KeyError` for a missing field.

```python
loading = Loading.load(
    table={
        "fields": ["amodal", "points", "keypoints"],
        "options": {"amodal": {"strides": [8]}},
    }
)
batch = next(iter(loading.loader(charts, batch_size=4)))
stride = 8
chart = batch[2].unpadded()
for series in chart.series:  # present series, in slot order
    series.slot  # index into every per-series array
    series.fields["amodal"][stride].target  # ceil(h / 8) × ceil(w / 8) cells
    series.fields["points"]  # .points, .valid, .links
    series.keypoints  # this series' keypoints, or None without `keypoints`
```

Slot `s` holds series id `s + 1` in every per-series field, and in `instance`
series `s` has value `s + 1` with background 0. A series missing from a
chart, such as one a dataset transform removed, keeps its slot with
`series_present` false and zero, unsupervised rows. Padded slots have
`series_present` false. Padded box labels, series, and keypoint kinds are
`-1`, so use the `present` and `valid` masks, not the fill value. A Hungarian
loss reads the batched arrays with `series_present`. The series view is for
inspection and custom losses. Its `fields` are views, but `series.keypoints`
is a gathered copy, because a boolean selection cannot be a view.

| Field | Layout |
| --- | --- |
| `image` | `N × 3 × H × W`, uint8 |
| `valid` | `N × H × W`, bool |
| Scalar maps at stride `s` | `N × h × w`, with `h = ceil(H / s)` and `w = ceil(W / s)` |
| `offset`, `tangent`, and `affinity` | `N × h × w × C` |
| Per-series maps | `N × S × h × w` |
| `landmark_heatmap` | `N × S × 4 × h × w` |
| `series_present` | `N × S`, bool |
| `keypoints` | `keypoints` `N × K × 2`, with `present`, `visible`, `series`, and `kind` |
| `points` | `points` `N × S × P × 2`, `valid` `N × S × P`, and `links` `N × S × (P − 1)` |
| `boxes` | `boxes` `N × B × 4`, with `labels`, `present`, `in_frame`, and `series` |
| `plot_box` | `N × 4` |
| `coordinates` | One `Coordinates` per chart, in output pixels |

A dense field is a `FieldTensor` with three members: `target`, a bool
`valid` of the same shape, and `stride`. The `strides` option decides how
the field appears in `batch.fields`, by its type and not its length:

- An integer, the packaged default of 1, gives one level.
  `batch.fields["binary"]` is a `FieldTensor`. A field at stride `s` has
  `ceil(H / s) × ceil(W / s)` cells, so stride 1 has one cell per image pixel.
- An array, even of one entry, such as `strides = [1, 8]`, gives one level per
  stride. `batch.fields["centerline"][8]` is a `FieldTensor`, in a table keyed
  by stride in the array's order. A table key always equals its value's
  `stride`.

Select the supervised entries with boolean indexing before reducing a loss, as
in `loss(logits[line.valid], line.target[line.valid].float())`.
Boolean maps stay bool, labels become int64, and continuous maps become
float32. Unsupervised and padded entries contain zero in a batch. A prepared
`Item` keeps `+inf` in `distance` beyond its radius, and the batch holds zero
there instead, so a loss that ignores `valid` reads zero, not infinity.
Slot `s` holds series ID `s + 1` in every per-series field. The series axis
pads to the most series in the batch, and the extra slots are unsupervised.

Use `batch.mask_instance_valid[field][stride]` for per-series mask eligibility.
Each flag is true when the series is present and the chart has image support.
A valid empty mask has a true flag. For Dice loss, pass the flags as
`instance_valid` and the field's `valid` mask as `valid` to
`synth_plot.losses.soft_dice_loss`. Pass probabilities with shape
`(N, S, h, w)`. Use a singleton series axis for a batch with one mask per chart.

Record coordinates are in each field's frame and format, and `batch.to`
converts their dtype for the model. Padded records have `present` or `valid` set to false, zero
coordinates, and -1 in `labels`, `series`, and `kind`. Use `present` and
`valid` to find padding: a real box outside any series also has series -1.
`links` is `N × S × 0` when `options.points.links` is false.

### Box formats and deltas

`synth_plot.torch.convert_boxes(boxes, source, target, *, reference=None)`
converts boxes in model code and losses. `xyxy`, `xywh`, and `cxcywh` are the
layouts of the `format` option. The shared Array API converter works on the
last axis. It keeps the device and gradients. Floating-point inputs with the
same dtype keep that dtype. Integer coordinates can promote to floating point
when the conversion uses division.

`dxdydwdh` encodes a box `g` against a reference box `p`, both as center and
size: `dx = (gx - px) / pw`, `dy = (gy - py) / ph`, `dw = log(gw / pw)`, and
`dh = log(gh / ph)`. Give `reference` in the other side's format, exactly when
one side is `dxdydwdh`. It broadcasts against `boxes`, and its width and height
must be positive. A missing or needless reference, or `dxdydwdh` on both
sides, raises `ValueError`.

```python
from synth_plot import Loading
from synth_plot.torch import convert_boxes

loading = Loading.load(
    table={
        "fields": ["boxes"],
        "options": {"boxes": {"format": "cxcywh", "frame": "pixels"}},
    }
)
batch = next(iter(loading.loader(charts, batch_size=8)))
boxes = batch.fields["boxes"]  # N × B × 4, output pixels: cx, cy, w, h
# A model's reference boxes belong here. This illustrative stand-in adds 4 to
# both center coordinates and both sizes of the truth, in the `cxcywh` layout.
predicted = boxes.boxes + 4.0  # N × B × 4, output pixels, with w and h above 0
usable = boxes.present & boxes.in_frame  # N × B bool, true for boxes to use
truth = boxes.boxes[usable]
deltas = convert_boxes(truth, "cxcywh", "dxdydwdh", reference=predicted[usable])
```

Select the boxes with `present` and `in_frame`, not by width. A padded box has
zero width and height. A box that the placement clips away has no area, so its
`dw` or `dh` would be `-inf`, but it can keep a positive width when its height
is zero, and with `clip = false` an out-of-frame box keeps its stored size. The
reference boxes must have a positive width and height, or `convert_boxes`
raises. The reference is usually a prediction, so make the deltas in the loss.

### Custom loops

The parts of the loader stay public, so you can wire them yourself. Here
`charts` is a `Dataset` and `loading` a `Loading`.

```python
from torch.utils.data import DataLoader

from synth_plot.loading import Prepared
from synth_plot.torch import Collate, EpochSampler, SizedBatchSampler

split = charts.split
prepared = Prepared(loading, charts, split)
order = EpochSampler(prepared, seed="run-1", training=split == "train")
batches = SizedBatchSampler(
    order,
    batch_size=8,
    loading=loading,
    split=split,
    seed="run-1",
    drop_last=False,
    source_size=charts.source_size,  # read only by choose = "aspect"
)
loader = DataLoader(prepared, batch_sampler=batches, collate_fn=Collate(loading, split))
```

- `Prepared(loading, dataset, split)` is a map-style dataset of prepared
  items. Its key is a chart index, or an `(index, size_index)` pair.
- `SizedBatchSampler` yields one list of keys per batch, such as
  `[(4, 1), (5, 1)]`. Each key is a chart index and a `size_index`, an index
  into `loading.split_geometry(split).size`. A `size_index` of None lets the
  chart draw its own size. The key goes straight to `Prepared`:
  `prepared[(4, 1)]` is chart 4 at size 1.
- `source_size(index)` takes a chart index and returns its `(width, height)` in
  pixels, before any dataset transform. `Dataset.source_size` does so for a
  generator without rendering the chart. Only `choose = "aspect"` with several
  sizes needs it.
- `Collate(loading, split)` pads the items into a `Batch`. Each item keeps the
  fingerprint of the definition that prepared it in
  `item.definition_fingerprint`, and `Collate` rejects an item from another
  definition, naming the chart. The collator's own definition gives the
  strides.
- `EpochSampler` orders the charts of each epoch across replicas.
  `build_loader` in `synth_plot.torch.loader` wires all of these as
  `Loading.loader` does.

`EpochSampler` pads the shuffled training order by repeating its prefix
across ranks, so every training rank gets the same number of samples. Set
`drop_last=True` on the sampler to drop the remainder instead.
Use the same loader batch size and loader drop setting on each rank.
Set `training=False` for evaluation. Each sample belongs to one rank.
The evaluation ranks can have different batch counts.
`EpochSampler(training=False, drop_last=True)` raises `ValueError`, because
evaluation includes each sample exactly once.

## Replay and evaluate

- Resolve a spec with `Generator.spec(index)`. Replay it with `make_sample(spec)`.
  Match package version, locked dependencies, and platform for exact pixels.
- Run `synth-plot sample --index 7 --out output` to save a spec and bundle.
  Run `synth-plot schema` to see the current wire format.
- Run `synth-plot evaluate --count 2 --out metrics.json` for a small
  robustness check. Install the `metrics` extra for structural similarity
  and exact assignment. Robustness protocol 2 uses shared stochastic
  draws for matching steps. Order and interaction estimates use sample IDs
  that are eligible in every condition used by that estimate.
- Read `view.metadata["warp"]` as the affine mapping from the chart named by
  `base_sample_id` to the view. A composed view records the combined
  geometry. `warp["source"]` is the width and height of the first chart in
  the chain, and warping a warped chart composes the two warps.
  `warp["steps"]` lists each step's affine and output size.
  - `antialias=True` averages floating maps and resizes the image with a
    filter that keeps thin lines. It needs whole-pixel offsets, positive
    scales, and a source size times each scale within 1e-6 of a whole number
    of at least one pixel, which it rounds to, and raises `ValueError`
    otherwise.
  - A step records `"antialias": true` when its image was resized with the
    antialiased filter. A step without the flag was sampled bilinearly. The
    flag also enters the warped `sample_id`, because changing the sampler can
    change pixels.
  - Call `valid_region(view)` for the pixels that show the chart at full
    weight. It resamples a plane of ones through the steps with the sampler
    the image used at each step. A pixel is valid when its replayed chart
    weight is at least 1 - 1e-6, so a fill contribution below one millionth is
    ignored, and a crop followed by a pad back marks only the kept pixels.
  - Pass a `profile` to change how a warp rebuilds its existing maps. Pass
    `maps=` to carry over only some maps.

  A warp maps the anatomy, landmark, and relationship geometry that
  synth-plot writes. It copies other metadata unchanged. After a warp,
  `ink_overlap` pixel counts are area estimates, and crossing and touching
  locations outside the view are dropped.
- Pass `series_matches=[(true_id, predicted_id)]` to `evaluate_sample`
  for localization comparisons without amodal masks. Use one-based series IDs.
  Without `series_matches`, and without amodal masks in both samples, series
  pair by shared ID only when both samples carry the same
  `metadata["sample_id"]`. Otherwise `points/mean_distance_px` and
  `landmarks/mean_distance_px` are `None`.
- Use `manifest plan` to check subset capacity. Use `manifest build` to
  freeze the selection and `manifest verify --regenerate` to compare it
  with regenerated samples. Pass the original configuration. Use the package
  that wrote older manifests and releases, or generate them again with the
  current package.

### Reduce metric scores

The direct metrics score one chart. Pass `batch_axis=0` for stacked charts or
for one entry per chart.

| Option | Values |
| --- | --- |
| `batch_reduction` | `"mean"`, the default, averages the chart scores. `"combine_then_score"` merges the chart statistics first. `"batchmean"` and `"instance_mean"` divide the sum of the independent terms by the chart or term count. `"none"` returns the chart scores. |
| `label_average` | `"macro"`, the default, gives each defined label equal weight. `"micro"` merges the labels before scoring. `"weighted"` uses the eligible truth counts. `None` returns the label scores. |

A score without evidence is `None`. Each decorated metric has a `reducer` and
a `contributions` method. `contributions` returns the statistics of one chart.
Pass a list of them to `reducer.reduce` to reduce charts yourself.

### Score loader predictions

Use direct metrics for one chart. The mask intersection over union (IoU)
is 0.5, and the point-set Chamfer distance is 1 pixel.

```python
import numpy as np
from synth_plot.eval.metrics import mask_iou_score, chamfer_distance

assert mask_iou_score(np.array([[1, 1]]), np.array([[1, 0]])) == 0.5
assert chamfer_distance(np.array([[0.0, 0.0]]), np.array([[0.0, 1.0]])) == 1
```

Use `Evaluator` for loader predictions. This example uses the target as a
prediction to demonstrate the interface. A model supplies predictions in
normal use. A reference ceiling measures the result of recovering curves
from the target grid. Inspect the failure reasons when a ceiling is unavailable.

```python
from synth_plot.config import load_config
from synth_plot.loading import Loading
from synth_plot.eval import ChartPrediction, DensePrediction, Evaluator

config = load_config(
    settings=(
        'seed="task-n"',
        "space.sizes=[[128,96]]",
        "space.quality=[]",
        "space.instances=[1,1]",
    )
)
source = config.generator()[0]
definition = Loading.load(
    table={
        "fields": ["coverage"],
        "options": {"coverage": {"strides": [1, 8]}},
    }
)
item = definition.prepare(source, split="train", index=0)
levels = item.maps["coverage"]
predictions = {
    stride: DensePrediction(
        field.target,
        item.transform.warp.size,
        item.series_present,
        stride,
        layout="spatial_last",
    )
    for stride, field in levels.items()
}
evaluator = Evaluator(definition, source=[source], seed="task-n", keep_instances=True)
evaluator.update(item, ChartPrediction(item.source, {"coverage": predictions}))
report = evaluator.report()
chart = report.charts[0]
print(chart.scores["coverage@1/iou"])
for reference in chart.references:
    print(reference.stride, reference.ceiling, reference.ceiling_failures)
summary = report.summaries[0].metrics["coverage@1/iou"]
print(summary.value, summary.interval, summary.count)
print(
    [
        (row.chart, row.truth_id, row.prediction_id, row.status)
        for row in report.instances
    ]
)
```

The interval is a seeded 95% bootstrap over charts. One chart gives a
single-point interval. Use more independent charts for an assessment.
Set `combined_metrics` at construction to pool selected contributions.
Use `InstanceLossBatch` from `synth_plot.eval` for supplied training matches.
Registered evaluation losses use the raw predictions. The report distinguishes
training and evaluation loss names.

### Loss recipes

Use `torch.nn.functional.binary_cross_entropy_with_logits` with binary
targets and `cross_entropy` with integer class IDs. Request
`reduction="none"` and select terms with `field.valid` before averaging.
Use `smooth_l1_loss` on predicted and target coordinates in a common frame.
For focal loss, compute the unweighted cross-entropy per entry. Compute
`p_t = exp(-cross_entropy)`, then multiply each valid term by
`(1 - p_t) ** gamma` before reduction. Choose `gamma` in model code.

Use `synth_plot.losses.soft_dice_loss` for probabilities and
`generalized_box_iou_loss` for aligned boxes. Set objective weights in
model code.

For point sets, wrap a pairwise Smooth L1 cost with Chamfer. The function
keeps the hard minimum and gradients on the input device.

```python
import torch
import torch.nn.functional as F
from synth_plot.utils.geometry import chamfer


def pairwise_smooth_l1(a, b, *, beta=1.0):
    delta = a[:, None, :] - b[None, :, :]
    return F.smooth_l1_loss(
        delta, torch.zeros_like(delta), reduction="none", beta=beta
    ).sum(-1)


truth_points = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
predicted_points = (truth_points + 0.5).requires_grad_()
point_loss = chamfer(pairwise_smooth_l1)(truth_points, predicted_points, beta=1.0)
point_loss.backward()
```

### Migration

Rename `field.supervised` to `field.valid`. `batch.valid` still marks image
support. Dense evaluator keys use `target@stride/metric`. Geometry keys use
`target/metric`. The `synth-plot evaluate` command keeps its name.

| Earlier report key | Current report key |
| --- | --- |
| `instance_precision` | `instances/precision` |
| `instance_recall` | `instances/recall` |
| `mask_iou` | `instances/matched_iou` |
| `foreground_iou` | `binary/iou` |
| `centerline_iou` | `centerline/tolerance_f1` |
| `curve_error_px` | `points/mean_distance_px` |
| `landmark_error_px` | `landmarks/mean_distance_px` |
| `axis_error_px` | `axes/projection_error_px` |
| `conditions[name]["relative_score"]` | `conditions[name]["mean_score_ratio"]` |
| `conditions[name]["paired_confidence_interval"]` | `conditions[name]["mean_delta_interval_95"]` |

Centerline tolerance F1 uses a 2 source-pixel default. The robustness ratio
is the mean of eligible view-to-base ratios. Its interval estimates the mean
paired score difference.

### Local fonts

Register a font in the configuration that selects it.

```toml
[space.drawing]
fonts = ["workspace-serif"]
font_files = { workspace-serif = "ExampleSerif.otf" }
```

Resolve the path from the defining config file. Pass the matching file with
`font_assets` to `make_sample` or `Dataset.offline`. For CLI audit, supply
the registry with `synth-plot audit ARCHIVE --config fonts.toml`.

### Release checks

Run these commands from the synth-plot repository root. The preparation
command uses the `uv.lock` file in that directory.

```sh
uv run --locked synth-plot release-prep --out candidate --subset test/id --limit 1
uv run --locked synth-plot fetch candidate --out downloaded
uv run --locked synth-plot rebuild --key downloaded/rebuild-key.json \
  --config downloaded/config.json --reference downloaded/manifest.json \
  --subset test/id --limit 1 --out rebuilt.json
```

Use the same subset and limit for preparation and rebuild.
Run `uv lock --check` in the matching checkout to verify the lock against
its project metadata. Release verification checks uv lock format 1, the
optional revision, the Python constraint, and the package version in the rebuild key.
Use the original font files for custom-font rebuilds.

For training examples, see the [PyTorch notebook](../notebooks/05-pytorch-training.ipynb).
For project checks, see [Contributing](../CONTRIBUTING.md).
