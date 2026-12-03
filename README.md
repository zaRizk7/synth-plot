# synth-plot

Generate scientific line charts and training targets for point cloud regression,
segmentation, and chart understanding. Use the same sample index to generate a
chart online or read it from an offline archive.

## Start

Use Python 3.12 or later. In the repository checkout, run `uv sync --locked`
to install the base environment for the Python examples and notebooks. Run
the examples with `uv run --locked python` from that checkout.

To install from Git, activate a Python 3.12 or later virtual environment.
Install this revision of the public repository.

```sh
uv pip install "git+https://github.com/zaRizk7/synth-plot.git@98b906cc737327a5811faf64d976a9b03adec44e"
synth-plot --help
```

To add synth-plot to another uv project, run these commands from that project.

```sh
uv add "synth-plot @ git+https://github.com/zaRizk7/synth-plot.git@98b906cc737327a5811faf64d976a9b03adec44e"
uv run --locked synth-plot --help
```

Both examples pin the same commit. To use a different revision, replace the
commit ID after `@`.

See [uv package installation](https://docs.astral.sh/uv/pip/packages/) and
[uv Git dependencies](https://docs.astral.sh/uv/concepts/projects/dependencies/#git).

To build and try the command-line tool from a wheel, run `uv build --wheel --no-sources`
in the checkout. Create a separate virtual environment and install the
built `.whl` file with `uv pip install <wheel-file>`. Use the path of the
wheel printed by the build. Run `synth-plot --help` in that environment.

Follow the [Jupyter notebook curriculum](notebooks/README.md) for runnable lessons
from first samples through replay, evaluation, and PyTorch training.
See the [contribution guide](CONTRIBUTING.md) to fork the project, extend it,
or submit a change.

```python
from synth_plot import Dataset, Generator, Profile

source = Generator("experiment-1", split="train", profile=Profile(fields=False))
dataset = Dataset.online(source, count=10_000)
sample = dataset[42]

image = sample.image
paths = [item.path_image for item in sample.instances]
instance_mask = sample.maps["instance"]
```

Run these commands to write and check an offline archive.

```sh
uv run --locked synth-plot generate data/train --seed experiment-1 --count 100
uv run --locked synth-plot audit data/train
```

Open the generated directory with `Dataset.offline("data/train")`. This path
points to the directory that contains `manifest.json` and the sample files.
`Dataset.offline()` uses that manifest to find images and targets. Use a
separate loader for loose images or folders arranged by class.

Pass a callable as the `transform` argument to either dataset constructor.
The callable receives a `Sample`. Apply each geometric change to the image, points, masks, and
coordinate transform together. Use a callable that worker processes can import
if the data loader starts new processes. Put calls to `write_dataset` that start
workers under an `if __name__ == "__main__":` guard in Python scripts.

Use the same configuration and an equal or larger count to resume a write.
For a named evaluation subset, resume also requires the same reservation
policy. Write a new archive when that policy changes. Generate a new archive
if its sample specification uses a different layout or render version.
The writer checks completed bundles and repairs corrupt bundles. Each bundle
has a lossless Portable Network Graphics (PNG) image, compressed NumPy arrays,
and JSON metadata. The writer publishes the manifest after it completes the
requested range. The image in the bundle includes any sampled blur, noise, or
Joint Photographic Experts Group (JPEG) compression.

Use `generate --format shard --shard-size 64` to write indexed tar
shards. Each entry has PNG pixels and a typed MessagePack record. The
reader derives distance, tangent, and mask targets on first access when
the record contains their base fields. The indexed record preserves
float and integer values. It packs Boolean fields as bits. It can store
8-bit raster coverage or lossless differences from base coverage. Use `--format spec` to store only the
resolved specification and profile. A spec archive requires the recorded
renderer environment. Open all archive formats with `Dataset.offline`.

## Configure a finite dataset

Use a checkout that includes finite dataset support. In its repository root,
run `uv sync --locked` and activate the environment with
`source .venv/bin/activate`. The pinned Git revision predates this feature.

Add a `[dataset]` table to a configuration overlay to set the dataset size.
The same configuration and seed assign the same labels to each index.

```toml
seed = "example"

[dataset]
count = 7

[[dataset.quotas]]
name = "instances"
weights = { "1" = 1, "2" = 1 }
```

Run `synth-plot generate OUTPUT --config dataset.toml`. The command uses the
config seed and count when you omit the corresponding options. Use
`--seed` to override the seed. To change the total, use
`--set dataset.count=VALUE`. An explicit `--count` must agree with the
effective count. A different count requires a new archive directory.

Use `load_config("dataset.toml").generator()` from `synth_plot.config` in
Python. Call `generator.assignment(index)` to read the quota labels, or
`generator[index]` to get a chart and its targets. The index starts at zero
and must be less than the configured count. Use `Dataset.online(generator)`
for a finite view. Pass the generator and output directory to
`synth_plot.storage.write_dataset` to write a ZIP archive with the configured
count.

List quotas in dependency order. A quota distributes its eligible indices
in proportion to its positive integer weights. It rounds down each share,
then assigns the remaining places in order of largest fractional remainder.
It breaks ties by label in ascending order. Each quota uses a separate
seeded shuffle. A `when` table can restrict eligibility to labels from
earlier quotas. Each condition maps a quota name to an array of allowed
labels. Use the empty string to match an index without that label.

Set `fraction` to assign only a share of the dataset or of the indices
that match `basis`. The resulting count rounds to the nearest integer,
with ties rounded up. The `when` table still controls eligibility.
Generation rejects a quota that needs more indices than are eligible.
The `instances` quota sets the number of curves. Its labels must be integer
strings within `space.instances`. It cannot share control of this selector
with a configured choice or draw. Other choices and draws can use the
assigned count as a condition. A crossing or overlap scene requires at
least two curves. Use named evaluation subsets with the split configuration.

Add weighted presets to vary the sampling space. This example adds two
presets to the dataset above.

```toml
[dataset.presets.compact]
weight = 3

[dataset.presets.compact.space]
sizes = [[320, 240]]

[dataset.presets.wide]
weight = 1
path = "wide.toml"

[[dataset.appearance]]
width_pt = [1.0, 2.0]
alpha = [0.8, 1.0]

[[dataset.appearance]]
when = { preset = ["wide"], instances = ["2"] }
style_weights = { "-" = 2, "--" = 1 }
markers = ["o", "x"]
marker_styles = ["-"]
marker_probability = 0.25
blur_px = [0.4, 0.8]
```

Give each preset a positive integer weight. The generator selects one preset
per index from an independent stream. Read its name in the `preset` label
from `generator.assignment(index)`. Reserve that name for preset selection.

Define a preset inline with `space`, in a separate file with `path`, or
with both. The file must contain one `[space]` table. Resolve a relative
path from the directory of the overlay that defines it. Resolve a path
set with `--set` from the current directory. Apply the selected preset over
the effective split. Apply the inline settings after the preset file.
Use `replace = true` at a preset space table or subtable to clear inherited
values at that point. Packaged defaults fill omitted settings. A preset
`joint` array replaces inherited choices. Put both arrays in the preset
if you want both forms.
Use the common or split drawing table to register fonts. Export includes
the preset content so that the exported config can load without the preset
file.

List appearance rules in increasing priority. A rule with no `when` table
applies to every index. Each field in a later matching rule replaces the
same field from an earlier rule. Set `width_pt` in points and `blur_px` in
image pixels. Sample one width and one opacity per chart when you set
`width_pt` and `alpha`. Stroke styles and marker draws use per-stroke streams.
Set `no_marker_probability` to suppress all markers with one chart-level
draw. Set `marker_styles` to limit marker draws to the listed line styles.

Set `palette` to choose colors from that list. Set `distinct_colors = true`
to select different colors for all curves. Set `distinct_pairs = true` to
select different style and marker pairs. This mode samples uniformly from
the available pairs and controls markers through that pool. Include
`"None"` in `markers` to allow a pair without a marker. A chart requires
enough colors and pairs for its curve count. Config validation checks the
pool before generation. It can sample a scene to check its realized count
and style when the pool cannot serve every possible scene.

### Measure overlap

Install the `metrics` extra to use measured overlap. Add named rules below
`dataset.overlap`. The generator uses the first rule whose `when` conditions
match the assignment. An index with one curve or no matching rule skips
measurement.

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

A rule accepts a chart when one band passes all of its bounds. Set
`score = [low, high]` for inclusive bounds on the mean nearby fraction.
Set `min_regions` or `max_regions` for the total number of intersection
regions. Set `min_regions_per_pair` for a lower bound on the total divided
by the number of possible curve pairs.

The measurement samples continuous native paths at intervals of at most
`step_px`. It marks pixel centers in the plot area within half the stroke
width of the sampled path, with a minimum radius of one pixel. It averages
the fraction of each curve footprint within `proximity_px` of any other
footprint. It counts 8-connected intersection regions for each pair.
Dashes, markers, color, opacity, foreground occlusion, and image effects
do not change the footprint. The footprint is a diagnostic measurement.

Set `attempts` from 1 through 64. The search uses separate curve streams
while preserving the first chart's layout and paint. A rule can optionally
steer placement with `placement.span`, which sets the response range of
each curve. Use `spacing` for center-to-center spacing, `center` for a
range of random offsets, and `second_offset` to replace the second
center before shuffling. Placement uses linear response-axis data units
and requires a space without holdout rules or provenance reservations.

Set `on_miss = "error"` to stop when no candidate passes. This is the
default. Use `"keep"` to retain the candidate with the smallest distance
to an allowed band. The loss adds the score distance and the largest
region shortfall multiplied by `region_penalty`. The first candidate
wins a tie. Empty footprints cannot pass. Generation fails if there is
no measurable candidate. Each native path has a limit of 100,000 sampled
points. The product of curve count and image pixel count has a limit of
8,000,000 per candidate.

Call `generator.dataset_result(index)` to inspect the selected spec,
assigned labels, rule name, measured score and regions, attempt count,
and zero-based selected attempt. Its status is `matched`, `miss`, or
`not_applicable`. The archive stores the selected spec for ordinary
replay. To repeat the measurement on that spec, use
`synth_plot.fields.overlap.measure_overlap(spec, config.dataset.overlap)`.

## Set up splits

Give every split its own `SplitSpace`. Reuse a space with different split names
for independent samples from the same distribution. Use `require` and
`exclude` to define out-of-distribution evaluation sets.

```python
from synth_plot import Generator, Holdout, SplitSpace

held_out = Holdout(styles=("plotly",), families=("chaotic",))
train = Generator(
    "experiment-1",
    "train",
    SplitSpace(exclude=(held_out,), provenance=(0, 8, 10)),
)
validation = Generator(
    "experiment-1",
    "validation",
    SplitSpace(exclude=(held_out,), provenance=(8, 9, 10)),
)
test = Generator(
    "experiment-1",
    "test",
    SplitSpace(require=(held_out,), provenance=(9, 10, 10)),
)
```

A rule matches when all its specified criteria match. The example holds out
charts that use the Plotly style and contain a chaotic function. Use a separate
rule for each criterion to exclude either criterion on its own. The sampler
checks all expression nodes, including nodes inside compositions. Composition
patterns use strings such as `sum(linear,peak)`. Each expression lists its
parameter names in schema order. Parameter ranges use
`(family, zero_based_parameter_index, minimum, maximum)`. Complexity is the
largest expression tree size in the chart, measured in nodes. The sampler
raises an error when it cannot satisfy the rules within the configured
attempt limit.

The provenance setting gives a lower bound, an exclusive upper bound, and
the total number of hash buckets. Use disjoint ranges with the same total
to isolate constituent expression trees across splits. The archive audit
checks scene and curve provenance across splits. It also reports duplicate
image content and duplicate observation geometry within or across archives.
The geometry hash uses observed points and connectivity at 12 decimal places.
The audit checks equality at this precision. Near-duplicate detection needs
a separate similarity metric.

Use `Choice` to set joint and conditional values. The sampler selects one
choice from each consecutive group with the same `when` condition.
`probability` is a relative weight in that group. Conditions can refer to the
initial `style`, `x_scale`, and `y_scale` values and to assignments from earlier
groups. Use `values` to assign any of those keys or `family`, `operator`,
`sampling`, `instances`, `observations`, `depth`, and `size`. Use strings for
all values. Write an image size as `"384x256"`. A family assignment sets the
first leaf in each expression. An operator assignment sets the root operator
when the expression has child nodes.

Pass TOML or JSON files with `--config` to configure generation from the
command line. Pass the option more than once to apply files in order.
Later files override earlier values. Tables merge and arrays are
replaced as a unit. Set `replace = true` in a table to discard earlier
overrides and common settings inherited by that table. Unspecified settings
use the packaged defaults.

Keep project settings in your workspace. Create the directory for the starter
file. The `config init` command writes a TOML file with instructions next to
the default values. Edit the file, validate it, and pass it to generation.
Both `config init` and `config export` refuse to overwrite a file.

```sh
mkdir -p /path/to/workspace/configs
synth-plot config init /path/to/workspace/configs/project.toml
synth-plot config validate --config /path/to/workspace/configs/project.toml
synth-plot generate /path/to/workspace/data --seed trial --count 1 --config /path/to/workspace/configs/project.toml
```

In Python, use `load_config(path)` from `synth_plot.config`. Pass more paths
to apply overlays in order. Each relative font path is relative to the
config file that declares it.

```toml
# common.toml
[space]
sizes = [[384, 256]]

[profile]
fields = false
```

```toml
# validation.toml
[splits.validation]
styles = ["bokeh"]
```

```sh
uv run --locked synth-plot generate data/validation --seed experiment-1 \
  --split validation --count 100 --config common.toml --config validation.toml
```

Use `synth-plot config show` to print the effective configuration.
Use `config export OUTPUT.json` to save it and `config validate` to verify it.
Add `--set space.drawing.dpi=72` after the file overlays to set a value for one
command. Use `[space.drawing]` for layout and stroke settings. Stroke widths
use points. Set `space.observation_domain` to the two endpoints in data units.

Use `space.distributions.parameters.<family>.<parameter>` to set the uniform
bounds for an expression parameter. Supply two finite numbers in increasing
order, or use equal bounds to fix a value. For example, use
`--set 'space.distributions.parameters.linear.slope_factor=[1.25,1.25]'`.
Use a positive peak width. Exponential rate bounds must keep evaluation
finite and exclude zero. Reciprocal pole bounds must lie outside the
normalized domain `[0, 1]`.
Use a chaotic rate in `(0, 4]` and an initial state in `(0, 1)`.
These settings affect future draws. Stored specs contain their sampled
parameters for replay.

Use the same loader from Python:

```python
from synth_plot.config import load_config

source = load_config("common.toml", "validation.toml").generator(
    seed="experiment-1", split="validation"
)
```

Existing JSON split definitions still work:

```json
{
  "splits": {
    "train": {
      "exclude": [{"styles": ["plotly"], "families": ["chaotic"]}],
      "provenance": [0, 8, 10]
    },
    "test": {
      "require": [{"styles": ["plotly"], "families": ["chaotic"]}],
      "provenance": [9, 10, 10]
    }
  },
  "profile": {"fields": false}
}
```

The root seed, split, subset, index, and node path select an independent
random stream. Appearance draws have separate streams from content draws.
A change to the style list preserves the sampled curves unless a configured
rule connects style and content.

Use `Generator.spec(index)` to resolve a specification. Use
`make_sample(spec, profile=profile)` to replay it. The sample ID is the hash of
the canonical MessagePack specification. Worker count, sample order, and
annotation profile preserve the ID and image. For exact reproduction, use
the same lock file, package version, renderer libraries, and platform.

Run `synth-plot sample --split train --index 7 --out output` to write
`spec.json` and a `sample.zip` bundle with the image and selected targets.
Run `synth-plot schema` to print the current specification schema.
Replay uses sample schema 0.8 and render semantics 0.6 for every chart.
The specification requires the `synth-plot/sample` format identifier.
The font reference is optional. Logit axes use the stable inverse transform.

Build a frozen evaluation manifest with `synth-plot manifest build OUTPUT.json`.
Use `--subset validation/id` or `--subset test/ood` to select namespaces.
Use `--limit 2` to check a two-chart prefix per namespace.
Use `manifest plan` to resolve the quota keys and check group capacity before
drawing the charts. Use `manifest verify PATH` to check the Merkle root.
Add `--regenerate` and the original configuration to compare each sample.
Use `manifest select SOURCE OUTPUT --subset test/id` to write a child manifest.
The Merkle root covers the selectors, the parent root for a selected
manifest, the annotation digest version, the effective configuration, and
the sample rows. Rebuild manifests and releases created with the previous
root format to verify them with this version. Release verification also
checks the decoded targets, including geometry retained for later views.

### Observation and quality settings

The default quality mix uses 30% low, 50% medium, and 20% high quality.
Each tier has its own size, resolution, and image effects. Set explicit
`space.sizes` to generate only charts with those dimensions.
Set `space.observation.shared_grid` to reuse the first series grid.
Use the `log` grid for positive domains and `jittered` for small
changes to regular spacing. Optional noise and outlier settings change the
plotted values. The latent values stay in the mathematics targets.
Use `scene_case` to generate a crossing, overlap, or narrow peak.
The structure holdouts include date axes, vertical time, sparklines,
inverted axes, and extreme aspect ratios. The evaluation distance uses
the closest row of a frozen 64-sample training reference.
Difficulty records tree size, normalized path length, and the count of
visible chart elements. Levels use a frozen prefix of training specs.

## Sample geometry and targets

The render pipeline uses Matplotlib's Anti-Grain Geometry (Agg) renderer.
It draws the chart, measures the chart geometry, and draws the line artists
again to collect coverage layers. The eight named framework presets approximate
Matplotlib, Seaborn, ggplot2, base R, MATLAB, Plotly, Altair, and Bokeh styles.
The `dark` preset adds a dark background.

| Field | Meaning |
| --- | --- |
| `image` | Height × width × 3. Eight-bit red, green, and blue channels. |
| `instances` | Ordered series. Each series has original observations, an observation presence array, interpolated path points, and pairs of path indices that identify connected points. |
| `coordinates` | Invertible mapping between data and image coordinates. Supports linear, base-10 logarithmic, exponential, symmetric logarithmic, and custom scales. Give a custom scale two or more increasing `(input, output)` knots. |
| `metadata` | Sample identity, provenance, chart elements, quantities and units, landmarks, relationships, and a scene graph. Chart elements include text, tick values, limits, legend entries, and bounding boxes. |
| `maps` | Raster masks and geometric fields aligned with the image pixel grid. |

Image coordinates use `(x, y)`. The top left pixel has its center at
`(0.5, 0.5)`. Bounding boxes use `[left, top, right, bottom]` in pixel-edge
coordinates. Use `sample.to_image()` and `sample.to_data()` with arrays of
shape `(N, 2)`. Use `sample.coordinates.to_plot_area()` for unit plot-area
coordinates from data. Each axis starts at its first displayed limit even
when that axis is reversed. The vertical plot coordinate increases upwards.
Use `from_plot_area()` to recover data and `to_centered()` to use the plot
center as the origin. Values outside the plot keep their coordinates.

`observations_data` includes the values of missing observations. Use
`observed` to select the points sent to the line artist. The ordered
`path_image` follows the rendered polyline center before clipping.
`path_data` gives its inverse transform. Paths have gaps at missing
observations and detected discontinuities. `edges` gives connectivity
across the path points. `clipped` marks points outside the axes or image.
`visibility` measures the transmittance of foreground artists at the point.
`visible` selects unclipped points with transmittance above 0.05. A visible
centerline point can be in a gap between dashes.

| Raster target | Meaning |
| --- | --- |
| `coverage`, `visible_coverage`, `occluded_coverage` | Instance × height × width. Stroke and marker opacity before and after occlusion, and the difference. |
| `geometric_coverage` | Isolated line and marker alpha with artist opacity set to one. |
| `soft` | Sum of visible series alpha. Request this field by name. |
| `amodal`, `multilabel`, `unclipped`, `visible_multilabel` | Per-instance Boolean support. Amodal and multilabel include overlap and retain axes clipping. Unclipped removes axes clipping within the canvas. |
| `binary`, `semantic`, `instance`, `panoptic` | Visible line segmentation. Zero is background. Semantic has one foreground class. Instance selects the frontmost series with nonzero visible coverage. Panoptic stores class 1 in the high 16 bits and the instance identifier in the low 16 bits. |
| `ambiguous`, `centerline` | Ambiguity marks pixels with ink from multiple series before occlusion. The per-instance centerline shows a solid one-pixel path without markers. |
| `distance`, `offset`, `tangent`, `field_instance`, `affinity` | Targets for the nearest segment with visible endpoints, or an isolated visible point, within `field_radius` pixels. Offset points from the pixel center to the projection. Tangent follows path order. `affinity_steps` sets the pixel offsets for comparing nonzero instance IDs. Distance is infinite outside the radius. |
| `landmark` | Per-instance visible landmark raster. Start, end, minimum, and maximum have bits 1, 2, 4, and 8. Metadata also gives the clipped or occluded landmark positions. |

These masks describe line strokes and markers. Error bars, uncertainty bands,
axes, grid lines, and text contribute to the chart image. Foreground legend,
annotation, and occlusion patches reduce line visibility. Image degradation
operates after annotation geometry is set. Set `space.sample_step` to 0.25
for a finer visibility grid. Target generation and spec replay reject paths
that would require more than two million resampled points per curve.
Increase `space.sample_step` if generation exceeds this limit.
`Profile` can omit points, anatomy, mathematics, masks, fields, or landmarks.
Use `Profile(targets=("distance", "coverage"))` to request named fields.
Set `tiers` to filter these fields by evidence tier. The output gives the
selected tiers in `field_tiers`. Request `landmark_heatmap` for four
channels per series. Its channels use the same landmark order as the raster.
Distance targets use projection onto eligible segments.

Treat the image and visible chart elements as observable. Treat path geometry
and maps as targets derived from the render. Treat overlap and occlusion as
sources of ambiguity. Treat hidden observations, sampled expressions,
parameters, derivatives, and provenance as privileged targets. The
`evidence` metadata lists examples of each category. Derivatives are central
finite differences in data units. A detected discontinuity gives a null
derivative. The scientific labels and units describe synthetic scenarios. The sampler
limits the response range on exponential axes to preserve numerical accuracy.

## Inspect charts and evaluate robustness

Run `synth-plot inspect ARCHIVE --out report.html` for a gallery with
path and axis overlays. Add `--style`, `--split`, `--difficulty`, or
`--reason` to filter the charts.

Run `uv sync --locked --extra metrics` in this checkout to enable structural
similarity (SSIM) and Hungarian instance matching. Run `synth-plot evaluate --out metrics.json`
to measure a 500-sample prefix of `test/id`. Use `--full` for a
1,000-sample prefix and `--count 2` for a small check. Add
`--interactions` to measure both orders of each severity-three pair.
Add `--scenarios` to measure capture scenarios and component attribution.
Use `view_pair` to apply ordered corruptions to an existing sample.

## Use PyTorch

Run `uv sync --locked --extra torch` to install the optional adapter. The
adapter pads each batch to its largest image and keeps variable-length
targets in sample order. Use `EpochSampler` to partition indices across
training processes. Set the epoch before each training pass. Use
`training=False` for fixed evaluation indices and `drop_last=True` for equal
partition lengths.

```python
from torch.utils.data import DataLoader
from synth_plot.torch import TorchDataset, collate

loader = DataLoader(TorchDataset(dataset), batch_size=8, collate_fn=collate)
batch = next(iter(loader))
images = batch.images.float() / 255
```

## Verify

Run `uv sync --locked` and `uv run --locked --no-sync poe verify core`.
Install the `all` extra and run `poe verify all` for the complete local
test suite, strict type checks and commit history checks. The workflow
uses the same gate for the core, metrics, and PyTorch environments.

Run `git config --local core.hooksPath .githooks` to enable the staged,
commit-message and pre-push checks. The pre-push check writes the audit
marker only after it verifies the history and passes the complete gate.

## Use a local font

Register a TrueType (TTF) or OpenType (OTF) file under a name in your drawing
settings. Use the name in the font list.

```toml
[space.drawing]
fonts = ["workspace-serif"]

[space.drawing.font_files]
workspace-serif = "../assets/fonts/ExampleSerif.otf"
```

The resolved specification stores the name and a SHA-256 digest of the
font file. For replay, pass the corresponding file to
`make_sample(spec, font_assets={"workspace-serif": font_path})` or
`Dataset.offline(archive, font_assets={"workspace-serif": font_path})`.
The file can move. Keep the original font bytes. To audit a spec-only archive
with local fonts, run `synth-plot audit ARCHIVE --config fonts.toml`.
Put the font paths in the common drawing settings or the drawing settings
for the archive's split.

For a release rebuild, supply those same font files. Apply a local overlay
after the candidate config to set their current paths. The release candidate
does not contain the font files.

## Prepare and reproduce a release

The default is one worker. Use `--workers` to process manifest rows and
shards in parallel. The option is also available for `manifest build`,
`rebuild`, and `evaluate`. Workers start in separate processes and results
retain input order. Each batch submits at most four jobs per worker. Peak
memory depends on the profile, image size, and platform. Measure a short
run on the target machine before raising the worker count.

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
The release contains the effective config, dataset card, lock, manifest,
checksums, rebuild key, and shards for the selected subsets.

Build a package from its release tag on clean `main` with
`uv run --locked python tools/release_build.py --out dist`. The command
uses the tag commit time as `SOURCE_DATE_EPOCH`.

## Local corruption calibration

Create the report directory and write the calibration report to an explicit path.

```sh
mkdir -p reports/calibration
uv run --locked --extra metrics python tools/calibrate_corruptions.py reports/calibration/corruption-calibration.json
```
