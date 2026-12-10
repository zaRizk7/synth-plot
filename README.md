# synth-plot

Synthetic line charts with pixel masks and curve coordinates.

## Start

### 1. Install synth-plot

In an empty working directory, create and activate a Python 3.12 environment.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install "git+https://github.com/zaRizk7/synth-plot.git@98b906cc737327a5811faf64d976a9b03adec44e"
```

### 2. Create a config

```sh
synth-plot config init plots.toml
```

Open `plots.toml` and set `sizes = [[320, 240]]` under `[space]` for
320 × 240 pixel charts.

### 3. Generate and inspect the dataset

```sh
synth-plot config validate --config plots.toml
synth-plot generate data/train --seed demo --count 4 --config plots.toml
synth-plot inspect data/train --out gallery.html
```

Open `gallery.html` in your browser.

### 4. Load a sample in Python

```python
from synth_plot import Dataset

sample = Dataset.offline("data/train")[0]
image, mask = sample.image, sample.maps["binary"]
```

### 5. Train with PyTorch

Install the `torch` extra. Name the targets in a loader definition and build
a PyTorch loader in one call.

```python
from synth_plot import Dataset, Loading

loading = Loading.load(table={"fields": ["binary"]})
for batch in loading.loader(Dataset.offline("data/train"), batch_size=2):
    images, masks = batch.image, batch.fields["binary"][1].target
```

See the [usage guide](docs/usage.md) for archive formats, loader options,
and instructions to run finite datasets from the checkout.

## Run a notebook

Start JupyterLab from the repository root.

```sh
uv run --locked --with jupyterlab jupyter lab
```

Open `notebooks/01-quickstart.ipynb` and select **Run All Cells**.
See the [notebook guide](notebooks/README.md) for the other lessons and their dependencies.

## Contribute

Run a quick test from your checkout.

```sh
uv sync --locked
uv run --locked pytest -q tests/test_normalize_notebooks.py
```

See the [contribution guide](CONTRIBUTING.md) for forks, full checks, and pull requests.
