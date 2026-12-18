# synth-plot

Synthetic line charts with pixel masks and curve coordinates.

## Start

### 1. Install synth-plot

In an empty working directory, create and activate a Python 3.12 environment.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install "git+https://github.com/zaRizk7/synth-plot.git@1aeede4cbcdc0067716f2203e5986436ab63f953"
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

Install the `torch` extra into the same environment. Name the targets in a
loader definition and build a PyTorch loader in one call.

```sh
uv pip install "synth-plot[torch] @ git+https://github.com/zaRizk7/synth-plot.git@1aeede4cbcdc0067716f2203e5986436ab63f953"
```

```python
import torch
import torch.nn.functional as F

from synth_plot import Dataset, Loading

loading = Loading.load(table={"fields": ["binary"]})
model = torch.nn.Conv2d(3, 1, kernel_size=1)
for batch in loading.loader(Dataset.offline("data/train"), batch_size=2):
    mask = batch.fields["binary"]
    logits = model(batch.image.float() / 255)[:, 0]
    loss = F.binary_cross_entropy_with_logits(
        logits[mask.valid], mask.target[mask.valid].float()
    )
```

`mask.target` holds the pixels and `mask.valid` marks the entries that
count in the loss. Each dense field is single scale by default. Set
`strides = [1, 8]` in a dense field's options to add a second scale. Record
fields have no stride.

See the [usage guide](docs/usage.md) for archive formats, loader options,
and instructions to run finite datasets from the checkout.

Use the [evaluation guide](docs/usage.md#score-loader-predictions) for direct
metrics, chart reports, and reference ceilings. See the
[migration notes](docs/usage.md#migration) for renamed report keys.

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
