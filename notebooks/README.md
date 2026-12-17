# synth-plot notebook curriculum

Use these five lessons to generate scientific line charts, inspect their
targets, and prepare data for training and evaluation. Run the cells in order
within each notebook. Each lesson starts with its own example data.

## Setup

From the repository root, start JupyterLab with the locked project environment.

```sh
uv run --locked --with jupyterlab jupyter lab
```

To run every cell in lessons 04 and 05, start JupyterLab with the `metrics` and
PyTorch extras.

```sh
uv run --locked --with jupyterlab --extra all jupyter lab
```

Open `notebooks/` in JupyterLab and select the Python 3 kernel. Use **Run All Cells**
to run a lesson from top to bottom. Select a cell and press Shift+Enter to run
it on its own. The examples that write files use temporary directories.
See [Using uv with Jupyter](https://docs.astral.sh/uv/guides/integration/jupyter/)
for other ways to use the project environment.

## Lessons

| Lesson | What you will do | Extras |
| --- | --- | --- |
| [01 · Quick start](01-quickstart.ipynb) | Generate a chart, view its instance mask, and index an online dataset. | Base |
| [02 · Configuration and targets](02-configuration-and-targets.ipynb) | Load TOML, apply an override, overlay visible paths, and convert point coordinates. | Base |
| [03 · Replay and archives](03-replay-and-archives.ipynb) | Replay a specification and compare ZIP, indexed, and spec-only archives. Resume an indexed write. | Base |
| [04 · Evaluation and robustness](04-evaluation-and-robustness.ipynb) | Build a manifest, compare views, and inspect seeded evaluation reports and reference ceilings. | `metrics` for the similarity cell |
| [05 · PyTorch training](05-pytorch-training.ipynb) | Build a loader in one call, exclude padding from the loss, and run one optimizer step. | `torch` |

See the [project README](../README.md) for the command-line interface and the
complete list of targets.

## Saved results

Run all five notebooks and save their results after a package, schema, or
render version change. Lesson 03 prints the three versions. From the repository
root, normalize the notebooks and check their saved results.

```sh
uv run --locked python tools/normalize_notebooks.py notebooks/0*.ipynb
uv run --locked python tools/normalize_notebooks.py --check notebooks/0*.ipynb
uv run --locked pytest tests/test_normalize_notebooks.py
```

Keep figures and lesson output. Display short descriptions of identity
checks and assert the full identifiers in code.
