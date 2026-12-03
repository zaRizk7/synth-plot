# Contributing to synth-plot

Use this guide to develop a fork, report a problem, or submit a change.

## Set up a checkout

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git.
Use Python 3.12 or later. To submit a pull request, fork
[`zaRizk7/synth-plot`](https://github.com/zaRizk7/synth-plot) on GitHub.
Replace `YOUR-ACCOUNT` with your GitHub username in the clone command.

```sh
git clone https://github.com/YOUR-ACCOUNT/synth-plot.git
cd synth-plot
git remote add upstream https://github.com/zaRizk7/synth-plot.git
git fetch upstream
git switch -c my-change upstream/main
uv sync --locked
uv run --locked --no-sync synth-plot --help
```

Follow the [notebook curriculum](notebooks/README.md) for examples. To use your
fork from another uv project, substitute your fork URL and its commit ID in
the [Git install example](README.md#start).

## Extend the project

Run `uv run --locked --no-sync synth-plot config init my-config.toml` to create
an editable config. Change themes, sampling distributions, or output targets
in that file. Pass it to generation with `--config my-config.toml`. Use the
Python API for custom dataset transforms. For changes to the library, use the
[module guide](https://github.com/zaRizk7/synth-plot/blob/main/.agents/skills/synth-plot-engineering/references/modules/README.md)
to find the public entry point, implementation, and tests.

Start from a small, repeatable example. For a generation or replay problem,
record your install revision, platform, seed, split, index, configuration,
and target profile. Show the expected and observed results. Share only
inputs and outputs that you can make public.

## Verify a change

Run the core gate from the base environment.

```sh
uv sync --locked
uv run --locked --no-sync poe verify core
```

For a change that needs an optional dependency, install the matching extra
and run its gate. For example, run these commands for a metrics change.

```sh
uv sync --locked --extra metrics
uv run --locked --no-sync poe verify metrics
```

Use `torch` for PyTorch changes. Use `all` for changes that span extras.
Run `uv sync --locked` again before the core gate to remove optional
dependencies. See the [verification workflow](https://github.com/zaRizk7/synth-plot/blob/main/.github/workflows/verify.yml)
for the checks that GitHub runs.

## Submit a pull request

1. Keep each change focused. Cover changed behavior through its usual
   Python API or command-line entry point. Update any affected examples.
2. Follow the [commit and version rules](https://github.com/zaRizk7/synth-plot/blob/main/.agents/skills/synth-plot-engineering/references/commits-and-versions.md)
   and the [related-file review instructions](https://github.com/zaRizk7/synth-plot/blob/main/.agents/skills/synth-plot-engineering/references/related-review.md).
   To enable the checked-in hooks, run `git config --local core.hooksPath .githooks`.
3. Push your branch to your fork with `git push -u origin my-change`.
   Open a pull request against `zaRizk7/synth-plot:main`.
4. Explain the change and list the verification commands and results.
   If the change affects replay, generated pixels, targets, or archive
   formats, describe that effect in the pull request.

Use the [issue tracker](https://github.com/zaRizk7/synth-plot/issues) to report
a problem or discuss a proposed change.
