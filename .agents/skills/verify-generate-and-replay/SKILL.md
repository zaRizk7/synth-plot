---
name: verify-generate-and-replay
description: Verify that an installed synth-plot CLI and Python API generate and replay the same two deterministic charts.
---

# Verify installed generation and replay

Install the candidate into a disposable environment outside the checkout.
Use the install commands in the [README](../../../README.md). Run
`synth-plot --help` with the environment's console script. Record the source
revision and Python and package versions.

Run `python tools/verify_installed_replay.py ENV_PYTHON ENV_SYNTH_PLOT` from
the checkout. Supply absolute paths to the installed interpreter and console
script. The recipe runs both from a temporary working directory. It uses the
public CLI to write two fixed-seed specs. It uses the installed Python API to
compare the IDs, pixels, and decoded annotation digests with online generation.

Run the recipe again with `--expected-count 3` as a negative control. Expect a
nonzero exit and the expected and observed counts. Supply a CLI from another
environment as a second control. Expect the recipe to reject it before generation.
For an import isolation control, set `PYTHONPATH` to a temporary directory
with a `synth_plot/__init__.py` that raises an error when imported. Use the
correct installed CLI and interpreter. Expect the recipe to pass. Remove
the directory after the check. Save command output and
exit status under ignored `reports/` before removing the disposable
environment. Use [behavior maintenance](../maintain-verification-skill/SKILL.md)
after a covered change.
