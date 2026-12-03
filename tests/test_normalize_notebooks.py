"""Check that notebook normalization preserves the lesson and its outputs."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

from synth_plot.spec import SEMANTICS_VERSION, SPEC_SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "normalize_notebooks.py"


def test_check_and_normalize_notebook(tmp_path: Path) -> None:
    path = tmp_path / "lesson.ipynb"
    stream = {"output_type": "stream", "name": "stdout", "text": ["Chart ready\n"]}
    display = {
        "output_type": "execute_result",
        "data": {"image/png": "cGxvdA==", "text/plain": ["chart"]},
        "metadata": {"image/png": {"width": 240}},
        "execution_count": 8,
    }
    source = ["assert sample.image.size\n"]
    path.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "id": "sample",
                        "source": source,
                        "metadata": {"execution": {"iopub.status.busy": "2020"}},
                        "outputs": [stream, display],
                        "execution_count": 8,
                    }
                ],
                "metadata": {"language_info": {"version": "3.12.11"}},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )
    options = (sys.executable, str(TOOL), str(path))
    original = path.read_bytes()
    result = subprocess.run([*options, "--check"], check=False, capture_output=True)
    assert result.returncode == 1
    assert path.read_bytes() == original
    subprocess.run(options, check=True)
    normalized = path.read_bytes()
    notebook = json.loads(normalized)
    cell = notebook["cells"][0]
    assert cell["source"] == source
    assert cell["execution_count"] is None
    assert cell["metadata"] == {}
    assert cell["outputs"][0] == stream
    assert cell["outputs"][1]["data"] == display["data"]
    assert cell["outputs"][1]["metadata"] == display["metadata"]
    assert cell["outputs"][1]["execution_count"] is None
    assert "language_info" not in notebook["metadata"]
    subprocess.run([*options, "--check"], check=True)
    subprocess.run(options, check=True)
    assert path.read_bytes() == normalized


def test_replay_notebook_reports_current_versions() -> None:
    """Check the saved replay lesson against the checkout package and spec."""
    notebook = json.loads(
        (ROOT / "notebooks/03-replay-and-archives.ipynb").read_bytes()
    )
    cell = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
    stdout = "".join(
        "".join(output["text"])
        for output in cell["outputs"]
        if output["output_type"] == "stream" and output["name"] == "stdout"
    )
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert stdout.splitlines() == [
        f"Package: {project['project']['version']}",
        f"Schema: {SPEC_SCHEMA_VERSION}",
        f"Render semantics: {SEMANTICS_VERSION}",
    ]
