"""Check that notebook normalization preserves the lesson and its outputs."""

import json
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "normalize_notebooks.py"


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
