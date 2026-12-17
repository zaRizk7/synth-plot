"""Check the source gates, the strict path settings, and the metric owners."""

import tomllib
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
from msgspec.structs import replace

from synth_plot import Generator, SplitSpace
from synth_plot.eval import evaluate_sample, metrics

ROOT = Path(__file__).resolve().parents[1]
GATE = run_path(str(ROOT / "tools" / "verify.py"))

CASES = {
    "check_private_modules": (
        {"loading/_helpers.py": "x = 1\n"},
        {"loading/__init__.py": "", "loading/helpers.py": "x = 1\n", "__main__.py": ""},
        r"loading/_helpers\.py",
    ),
    "check_private_imports": (
        {"eval/matching.py": "from ..utils.boxes import _area\n"},
        {
            "eval/matching.py": "from ..utils.boxes import area\nfrom .types import _Alias\n",
            "release/fetch.py": "from .verify import _checksums\n",
        },
        r"_area.*eval/matching\.py:1",
    ),
    "check_reexports": (
        {
            "torch/boxes.py": "from ..utils.boxes import area\n",
            "eval/matching.py": "from ..torch.boxes import area\n",
        },
        {
            "torch/__init__.py": "from .boxes import area\n",
            "torch/boxes.py": "def area() -> None:\n    pass\n",
            "eval/matching.py": "from ..torch import area\nfrom . import boxes\n",
        },
        r"area.*eval/matching\.py:1",
    ),
    "check_container_bases": (
        {"split/fields.py": "class Fields(dict[str, int]):\n    pass\n"},
        {
            "loading/definition.py": "class ReadOnlyDict(dict):\n    pass\n",
            "split/fields.py": "class Fields:\n    pass\n",
        },
        r"Fields.*split/fields\.py:1",
    ),
    "check_function_imports": (
        {"eval/matching.py": "def run():\n    from ..utils import boxes\n"},
        {
            "eval/matching.py": "def run():\n    from numpy import array\n",
            "split/audit.py": "def run():\n    from ..utils import boxes\n",
        },
        r"eval/matching\.py:2",
    ),
    "layering": (
        {
            "utils/geometry.py": "def run():\n    from ..torch.geometry import pairwise\n"
        },
        {
            "utils/geometry.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n"
                "    from ..torch.boxes import Boxes\n"
            ),
            "loading/definition.py": (
                "def build():\n    from ..torch.loader import build_loader\n"
            ),
            "torch/loader.py": "from . import batch\nfrom ..utils import geometry\n",
        },
        r"Layer boundary.*torch\.geometry.*utils/geometry\.py:2",
    ),
}


def write_tree(root: Path, files: dict[str, str]) -> None:
    for name, source in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


@pytest.mark.parametrize("check", CASES)
def test_gate_rejects_the_source_pattern(tmp_path: Path, check: str) -> None:
    failing, _, message = CASES[check]
    write_tree(tmp_path, failing)
    with pytest.raises(ValueError, match=message):
        GATE[check](tmp_path)


@pytest.mark.parametrize("check", CASES)
def test_gate_accepts_the_clean_source(tmp_path: Path, check: str) -> None:
    _, passing, _ = CASES[check]
    write_tree(tmp_path, passing)
    GATE[check](tmp_path)


def test_ruff_and_mypy_settings_name_the_strict_paths() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    strict = set(config["tool"]["synth_plot"]["gates"]["strict_paths"])
    ignores = config["tool"]["ruff"]["lint"]["per-file-ignores"]
    glob = next(key for key in ignores if key.startswith("!"))
    entries = glob.removeprefix("!src/synth_plot/{").removesuffix("}").split(",")
    ruff = {f"src/synth_plot/{entry.removesuffix('**')}" for entry in entries}
    override = next(
        item
        for item in config["tool"]["mypy"]["overrides"]
        if item.get("disallow_any_explicit")
    )
    mypy = set()
    for module in override["module"]:
        path = "src/" + module.replace(".", "/")
        mypy.add(path.removesuffix("*") if path.endswith("/*") else path + ".py")
    assert ruff == strict
    assert mypy == strict


def test_metrics_accept_metric_inputs_without_samples() -> None:
    mask = np.array([[True, True], [False, False]])
    predicted_mask = np.array([[True, False], [False, False]])
    points = np.array([[0.0, 0.0], [1.0, 0.0]])

    assert metrics.mask_iou_score(mask, predicted_mask) == 0.5
    assert (
        float(np.asarray(metrics.axis_projection_error(points, points + [3.0, 4.0])))
        == 5
    )
    assert metrics.curve_distance(points, points + [0.0, 1.0]) == 1.0
    assert metrics.landmark_distance((1.0, 1.0), (1.0, 3.0)) == 2.0


def test_eval_uses_canonical_metric_definitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Build the sample report with the same metrics that callers can import."""
    assert find_spec("synth_plot.eval.legacy") is None

    from synth_plot.eval import axes, curves, dense, keypoints
    from synth_plot.split import audit
    from synth_plot.utils import masks

    assert metrics.mask_iou_score is dense.mask_iou_score
    assert metrics.mask_iou is masks.mask_iou
    assert metrics.axis_projection_error is axes.axis_projection_error
    assert metrics.curve_distance is curves.curve_distance
    assert metrics.landmark_distance is keypoints.landmark_distance
    assert metrics.structural_similarity_score is dense.structural_similarity_score

    source = Generator(
        "metric-definitions", space=SplitSpace(sizes=((192, 128),), instances=(1, 1))
    )
    base = source[0]
    sample = replace(base, metadata={**base.metadata, "subset": "contract"})
    with monkeypatch.context() as shared:
        shared.setattr(masks, "iou_from_counts", lambda *_: 0.125)
        assert (
            metrics.mask_iou_score(sample.maps["binary"], sample.maps["binary"])
            == 0.125
        )
        assert audit.shortcuts(sample)["color_iou"] == 0.125
        assert audit.shortcuts(sample)["darkest_iou"] == 0.125

    monkeypatch.setattr(dense, "tolerance_f1_score", lambda *_: 0.25)
    monkeypatch.setattr(curves, "curve_distance", lambda *_: 2.0)
    monkeypatch.setattr(keypoints, "landmark_distance", lambda *_: 3.0)
    monkeypatch.setattr(axes, "axis_projection_error", lambda *_: 4.0)

    assert evaluate_sample(sample, sample) == {
        "instances/precision": 1.0,
        "instances/recall": 1.0,
        "instances/matched_iou": 1.0,
        "centerline/tolerance_f1": 0.25,
        "points/mean_distance_px": 2.0,
        "landmarks/mean_distance_px": 3.0,
        "axes/projection_error_px": 4.0,
        "subset": "contract",
    }

    binary_only = replace(sample, maps={"binary": sample.maps["binary"]})
    monkeypatch.setattr(dense, "mask_iou_score", lambda *_: 0.5)
    assert evaluate_sample(binary_only, binary_only)["binary/iou"] == 0.5
    assert metrics.darkest_score(binary_only) == 0.5

    monkeypatch.setattr(dense, "structural_similarity_score", lambda *_: 0.75)
    assert metrics.similarity(sample, sample) == 0.75
