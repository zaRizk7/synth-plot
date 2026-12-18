"""Check the source gates, the strict path settings, and the metric owners."""

import subprocess
import sys
import tomllib
from collections.abc import Callable
from importlib.util import find_spec
from inspect import Parameter, signature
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


EVAL_GATE = (
    "layering",
    "check_metric_dispatcher",
    "check_report_dispatchers",
    "check_eval_imports",
    "check_eval_operations",
)


def run_eval_gate(root: Path) -> None:
    for check in EVAL_GATE:
        GATE[check](root)


def test_metric_dispatchers_only_compose() -> None:
    """Check the real package with the same rules used by the gate."""
    run_eval_gate(ROOT / "src/synth_plot")


def test_eval_rules_gate_rejects_prohibited_fixtures(tmp_path: Path) -> None:
    """Report the file and line of each forbidden operation."""
    clean = {
        "eval/metrics.py": (
            '"""Exports."""\n'
            "from .dense import mask_iou_score\n"
            "score = mask_iou_score\n"
            '__all__ = ["mask_iou_score", "score"]\n'
        ),
        "eval/dense.py": (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    from ..torch.batch import Batch\n"
            "if TYPE_CHECKING:\n    from scipy import sparse\n"
            "def score(x):\n    import scipy\n    return x.detach()\n"
        ),
        "eval/reporting.py": (
            "import numpy as np\n"
            "def read_indexed(root):\n"
            "    from ..storage.shards import reader\n"
            "    return reader.ShardArchive(root)\n"
            "def evaluate_masks(a, b):\n    return mask_iou_score(a, b)\n"
            "def evaluate_sample(a):\n    return np.concatenate(a)\n"
        ),
    }
    write_tree(tmp_path, clean)
    run_eval_gate(tmp_path)
    prohibited = [
        ("dense.py", "import torch\n", 1),
        ("dense.py", "from ..torch.batch import Batch\n", 1),
        ("dense.py", "import torchvision.models\n", 1),
        ("dense.py", "import transformers\n", 1),
        ("dense.py", "import scipy\n", 1),
        ("dense.py", "if True:\n    import scipy\n", 2),
        ("dense.py", "class Probe:\n    import scipy\n", 2),
        ("dense.py", "from skimage import metrics\n", 1),
        ("dense.py", "import zipfile\n", 1),
        ("dense.py", "from ..storage import zipfile\n", 1),
        ("dense.py", "def score(x):\n    return x.cpu()\n", 2),
        ("dense.py", "def score(x):\n    return x.cuda()\n", 2),
        ("dense.py", "def score(x):\n    return x.to('cpu')\n", 2),
        ("dense.py", "def score(x):\n    return x.numpy()\n", 2),
        ("metrics.py", "def score(x):\n    return x + 1\n", 1),
        ("metrics.py", "value = 1 + 2\n", 1),
        ("reporting.py", "from ..storage.bundles import Archive\n", 1),
        ("reporting.py", "from ..storage import Archive\n", 1),
        ("reporting.py", "from ..storage.archive import open_archive\n", 1),
        (
            "reporting.py",
            "from .. import storage as st\ndef read(root):\n    return st.Archive(root)\n",
            3,
        ),
        (
            "reporting.py",
            "from ..storage import archive as reader\n"
            "def read(root):\n    return reader.open_archive(root)\n",
            3,
        ),
        (
            "reporting.py",
            "import numpy as np\ndef evaluate_masks(a, b):\n"
            "    return np.divide(a, b)\n",
            3,
        ),
        (
            "reporting.py",
            "def evaluate_masks(a, b):\n    return (a & b).sum() / (a | b).sum()\n",
            2,
        ),
        (
            "reporting.py",
            "from ..storage import archive as reader\nclass Report:\n    from ..storage.shards import reader\n    def read(self, root):\n        return reader.open_archive(root)\n",
            5,
        ),
        (
            "reporting.py",
            "from typing import TYPE_CHECKING\nfrom ..storage import archive as reader\nclass Report:\n    if TYPE_CHECKING:\n        from ..storage.shards import reader\n    read = staticmethod(reader.open_archive)\n",
            6,
        ),
        (
            "reporting.py",
            "from typing import TYPE_CHECKING\nfrom ..storage import archive as reader\ndef read(root):\n    from ..storage.shards import reader\n    class Report:\n        if TYPE_CHECKING:\n            from ..storage.shards import reader\n        archive = reader.open_archive(root)\n    return Report.archive\n",
            8,
        ),
        (
            "reporting.py",
            "from ..storage import archive as reader\nclass Report:\n    archive = reader.open_archive(root)\n    from ..storage.shards import reader\n",
            3,
        ),
        (
            "reporting.py",
            "from ..storage import archive as reader\ndef read(root):\n    class Report:\n        from ..storage.shards import reader\n        del reader\n        archive = reader.open_archive(root)\n    return Report.archive\n",
            6,
        ),
        ("reporting.py", "def build_report(x):\n    return sum(x)\n", 2),
        ("robustness.py", "def robustness_report(x):\n    return x.mean()\n", 2),
        ("evaluator.py", "def _measure(x):\n    return x - 1\n", 2),
        ("evaluator.py", "def report(x):\n    return sum(x)\n", 2),
    ]
    for name, source, line in prohibited:
        write_tree(tmp_path, clean | {f"eval/{name}": source})
        with pytest.raises(ValueError, match=rf"eval/{name}:{line}"):
            run_eval_gate(tmp_path)
        (tmp_path / "eval" / name).unlink()


def test_metrics_optional_dependencies_keep_core_importable() -> None:
    """Import the public evaluator while optional packages are unavailable."""
    code = """
import builtins
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'scipy', 'skimage'}:
        raise ImportError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
from synth_plot.eval import Evaluator, InstanceLossBatch, EvaluationReport
from synth_plot.eval.metrics import mask_iou_score
import numpy as np
assert mask_iou_score(np.array([[True]]), np.array([[True]])) == 1
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_decorated_metrics_keep_declared_reduction_keywords() -> None:
    """Keep signatures and forward metric-specific options through reductions."""
    for metric in (metrics.mask_iou_score, metrics.mean_absolute_error):
        found = signature(metric)
        for name, default in (
            ("batch_axis", None),
            ("batch_reduction", "mean"),
            ("label_average", "macro"),
        ):
            assert found.parameters[name].kind is Parameter.KEYWORD_ONLY
            assert found.parameters[name].default == default
        assert found.return_annotation is not Parameter.empty
    points = np.array([[0.0, 0.0]])
    assert (
        float(np.asarray(metrics.chamfer_distance(points, points + [3, 4], p=1))) == 7
    )
    unchecked: Callable[..., object] = metrics.mask_iou_score
    with pytest.raises(TypeError):
        unchecked(points, points, batch_reducion="mean")
    with pytest.raises(ValueError):
        unchecked(
            np.ones((1, 1), dtype=bool),
            np.ones((1, 1), dtype=bool),
            batch_reduction="bad",
        )


def test_direct_metric_imports_work_in_validation() -> None:
    """Use standalone metrics without sample records."""
    from synth_plot.eval.metrics import chamfer_distance, mask_iou_score

    assert mask_iou_score(np.array([[1, 1]]), np.array([[1, 0]])) == 0.5
    assert (
        float(
            np.asarray(chamfer_distance(np.array([[0.0, 0.0]]), np.array([[0.0, 1.0]])))
        )
        == 1
    )
