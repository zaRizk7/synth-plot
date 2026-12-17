"""Check the syntactic source gates and the strict path settings."""

import tomllib
from pathlib import Path
from runpy import run_path

import pytest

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
