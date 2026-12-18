"""Check commit messages and required trailers against the project rules."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_commit_check_rejects_missing_dependency_reason(tmp_path: Path) -> None:

    tool = Path(__file__).resolve().parents[1] / "tools" / "commit_rules.py"
    config = tool.parents[1] / "pyproject.toml"
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "uv.lock").write_text("# test\n", encoding="utf-8")
    subprocess.run(["git", "add", "uv.lock"], cwd=tmp_path, check=True)
    message = tmp_path / "message"
    subject = "build(project): record tool dependencies"
    byline = "Co-authored-by: GPT-6.2 Sol (Orchestrator, Tester) <noreply@openai.com>"
    message.write_text(f"{subject}\n\n{byline}\n", encoding="utf-8")
    args = [sys.executable, str(tool), "--config", str(config), "message", str(message)]
    failed = subprocess.run(
        args, cwd=tmp_path, check=False, capture_output=True, text=True
    )
    assert failed.returncode != 0
    assert "Dependency-Change" in failed.stderr
    message.write_text(
        f"{subject}\n\nDependency-Change: Add test tool\n{byline}\n", encoding="utf-8"
    )
    subprocess.run(args, cwd=tmp_path, check=True)
    message.write_text(
        f"{subject}\n\n- work which was tested\n\n{byline}\n", encoding="utf-8"
    )
    failed = subprocess.run(
        args, cwd=tmp_path, check=False, capture_output=True, text=True
    )
    assert failed.returncode != 0
    assert "body" in failed.stderr


def test_commit_scope_must_own_every_changed_package(tmp_path: Path) -> None:
    tool = Path(__file__).resolve().parents[1] / "tools" / "commit_rules.py"
    config = tool.parents[1] / "pyproject.toml"
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for name in ("__init__.py", "eval/matching.py", "loading/prepare.py"):
        path = tmp_path / "src" / "synth_plot" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "src"], cwd=tmp_path, check=True)
    message = tmp_path / "message"
    byline = "Co-authored-by: GPT-6.2 Sol (Orchestrator, Tester) <noreply@openai.com>"
    args = [sys.executable, str(tool), "--config", str(config), "message", str(message)]
    message.write_text(f"feat(eval): add matching\n\n{byline}\n", encoding="utf-8")
    failed = subprocess.run(
        args, cwd=tmp_path, check=False, capture_output=True, text=True
    )
    assert failed.returncode != 0
    assert "does not own src/synth_plot/__init__.py" in failed.stderr
    message.write_text(
        f"feat(synth_plot): add matching\n\n{byline}\n", encoding="utf-8"
    )
    subprocess.run(args, cwd=tmp_path, check=True)


def test_history_audit_detects_bypass_and_accepts_repair(tmp_path: Path) -> None:
    tool = Path(__file__).resolve().parents[1] / "tools" / "commit_rules.py"
    config = tool.parents[1] / "pyproject.toml"
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for key, value in (
        ("user.name", "Example Human"),
        ("user.email", "human@example.org"),
    ):
        subprocess.run(["git", "config", key, value], cwd=tmp_path, check=True)
    (tmp_path / "sample.txt").write_text("example", encoding="utf-8")
    subprocess.run(["git", "add", "sample.txt"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "commit", "--no-verify", "-qm", "bad"], cwd=tmp_path, check=True
    )
    audit = [sys.executable, str(tool), "--config", str(config), "history"]
    result = subprocess.run(
        audit, cwd=tmp_path, check=False, text=True, capture_output=True
    )
    assert result.returncode != 0
    assert "subject" in result.stderr
    subprocess.run(
        [
            "git",
            "commit",
            "--no-verify",
            "--amend",
            "-qm",
            "chore(project): establish fixture",
            "-m",
            "Co-authored-by: GPT-6.2 Sol (Orchestrator, Tester) <noreply@openai.com>",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(audit, cwd=tmp_path, check=True)


def test_git_fixtures_ignore_the_hook_repository(tmp_path: Path) -> None:
    """Keep git fixtures off the repository a hook names in ``GIT_DIR``."""
    root = Path(__file__).resolve().parents[1]
    decoy = tmp_path / "decoy"
    subprocess.run(["git", "init", "-q", str(decoy)], check=True)
    config = (decoy / ".git" / "config").read_bytes()
    probe = "tests/test_commit_rules.py::test_history_audit_detects_bypass_and_accepts_repair"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", probe],
        cwd=root,
        env={
            **os.environ,
            "GIT_DIR": str(decoy / ".git"),
            "GIT_INDEX_FILE": str(decoy / ".git" / "index"),
        },
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    refs = subprocess.run(
        ["git", "for-each-ref"], cwd=decoy, check=True, capture_output=True, text=True
    )
    assert refs.stdout == ""
    assert (decoy / ".git" / "config").read_bytes() == config


def test_commitizen_maps_release_and_performance_versions(tmp_path: Path) -> None:
    import tomllib

    root = Path(__file__).resolve().parents[1]
    settings = tomllib.loads((root / "pyproject.toml").read_text())["tool"][
        "commitizen"
    ]

    def run(*args: str, cwd: Path = tmp_path) -> str:
        """Invoke the versioning command in the test repository.

        Returns:
            The completed versioning subprocess, including its captured output.
        """
        return subprocess.run(
            args, cwd=cwd, check=True, capture_output=True, text=True
        ).stdout

    run("git", "init", "-q")
    run("git", "config", "user.name", "Example Human")
    run("git", "config", "user.email", "example@example.org")
    config = tmp_path / "pyproject.toml"

    def update(version: str) -> None:
        common = (
            f'[project]\nname = "sample"\nversion = "{version}"\n\n[tool.commitizen]\n'
        )
        for key in ("name", "version_provider", "tag_format"):
            common += f'{key} = "{settings[key]}"\n'
        config.write_text(common, encoding="utf-8")
        run("git", "add", "pyproject.toml")
        run("git", "commit", "--no-verify", "-qm", "chore(project): establish fixture")
        run("git", "tag", f"v{version}")

    def bump(message: str, expected: str) -> None:
        run("git", "commit", "--no-verify", "--allow-empty", "-qm", message)
        output = run(sys.executable, "-m", "commitizen", "bump", "--dry-run", "--yes")
        assert f"v{expected}" in output

    update("0.9.7")
    run(
        "git",
        "commit",
        "--no-verify",
        "--allow-empty",
        "-qm",
        "perf(project): simplify sample reads",
    )
    unchanged = subprocess.run(
        [sys.executable, "-m", "commitizen", "bump", "--dry-run", "--yes"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert unchanged.returncode != 0
    assert "NO_COMMITS_TO_BUMP" in unchanged.stderr
    bump("feat(project)!: change field layout", "0.10.0")
    release = run(
        sys.executable, "-m", "commitizen", "bump", "--dry-run", "--yes", "1.0.0"
    )
    assert "v1.0.0" in release
    update("1.0.0")
    bump("perf(project): simplify sample reads", "1.0.1")
    bump("feat(project)!: change field layout", "2.0.0")


def test_gate_rejects_layer_and_coverage_regressions(tmp_path: Path) -> None:
    from runpy import run_path

    from msgspec.json import encode as encode_json
    from pytest import raises

    gate = run_path(str(Path(__file__).resolve().parents[1] / "tools" / "verify.py"))
    module = tmp_path / "model.py"
    module.write_text("import torch\n", encoding="utf-8")
    with raises(ValueError, match="Layer boundary"):
        gate["layering"](tmp_path)
    module.rename(tmp_path / "torch.py")
    gate["layering"](tmp_path)
    data = {
        "totals": {
            "covered_lines": 87,
            "num_statements": 100,
            "covered_branches": 9,
            "num_branches": 10,
        }
    }
    floor = gate["STATEMENT_THRESHOLD"]
    assert floor >= 90
    data["totals"]["covered_lines"] = floor - 1
    report = tmp_path / "coverage.json"
    report.write_bytes(encode_json(data))
    with raises(ValueError, match="Coverage does not meet"):
        gate["coverage_report"](report)
    data["totals"]["covered_lines"] = floor
    report.write_bytes(encode_json(data))
    gate["coverage_report"](report)


def test_core_coverage_omits_the_torch_layer(tmp_path: Path) -> None:
    from runpy import run_path

    from msgspec.json import encode as encode_json
    from pytest import raises

    gate = run_path(str(Path(__file__).resolve().parents[1] / "tools" / "verify.py"))

    def summary(covered: int, statements: int) -> dict[str, dict[str, int]]:
        return {
            "summary": {
                "covered_lines": covered,
                "num_statements": statements,
                "covered_branches": 1,
                "num_branches": 2,
            }
        }

    files = {
        "src/synth_plot/loading/prepare.py": summary(90, 100),
        "src/synth_plot/torch/collation.py": summary(0, 50),
    }
    totals = {
        "covered_lines": 90,
        "num_statements": 150,
        "covered_branches": 2,
        "num_branches": 4,
    }
    report = tmp_path / "coverage.json"
    report.write_bytes(encode_json({"totals": totals, "files": files}))
    with raises(ValueError, match="Coverage does not meet"):
        gate["coverage_report"](report)
    gate["coverage_report"](report, omit=("synth_plot/torch",))


def test_import_layering_checks_nested_modules(tmp_path: Path) -> None:
    from runpy import run_path

    import pytest

    tool = Path(__file__).resolve().parents[1] / "tools" / "verify.py"
    layering = run_path(str(tool))["layering"]
    allowed = tmp_path / "render" / "axes.py"
    allowed.parent.mkdir()
    allowed.write_text("import matplotlib\n", encoding="utf-8")
    assert layering(tmp_path) == {"matplotlib"}
    forbidden = tmp_path / "sampling" / "observations.py"
    forbidden.parent.mkdir()
    forbidden.write_text("import matplotlib.pyplot\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Layer boundary.*observations.py"):
        layering(tmp_path)


def test_layering_keeps_type_aliases_in_types_modules(tmp_path: Path) -> None:
    from runpy import run_path

    import pytest

    tool = Path(__file__).resolve().parents[1] / "tools" / "verify.py"
    layering = run_path(str(tool))["layering"]
    package = tmp_path / "pkg"
    package.mkdir()
    alias = "type Size = tuple[int, int]\n"
    (package / "types.py").write_text(alias, encoding="utf-8")
    assert layering(tmp_path) == set()
    (package / "module.py").write_text(alias, encoding="utf-8")
    with pytest.raises(ValueError, match=r"Type alias Size in pkg/module\.py:1 "):
        layering(tmp_path)


@pytest.mark.parametrize(
    "previous,current_version", [(4, "0.1"), ("0.1", "0.2"), ("0.9", "0.10")]
)
def test_semantics_trailer_tracks_annotated_version_changes(
    tmp_path: Path, previous: str | int, current_version: str
) -> None:
    tool = Path(__file__).resolve().parents[1] / "tools" / "commit_rules.py"
    args = [
        sys.executable,
        str(tool),
        "--config",
        str(tool.parents[1] / "pyproject.toml"),
    ]
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for key, value in (
        ("user.name", "Example Human"),
        ("user.email", "human@example.org"),
    ):
        subprocess.run(["git", "config", key, value], cwd=tmp_path, check=True)
    current = tmp_path / "src/synth_plot/spec/records.py"
    current.parent.mkdir(parents=True)
    current.write_text(f"SEMANTICS_VERSION = {previous!r}\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    message = tmp_path / "message"
    byline = "Co-authored-by: GPT-6.2 Sol (Orchestrator, Tester) <noreply@openai.com>"
    message.write_text(
        f"fix(spec): adjust render semantics\n\n{byline}\n", encoding="utf-8"
    )
    subprocess.run(
        ["git", "commit", "--no-verify", "-qF", str(message)], cwd=tmp_path, check=True
    )
    current.write_text(
        f"SEMANTICS_VERSION: str = {current_version!r}\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "src"], cwd=tmp_path, check=True)
    result = subprocess.run(
        [*args, "message", str(message)], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 1
    assert "Semantics-Change" in result.stderr
    subprocess.run(
        ["git", "commit", "--no-verify", "-qF", str(message)], cwd=tmp_path, check=True
    )
    result = subprocess.run(
        [*args, "history"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 1
    assert "Semantics-Change" in result.stderr


def test_extra_gate_stops_when_the_active_environment_lacks_a_dependency() -> None:
    from runpy import run_path
    from types import ModuleType
    from unittest.mock import Mock, patch

    from pytest import raises

    tool = Path(__file__).resolve().parents[1] / "tools" / "verify.py"
    verify = run_path(str(tool))["verify"]

    def import_optional(module: str) -> ModuleType:
        if module == "skimage":
            raise ModuleNotFoundError(module)
        return ModuleType(module)

    command = Mock()
    with patch.dict(
        verify.__globals__, {"import_module": import_optional, "command": command}
    ):
        with raises(ImportError, match="metrics requires skimage"):
            verify("metrics")
    command.assert_not_called()


def test_core_gate_rejects_loaded_optional_dependencies() -> None:
    from runpy import run_path
    from unittest.mock import Mock, patch

    from pytest import raises

    tool = Path(__file__).resolve().parents[1] / "tools" / "verify.py"
    verify = run_path(str(tool))["verify"]
    command = Mock()
    with patch.dict(
        verify.__globals__,
        {"find_spec": lambda name: name == "torch" or None, "command": command},
    ):
        with raises(ValueError, match="core.*torch"):
            verify("core")
    command.assert_not_called()
