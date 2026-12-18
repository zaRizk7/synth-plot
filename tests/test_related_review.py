"""Exercise related-file review through the Git hook entry points."""

import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
INDEX = ".agents/verification/related-files.toml"
MODULES = ".agents/skills/synth-plot-engineering/references/modules"
CREDIT = "Co-authored-by: GPT-6.2 Sol (Orchestrator, Tester) <noreply@openai.com>"


def run(
    root: Path, *command: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, cwd=root, capture_output=True, text=True, check=check
    )


def staged(root: Path, *paths: str) -> None:
    run(root, "git", "add", "-A", "--", *paths)


def write(root: Path, path: str, content: str) -> None:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def index(root: Path) -> None:
    run(root, sys.executable, str(TOOLS / "related_review.py"), "generate", "--staged")
    staged(root, INDEX)


def records(root: Path, *options: str) -> str:
    result = run(
        root, sys.executable, str(TOOLS / "related_review.py"), "staged", *options
    )
    return "\n".join(
        line.replace("<review result>", "Checked public entry points and tests")
        for line in result.stdout.splitlines()
        if line.startswith("Related-Review: ")
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    run(tmp_path, "git", "init", "-q")
    run(tmp_path, "git", "config", "user.email", "test@example.com")
    run(tmp_path, "git", "config", "user.name", "Test")
    rules = TOOLS.parent / "pyproject.toml"
    write(tmp_path, "pyproject.toml", rules.read_text(encoding="utf-8"))
    write(tmp_path, "src/synth_plot/release/verify.py", "def verify():\n    return 1\n")
    write(tmp_path, "src/synth_plot/release/reader.py", "pass\n")
    write(tmp_path, "docs/release.md", "# Release\n")
    write(tmp_path, ".agents/skills/release/SKILL.md", "# Release skill\n")
    write(
        tmp_path,
        f"{MODULES}/release.md",
        "# Release\n\n```related-files\n[release]\n"
        'prefixes = ["src/synth_plot/release/"]\n'
        'files = ["docs/release.md", ".agents/skills/release/SKILL.md"]\n'
        'symbols = ["src/synth_plot/release/verify.py:verify"]\n```\n',
    )
    staged(tmp_path, ".")
    run(
        tmp_path,
        "git",
        "commit",
        "-qm",
        f"docs(project): seed fixture\n\n{CREDIT}\nDependency-Change: Seed fixture config",
    )
    index(tmp_path)
    accept(tmp_path, records(tmp_path))
    run(tmp_path, "git", "commit", "-qF", "message")
    return tmp_path


def accept(
    root: Path, trailers: str, *, ok: bool = True, scope: str = "project"
) -> str:
    write(
        root, "message", f"docs({scope}): check related files\n\n{CREDIT}\n{trailers}\n"
    )
    result = run(
        root,
        sys.executable,
        str(TOOLS / "commit_rules.py"),
        "message",
        "message",
        check=False,
    )
    assert (result.returncode == 0) is ok, result.stderr
    return result.stderr


@pytest.mark.parametrize(
    "path",
    [
        "src/synth_plot/release/verify.py",
        "docs/release.md",
        ".agents/skills/release/SKILL.md",
    ],
)
def test_each_related_kind_requires_review(repo: Path, path: str) -> None:
    target = repo / path
    write(repo, path, target.read_text(encoding="utf-8") + "\n# change\n")
    staged(repo, path)
    scope = "release" if path.endswith(".py") else "project"
    assert "Missing Related-Review for release" in accept(
        repo, "", ok=False, scope=scope
    )
    note = records(repo)
    assert note
    assert "Duplicate" in accept(repo, f"{note}\n{note}", ok=False, scope=scope)
    accept(repo, note, scope=scope)


def test_staged_review_survives_unstaged_changes_only(repo: Path) -> None:
    write(repo, "docs/release.md", "# Changed\n")
    staged(repo, "docs/release.md")
    note = records(repo)
    write(repo, "docs/release.md", "# Changed again\n")
    accept(repo, note)
    staged(repo, "docs/release.md")
    assert "Stale" in accept(repo, note, ok=False)


def test_unrelated_change_needs_no_review(repo: Path) -> None:
    write(repo, "notes.md", "# Notes\n")
    staged(repo, "notes.md")
    assert not records(repo)
    accept(repo, "")


def test_added_file_updates_index_and_reports_static_import(repo: Path) -> None:
    path = "src/synth_plot/release/publish.py"
    write(repo, path, "from .reader import item\n")
    staged(repo, path)
    assert "generated index" in accept(repo, "", ok=False, scope="release")
    index(repo)
    before = (repo / INDEX).read_bytes()
    index(repo)
    assert (repo / INDEX).read_bytes() == before
    result = run(repo, sys.executable, str(TOOLS / "related_review.py"), "staged")
    assert "synth_plot.release.reader" in result.stdout
    accept(repo, records(repo), scope="release")


def test_unmapped_source_and_stale_symbol_fail_generation(repo: Path) -> None:
    write(repo, "tools/new_tool.py", "pass\n")
    staged(repo, "tools/new_tool.py")
    command = (sys.executable, str(TOOLS / "related_review.py"), "generate", "--staged")
    assert "Unmapped Python file" in run(repo, *command, check=False).stderr
    run(repo, "git", "rm", "-f", "tools/new_tool.py")
    path = "src/synth_plot/release/verify.py"
    write(repo, path, "def renamed():\n    return 1\n")
    staged(repo, path)
    assert "Unknown symbol" in run(repo, *command, check=False).stderr


def test_history_rejects_a_commit_made_without_review(repo: Path) -> None:
    write(repo, "docs/release.md", "# Changed\n")
    staged(repo, "docs/release.md")
    run(
        repo,
        "git",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-qm",
        f"docs(project): bypass fixture\n\n{CREDIT}",
    )
    result = run(
        repo, sys.executable, str(TOOLS / "commit_rules.py"), "history", check=False
    )
    assert result.returncode == 1
    assert "Missing Related-Review for release" in result.stderr


def test_generation_rejects_a_stale_module_link(repo: Path) -> None:
    page = f"{MODULES}/release.md"
    existing = (repo / page).read_text(encoding="utf-8")
    write(repo, page, existing + "\n[Missing module](missing.md)\n")
    staged(repo, page)
    result = run(
        repo,
        sys.executable,
        str(TOOLS / "related_review.py"),
        "generate",
        "--staged",
        check=False,
    )
    assert "Broken module reference" in result.stderr


def test_rename_requires_old_and_new_groups(repo: Path) -> None:
    write(repo, "src/synth_plot/config/loader.py", "pass\n")
    write(
        repo,
        f"{MODULES}/config.md",
        "# Config\n\n```related-files\n[config]\n"
        'prefixes = ["src/synth_plot/config/"]\n```\n',
    )
    staged(repo, "src", MODULES)
    index(repo)
    accept(repo, records(repo), scope="config")
    run(repo, "git", "commit", "-qF", "message")
    run(
        repo,
        "git",
        "mv",
        "src/synth_plot/release/reader.py",
        "src/synth_plot/config/reader.py",
    )
    index(repo)
    note = records(repo)
    assert "Related-Review: release " in note
    assert "Related-Review: config " in note
    assert "release" in accept(repo, note.splitlines()[0], ok=False, scope="synth_plot")
    accept(repo, note, scope="synth_plot")


def test_retirement_requires_review_and_rejects_disabling_index(repo: Path) -> None:
    page = f"{MODULES}/release.md"
    write(
        repo,
        f"{MODULES}/replacement.md",
        "# Replacement\n\n```related-files\n[replacement]\n"
        'prefixes = ["src/synth_plot/release/"]\n```\n',
    )
    run(repo, "git", "rm", page)
    staged(repo, MODULES)
    index(repo)
    note = records(repo)
    assert "Related-Review: release " in note
    assert "Related-Review: replacement " in note
    accept(repo, note)
    run(repo, "git", "rm", "-f", INDEX)
    assert "Cannot remove" in accept(repo, note, ok=False)


def test_amend_uses_the_current_group_digest(repo: Path) -> None:
    write(repo, "docs/release.md", "# Changed\n")
    staged(repo, "docs/release.md")
    first = records(repo)
    accept(repo, first)
    run(repo, "git", "commit", "-qF", "message")
    write(repo, "docs/release.md", "# Corrected\n")
    staged(repo, "docs/release.md")
    assert "Stale" in accept(repo, first, ok=False)
    accept(repo, records(repo))
    run(repo, "git", "commit", "--amend", "-qF", "message")
    result = run(
        repo, sys.executable, str(TOOLS / "commit_rules.py"), "history", check=False
    )
    assert result.returncode == 0, result.stderr


def test_removed_member_edit_invalidates_review(repo: Path) -> None:
    page = f"{MODULES}/release.md"
    existing = (repo / page).read_text(encoding="utf-8")
    write(repo, page, existing.replace('"docs/release.md", ', ""))
    staged(repo, page)
    index(repo)
    prior = records(repo)
    accept(repo, prior)
    write(repo, "docs/release.md", "# Changed after review\n")
    staged(repo, "docs/release.md")
    assert "Stale Related-Review for release" in accept(repo, prior, ok=False)


def test_amend_retains_reviews_from_the_parent_diff(repo: Path) -> None:
    page = f"{MODULES}/release.md"
    existing = (repo / page).read_text(encoding="utf-8")
    write(
        repo,
        page,
        existing + '\n```related-files\n[other]\nfiles = ["other.md"]\n```\n',
    )
    write(repo, "other.md", "# Other\n")
    staged(repo, page, "other.md")
    index(repo)
    accept(repo, records(repo))
    run(repo, "git", "commit", "-qF", "message")

    write(repo, "docs/release.md", "# Changed\n")
    staged(repo, "docs/release.md")
    accept(repo, records(repo))
    run(repo, "git", "commit", "-qF", "message")
    write(repo, "other.md", "# Changed in the amendment\n")
    staged(repo, "other.md")
    amended = records(repo, "--amend")
    assert "Related-Review: release " in amended
    assert "Related-Review: other " in amended

    write(repo, "message", f"docs(project): check amendment\n\n{CREDIT}\n{amended}\n")
    run(
        repo,
        sys.executable,
        str(TOOLS / "commit_rules.py"),
        "message",
        "message",
        "--amend",
    )
    run(repo, "git", "commit", "--amend", "-qF", "message")
    run(repo, sys.executable, str(TOOLS / "commit_rules.py"), "history")


def test_fallback_group_reviews_unmapped_artifact_lifecycle(repo: Path) -> None:
    page = f"{MODULES}/repository.md"
    write(
        repo,
        page,
        "# Repository\n\n```related-files\n[repository]\nfallback = true\n```\n",
    )
    staged(repo, page)
    index(repo)
    accept(repo, records(repo))
    run(repo, "git", "commit", "-qF", "message")

    artifact = "docs/new-workflow.md"
    write(repo, artifact, "# Workflow\n")
    staged(repo, artifact)
    assert "generated index" in accept(repo, "", ok=False)
    index(repo)
    first = records(repo)
    assert first.startswith("Related-Review: repository ")
    accept(repo, first)
    run(repo, "git", "commit", "-qF", "message")

    write(repo, artifact, "# Updated workflow\n")
    staged(repo, artifact)
    assert (second := records(repo)) != first
    accept(repo, second)
    run(repo, "git", "commit", "-qF", "message")

    (repo / artifact).unlink()
    staged(repo, artifact)
    index(repo)
    assert (third := records(repo)) != second
    accept(repo, third)
