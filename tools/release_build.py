"""Build a tagged release with a reproducible source timestamp."""

import gzip
import os
import subprocess
import tarfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from zipfile import ZipFile

import typer


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, text=True, capture_output=True
    ).stdout.strip()


def _normalize_archive(source: Path, destination: Path, epoch: int) -> None:
    if source.suffix == ".whl":
        date = datetime.fromtimestamp(max(epoch, 315532800), tz=UTC)
        stamp = (date.year, date.month, date.day, date.hour, date.minute, date.second)
        with ZipFile(source) as before, ZipFile(destination, "w") as after:
            for entry in before.infolist():
                data = before.read(entry)
                entry.date_time = stamp
                after.writestr(entry, data)
    elif source.name.endswith(".tar.gz"):
        with (
            destination.open("wb") as output,
            gzip.GzipFile(
                fileobj=output, filename="", mode="wb", mtime=epoch
            ) as compressed,
        ):
            with (
                tarfile.open(source, "r:gz") as before,
                tarfile.open(fileobj=compressed, mode="w|") as after,
            ):
                for member in before:
                    member.mtime = epoch
                    member.pax_headers.pop("mtime", None)
                    if member.isfile():
                        stream = before.extractfile(member)
                        if stream is None:
                            raise ValueError(f"Could not read built file {member.name}")
                        with stream:
                            after.addfile(member, stream)
                    else:
                        after.addfile(member)
    else:
        raise ValueError(f"Unsupported build artifact {source.name}")


def build(output: Path) -> None:
    """Build the current clean release tag into the selected directory."""
    if git("branch", "--show-current") != "main" or git("status", "--porcelain"):
        raise ValueError("Use a clean main checkout to build the release")
    package = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["version"]
    tag = f"v{package}"
    if git("rev-parse", f"{tag}^{{commit}}") != git("rev-parse", "HEAD"):
        raise ValueError("HEAD must match the package release tag")
    timestamp = git("show", "-s", "--format=%ct", f"{tag}^{{commit}}")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".synth-plot-build-", dir=output) as work:
        temporary = Path(work)
        complete = temporary / "complete"
        complete.mkdir()
        subprocess.run(
            ["uv", "build", "--no-sources", "--out-dir", str(temporary)],
            check=True,
            env={**os.environ, "SOURCE_DATE_EPOCH": timestamp},
        )
        artifacts = sorted((*temporary.glob("*.whl"), *temporary.glob("*.tar.gz")))
        if len(artifacts) != 2:
            raise ValueError("The build must produce one wheel and one source archive")
        for source in artifacts:
            stamped = complete / source.name
            _normalize_archive(source, stamped, int(timestamp))
        for stamped in complete.iterdir():
            stamped.replace(output / stamped.name)


def main(out: Annotated[Path, typer.Option()]) -> None:
    """Build the current clean release tag."""
    build(out)


if __name__ == "__main__":
    typer.run(main)
