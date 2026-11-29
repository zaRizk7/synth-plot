"""Prepare and check portable dataset release candidates."""

from __future__ import annotations

import hashlib
import shutil
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from http.client import HTTPSConnection
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Protocol
from urllib.parse import quote, urlsplit

import msgspec

from .config import Config, load_config
from .shards import ShardArchive, write_shards
from .spec import canonical_bytes
from .split import (
    Manifest,
    build_manifest,
    check_capacity,
    subset_selection,
    verify_manifest,
)

DATASET_VERSION = "1.0.0"


class ReleaseKey(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    dataset_version: str
    package_version: str
    config_hash: str
    root_seed: str
    manifest_root: str


def _config_hash(config: Config) -> str:
    return hashlib.sha256(
        canonical_bytes(config.document(include_font_paths=False))
    ).hexdigest()


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, value: object) -> None:
    with path.open("xb") as stream:
        stream.write(msgspec.json.format(msgspec.json.encode(value), indent=2) + b"\n")


def prepare_release(
    config: Config,
    output: Path,
    *,
    lock: Path,
    selectors: Sequence[str] = (),
    limit: int | None = None,
    workers: int = 1,
) -> ReleaseKey:
    """Prepare a local release candidate with an immutable checksum list."""
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(
        prefix=".synth-plot-release-", dir=output.parent
    ) as temporary:
        root = Path(temporary)
        _write_json(
            root / "capacity.json",
            check_capacity(config, selectors=selectors, limit=limit),
        )
        manifest = build_manifest(
            config, root / "manifest.json", selectors=selectors, limit=limit
        )
        key = ReleaseKey(
            DATASET_VERSION,
            version("synth-plot"),
            _config_hash(config),
            config.seed,
            manifest.merkle_root,
        )
        _write_json(root / "rebuild-key.json", key)
        _write_json(root / "config.json", config.document())
        shutil.copyfile(lock, root / "uv.lock")
        count_by_subset: dict[str, int] = {}
        for record in manifest.samples:
            count_by_subset[record.subset] = count_by_subset.get(record.subset, 0) + 1
        for subset in subset_selection(selectors):
            count = count_by_subset.get(subset.name, 0)
            if count and subset.split != "train":
                generator = config.generator(split=subset.split, subset=subset.name)
                write_shards(generator, root / subset.name, count, workers=workers)
                (root / subset.name / ".writer.lock").unlink()
        counts = "\n".join(
            f"- {name} — {count}" for name, count in sorted(count_by_subset.items())
        )
        (root / "dataset-card.md").write_text(
            "# Synth-plot dataset candidate\n\n"
            "This dataset contains synthetic single-panel line charts and image-aligned targets. "
            "Use the training namespace for fitting and validation for selection. Keep the test "
            "namespace for final evaluation. The training samples can be regenerated from the "
            "resolved config and manifest. The evaluation shards contain PNG images and indexed "
            "MessagePack ground truth.\n\n"
            f"Package {key.package_version}. Intended dataset release {key.dataset_version}.\n\n"
            f"## Included samples\n\n{counts}\n",
            encoding="utf-8",
        )
        checksums = [
            f"{_file_hash(path)}  {path.relative_to(root).as_posix()}\n"
            for path in sorted(root.rglob("*"))
            if path.is_file()
        ]
        (root / "SHA256SUMS").write_text("".join(checksums), encoding="utf-8")
        verify_release(root)
        root.rename(output)
    return key


def _checksums(text: str) -> dict[str, str]:
    result = {}
    for row in text.splitlines():
        expected, sep, name = row.partition("  ")
        path = PurePosixPath(name)
        if (
            name != path.as_posix()
            or "\\" in name
            or path.is_absolute()
            or any(part in ("", ".", "..") or ":" in part for part in path.parts)
        ):
            raise ValueError(f"Unsafe release path {name!r}")
        if (
            not sep
            or len(expected) != 64
            or any(ch not in "0123456789abcdef" for ch in expected)
        ):
            raise ValueError("Invalid release checksum line")
        if not name or name in result or name == "SHA256SUMS":
            raise ValueError("Duplicate or invalid release checksum entry")
        result[name] = expected
    return result


def verify_release(root: Path) -> ReleaseKey:
    """Verify file checksums, configuration identity and manifest identity."""
    checksums = _checksums((root / "SHA256SUMS").read_text(encoding="utf-8"))
    required = {
        "config.json",
        "manifest.json",
        "rebuild-key.json",
        "dataset-card.md",
        "uv.lock",
    }
    if required - checksums.keys():
        raise ValueError("Incomplete release checksum list")
    resolved = root.resolve()
    for name, expected in checksums.items():
        path = root / name
        if (
            not path.resolve().is_relative_to(resolved)
            or not path.is_file()
            or _file_hash(path) != expected
        ):
            raise ValueError(f"Checksum mismatch for {name}")
    key = msgspec.json.decode((root / "rebuild-key.json").read_bytes(), type=ReleaseKey)
    manifest = verify_manifest(root / "manifest.json")
    if manifest.merkle_root != key.manifest_root or manifest.root_seed != key.root_seed:
        raise ValueError("Release manifest does not match its rebuild key")
    if _config_hash(load_config(root / "config.json")) != key.config_hash:
        raise ValueError("Release configuration does not match its rebuild key")
    evaluation = Counter(row.subset for row in manifest.samples if row.split != "train")
    for subset, count in evaluation.items():
        if f"{subset}/manifest.json" not in checksums:
            raise ValueError(f"Missing evaluation shard manifest for {subset}")
        archive = ShardArchive(root / subset)
        if (
            len(archive) != count
            or archive.manifest.subset != subset
            or archive.manifest.format != "shard"
        ):
            raise ValueError(
                f"Evaluation shard count or format does not match {subset}"
            )
        size = archive.manifest.shard_size
        for number in range((count + size - 1) // size):
            for extension in ("json", "tar"):
                if f"{subset}/{number:06}.{extension}" not in checksums:
                    raise ValueError(f"Missing evaluation shard file for {subset}")
    return key


class _Readable(Protocol):
    def read(self, size: int = -1, /) -> bytes: ...


@contextmanager
def _release_file(source: str, name: str) -> Iterator[_Readable]:
    folder = Path(source)
    if folder.is_dir():
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"Unsafe release path {name!r}")
        with path.open("rb") as stream:
            yield stream
        return
    url = urlsplit(source)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username
        or url.query
        or url.fragment
    ):
        raise ValueError("Use a local directory or an HTTPS release directory")
    connection = HTTPSConnection(url.hostname, url.port, timeout=60)
    try:
        endpoint = f"{url.path.rstrip('/')}/{quote(name)}"
        connection.request("GET", endpoint)
        with connection.getresponse() as response:
            if response.status != 200:
                raise OSError(
                    f"Release download failed for {name} with HTTP {response.status}"
                )
            yield response
    finally:
        connection.close()


def fetch_release(source: str, output: Path) -> ReleaseKey:
    """Download or copy files, then publish the verified directory locally."""
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(
        prefix=".synth-plot-fetch-", dir=output.parent
    ) as temporary:
        root = Path(temporary)
        with _release_file(source, "SHA256SUMS") as stream:
            raw = stream.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("Release checksum list is too large")
        for name, expected in _checksums(raw.decode("utf-8")).items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with _release_file(source, name) as stream, path.open("xb") as target:
                shutil.copyfileobj(stream, target)
            if _file_hash(path) != expected:
                raise ValueError(f"Checksum mismatch for {name}")
        (root / "SHA256SUMS").write_bytes(raw)
        key = verify_release(root)
        root.rename(output)
    return key


def rebuild(
    config: Config,
    key_file: Path,
    output: Path,
    *,
    reference: Path | None = None,
    selectors: Sequence[str] = (),
    limit: int | None = None,
) -> bool:
    """Regenerate manifest rows and record whether they match the rebuild key."""
    key = msgspec.json.decode(key_file.read_bytes(), type=ReleaseKey)
    config = replace(config, seed=key.root_seed)
    expected: Manifest | None = (
        verify_manifest(reference) if reference is not None else None
    )
    if expected is not None and expected.merkle_root != key.manifest_root:
        raise ValueError("Reference manifest does not match the rebuild key")
    result = build_manifest(config, output, selectors=selectors, limit=limit)
    canonical = key.package_version == version(
        "synth-plot"
    ) and key.config_hash == _config_hash(config)
    if expected is None:
        canonical = canonical and result.merkle_root == key.manifest_root
    else:
        names = {subset.name for subset in subset_selection(selectors)}
        selected = tuple(
            item
            for item in expected.samples
            if item.subset in names and (limit is None or item.index < limit)
        )
        canonical = canonical and selected == result.samples
    _write_json(
        output.with_suffix(".status.json"),
        {
            "canonical": canonical,
            "rebuilt_manifest_root": result.merkle_root,
            "reference_manifest_root": key.manifest_root,
        },
    )
    return canonical
