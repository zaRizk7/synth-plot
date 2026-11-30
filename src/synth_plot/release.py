"""Prepare and check portable dataset release candidates.

Use prepare_release to create a local candidate. Use verify_release or
fetch_release to check its declared files before use.
"""

from __future__ import annotations

import shutil
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from http.client import HTTPSConnection
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Protocol
from urllib.parse import quote, urlsplit

from msgspec import Struct
from msgspec.json import decode as decode_json
from msgspec.structs import replace

from .archive_files import byte_sha256, file_sha256
from .config import Config, load_config
from .serialization import write_json
from .shards.reader import ShardArchive
from .shards.writer import write_shards
from .spec import canonical_bytes
from .split.manifest import Manifest, build_manifest, verify_manifest
from .split.quotas import check_capacity, subset_selection

DATASET_VERSION = "1.0.0"


class ReleaseKey(Struct, frozen=True, forbid_unknown_fields=True):
    """Hashes and versions needed to reconstruct a dataset release.

    Attributes:
        dataset_version: Version of the generated dataset release.
        package_version: Version of the package that generated the release.
        config_hash: Digest of the effective generation settings.
        root_seed: Root seed used to resolve samples in the manifest.
        manifest_root: Merkle root of the release manifest.
    """

    dataset_version: str
    package_version: str
    config_hash: str
    root_seed: str
    manifest_root: str


def _config_hash(config: Config) -> str:
    """Return the hash of the effective config without local font paths.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.

    Returns:
        The hash of the effective config without local font paths.
    """
    return byte_sha256(canonical_bytes(config.document(include_font_paths=False)))


def prepare_release(
    config: Config,
    output: Path,
    *,
    lock: Path,
    selectors: Sequence[str] = (),
    limit: int | None = None,
    workers: int = 1,
) -> ReleaseKey:
    """Prepare a local release candidate with an immutable checksum list.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        output: Path at which to write the result.
        lock: Path to the dependency lock file copied into the release.
        selectors: Evaluation namespace selectors in the requested order.
        limit: Maximum number of items to process. Where optional, omit for all
            items.
        workers: Number of worker processes. Use one for serial execution.

    Returns:
        The key required to reproduce the release manifest.

    Raises:
        FileExistsError: The output directory already exists.
    """
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(
        prefix=".synth-plot-release-", dir=output.parent
    ) as temporary:
        root = Path(temporary)
        write_json(
            root / "capacity.json",
            check_capacity(config, selectors=selectors, limit=limit),
        )
        manifest = build_manifest(
            config,
            root / "manifest.json",
            selectors=selectors,
            limit=limit,
            workers=workers,
        )
        key = ReleaseKey(
            DATASET_VERSION,
            version("synth-plot"),
            _config_hash(config),
            config.seed,
            manifest.merkle_root,
        )
        write_json(root / "rebuild-key.json", key)
        write_json(root / "config.json", config.document())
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
            f"{file_sha256(path)}  {path.relative_to(root).as_posix()}\n"
            for path in sorted(root.rglob("*"))
            if path.is_file()
        ]
        (root / "SHA256SUMS").write_text("".join(checksums), encoding="utf-8")
        verify_release(root)
        root.rename(output)
    return key


def _checksums(text: str) -> dict[str, str]:
    """Parse and validate the checksum list for a release.

    Args:
        text: Input text to parse.

    Returns:
        Expected SHA-256 digests keyed by safe relative paths.

    Raises:
        ValueError: A checksum line has an invalid digest or unsafe or repeated
            path.
    """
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
    """Verify file checksums, configuration identity and manifest identity.

    Args:
        root: Root directory of the source tree, archive, or release.

    Returns:
        The verified key for the release.

    Raises:
        ValueError: A release member is missing, unsafe, corrupt, or mismatched.
    """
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
            or file_sha256(path) != expected
        ):
            raise ValueError(f"Checksum mismatch for {name}")
    key = decode_json((root / "rebuild-key.json").read_bytes(), type=ReleaseKey)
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
    """Common read interface for local files and HTTPS responses."""

    def read(self, size: int = -1, /) -> bytes:
        """Return up to size bytes, or read to the end when size is negative."""
        ...


@contextmanager
def _release_file(source: str, name: str) -> Iterator[_Readable]:
    """Open a local or HTTPS release file for streaming.

    Args:
        source: Local release directory or HTTPS release URL.
        name: Safe path to a member relative to the release root.

    Yields:
        An open binary reader for one release file.

    Raises:
        OSError: The remote response length does not match the expected file
            size.
        ValueError: The member path is unsafe or the source is neither local nor
            HTTPS.
    """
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
    """Download or copy files, then publish the verified directory locally.

    Args:
        source: Local release directory or HTTPS release URL.
        output: Path at which to write the result.

    Returns:
        The verified key for the copied release.

    Raises:
        FileExistsError: The output directory already exists.
        ValueError: The source or its checksums fail validation.
    """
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
            if file_sha256(path) != expected:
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
    workers: int = 1,
) -> bool:
    """Regenerate manifest rows and record whether they match the rebuild key.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        key_file: Path to the stored rebuild key.
        output: Path at which to write the result.
        reference: Optional path to a manifest for comparison.
        selectors: Evaluation namespace selectors in the requested order.
        limit: Maximum number of items to process. Where optional, omit for all
            items.
        workers: Number of worker processes. Use one for serial execution.

    Returns:
        True if the rebuilt manifest agrees with the stored release identity.

    Raises:
        ValueError: The reference manifest does not match the supplied key.
    """
    key = decode_json(key_file.read_bytes(), type=ReleaseKey)
    config = replace(config, seed=key.root_seed)
    expected: Manifest | None = (
        verify_manifest(reference) if reference is not None else None
    )
    if expected is not None and expected.merkle_root != key.manifest_root:
        raise ValueError("Reference manifest does not match the rebuild key")
    result = build_manifest(
        config, output, selectors=selectors, limit=limit, workers=workers
    )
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
    write_json(
        output.with_suffix(".status.json"),
        {
            "canonical": canonical,
            "rebuilt_manifest_root": result.merkle_root,
            "reference_manifest_root": key.manifest_root,
        },
    )
    return canonical
