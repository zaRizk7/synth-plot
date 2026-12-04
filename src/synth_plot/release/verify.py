"""Verify dataset release checksums and frozen manifests."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path, PurePosixPath
from re import sub
from tomllib import load as load_toml

from msgspec.json import decode as decode_json
from packaging.specifiers import Specifier
from packaging.utils import canonicalize_name
from packaging.version import Version

from ..config.loader import load_config
from ..split.manifest import ManifestSample, verify_manifest
from ..storage.shards.reader import ShardArchive
from ..utils.digest import file_sha256
from .records import ReleaseKey

_UV_LOCK_FORMAT_VERSION = 1
_UV_MAX_LOCK_REVISION = (1 << 32) - 1
_UV_RESERVED_VERSION_COMPONENT = (1 << 64) - 1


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


def _parse_lock_version(value: str) -> tuple[Version, tuple[int | str, ...]]:
    """Validate a lock version and return its comparison value.

    Args:
        value: A package version or a version from a Python constraint.

    Returns:
        The public version and its normalized local components.

    Raises:
        ValueError: The syntax is invalid or a public component exceeds uv's limit.
    """
    trimmed = value.strip(" \t\n\r\f")
    if not trimmed.isascii() or trimmed != trimmed.strip():
        raise ValueError("Invalid whitespace or character in version")
    public, separator, local = trimmed.partition("+")
    public = sub(r"[0-9]+", lambda match: match[0].lstrip("0") or "0", public)
    checked = Version(public + separator + sub(r"[0-9]+", "0", local))
    version = Version(checked.public)
    components = (
        version.epoch,
        *version.release,
        version.pre[1] if version.pre else 0,
        version.post or 0,
        version.dev or 0,
    )
    if max(components) >= _UV_RESERVED_VERSION_COMPONENT:
        raise ValueError("Version component is out of range")
    local_components: list[int | str] = []
    if separator:
        for part in sub(r"[-_]", ".", local.lower()).split("."):
            significant = part.lstrip("0") or "0"
            if part.isascii() and part.isdigit() and len(significant) <= 20:
                numeric = int(significant)
                if numeric <= _UV_RESERVED_VERSION_COMPONENT:
                    local_components.append(numeric)
                    continue
            local_components.append(part)
    return version, tuple(local_components)


def _validate_python_constraint(constraint: str) -> None:
    """Check Python version clauses against uv's metadata limits.

    Args:
        constraint: Python version constraint from the lock file.

    Raises:
        ValueError: A clause has invalid syntax or exceeds uv's numeric limits.
    """
    if constraint == "":
        return
    try:
        if any("\x1c" <= character <= "\x1f" for character in constraint):
            raise ValueError("Invalid whitespace in version constraint")
        for clause in constraint.split(","):
            specifier = Specifier(clause)
            operand = specifier.version
            if specifier.operator in {"==", "!="}:
                operand = operand.removesuffix(".*")
            _parse_lock_version(operand)
    except ValueError as exc:
        raise ValueError("Lock file has invalid Python version metadata") from exc


def validate_lock_version(path: Path, package_version: str) -> None:
    """Require the lock to identify the same package as the rebuild key.

    Args:
        path: Path to the release dependency lock.
        package_version: Synth-plot version in the rebuild key.

    Raises:
        ValueError: The lock metadata is invalid or the package version differs.
    """
    with path.open("rb") as handle:
        lock = load_toml(handle)
    format_version = lock.get("version")
    requires_python = lock.get("requires-python")
    if type(format_version) is not int or not isinstance(requires_python, str):
        raise ValueError("Lock file is missing valid format or Python version metadata")
    if format_version != _UV_LOCK_FORMAT_VERSION:
        raise ValueError(f"Unsupported lock format version {format_version}")
    revision = lock.get("revision", 0)
    if type(revision) is not int or not 0 <= revision <= _UV_MAX_LOCK_REVISION:
        raise ValueError("Lock file has invalid revision metadata")
    _validate_python_constraint(requires_python)
    packages = lock.get("package")
    if not isinstance(packages, list):
        raise ValueError("Lock package version requires a synth-plot package entry")
    versions = [
        package.get("version")
        for package in packages
        if isinstance(package, dict)
        and isinstance(name := package.get("name"), str)
        and canonicalize_name(name) == "synth-plot"
    ]
    try:
        matches = (
            len(versions) == 1
            and isinstance(locked := versions[0], str)
            and _parse_lock_version(locked) == _parse_lock_version(package_version)
        )
    except ValueError as exc:
        raise ValueError("Lock package version metadata is invalid") from exc
    if not matches:
        raise ValueError(
            f"Lock package version does not match synth-plot {package_version}"
        )


def _verify_checksums(root: Path) -> dict[str, str]:
    """Validate the checksummed file inventory in the release directory.

    Returns:
        The verified checksums by relative path.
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
    return checksums


def _verify_evaluation_shard(
    root: Path,
    subset: str,
    rows: list[ManifestSample],
    checksums: dict[str, str],
) -> None:
    """Check one evaluation archive against the corresponding manifest rows."""
    count = len(rows)
    if f"{subset}/manifest.json" not in checksums:
        raise ValueError(f"Missing evaluation shard manifest for {subset}")
    archive = ShardArchive(root / subset)
    if (
        len(archive) != count
        or archive.manifest.subset != subset
        or archive.manifest.format != "shard"
    ):
        raise ValueError(f"Evaluation shard count or format does not match {subset}")
    size = archive.manifest.shard_size
    for number in range((count + size - 1) // size):
        for extension in ("json", "tar"):
            if f"{subset}/{number:06}.{extension}" not in checksums:
                raise ValueError(f"Missing evaluation shard file for {subset}")
    for index, (row, fingerprints) in enumerate(
        zip(
            sorted(rows, key=lambda row: row.index),
            archive.materialized_fingerprints(),
            strict=True,
        )
    ):
        if (row.index, row.split) != (index, archive.split) or (
            row.sample_id,
            row.spec_digest,
            row.image_digest,
            row.annotation_digest,
        ) != fingerprints:
            raise ValueError(
                f"Evaluation shard identity does not match {subset}[{index}]"
            )


def verify_release(root: Path) -> ReleaseKey:
    """Verify file checksums, configuration identity and manifest identity.

    Args:
        root: Root directory of the source tree, archive, or release.

    Returns:
        The verified key for the release.

    Raises:
        ValueError: A release member is missing, unsafe, corrupt, or mismatched.
    """
    checksums = _verify_checksums(root)
    key = decode_json((root / "rebuild-key.json").read_bytes(), type=ReleaseKey)
    validate_lock_version(root / "uv.lock", key.package_version)
    manifest = verify_manifest(root / "manifest.json")
    if (
        manifest.merkle_root != key.manifest_root
        or manifest.root_seed != key.root_seed
        or manifest.annotation_version != key.annotation_version
    ):
        raise ValueError("Release manifest does not match its rebuild key")
    config = load_config(root / "config.json")
    if config.seed != key.root_seed or config.fingerprint() != key.config_hash:
        raise ValueError("Release configuration does not match its rebuild key")
    config_hash = manifest.release_config_hash
    if config_hash != key.config_hash:
        raise ValueError("Release configuration does not match its frozen manifest")
    evaluation: dict[str, list[ManifestSample]] = defaultdict(list)
    for row in manifest.samples:
        if row.split != "train":
            evaluation[row.subset].append(row)
    for subset, rows in evaluation.items():
        _verify_evaluation_shard(root, subset, rows, checksums)
    return key
