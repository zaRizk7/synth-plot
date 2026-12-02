"""Verify dataset release checksums and frozen manifests."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path, PurePosixPath

from msgspec.json import decode as decode_json

from ..config.loader import load_config
from ..split.manifest import ManifestSample, verify_manifest
from ..storage.shards.reader import ShardArchive
from ..utils.digest import file_sha256
from .records import ReleaseKey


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
    if (config_hash is not None) != key.config_bound or (
        config_hash is not None and config_hash != key.config_hash
    ):
        raise ValueError("Release configuration does not match its frozen manifest")
    evaluation: dict[str, list[ManifestSample]] = defaultdict(list)
    for row in manifest.samples:
        if row.split != "train":
            evaluation[row.subset].append(row)
    for subset, rows in evaluation.items():
        count = len(rows)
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
        for index, (row, fingerprints) in enumerate(
            zip(
                sorted(rows, key=lambda row: row.index),
                archive.materialized_fingerprints(
                    annotation_version=manifest.annotation_version
                ),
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
    return key
