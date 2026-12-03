"""Dispatch archive readers and audit archives across splits."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from msgspec.json import decode as decode_json

from ..config.types import FontRegistry
from ..utils.digest import byte_sha256
from .bundles import Archive

if TYPE_CHECKING:
    from .shards.reader import ShardArchive


type ArchiveFonts = FontRegistry | Callable[[str], FontRegistry]


def open_archive(
    root: Path, *, font_assets: ArchiveFonts | None = None
) -> Archive | ShardArchive:
    """Open an indexed shard directory or a ZIP archive.

    Args:
        root: Root directory of the source tree, archive, or release.
        font_assets: Registry that maps custom font names to local TTF or OTF
            files, or a function that returns that mapping for a split.

    Returns:
        The reader appropriate to the archive's stored format.
    """
    header = decode_json((root / "manifest.json").read_bytes())
    if header.get("format") in ("shard", "spec"):
        from .shards.reader import ShardArchive

        if callable(font_assets):
            split = header.get("split")
            font_assets = font_assets(split) if isinstance(split, str) else None
        return ShardArchive(root, font_assets=font_assets)
    return Archive(root)


def audit_splits(
    roots: Iterable[str | Path], *, font_assets: ArchiveFonts | None = None
) -> list[dict[str, Any]]:
    """Report duplicate geometry or images and provenance shared across splits.

    Args:
        roots: Paths to the archives to compare.
        font_assets: Custom font registry or a function that resolves it by split.

    Returns:
        Details of shared provenance, geometry, or pixels across splits.

    Raises:
        ValueError: An archive declares an unexpected number of samples.
    """
    seen: dict[tuple[str, str], tuple[str, int, str]] = {}
    findings = []
    for root in roots:
        archive = open_archive(Path(root), font_assets=font_assets)
        for index in range(len(archive)):
            sample = archive[index]
            metadata = sample.metadata
            provenance, geometry = metadata["provenance"], metadata["geometry"]
            curves = metadata["curve_provenance"]
            if not (
                isinstance(provenance, str)
                and isinstance(geometry, str)
                and isinstance(curves, list)
                and all(isinstance(value, str) for value in curves)
            ):
                raise ValueError(f"Invalid provenance in {archive.root}[{index}]")
            current = (archive.split, index, str(archive.root))
            for key, value in (
                ("provenance", provenance),
                ("geometry", geometry),
                ("image", byte_sha256(sample.image.tobytes())),
                *(
                    ("curve_provenance", value)
                    for value in set(curves)
                    if isinstance(value, str)
                ),
            ):
                previous = seen.setdefault((key, value), current)
                if previous != current and (
                    not key.endswith("provenance") or previous[0] != current[0]
                ):
                    findings.append({"kind": key, "first": previous, "second": current})
    return findings
