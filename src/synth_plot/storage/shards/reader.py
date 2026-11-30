"""Provide indexed access to materialized and spec-only samples.

Use ShardArchive for random sample access. A spec-only archive needs the
renderer and any custom fonts required for replay.
"""

from collections.abc import Iterator
from pathlib import Path

from msgspec.json import decode as decode_json

from ...config.types import FontRegistry
from ...sample.fingerprints import ANNOTATION_DIGEST_VERSION, annotation_digest
from ...sample.records import Sample
from ...spec.replay import make_sample
from ...utils.digest import byte_sha256
from ...utils.images import decode_rgb
from ..metadata import RENDERER
from .index import ShardIndex, ShardManifest, read_member, shard_paths
from .records import unpack_sample
from .validation import read_entry


class ShardArchive:
    """Indexed samples backed by tar shards and lazy target decoding.

    Attributes:
        font_assets: Local font registry for replay.
        root: Resolved archive directory.
        manifest: Parsed shard manifest that defines the archive.
        split: Split name stored in the manifest.
    """

    def __init__(self, root: Path, *, font_assets: FontRegistry | None = None) -> None:
        """Read the shard manifest and validate the archive environment.

        Args:
            root: Root directory of the source tree, archive, or release.
            font_assets: Registry that maps custom font names to local TTF or
                OTF files.

        Raises:
            ValueError: The manifest is invalid or spec replay requires another
                renderer.
        """
        self.font_assets = dict(font_assets or {})
        self.root = root.resolve()
        self.manifest = decode_json(
            (root / "manifest.json").read_bytes(), type=ShardManifest
        )
        self.split = self.manifest.split
        if self.manifest.count < 0 or self.manifest.shard_size < 1:
            raise ValueError("Invalid shard manifest count or size")
        if self.manifest.format == "spec" and self.manifest.renderer != tuple(RENDERER):
            raise ValueError("Spec archive requires its original renderer environment")

    def __len__(self) -> int:
        """Return the number of samples declared by the manifest.

        Returns:
            The number of samples declared by the manifest.
        """
        return self.manifest.count

    def __getitem__(self, index: int) -> Sample:
        """Read or replay the indexed sample and verify its identity.

        Args:
            index: Zero-based sample index.

        Returns:
            The rendered or reconstructed sample.

        Raises:
            IndexError: The requested index is outside the archive.
            ValueError: The requested entry is missing, inconsistent, or
                corrupt.
        """
        if not 0 <= index < len(self):
            raise IndexError(index)
        ordinal, slot = divmod(index, self.manifest.shard_size)
        tar, idx = shard_paths(self.root, ordinal)
        table = decode_json(idx.read_bytes(), type=ShardIndex)
        if table.configuration != self.manifest.configuration or slot >= len(
            table.entries
        ):
            raise ValueError(f"Invalid shard index for sample {index}")
        entry = table.entries[slot]
        with tar.open("rb") as archive:
            record, spec = read_entry(archive, entry, self.manifest, index)
            if entry.image is None:
                return make_sample(
                    spec, profile=record.profile, font_assets=self.font_assets
                )
            image = decode_rgb(read_member(archive, entry.image))
        return unpack_sample(record, image, exact=spec.semantics_version > "0.1")

    def materialized_fingerprints(
        self, *, annotation_version: int = ANNOTATION_DIGEST_VERSION
    ) -> Iterator[tuple[str, str, str, str]]:
        """Verify and fingerprint materialized entries in shard order.

        Args:
            annotation_version: Digest contract for the sample annotations.

        Yields:
            The sample ID and digests of its spec, RGB pixels, and annotations.

        Raises:
            ValueError: The archive is spec-only or an entry is inconsistent.
        """
        if self.manifest.format != "shard":
            raise ValueError("Expected a materialized shard archive")
        size = self.manifest.shard_size
        for first in range(0, len(self), size):
            tar, idx = shard_paths(self.root, first // size)
            table = decode_json(idx.read_bytes(), type=ShardIndex)
            stop = min(first + size, len(self))
            if (
                table.configuration != self.manifest.configuration
                or len(table.entries) != stop - first
            ):
                raise ValueError(f"Invalid shard index at sample {first}")
            with tar.open("rb") as archive:
                for index, entry in enumerate(table.entries, start=first):
                    record, spec = read_entry(archive, entry, self.manifest, index)
                    if entry.image is None:
                        raise ValueError(f"Missing shard image at {index}")
                    image = decode_rgb(read_member(archive, entry.image))
                    yield (
                        entry.sample_id,
                        byte_sha256(record.spec),
                        byte_sha256(image.tobytes()),
                        annotation_digest(
                            unpack_sample(
                                record, image, exact=spec.semantics_version > "0.1"
                            ),
                            version=annotation_version,
                        ),
                    )
