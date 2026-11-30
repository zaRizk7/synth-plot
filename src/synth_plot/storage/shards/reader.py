"""Provide indexed access to materialized and spec-only samples.

Use ShardArchive for random sample access. A spec-only archive needs the
renderer and any custom fonts required for replay.
"""

from io import BytesIO
from pathlib import Path

import numpy as np
from msgspec.json import decode as decode_json
from msgspec.msgpack import decode as decode_msgpack
from PIL import Image

from ...config.fonts import FontRegistry
from ...sample.records import Sample
from ...spec.records import SampleSpec
from ...spec.replay import make_sample
from ..metadata import RENDERER
from .index import ShardIndex, ShardManifest, read_member, shard_paths
from .records import Record, unpack_sample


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
        if entry.index != index or (entry.image is None) != (
            self.manifest.format == "spec"
        ):
            raise ValueError(f"Invalid shard entry for sample {index}")
        with tar.open("rb") as archive:
            record = decode_msgpack(read_member(archive, entry.record), type=Record)
            spec = decode_msgpack(record.spec, type=SampleSpec)
            if (spec.sample_id, spec.split, spec.subset, spec.index) != (
                entry.sample_id,
                self.split,
                self.manifest.subset,
                index,
            ):
                raise ValueError(f"Shard sample identity mismatch at {index}")
            if entry.image is None:
                return make_sample(
                    spec, profile=record.profile, font_assets=self.font_assets
                )
            if (
                record.metadata is None
                or record.coordinates is None
                or record.metadata.get("sample_id") != entry.sample_id
            ):
                raise ValueError(f"Missing or mismatched ground truth at {index}")
            with Image.open(BytesIO(read_member(archive, entry.image))) as decoded:
                image = np.array(decoded.convert("RGB"))
        return unpack_sample(record, image, exact=spec.semantics_version > "0.1")
