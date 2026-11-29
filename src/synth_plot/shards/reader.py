"""Provide indexed access to materialized and spec-only samples."""

from io import BytesIO
from pathlib import Path

import msgspec
import numpy as np
from PIL import Image

from ..font_assets import FontRegistry
from ..model import Sample
from ..spec import SampleSpec, make_sample
from ..storage import RENDERER
from .index import ShardIndex, ShardManifest, read_member, shard_paths
from .records import Record, unpack_sample


class ShardArchive:
    def __init__(self, root: Path, *, font_assets: FontRegistry | None = None) -> None:
        self.font_assets = dict(font_assets or {})
        self.root = root.resolve()
        self.manifest = msgspec.json.decode(
            (root / "manifest.json").read_bytes(), type=ShardManifest
        )
        self.split = self.manifest.split
        if self.manifest.count < 0 or self.manifest.shard_size < 1:
            raise ValueError("Invalid shard manifest count or size")
        if self.manifest.format == "spec" and self.manifest.renderer != tuple(RENDERER):
            raise ValueError("Spec archive requires its original renderer environment")

    def __len__(self) -> int:
        return self.manifest.count

    def __getitem__(self, index: int) -> Sample:
        if not 0 <= index < len(self):
            raise IndexError(index)
        ordinal, slot = divmod(index, self.manifest.shard_size)
        tar, idx = shard_paths(self.root, ordinal)
        table = msgspec.json.decode(idx.read_bytes(), type=ShardIndex)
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
            record = msgspec.msgpack.decode(
                read_member(archive, entry.record), type=Record
            )
            spec = msgspec.msgpack.decode(record.spec, type=SampleSpec)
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
