"""Build, verify, and select immutable evaluation manifests.

Build manifests from named evaluation reservations. Verify the Merkle root
before selecting rows for downstream use.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np
from msgspec import Struct, field
from msgspec.json import decode as decode_json
from PIL import Image

from .._digest import byte_sha256
from ..serialization import pretty_json
from ..spec.records import canonical_bytes
from ..spec.replay import make_sample
from ..workers import ordered_spawn
from .audit import shortcuts
from .quotas import get_subset, planned_sources, subset_selection
from .reference import group_keys

if TYPE_CHECKING:
    from ..config.records import Config
    from ..dataset import Generator


class ManifestSample(Struct, frozen=True, forbid_unknown_fields=True):
    """Identity, fingerprints, and evaluation tags for one sample.

    Attributes:
        split: Name of the sample split.
        subset: Named evaluation reservation, if one is selected.
        index: Zero-based sample index within its split or reservation.
        config_hash: Digest of the effective generation settings.
        sample_id: Digest of the canonical resolved sample specification.
        schema_version: Version of the sample specification fields.
        semantics_version: Version of rendering and target generation behavior.
        spec_digest: Digest of the canonical encoded specification.
        image_digest: Digest of the decoded RGB pixel bytes.
        annotation_digest: Digest of the sample's annotation data.
        provenance: Expression digest or constraints on its allowed hash
            buckets.
        geometry: Fingerprint of observed positions and path connections.
        groups: Fingerprints for expression structure, function shape, and
            layout.
        features: Categorical features used in split association checks.
        perceptual_hash: Perceptual fingerprint for near-duplicate image checks.
        shortcuts: Metrics for simple image-only or layout-only baselines.
    """

    split: str
    subset: str
    index: int
    config_hash: str
    sample_id: str
    schema_version: str
    semantics_version: str
    spec_digest: str
    image_digest: str
    annotation_digest: str
    provenance: str
    geometry: str
    groups: dict[str, str]
    features: dict[str, str]
    perceptual_hash: int
    shortcuts: dict[str, float] = field(default_factory=dict)


class Manifest(Struct, frozen=True, forbid_unknown_fields=True):
    """Versioned sample rows and their Merkle root.

    Attributes:
        root_seed: Root seed used to resolve samples in the manifest.
        selectors: Evaluation selectors used to build the manifest.
        samples: Sample rows in manifest order.
        merkle_root: Hash tree root computed from the ordered sample rows.
        parent_hash: Root of the source manifest, if this is a selected subset.
    """

    root_seed: str
    selectors: tuple[str, ...]
    samples: tuple[ManifestSample, ...]
    merkle_root: str
    parent_hash: str | None = None


def _merkle(records: Sequence[ManifestSample]) -> str:
    """Return the Merkle root of the ordered sample rows.

    Args:
        records: Ordered records used to compute the manifest root.

    Returns:
        The Merkle root of the ordered sample rows.
    """
    leaves = [hashlib.sha256(canonical_bytes(record)).digest() for record in records]
    while len(leaves) > 1:
        if len(leaves) % 2:
            leaves.append(leaves[-1])
        leaves = [
            hashlib.sha256(leaves[index] + leaves[index + 1]).digest()
            for index in range(0, len(leaves), 2)
        ]
    return leaves[0].hex() if leaves else hashlib.sha256(b"").hexdigest()


def _record_sample(job: tuple[Generator, int]) -> ManifestSample:
    """Render or resolve a sample and record its split fingerprints.

    Args:
        job: Args and settings for one worker operation.

    Returns:
        The evaluated sample's identity and split audit features.

    Raises:
        ValueError: The sample has no reservation or lacks required
            fingerprints.
    """
    source, index = job
    if source.subset is None:
        raise ValueError("Manifest samples require a named subset")
    spec = source.spec(index)
    sample = make_sample(
        spec, profile=source.profile, font_assets=source.space.drawing.font_files
    )
    array_digest = hashlib.sha256(
        canonical_bytes([sample.metadata, sample.coordinates.settings()])
    )
    for name, array in sorted(sample.maps.items()):
        array_digest.update(canonical_bytes((name, array.shape, array.dtype.str)))
        array_digest.update(array.tobytes())
    for item in sample.instances:
        array_digest.update(canonical_bytes([item.id, item.attributes]))
        for array in (
            item.observations_data,
            item.path_image,
            item.edges,
            item.visible,
        ):
            array_digest.update(array.tobytes())
    grid = np.asarray(Image.fromarray(sample.image).convert("L").resize((9, 8)))
    difference = np.packbits(grid[:, 1:] > grid[:, :-1]).tobytes()
    provenance = sample.metadata["provenance"]
    geometry = sample.metadata["geometry"]
    if not isinstance(provenance, str) or not isinstance(geometry, str):
        raise ValueError(f"Invalid provenance or geometry for {source.subset}[{index}]")
    return ManifestSample(
        source.split,
        source.subset,
        index,
        spec.config_hash,
        spec.sample_id,
        spec.schema_version,
        spec.semantics_version,
        byte_sha256(spec.encode()),
        byte_sha256(sample.image.tobytes()),
        array_digest.hexdigest(),
        provenance,
        geometry,
        group_keys(spec),
        {
            "content": spec.content.curves[0].expression.name,
            "appearance": spec.appearance.style,
            "annotation": "points" if source.profile.points else "other",
            "distribution": str(sample.metadata.get("distribution", "")),
            "ood_distance": str(sample.metadata.get("ood_distance", "")),
            "selection_allowed": str(sample.metadata.get("selection_allowed", "")),
        },
        int.from_bytes(difference, "big"),
        shortcuts(sample),
    )


def build_manifest(
    config: Config,
    output: Path,
    *,
    selectors: Sequence[str] = (),
    limit: int | None = None,
    workers: int = 1,
) -> Manifest:
    """Render, fingerprint, and write a new manifest for selected prefixes.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        output: Path at which to write the result.
        selectors: Evaluation namespace selectors in the requested order.
        limit: Maximum number of items to process. Where optional, omit for all
            items.
        workers: Number of worker processes. Use one for serial execution.

    Returns:
        The manifest written to the requested path.
    """
    jobs = (
        (source, index)
        for _, source, count in planned_sources(config, selectors, limit)
        for index in range(count)
    )
    records = tuple(ordered_spawn(_record_sample, jobs, workers))
    result = Manifest(config.seed, tuple(selectors), records, _merkle(records))
    return _write_manifest(output, result)


def _write_manifest(output: Path, manifest: Manifest) -> Manifest:
    """Create a manifest file and return the record that was written.

    Args:
        output: Path at which to write the result.
        manifest: Typed sample manifest or shard archive metadata.

    Returns:
        The same manifest that was written to disk.
    """
    with NamedTemporaryFile(dir=output.parent, delete=False) as writer:
        temporary = Path(writer.name)
        try:
            writer.write(pretty_json(manifest) + b"\n")
            writer.close()
            verify_manifest(temporary)
            os.link(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    return manifest


def verify_manifest(path: Path, *, config: Config | None = None) -> Manifest:
    """Validate a manifest's typed payload, hash tree, and sample keys.

    Args:
        path: Path to the manifest JSON file.
        config: Effective configuration. For CLI commands, paths of overlays in
            order.

    Returns:
        The decoded manifest with a verified identity.

    Raises:
        ValueError: The manifest contains invalid, repeated, or mismatched
            records.
    """
    result = decode_json(path.read_bytes(), type=Manifest)
    if _merkle(result.samples) != result.merkle_root:
        raise ValueError("Manifest digest does not match its sample records")
    keys: set[tuple[str, int]] = set()
    ids: set[str] = set()
    for sample in result.samples:
        subset = get_subset(sample.split, sample.subset)
        key = (subset.name, sample.index)
        if key in keys or sample.sample_id in ids or sample.index < 0:
            raise ValueError(f"Invalid or repeated manifest key {key}")
        keys.add(key)
        ids.add(sample.sample_id)
    if config is not None:
        if config.seed != result.root_seed:
            raise ValueError(
                "Manifest root seed does not match the verification config"
            )
        sources = {
            item.name: config.generator(split=item.split, subset=item.name)
            for item in subset_selection(result.selectors)
        }
        for sample in result.samples:
            if (
                sample.subset not in sources
                or _record_sample((sources[sample.subset], sample.index)) != sample
            ):
                raise ValueError(
                    f"Manifest sample does not match {sample.subset}[{sample.index}]"
                )
    return result


def select_manifest(source: Path, output: Path, selectors: Sequence[str]) -> Manifest:
    """Write a verified subset with a parent manifest hash.

    Args:
        source: Path to the source manifest JSON file.
        output: Path at which to write the result.
        selectors: Evaluation namespace selectors in the requested order.

    Returns:
        The written manifest containing the selected subsets.
    """
    parent = verify_manifest(source)
    selected = {item.name for item in subset_selection(selectors)}
    records = tuple(item for item in parent.samples if item.subset in selected)
    result = Manifest(
        parent.root_seed,
        tuple(selectors),
        records,
        _merkle(records),
        parent.merkle_root,
    )
    return _write_manifest(output, result)
