"""Build, verify, and select immutable evaluation manifests.

Build manifests from named evaluation reservations. Verify the Merkle root
before selecting rows for downstream use.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from msgspec import Struct, field
from msgspec.json import decode as decode_json
from PIL import Image

from ..sample.fingerprints import ANNOTATION_DIGEST_VERSION, annotation_digest
from ..sample.types import (
    AnnotationDigestVersion,
    ConfigHash,
    SampleId,
    SampleIndex,
    SplitName,
)
from ..spec.replay import make_sample
from ..utils.digest import byte_sha256
from ..utils.files import temporary_path
from ..utils.serialization import deterministic_msgpack, pretty_json
from ..utils.workers import ordered_spawn
from . import types as field_types
from .audit import shortcuts
from .quotas import definition, get_subset, planned_sources, subset_selection
from .reference import group_keys

if TYPE_CHECKING:
    from ..config.records import Config
    from ..dataset import Generator


class ManifestSample(Struct, frozen=True, forbid_unknown_fields=True):
    """Identity, fingerprints, and evaluation tags for one sample."""

    split: SplitName
    subset: field_types._Subset
    index: SampleIndex
    config_hash: ConfigHash
    sample_id: SampleId
    schema_version: field_types._SchemaVersion
    semantics_version: field_types._SemanticsVersion
    spec_digest: field_types._SpecDigest
    image_digest: field_types._ImageDigest
    annotation_digest: field_types._AnnotationDigest
    provenance: field_types._Provenance
    geometry: field_types._Geometry
    groups: field_types._Groups
    features: field_types._Features
    perceptual_hash: field_types._PerceptualHash
    shortcuts: field_types._Shortcuts = field(default_factory=dict)


class Manifest(Struct, frozen=True, forbid_unknown_fields=True):
    """Versioned sample rows and their Merkle root."""

    root_seed: field_types._RootSeed
    selectors: field_types._Selectors
    samples: field_types._Samples[ManifestSample]
    merkle_root: field_types._MerkleRoot
    parent_hash: field_types._ParentHash = None
    evaluation_version: field_types.EvaluationVersion = 1
    annotation_version: AnnotationDigestVersion = 1
    release_config_hash: field_types._ReleaseConfigHash = None


def _merkle(
    records: Sequence[ManifestSample],
    evaluation_version: int,
    annotation_version: int = 1,
    config_identity: tuple[str, str] | None = None,
) -> str:
    """Return the Merkle root of the ordered sample rows.

    Args:
        records: Ordered records used to compute the manifest root.
        evaluation_version: Reservation policy to bind to the sample rows.
        annotation_version: Digest contract for the sample annotations.
        config_identity: Root seed and effective configuration digest, when bound.

    Returns:
        The Merkle root of the ordered sample rows.
    """
    leaves = [
        hashlib.sha256(deterministic_msgpack(record)).digest() for record in records
    ]
    while len(leaves) > 1:
        if len(leaves) % 2:
            leaves.append(leaves[-1])
        leaves = [
            hashlib.sha256(leaves[index] + leaves[index + 1]).digest()
            for index in range(0, len(leaves), 2)
        ]
    root = leaves[0].hex() if leaves else hashlib.sha256(b"").hexdigest()
    if config_identity is not None:
        return byte_sha256(
            deterministic_msgpack(
                [
                    "synth-plot-configured-manifest",
                    evaluation_version,
                    annotation_version,
                    config_identity,
                    root,
                ]
            )
        )
    if annotation_version != 1:
        return byte_sha256(
            deterministic_msgpack(
                ["synth-plot-manifest", evaluation_version, annotation_version, root]
            )
        )
    if evaluation_version == 1:
        return root
    return byte_sha256(
        deterministic_msgpack(["synth-plot-evaluation", evaluation_version, root])
    )


def _record_sample(
    job: tuple[Generator, int], *, annotation_version: int = ANNOTATION_DIGEST_VERSION
) -> ManifestSample:
    """Render or resolve a sample and record its split fingerprints.

    Args:
        job: Args and settings for one worker operation.
        annotation_version: Digest contract for the sample annotations.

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
    grid = np.asarray(Image.fromarray(sample.image).convert("L").resize((9, 8)))
    difference = np.packbits(grid[:, 1:] > grid[:, :-1]).tobytes()
    provenance = sample.metadata["provenance"]
    geometry = sample.metadata["geometry"]
    if not isinstance(provenance, str) or not isinstance(geometry, str):
        raise ValueError(f"Invalid provenance or geometry for {source.subset}[{index}]")
    points = (
        source.profile.points if annotation_version == 1 else bool(sample.instances)
    )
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
        annotation_digest(sample, version=annotation_version),
        provenance,
        geometry,
        group_keys(spec),
        {
            "content": spec.content.curves[0].expression.name,
            "appearance": spec.appearance.style,
            "annotation": "points" if points else "other",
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
    annotation_version: int = ANNOTATION_DIGEST_VERSION,
    bind_config: bool = True,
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
        annotation_version: Digest contract to use for the sample annotations.
        bind_config: Include the effective configuration in the root. Earlier
            release keys can request their original roots.

    Returns:
        The manifest written to the requested path.

    Raises:
        ValueError: The annotation digest version is unsupported.
    """
    if annotation_version not in (1, ANNOTATION_DIGEST_VERSION):
        raise ValueError("Unsupported annotation digest version")
    jobs = (
        (source, index)
        for _, source, count in planned_sources(config, selectors, limit)
        for index in range(count)
    )
    record = partial(_record_sample, annotation_version=annotation_version)
    records = tuple(ordered_spawn(record, jobs, workers))
    config_hash = config.fingerprint() if bind_config else None
    identity = (config.seed, config_hash) if config_hash is not None else None
    result = Manifest(
        config.seed,
        tuple(selectors),
        records,
        _merkle(records, definition().version, annotation_version, identity),
        evaluation_version=definition().version,
        annotation_version=annotation_version,
        release_config_hash=config_hash,
    )
    return _write_manifest(output, result)


def _write_manifest(output: Path, manifest: Manifest) -> Manifest:
    """Create a manifest file and return the record that was written.

    Args:
        output: Path at which to write the result.
        manifest: Typed sample manifest or shard archive metadata.

    Returns:
        The same manifest that was written to disk.
    """
    with temporary_path(output.parent) as temporary:
        temporary.write_bytes(pretty_json(manifest) + b"\n")
        verify_manifest(temporary)
        os.link(temporary, output)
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
    if result.evaluation_version not in (1, definition().version):
        raise ValueError("Unsupported evaluation policy version")
    if result.annotation_version not in (1, ANNOTATION_DIGEST_VERSION):
        raise ValueError("Unsupported annotation digest version")
    config_hash = result.release_config_hash
    identity = (result.root_seed, config_hash) if config_hash is not None else None
    if (
        _merkle(
            result.samples,
            result.evaluation_version,
            result.annotation_version,
            identity,
        )
        != result.merkle_root
    ):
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
        if result.evaluation_version != definition().version:
            raise ValueError("Manifest uses an earlier evaluation policy")
        if config.seed != result.root_seed:
            raise ValueError(
                "Manifest root seed does not match the verification config"
            )
        if config_hash is not None and config.fingerprint() != config_hash:
            raise ValueError(
                "Manifest configuration does not match the verification config"
            )
        sources = {
            item.name: config.generator(split=item.split, subset=item.name)
            for item in subset_selection(result.selectors)
        }
        for sample in result.samples:
            if (
                sample.subset not in sources
                or _record_sample(
                    (sources[sample.subset], sample.index),
                    annotation_version=result.annotation_version,
                )
                != sample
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
    config_hash = parent.release_config_hash
    identity = (parent.root_seed, config_hash) if config_hash is not None else None
    result = Manifest(
        parent.root_seed,
        tuple(selectors),
        records,
        _merkle(
            records, parent.evaluation_version, parent.annotation_version, identity
        ),
        parent.merkle_root,
        parent.evaluation_version,
        parent.annotation_version,
        config_hash,
    )
    return _write_manifest(output, result)
