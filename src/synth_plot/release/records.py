"""Rebuild keys and configuration identity for dataset releases."""

from __future__ import annotations

from msgspec import Struct

from ..sample.fingerprints import ANNOTATION_DIGEST_VERSION
from ..sample.types import AnnotationDigestVersion, ConfigHash
from .types import (
    _ConfigBound,
    _DatasetVersion,
    _ManifestRoot,
    _PackageVersion,
    _RootSeed,
)

DATASET_VERSION = "1.0.0"


class ReleaseKey(Struct, frozen=True, forbid_unknown_fields=True):
    """Hashes and versions needed to reconstruct a dataset release."""

    dataset_version: _DatasetVersion
    package_version: _PackageVersion
    config_hash: ConfigHash
    root_seed: _RootSeed
    manifest_root: _ManifestRoot
    annotation_version: AnnotationDigestVersion
    config_bound: _ConfigBound

    def __post_init__(self) -> None:
        """Require the current configuration and annotation identity fields."""
        if not self.config_bound:
            raise ValueError("Release key requires a configuration-bound manifest")
        if self.annotation_version != ANNOTATION_DIGEST_VERSION:
            raise ValueError("Unsupported annotation digest version")
