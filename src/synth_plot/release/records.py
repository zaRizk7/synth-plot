"""Rebuild keys and configuration identity for dataset releases."""

from __future__ import annotations

from msgspec import Struct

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
    annotation_version: AnnotationDigestVersion = 1
    config_bound: _ConfigBound = False
