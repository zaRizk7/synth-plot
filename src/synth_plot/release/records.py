"""Rebuild keys and configuration identity for dataset releases."""

from __future__ import annotations

from msgspec import Struct

from ..config.records import Config
from ..sample.types import ConfigHash
from ..spec.records import canonical_bytes
from ..utils.digest import byte_sha256
from .types import _DatasetVersion, _ManifestRoot, _PackageVersion, _RootSeed

DATASET_VERSION = "1.0.0"


class ReleaseKey(Struct, frozen=True, forbid_unknown_fields=True):
    """Hashes and versions needed to reconstruct a dataset release."""

    dataset_version: _DatasetVersion
    package_version: _PackageVersion
    config_hash: ConfigHash
    root_seed: _RootSeed
    manifest_root: _ManifestRoot


def _config_hash(config: Config) -> str:
    """Return the hash of the effective config without local font paths.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.

    Returns:
        The hash of the effective config without local font paths.
    """
    return byte_sha256(canonical_bytes(config.document(include_font_paths=False)))
