"""Rebuild keys and configuration identity for dataset releases."""

from __future__ import annotations

from msgspec import Struct

from .._digest import byte_sha256
from ..config.records import Config
from ..spec.records import canonical_bytes

DATASET_VERSION = "1.0.0"


class ReleaseKey(Struct, frozen=True, forbid_unknown_fields=True):
    """Hashes and versions needed to reconstruct a dataset release.

    Attributes:
        dataset_version: Version of the generated dataset release.
        package_version: Version of the package that generated the release.
        config_hash: Digest of the effective generation settings.
        root_seed: Root seed used to resolve samples in the manifest.
        manifest_root: Merkle root of the release manifest.
    """

    dataset_version: str
    package_version: str
    config_hash: str
    root_seed: str
    manifest_root: str


def _config_hash(config: Config) -> str:
    """Return the hash of the effective config without local font paths.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.

    Returns:
        The hash of the effective config without local font paths.
    """
    return byte_sha256(canonical_bytes(config.document(include_font_paths=False)))
