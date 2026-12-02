"""Prepare dataset releases and rebuild frozen manifests."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from msgspec.json import decode as decode_json
from msgspec.structs import replace

from ..config.records import Config
from ..split.manifest import Manifest, build_manifest, verify_manifest
from ..split.quotas import check_capacity, subset_selection
from ..storage.shards.writer import write_shards
from ..utils.digest import file_sha256
from ..utils.serialization import write_json
from .records import DATASET_VERSION, ReleaseKey
from .verify import verify_release


def prepare_release(
    config: Config,
    output: Path,
    *,
    lock: Path,
    selectors: Sequence[str] = (),
    limit: int | None = None,
    workers: int = 1,
) -> ReleaseKey:
    """Prepare a local release candidate with an immutable checksum list.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        output: Path at which to write the result.
        lock: Path to the dependency lock file copied into the release.
        selectors: Evaluation namespace selectors in the requested order.
        limit: Maximum number of items to process. Where optional, omit for all
            items.
        workers: Number of worker processes. Use one for serial execution.

    Returns:
        The key required to reproduce the release manifest.

    Raises:
        FileExistsError: The output directory already exists.
    """
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(
        prefix=".synth-plot-release-", dir=output.parent
    ) as temporary:
        root = Path(temporary)
        write_json(
            root / "capacity.json",
            check_capacity(config, selectors=selectors, limit=limit),
        )
        manifest = build_manifest(
            config,
            root / "manifest.json",
            selectors=selectors,
            limit=limit,
            workers=workers,
        )
        key = ReleaseKey(
            DATASET_VERSION,
            version("synth-plot"),
            config.fingerprint(),
            config.seed,
            manifest.merkle_root,
            manifest.annotation_version,
            config_bound=True,
        )
        write_json(root / "rebuild-key.json", key)
        write_json(root / "config.json", config.document())
        shutil.copyfile(lock, root / "uv.lock")
        count_by_subset: dict[str, int] = {}
        for record in manifest.samples:
            count_by_subset[record.subset] = count_by_subset.get(record.subset, 0) + 1
        for subset in subset_selection(selectors):
            count = count_by_subset.get(subset.name, 0)
            if count and subset.split != "train":
                generator = config.generator(split=subset.split, subset=subset.name)
                write_shards(generator, root / subset.name, count, workers=workers)
                (root / subset.name / ".writer.lock").unlink()
        counts = "\n".join(
            f"- {name} — {count}" for name, count in sorted(count_by_subset.items())
        )
        (root / "dataset-card.md").write_text(
            "# Synth-plot dataset candidate\n\n"
            "This dataset contains synthetic single-panel line charts and image-aligned targets. "
            "Use the training namespace for fitting and validation for selection. Keep the test "
            "namespace for final evaluation. The training samples can be regenerated from the "
            "resolved config and manifest. The evaluation shards contain PNG images and indexed "
            "MessagePack ground truth.\n\n"
            f"Package {key.package_version}. Intended dataset release {key.dataset_version}.\n\n"
            f"## Included samples\n\n{counts}\n",
            encoding="utf-8",
        )
        checksums = [
            f"{file_sha256(path)}  {path.relative_to(root).as_posix()}\n"
            for path in sorted(root.rglob("*"))
            if path.is_file()
        ]
        (root / "SHA256SUMS").write_text("".join(checksums), encoding="utf-8")
        verify_release(root)
        root.rename(output)
    return key


def rebuild(
    config: Config,
    key_file: Path,
    output: Path,
    *,
    reference: Path | None = None,
    selectors: Sequence[str] = (),
    limit: int | None = None,
    workers: int = 1,
) -> bool:
    """Regenerate manifest rows and record whether they match the rebuild key.

    Args:
        config: Effective configuration. For CLI commands, paths of overlays in
            order.
        key_file: Path to the stored rebuild key.
        output: Path at which to write the result.
        reference: Optional path to a manifest for comparison.
        selectors: Evaluation namespace selectors in the requested order.
        limit: Maximum number of items to process. Where optional, omit for all
            items.
        workers: Number of worker processes. Use one for serial execution.

    Returns:
        True if the rebuilt manifest agrees with the stored release identity.

    Raises:
        ValueError: The reference manifest does not match the supplied key.
    """
    key = decode_json(key_file.read_bytes(), type=ReleaseKey)
    config = replace(config, seed=key.root_seed)
    expected: Manifest | None = (
        verify_manifest(reference) if reference is not None else None
    )
    if expected is not None and (
        expected.merkle_root != key.manifest_root
        or expected.annotation_version != key.annotation_version
        or (expected.release_config_hash is not None) != key.config_bound
        or (
            expected.release_config_hash is not None
            and expected.release_config_hash != key.config_hash
        )
    ):
        raise ValueError("Reference manifest does not match the rebuild key")
    result = build_manifest(
        config,
        output,
        selectors=selectors,
        limit=limit,
        workers=workers,
        annotation_version=key.annotation_version,
        bind_config=key.config_bound,
    )
    canonical = (
        key.package_version == version("synth-plot")
        and key.config_hash == config.fingerprint()
    )
    if expected is None:
        canonical = canonical and result.merkle_root == key.manifest_root
    else:
        names = {subset.name for subset in subset_selection(selectors)}
        selected = tuple(
            item
            for item in expected.samples
            if item.subset in names and (limit is None or item.index < limit)
        )
        canonical = (
            canonical
            and expected.evaluation_version == result.evaluation_version
            and expected.annotation_version == result.annotation_version
            and selected == result.samples
        )
    write_json(
        output.with_suffix(".status.json"),
        {
            "canonical": canonical,
            "rebuilt_manifest_root": result.merkle_root,
            "reference_manifest_root": key.manifest_root,
        },
    )
    return canonical
