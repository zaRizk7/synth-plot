"""Read and write the ZIP sample bundle format."""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile, ZipInfo
from zlib import error as DeflateError

import numpy as np
from msgspec import convert, to_builtins
from msgspec.json import decode as decode_json
from PIL import Image

from ..dataset import SCHEMA, Generator
from ..sample.coordinates import AxisScale, Coordinates, swap_archive_plot_bounds
from ..sample.records import INSTANCE_ARRAYS, Instance, Profile, Sample
from ..spec.records import (
    SEMANTICS_VERSION,
    SPEC_FORMAT,
    SPEC_SCHEMA_VERSION,
    SampleSpec,
    validate_versions,
)
from ..utils.digest import byte_sha256, identity_digest
from ..utils.files import temporary_path
from ..utils.images import decode_rgb, encode_png
from ..utils.serialization import encode_standard_json, write_json
from ..utils.workers import ordered_spawn
from .files import atomic_json, lock_writer
from .metadata import RENDERER


def _file(root: Path, index: int) -> Path:
    """Return the expected ZIP bundle path for an index.

    Args:
        root: Root directory of the source tree, archive, or release.
        index: Zero-based sample index.

    Returns:
        The expected ZIP bundle path for an index.
    """
    return root / f"{index:09d}.zip"


def _write_bundle(path: Path, sample: Sample, configuration: str) -> None:
    """Write a sample and its configuration identity to a ZIP bundle.

    Args:
        path: Destination ZIP bundle path.
        sample: Chart image and its aligned annotations.
        configuration: Digest of the generation settings expected by the reader
            or writer.
    """
    arrays = dict(sample.maps)
    records = []
    if sample.target_coverage is not None:
        arrays["_target_coverage"] = sample.target_coverage
    for item in (
        sample.target_paths if sample.target_paths is not None else sample.instances
    ):
        records.append(
            {
                "id": item.id,
                "attributes": item.attributes,
                "observation_count": item.observation_count,
            }
        )
        for name in INSTANCE_ARRAYS:
            arrays[f"instance_{item.id}_{name}"] = getattr(item, name)
    with temporary_path(path.parent) as temp:
        metadata: dict[str, object] = {
            "sample": sample.metadata,
            "configuration": configuration,
            "instances": records,
            "maps": sorted(sample.maps),
            "coordinates": swap_archive_plot_bounds(sample.coordinates).settings(),
            "image_digest": byte_sha256(sample.image.tobytes()),
        }
        if sample.target_paths is not None:
            metadata["target_paths_only"] = True
        if sample.target_profile is not None:
            metadata["target_profile"] = to_builtins(sample.target_profile)
        with ZipFile(temp, "w") as bundle, BytesIO() as packed:
            archive_fields_and_options = dict[str, Any](arrays, allow_pickle=False)
            np.savez_compressed(packed, **archive_fields_and_options)
            payload = packed.getvalue()
            metadata["arrays_digest"] = byte_sha256(payload)
            bundle.writestr(
                ZipInfo("rgb.png"), encode_png(Image.fromarray(sample.image))
            )
            bundle.writestr(ZipInfo("arrays.npz"), payload)
            header = encode_standard_json(metadata)
            bundle.writestr(ZipInfo("sample.json"), header)
            bundle.writestr(
                ZipInfo("sample.sha256"), byte_sha256(header).encode("ascii")
            )
        os.replace(temp, path)


def write_sample_files(output: Path, spec: SampleSpec, sample: Sample) -> None:
    """Write a chart, targets, and specification to a new directory.

    Args:
        output: Path at which to write the result.
        spec: Resolved specification for one chart.
        sample: Chart image and its aligned annotations.
    """
    output.mkdir(parents=True)
    _write_bundle(output / "sample.zip", sample, spec.config_hash)
    write_json(output / "spec.json", spec.document())


def _header(bundle: ZipFile) -> Any:
    """Return the decoded archive header.

    Args:
        bundle: Open ZIP file containing the sample.

    Returns:
        The decoded archive header.

    Raises:
        ValueError: The ZIP bundle has an invalid checksum or schema.
    """
    header = bundle.read("sample.json")
    try:
        expected_digest = bundle.read("sample.sha256")
    except KeyError as exc:
        raise ValueError("Sample header checksum is missing") from exc
    if byte_sha256(header).encode("ascii") != expected_digest:
        raise ValueError("Sample header checksum mismatch")
    info = decode_json(header)
    if info["sample"]["schema"] != SCHEMA:
        raise ValueError(f"Unsupported sample schema {info['sample']['schema']}")
    if info["sample"].get("spec_format") != SPEC_FORMAT:
        raise ValueError("Unsupported sample specification format")
    validate_versions(
        info["sample"].get("spec_schema_version"),
        info["sample"].get("semantics_version"),
    )
    return info


def _read_bundle(path: Path, configuration: str, split: str, index: int) -> Sample:
    """Read a ZIP bundle and check its index and configuration identity.

    Args:
        path: Path to the stored ZIP sample bundle.
        configuration: Digest of the generation settings expected by the reader
            or writer.
        split: Name of the generation or evaluation split.
        index: Zero-based sample index.

    Returns:
        An RGB sample and its stored targets.

    Raises:
        ValueError: The bundle identity or stored payload does not match its
            header.
    """
    with ZipFile(path) as bundle:
        info = _header(bundle)
        if (
            info["configuration"] != configuration
            or info["sample"]["index"] != index
            or info["sample"]["split"] != split
        ):
            raise ValueError(f"Sample identity mismatch in {path}")
        image = decode_rgb(bundle.read("rgb.png"))
        if byte_sha256(image.tobytes()) != info["image_digest"]:
            raise ValueError(f"Image checksum mismatch in {path}")
        payload = bundle.read("arrays.npz")
        if byte_sha256(payload) != info.get("arrays_digest"):
            raise ValueError(f"Target array checksum mismatch in {path}")
        records = info["instances"]
        if len({record["id"] for record in records}) != len(records):
            raise ValueError(f"Duplicate series ID in {path}")
        with np.load(BytesIO(payload), allow_pickle=False) as arrays:
            expected_names = set(info["maps"])
            expected_names.update(
                f"instance_{record['id']}_{name}"
                for record in records
                for name in INSTANCE_ARRAYS
            )
            if set(arrays.files) - {"_target_coverage"} != expected_names:
                raise ValueError(
                    f"Target array names do not match the header in {path}"
                )
            maps = {name: arrays[name] for name in info["maps"]}
            retained_coverage = arrays.get("_target_coverage")
            instances = [
                Instance(
                    **record,
                    **{
                        name: arrays[f"instance_{record['id']}_{name}"]
                        for name in INSTANCE_ARRAYS
                    },
                )
                for record in records
            ]
    params = info["coordinates"]
    for axis in ("x", "y"):
        params[axis]["knots"] = tuple(map(tuple, params[axis]["knots"]))
    coordinates = Coordinates(
        AxisScale(**params["x"]),
        AxisScale(**params["y"]),
        tuple(params["scale"]),
        tuple(params["offset"]),
        tuple(params["plot_bounds"]) if params.get("plot_bounds") else None,
    )
    hidden = info.get("target_paths_only", False)
    return Sample(
        image,
        [] if hidden else instances,
        maps,
        info["sample"],
        swap_archive_plot_bounds(coordinates),
        target_paths=instances if hidden else None,
        target_coverage=retained_coverage,
        target_profile=convert(info.get("target_profile"), Profile | None),
    )


def _valid_sample(path: Path, configuration: str, split: str, index: int) -> bool:
    """Return whether a bundle can be read under the expected settings.

    Args:
        path: Expected path to the ZIP bundle.
        configuration: Digest of the generation settings expected by the reader
            or writer.
        split: Name of the generation or evaluation split.
        index: Zero-based sample index.

    Returns:
        Whether a bundle can be read under the expected settings.
    """
    if not path.is_file():
        return False
    try:
        _read_bundle(path, configuration, split, index)
    except (
        BadZipFile,
        DeflateError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        EOFError,
        OSError,
    ):
        return False
    return True


def _generate(index: int, generator: Generator, root: Path, configuration: str) -> None:
    """Generate and write one archive bundle.

    Args:
        index: Zero-based sample index.
        generator: Source that resolves and renders charts by sample index.
        root: Root directory of the source tree, archive, or release.
        configuration: Digest of the generation settings expected by the reader
            or writer.
    """
    path = _file(root, index)
    if not _valid_sample(path, configuration, generator.split, index):
        _write_bundle(path, generator[index], configuration)


def _generate_with_arguments(args: tuple[int, Generator, Path, str]) -> None:
    """Unpack a archive write job for a worker process.

    Args:
        args: Positional arguments or a tuple for one job.
    """
    _generate(*args)


def write_dataset(
    generator: Generator,
    root: str | Path,
    count: int | None = None,
    *,
    workers: int = 1,
) -> None:
    """Write or resume an archive. Publish the manifest after all bundles exist.

    Args:
        generator: Source that resolves and renders charts by sample index.
        root: Root directory of the source tree, archive, or release.
        count: Number of samples or observations to process.
        workers: Number of worker processes. Use one for serial execution.

    Raises:
        ValueError: Existing archive settings differ or the requested count is
            invalid.
    """
    count = generator.resolve_count(count)
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("Workers must be positive")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    configuration = identity_digest(
        [SCHEMA, SPEC_SCHEMA_VERSION, SEMANTICS_VERSION, RENDERER, generator.settings()]
    )
    identity = root / "configuration.json"
    lock = root / ".writer.lock"
    with lock.open("a+b") as handle:
        lock_writer(handle)
        if (root / "shard-configuration.json").exists():
            raise ValueError("This directory contains an indexed shard archive")
        if identity.exists():
            if decode_json(identity.read_bytes())["configuration"] != configuration:
                raise ValueError("Archive configuration differs from generator")
        else:
            atomic_json(identity, {"configuration": configuration})
        if manifest.exists():
            previous = Archive(root)
            if previous.configuration != configuration or count < len(previous):
                raise ValueError("Cannot change the configuration or shrink an archive")
        jobs = ((index, generator, root, configuration) for index in range(count))
        for _ in ordered_spawn(_generate_with_arguments, jobs, workers):
            pass
        atomic_json(
            manifest,
            {
                "schema": SCHEMA,
                "count": count,
                "split": generator.split,
                "configuration": configuration,
                "renderer": RENDERER,
            },
        )


class Archive:
    """Read-only index over ZIP sample bundles.

    Attributes:
        root: Resolved archive directory.
        count: Sample count stored in the manifest.
        split: Split name stored in the manifest.
        configuration: Generation settings digest stored in the manifest.
    """

    def __init__(self, root: Path):
        """Read the manifest and retain its archive directory.

        Args:
            root: Root directory of the source tree, archive, or release.

        Raises:
            ValueError: The manifest does not identify a supported ZIP archive.
        """
        self.root = root.resolve()
        manifest = decode_json((root / "manifest.json").read_bytes())
        if manifest["schema"] != SCHEMA:
            raise ValueError(f"Unsupported archive schema {manifest['schema']}")
        self.count: int = manifest["count"]
        self.split: str = manifest["split"]
        self.configuration: str = manifest["configuration"]

    def __len__(self) -> int:
        """Return the number of samples declared in the manifest.

        Returns:
            The number of samples declared in the manifest.
        """
        return self.count

    def __getitem__(self, index: int) -> Sample:
        """Load the indexed ZIP sample and verify its configuration.

        Args:
            index: Zero-based sample index.

        Returns:
            The sample from the indexed archive bundle.

        Raises:
            IndexError: The requested index is outside the stored sample range.
        """
        if not 0 <= index < self.count:
            raise IndexError(index)
        return _read_bundle(
            _file(self.root, index), self.configuration, self.split, index
        )
