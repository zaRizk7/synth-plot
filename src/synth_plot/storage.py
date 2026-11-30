"""Atomic, resumable sample bundles and split audits.

Use open_archive for indexed read access to either archive format. Use
write_dataset to create or repair legacy ZIP archives.
"""

from __future__ import annotations

import os
import platform
from collections.abc import Iterable
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any
from zipfile import BadZipFile, ZipFile, ZipInfo
from zlib import error as DeflateError

import msgspec
import numpy as np
from PIL import Image
from PIL import __version__ as pillow_version

from .archive_files import atomic_json, byte_sha256, lock_writer
from .dataset import SCHEMA, Generator
from .font_assets import FontRegistry
from .model import AxisScale, Coordinates, Instance, Sample
from .render import renderer_versions
from .sampling.keys import digest
from .serialization import legacy_json, write_json
from .spec import SEMANTICS_VERSION, SampleSpec
from .workers import ordered_spawn

if TYPE_CHECKING:
    from .shards.reader import ShardArchive

INSTANCE_ARRAYS = (
    "observations_data",
    "observations_image",
    "observed",
    "path_data",
    "path_image",
    "edges",
    "visible",
    "clipped",
    "ambiguous",
    "visibility",
)
RENDERER = [
    version("synth-plot"),
    platform.python_version(),
    platform.system(),
    platform.machine(),
    renderer_versions()[0],
    np.__version__,
    pillow_version,
    renderer_versions()[1],
]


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
    """Write a sample and its configuration identity to a legacy ZIP bundle.

    Args:
        path: Destination ZIP bundle path.
        sample: Chart image and its aligned annotations.
        configuration: Digest of the generation settings expected by the reader
            or writer.
    """
    arrays = dict(sample.maps)
    records = []
    for item in sample.instances:
        records.append(
            {
                "id": item.id,
                "attributes": item.attributes,
                "observation_count": item.observation_count,
            }
        )
        for name in INSTANCE_ARRAYS:
            arrays[f"instance_{item.id}_{name}"] = getattr(item, name)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            metadata = {
                "sample": sample.metadata,
                "configuration": configuration,
                "instances": records,
                "maps": sorted(sample.maps),
                "coordinates": sample.coordinates.settings(),
                "image_digest": byte_sha256(sample.image.tobytes()),
            }
            with (
                ZipFile(handle, "w") as bundle,
                BytesIO() as image,
                BytesIO() as packed,
            ):
                Image.fromarray(sample.image).save(image, format="PNG")
                np.savez_compressed(packed, allow_pickle=False, **arrays)  # pyright: ignore[reportCallIssue]
                bundle.writestr(ZipInfo("rgb.png"), image.getvalue())
                bundle.writestr(ZipInfo("arrays.npz"), packed.getvalue())
                bundle.writestr(ZipInfo("sample.json"), legacy_json(metadata))
            handle.flush()
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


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
        ValueError: The ZIP bundle has unsupported schema settings.
    """
    info = msgspec.json.decode(bundle.read("sample.json"))
    if info["sample"]["schema"] != SCHEMA:
        raise ValueError(f"Unsupported sample schema {info['sample']['schema']}")
    return info


def _read_bundle(path: Path, configuration: str, split: str, index: int) -> Sample:
    """Read a legacy ZIP bundle and check its index and configuration identity.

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
        with Image.open(BytesIO(bundle.read("rgb.png"))) as decoded:
            image = np.array(decoded.convert("RGB"))
        if byte_sha256(image.tobytes()) != info["image_digest"]:
            raise ValueError(f"Image checksum mismatch in {path}")
        with np.load(BytesIO(bundle.read("arrays.npz")), allow_pickle=False) as arrays:
            maps = {name: arrays[name] for name in info["maps"]}
            instances = [
                Instance(
                    **record,
                    **{
                        name: arrays[f"instance_{record['id']}_{name}"]
                        for name in INSTANCE_ARRAYS
                    },
                )
                for record in info["instances"]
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
    return Sample(image, instances, maps, info["sample"], coordinates)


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
    """Generate and write one legacy archive bundle.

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
    """Unpack a legacy archive write job for a worker process.

    Args:
        args: Positional arguments or a tuple for one job.
    """
    _generate(*args)


def write_dataset(
    generator: Generator, root: str | Path, count: int, *, workers: int = 1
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
    if (
        not isinstance(count, int)
        or isinstance(count, bool)
        or count < 0
        or not isinstance(workers, int)
        or isinstance(workers, bool)
        or workers < 1
    ):
        raise ValueError("Count must be nonnegative and workers must be positive")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    configuration = digest([SCHEMA, SEMANTICS_VERSION, RENDERER, generator.settings()])
    identity = root / "configuration.json"
    # A directory lock covers manifest updates and rejects simultaneous writers.
    lock = root / ".writer.lock"
    with lock.open("a+b") as handle:
        lock_writer(handle)
        if (root / "shard-configuration.json").exists():
            raise ValueError("This directory contains an indexed shard archive")
        if identity.exists():
            if (
                msgspec.json.decode(identity.read_bytes())["configuration"]
                != configuration
            ):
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
    """Read-only index over legacy ZIP sample bundles.

    Attributes:
        root: Resolved archive directory.
        count: Sample count stored in the manifest.
        split: Split name stored in the manifest.
        configuration: Generation settings digest stored in the manifest.
    """

    def __init__(self, root: Path):
        """Read the legacy manifest and retain its archive directory.

        Args:
            root: Root directory of the source tree, archive, or release.

        Raises:
            ValueError: The manifest does not identify a supported ZIP archive.
        """
        self.root = root.resolve()
        manifest = msgspec.json.decode((root / "manifest.json").read_bytes())
        if manifest["schema"] != SCHEMA:
            raise ValueError(f"Unsupported archive schema {manifest['schema']}")
        self.count: int = manifest["count"]
        self.split: str = manifest["split"]
        self.configuration: str = manifest["configuration"]

    def __len__(self) -> int:
        """Return the number of samples declared in the legacy manifest.

        Returns:
            The number of samples declared in the legacy manifest.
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


def open_archive(
    root: Path, *, font_assets: FontRegistry | None = None
) -> Archive | ShardArchive:
    """Open an indexed shard directory or a legacy ZIP archive.

    Args:
        root: Root directory of the source tree, archive, or release.
        font_assets: Registry that maps custom font names to local TTF or OTF
            files.

    Returns:
        The reader appropriate to the archive's stored format.
    """
    header = msgspec.json.decode((root / "manifest.json").read_bytes())
    if header.get("format") in ("shard", "spec"):
        from .shards.reader import ShardArchive

        return ShardArchive(root, font_assets=font_assets)
    return Archive(root)


def audit_splits(roots: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Report duplicate geometry or images and provenance shared across splits.

    Args:
        roots: Paths to the archives to compare.

    Returns:
        Details of shared provenance, geometry, or pixels across splits.

    Raises:
        ValueError: An archive declares an unexpected number of samples.
    """
    seen: dict[tuple[str, str], tuple[str, int, str]] = {}
    findings = []
    for root in roots:
        archive = open_archive(Path(root))
        for index in range(len(archive)):
            sample = archive[index]
            metadata = sample.metadata
            provenance, geometry = metadata["provenance"], metadata["geometry"]
            curves = metadata["curve_provenance"]
            if not (
                isinstance(provenance, str)
                and isinstance(geometry, str)
                and isinstance(curves, list)
                and all(isinstance(value, str) for value in curves)
            ):
                raise ValueError(f"Invalid provenance in {archive.root}[{index}]")
            current = (archive.split, index, str(archive.root))
            for key, value in (
                ("provenance", provenance),
                ("geometry", geometry),
                ("image", byte_sha256(sample.image.tobytes())),
                *(
                    ("curve_provenance", value)
                    for value in set(curves)
                    if isinstance(value, str)
                ),
            ):
                previous = seen.setdefault((key, value), current)
                if previous != current and (
                    not key.endswith("provenance") or previous[0] != current[0]
                ):
                    findings.append({"kind": key, "first": previous, "second": current})
    return findings
