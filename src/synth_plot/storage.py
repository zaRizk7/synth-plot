"""Atomic, resumable sample bundles and split audits."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np
from PIL import Image
from PIL import __version__ as pillow_version

from .dataset import SCHEMA, Generator
from .font_assets import FontRegistry
from .model import AxisScale, Coordinates, Instance, Sample
from .render import renderer_versions
from .sampling import digest
from .spec import SEMANTICS_VERSION, SampleSpec

if TYPE_CHECKING:
    from .shards import ShardArchive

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
    return root / f"{index:09d}.zip"


def _atomic_json(path: Path, data: object) -> None:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temp = Path(handle.name)
        try:
            json.dump(data, handle, allow_nan=False, sort_keys=True)
            handle.flush()
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _write_bundle(path: Path, sample: Sample, configuration: str) -> None:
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
                "coordinates": asdict(sample.coordinates),
                "image_digest": hashlib.sha256(sample.image.tobytes()).hexdigest(),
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
                bundle.writestr(
                    ZipInfo("sample.json"), json.dumps(metadata, allow_nan=False)
                )
            handle.flush()
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_sample_files(output: Path, spec: SampleSpec, sample: Sample) -> None:
    """Write a chart, targets, and specification to a new directory."""
    import msgspec

    output.mkdir(parents=True)
    _write_bundle(output / "sample.zip", sample, spec.config_hash)
    (output / "spec.json").write_bytes(
        msgspec.json.format(msgspec.json.encode(spec.document()), indent=2) + b"\n"
    )


def _header(bundle: ZipFile) -> Any:
    info = json.loads(bundle.read("sample.json"))
    if info["sample"]["schema"] != SCHEMA:
        raise ValueError(f"Unsupported sample schema {info['sample']['schema']}")
    return info


def _read_bundle(path: Path, configuration: str, split: str, index: int) -> Sample:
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
        if hashlib.sha256(image.tobytes()).hexdigest() != info["image_digest"]:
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
    if not path.is_file():
        return False
    try:
        _read_bundle(path, configuration, split, index)
    except (BadZipFile, ValueError, KeyError, IndexError, TypeError, EOFError, OSError):
        return False
    return True


def _generate(index: int, generator: Generator, root: Path, configuration: str) -> None:
    path = _file(root, index)
    if not _valid_sample(path, configuration, generator.split, index):
        _write_bundle(path, generator[index], configuration)


def _generate_with_arguments(args: tuple[int, Generator, Path, str]) -> None:
    _generate(*args)


def write_dataset(
    generator: Generator, root: str | Path, count: int, *, workers: int = 1
) -> None:
    """Write or resume an archive. Publish the manifest after all bundles exist."""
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
        _lock_writer(handle)
        if (root / "shard-configuration.json").exists():
            raise ValueError("This directory contains an indexed shard archive")
        if identity.exists():
            if (
                json.loads(identity.read_text(encoding="utf-8"))["configuration"]
                != configuration
            ):
                raise ValueError("Archive configuration differs from generator")
        else:
            _atomic_json(identity, {"configuration": configuration})
        if manifest.exists():
            previous = Archive(root)
            if previous.configuration != configuration or count < len(previous):
                raise ValueError("Cannot change the configuration or shrink an archive")
        if workers == 1:
            for index in range(count):
                _generate(index, generator, root, configuration)
        else:
            arguments = (
                (index, generator, root, configuration) for index in range(count)
            )
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=get_context("spawn")
            ) as pool:
                # Bound submissions and their retained configuration copies.
                for start in range(0, count, workers * 4):
                    batch = [
                        next(arguments) for _ in range(min(workers * 4, count - start))
                    ]
                    for _ in pool.map(_generate_with_arguments, batch):
                        pass
        _atomic_json(
            manifest,
            {
                "schema": SCHEMA,
                "count": count,
                "split": generator.split,
                "configuration": configuration,
                "renderer": RENDERER,
            },
        )


def _lock_writer(handle: Any) -> None:
    if sys.platform == "win32":
        import msvcrt

        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise ValueError("An archive writer is already active") from exc
    else:
        import fcntl

        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("An archive writer is already active") from exc


class Archive:
    def __init__(self, root: Path):
        self.root = root.resolve()
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest["schema"] != SCHEMA:
            raise ValueError(f"Unsupported archive schema {manifest['schema']}")
        self.count: int = manifest["count"]
        self.split: str = manifest["split"]
        self.configuration: str = manifest["configuration"]

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> Sample:
        if not 0 <= index < self.count:
            raise IndexError(index)
        return _read_bundle(
            _file(self.root, index), self.configuration, self.split, index
        )


def open_archive(
    root: Path, *, font_assets: FontRegistry | None = None
) -> Archive | ShardArchive:
    """Open an indexed shard directory or a legacy ZIP archive."""
    header = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if header.get("format") in ("shard", "spec"):
        from .shards import ShardArchive

        return ShardArchive(root, font_assets=font_assets)
    return Archive(root)


def audit_splits(roots: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Report duplicate geometry or images and provenance shared across splits."""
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
                ("image", hashlib.sha256(sample.image.tobytes()).hexdigest()),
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
