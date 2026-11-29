"""Deterministic sample access and optional transforms."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, overload

from .model import Profile, Sample, SplitSpace
from .render import render
from .sampling import Scene, digest, rng_for, sample_scene, validate_rules

if TYPE_CHECKING:
    from .storage import Archive

SCHEMA = 1
T = TypeVar("T")


@dataclass(frozen=True)
class Generator:
    seed: str
    split: str = "train"
    space: SplitSpace = SplitSpace()
    profile: Profile = Profile()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.seed, str)
            or not isinstance(self.split, str)
            or not self.split
        ):
            raise ValueError("Use a string seed and a nonempty split name")
        validate_rules(self.space)

    def scene(self, index: int) -> Scene:
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise IndexError(index)
        return sample_scene(self.seed, self.split, index, self.space)

    def __getitem__(self, index: int) -> Sample:
        scene = self.scene(index)
        image, instances, maps, metadata, coordinates = render(
            scene,
            self.space,
            self.profile,
            rng_for(self.seed, self.split, index, "render"),
        )
        metadata.update(
            {
                "schema": SCHEMA,
                "index": index,
                "config_hash": digest(asdict(self.space)),
                "split": self.split,
                "sample_id": digest(
                    [SCHEMA, self.seed, self.split, asdict(self.space), index]
                ),
                "geometry": scene.geometry,
                "provenance": scene.provenance,
                "curve_provenance": [curve.provenance() for curve in scene.curves],
                "evidence": {
                    "observable": ["image", "anatomy.text", "anatomy.legend"],
                    "derived": [
                        "observations_image",
                        "path_image",
                        "coordinates",
                        "maps",
                        "landmarks",
                    ],
                    "ambiguous": [
                        "ambiguous",
                        "visible_multilabel",
                        "occluded_coverage",
                    ],
                    "privileged": [
                        "observations_data",
                        "path_data",
                        "expression",
                        "derivative",
                        "relationships",
                        "provenance",
                    ],
                },
            }
        )
        return Sample(image, instances, maps, metadata, coordinates)


class Dataset[T]:
    """A finite, indexable dataset with an optional whole-sample transform."""

    def __init__(
        self, source: Generator | Archive, count: int, transform: Callable[[Sample], T]
    ):
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("Count must be a nonnegative integer")
        self.source = source
        self.count = count
        self.transform = transform

    @overload
    @staticmethod
    def online(
        generator: Generator, count: int, transform: None = None
    ) -> Dataset[Sample]: ...

    @overload
    @staticmethod
    def online(
        generator: Generator, count: int, transform: Callable[[Sample], T]
    ) -> Dataset[T]: ...

    @staticmethod
    def online(
        generator: Generator, count: int, transform: Callable[[Sample], T] | None = None
    ) -> Dataset[Sample] | Dataset[T]:
        if transform is None:
            return Dataset(generator, count, _identity)
        return Dataset(generator, count, transform)

    @overload
    @staticmethod
    def offline(root: str | Path, transform: None = None) -> Dataset[Sample]: ...

    @overload
    @staticmethod
    def offline(root: str | Path, transform: Callable[[Sample], T]) -> Dataset[T]: ...

    @staticmethod
    def offline(
        root: str | Path, transform: Callable[[Sample], T] | None = None
    ) -> Dataset[Sample] | Dataset[T]:
        from .storage import Archive

        archive = Archive(Path(root))
        if transform is None:
            return Dataset(archive, len(archive), _identity)
        return Dataset(archive, len(archive), transform)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> T:
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not -self.count <= index < self.count
        ):
            raise IndexError(index)
        return self.transform(self.source[index % self.count])


def _identity(sample: Sample) -> Sample:
    return sample
