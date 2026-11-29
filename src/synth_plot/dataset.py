"""Deterministic sample access and optional transforms."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, overload

from .model import Profile, Sample, SplitSpace
from .sampling import SampleKey, Scene, sample_scene, validate_rules
from .spec import ARCHIVE_SCHEMA, SampleSpec, make_sample, resolve

if TYPE_CHECKING:
    from .shards import ShardArchive
    from .storage import Archive

SCHEMA = ARCHIVE_SCHEMA
T = TypeVar("T")


@dataclass(frozen=True)
class Generator:
    seed: str
    split: str = "train"
    space: SplitSpace = SplitSpace()
    profile: Profile = Profile()
    subset: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.seed, str)
            or not isinstance(self.split, str)
            or not self.split
        ):
            raise ValueError("Use a string seed and a nonempty split name")
        validate_rules(self.space)

    def scene(self, index: int) -> Scene:
        return sample_scene(
            SampleKey(self.seed, self.split, index, self.subset), self.space
        )

    def spec(self, index: int, *, subset: str | None = None) -> SampleSpec:
        """Resolve one sample without drawing it."""
        active = self.subset if subset is None else subset
        key = SampleKey(self.seed, self.split, index, active)
        if self.subset is not None and "/complexity" in self.subset:
            from .complexity import difficulty

            level = 4 if self.split == "validation" else 5
            for attempt in range(self.space.attempts):
                spec = resolve(
                    SampleKey(self.seed, self.split, index, active, attempt), self.space
                )
                if difficulty(spec)["level"] == level:
                    return spec
            raise ValueError(
                f"Could not reserve complexity level {level} for {active}[{index}]"
            )
        return resolve(key, self.space)

    def __getitem__(self, index: int) -> Sample:
        return make_sample(self.spec(index), profile=self.profile)


class Dataset[T]:
    """A finite, indexable dataset with an optional whole-sample transform."""

    def __init__(
        self,
        source: Generator | Archive | ShardArchive,
        count: int,
        transform: Callable[[Sample], T],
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
        from .storage import open_archive

        archive = open_archive(Path(root))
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
