"""Deterministic sample access and optional transforms."""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, overload

import msgspec

from .font_assets import FontRegistry, identify_font
from .model import Profile, Sample, SplitSpace, space_settings
from .sampling import Scene, sample_scene
from .sampling.keys import SampleKey
from .sampling.rules import validate_rules
from .spec import ARCHIVE_SCHEMA, SampleSpec, make_sample, resolve

if TYPE_CHECKING:
    from .shards.reader import ShardArchive
    from .storage import Archive

SCHEMA = ARCHIVE_SCHEMA
T = TypeVar("T")


class Generator(msgspec.Struct, frozen=True, dict=True):
    seed: str
    split: str = "train"
    space: SplitSpace = msgspec.field(default_factory=SplitSpace)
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

    @cached_property
    def _reserved_space(self) -> SplitSpace:
        if self.subset is None:
            return self.space
        from .split.quotas import get_subset, subset_space

        return subset_space(self.space, get_subset(self.split, self.subset))

    def _space(self, index: int) -> SplitSpace:
        if self.subset is not None and self.subset.endswith(
            ("/mixed", "/structure", "/structure/near", "/structure/far")
        ):
            from .split.quotas import get_subset, subset_space

            return subset_space(self.space, get_subset(self.split, self.subset), index)
        return self._reserved_space

    def scene(self, index: int) -> Scene:
        key = SampleKey(self.seed, self.split, index, self.subset)
        return sample_scene(key, self._space(index))

    def spec(self, index: int, *, subset: str | None = None) -> SampleSpec:
        """Resolve one sample without drawing it."""
        active = self.subset if subset is None else subset
        key = SampleKey(self.seed, self.split, index, active)
        space = self._space(index)
        if self.subset is not None and "/complexity" in self.subset:
            from .complexity import difficulty

            level = 4 if self.split == "validation" else 5
            for attempt in range(space.attempts):
                spec = resolve(
                    SampleKey(self.seed, self.split, index, active, attempt), space
                )
                if difficulty(spec)["level"] == level:
                    return spec
            raise ValueError(
                f"Could not reserve complexity level {level} for {active}[{index}]"
            )
        return resolve(key, space)

    def settings(self) -> dict[str, Any]:
        """Return archive settings with custom font digests in place of paths."""
        settings: dict[str, Any] = msgspec.to_builtins(self)
        space = space_settings(self.space, include_font_paths=False)
        registry = self.space.drawing.font_files
        if registry:
            space["drawing"]["font_files"] = {
                name: identify_font(name, registry).sha256 for name in registry
            }
        settings["space"] = space
        return settings

    def __getitem__(self, index: int) -> Sample:
        return make_sample(
            self.spec(index),
            profile=self.profile,
            font_assets=self.space.drawing.font_files,
        )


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
    def offline(
        root: str | Path,
        transform: None = None,
        *,
        font_assets: FontRegistry | None = None,
    ) -> Dataset[Sample]: ...

    @overload
    @staticmethod
    def offline(
        root: str | Path,
        transform: Callable[[Sample], T],
        *,
        font_assets: FontRegistry | None = None,
    ) -> Dataset[T]: ...

    @staticmethod
    def offline(
        root: str | Path,
        transform: Callable[[Sample], T] | None = None,
        *,
        font_assets: FontRegistry | None = None,
    ) -> Dataset[Sample] | Dataset[T]:
        from .storage import open_archive

        archive = open_archive(Path(root), font_assets=font_assets)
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
