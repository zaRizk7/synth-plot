"""Deterministic sample access and optional transforms.

Use Generator for addressable samples from a root seed. Use Dataset.online or
Dataset.offline when the source needs a finite length.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from msgspec import Struct, field, to_builtins
from msgspec.structs import force_setattr, replace

from .config.fonts import identify_font
from .config.settings import SplitSpace, space_settings
from .config.types import CommonSpace, FontRegistry, TargetProfile
from .sample.records import Profile, Sample
from .sample.types import RootSeed, SplitName, SubsetName
from .sampling import SampleRejection, Scene, sample_scene
from .sampling.keys import SampleKey
from .sampling.rules import ReservationSelectionError, validate_rules
from .spec.records import ARCHIVE_SCHEMA, SampleSpec
from .spec.replay import make_sample
from .spec.resolution import resolve

if TYPE_CHECKING:
    from .split.quotas import Subset
    from .storage.bundles import Archive
    from .storage.shards.reader import ShardArchive

SCHEMA = ARCHIVE_SCHEMA


class Generator(Struct, frozen=True, dict=True):
    """Deterministic source of chart specs and rendered samples by index."""

    seed: RootSeed
    split: SplitName = "train"
    space: CommonSpace[SplitSpace] = field(default_factory=SplitSpace)
    profile: TargetProfile[Profile] = Profile()
    subset: SubsetName = None

    def __post_init__(self) -> None:
        """Validate the seed, split name, and sampling rules.

        Raises:
            ValueError: The seed, split name, or selection rules are invalid.
        """
        if (
            not isinstance(self.seed, str)
            or not isinstance(self.split, str)
            or not self.split
        ):
            raise ValueError("Use a string seed and a nonempty split name")
        validate_rules(self.space)
        if self.subset is not None:
            from .split.quotas import get_subset

            force_setattr(self, "subset", get_subset(self.split, self.subset).name)

    @cached_property
    def _reservation(self) -> Subset | None:
        """Return the named evaluation policy, if selected.

        Returns:
            The reservation used for seed and space selection.
        """
        from .split.quotas import get_subset

        return None if self.subset is None else get_subset(self.split, self.subset)

    @cached_property
    def _reserved_space(self) -> SplitSpace:
        """Return the space for reservations without per-index cases.

        Returns:
            The common space or the resolved reservation at index zero.
        """
        from .split.quotas import subset_space

        reservation = self._reservation
        return (
            self.space if reservation is None else subset_space(self.space, reservation)
        )

    def _space(self, index: int) -> SplitSpace:
        """Return the applicable space for one sample index.

        Args:
            index: Zero-based sample index.

        Returns:
            The applicable space for one sample index.
        """
        reservation = self._reservation
        if reservation is not None and "structure" in reservation.axes:
            from .split.quotas import subset_space

            return subset_space(self.space, reservation, index)
        return self._reserved_space

    def _reserved_sample(self, index: int, subset: Subset) -> tuple[Scene, SampleSpec]:
        """Resolve the scene and spec together for a named reservation.

        Args:
            index: Zero-based sample index.
            subset: Namespace whose policy applies to this index.

        Returns:
            The first eligible scene and its resolved specification.

        Raises:
            ValueError: No candidate satisfies the reservation.
        """
        from .split.quotas import reservation_matches

        space = self._space(index)
        rejection = None
        for attempt in range(space.attempts):
            key = SampleKey(self.seed, self.split, index, subset.name, attempt)
            try:
                scene = sample_scene(key, space)
            except (ReservationSelectionError, SampleRejection) as error:
                rejection = error
                continue
            spec = resolve(key, space, scene=scene)
            if reservation_matches(spec, subset):
                return scene, spec
        detail = f": {rejection}" if rejection is not None else ""
        raise ValueError(
            f"Could not satisfy reservation {subset.name}[{index}] in {space.attempts} attempts{detail}"
        ) from rejection

    def scene(self, index: int) -> Scene:
        """Return the resolved scene without drawing it.

        Args:
            index: Zero-based sample index.

        Returns:
            The resolved scene without drawing it.
        """
        if self._reservation is not None:
            return self._reserved_sample(index, self._reservation)[0]
        return sample_scene(SampleKey(self.seed, self.split, index), self.space)

    def spec(self, index: int, *, subset: str | None = None) -> SampleSpec:
        """Resolve one sample without drawing it.

        Args:
            index: Zero-based sample index.
            subset: Named evaluation reservation or selector.

        Returns:
            The resolved specification with content, layout, and effects.

        Raises:
            ValueError: No candidate meets the split or reservation rules.
            IndexError: The index is not a nonnegative integer.
        """
        if subset is not None and subset != self.subset:
            return replace(self, subset=subset).spec(index)
        if self._reservation is not None:
            return self._reserved_sample(index, self._reservation)[1]
        return resolve(SampleKey(self.seed, self.split, index), self.space)

    def settings(self) -> dict[str, Any]:
        """Return archive settings with font digests and reservation version.

        Returns:
            Archive settings with custom font digests in place of paths.
        """
        settings: dict[str, Any] = to_builtins(self)
        space = space_settings(self.space, include_font_paths=False)
        registry = self.space.drawing.font_files
        if registry:
            space["drawing"]["font_files"] = {
                name: identify_font(name, registry).sha256 for name in registry
            }
        settings["space"] = space
        if self.subset is not None:
            from .split.quotas import definition

            settings["evaluation_version"] = definition().version
        return settings

    def __getitem__(self, index: int) -> Sample:
        """Return a rendered chart with the configured profile.

        Args:
            index: Zero-based sample index.

        Returns:
            A rendered chart with the configured profile.
        """
        return self.sample(index)

    def sample(self, index: int, *, retain_paths: bool = False) -> Sample:
        """Render a sample with optional paths for downstream measurements.

        Args:
            index: Zero-based sample index.
            retain_paths: Retain paths even if the profile omits them.

        Returns:
            The rendered sample with the configured public targets.
        """
        return make_sample(
            self.spec(index),
            profile=self.profile,
            font_assets=self.space.drawing.font_files,
            retain_paths=retain_paths,
        )


class Dataset[T]:
    """A finite, indexable dataset with an optional whole-sample transform.

    Attributes:
        source: Indexed generator or archive that provides the samples.
        count: Number of samples visible through this dataset.
        transform: Callable applied to each returned sample.
    """

    def __init__(
        self,
        source: Generator | Archive | ShardArchive,
        count: int,
        transform: Callable[[Sample], T],
    ):
        """Bind a finite indexed source and an optional sample transform.

        Args:
            source: Indexed generator or archive that provides the samples.
            count: Number of samples or observations to process.
            transform: Callable applied to a sample before returning it.

        Raises:
            ValueError: Count must be a nonnegative integer.
        """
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
        """Return a finite view over an online generator.

        Args:
            generator: Source that resolves and renders charts by sample index.
            count: Number of samples or observations to process.
            transform: Mapping or callable applied to the supplied data or
                sample.

        Returns:
            A finite view over an online generator.
        """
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
        """Return a finite view over a stored archive.

        Args:
            root: Root directory of the source tree, archive, or release.
            transform: Mapping or callable applied to the supplied data or
                sample.
            font_assets: Registry that maps custom font names to local TTF or
                OTF files.

        Returns:
            A finite view over a stored archive.
        """
        from .storage.archive import open_archive

        archive = open_archive(Path(root), font_assets=font_assets)
        if transform is None:
            return Dataset(archive, len(archive), _identity)
        return Dataset(archive, len(archive), transform)

    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns:
            The number of samples in the dataset.
        """
        return self.count

    def __getitem__(self, index: int) -> T:
        """Return one sample after applying the configured transform.

        Args:
            index: Zero-based sample index.

        Returns:
            One sample after applying the configured transform.

        Raises:
            IndexError: The index is outside the dataset.
        """
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not -self.count <= index < self.count
        ):
            raise IndexError(index)
        return self.transform(self.source[index % self.count])


def _identity(sample: Sample) -> Sample:
    """Return the sample without transformation.

    Args:
        sample: Chart image and its aligned annotations.

    Returns:
        The sample without transformation.
    """
    return sample
