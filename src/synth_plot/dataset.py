"""Deterministic sample access and optional transforms.

Use Generator for addressable samples from a root seed. Use Dataset.online or
Dataset.offline when the source needs a finite length.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from msgspec import Struct, field, to_builtins
from msgspec.msgpack import decode
from msgspec.structs import asdict, force_setattr, replace

from .config.dataset import DatasetSettings, allocate, decode_dataset_snapshot
from .config.fonts import identify_font
from .config.settings import SplitSpace, space_settings
from .config.types import CommonSpace, FontRegistry, TargetProfile, _DatasetSnapshot
from .sample.records import Profile, Sample
from .sample.types import RootSeed, SplitName, SubsetName
from .sampling import SampleRejection, Scene, sample_scene
from .sampling.keys import SampleKey
from .sampling.rules import ReservationSelectionError, validate_rules
from .spec.appearance import appearance_for, apply_appearance, validate_capacity
from .spec.records import ARCHIVE_SCHEMA, SampleSpec
from .spec.replay import make_sample, scene_from_spec
from .spec.resolution import content_spec, resolve
from .spec.selection import (
    DatasetResult,
    overlap_rule,
    select_overlap,
    validate_placement_axis,
)
from .utils.digest import identity_digest
from .utils.serialization import deterministic_msgpack

if TYPE_CHECKING:
    from .config.records import Config
    from .split.quotas import Subset
    from .storage.bundles import Archive
    from .storage.shards.reader import ShardArchive

SCHEMA = ARCHIVE_SCHEMA


class _FiniteSpaceSnapshot(Struct, frozen=True):
    """Encoded space and inputs used to validate it on construction."""

    source: SplitSpace
    encoded: bytes
    context: tuple[str, str, bytes]


class Generator(Struct, frozen=True, dict=True):
    """Deterministic source of chart specs and rendered samples by index."""

    seed: RootSeed
    split: SplitName = "train"
    space: CommonSpace[SplitSpace] = field(default_factory=SplitSpace)
    profile: TargetProfile[Profile] = Profile()
    subset: SubsetName = None

    dataset_snapshot: _DatasetSnapshot = None
    _space_snapshot: _FiniteSpaceSnapshot | None = None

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
        if self.dataset_snapshot is None:
            force_setattr(self, "_space_snapshot", None)
            validate_rules(self.space)
        else:
            if self.subset is not None:
                raise ValueError(
                    "Finite datasets cannot be combined with an evaluation subset"
                )
            self._initialize_finite_space(self.dataset_snapshot)
        if self.subset is not None:
            from .split.quotas import get_subset

            force_setattr(self, "subset", get_subset(self.split, self.subset).name)

    def __reduce__(self) -> tuple[type[Generator], tuple[object, ...]]:
        """Serialize the validated space for worker processes.

        Returns:
            The constructor and its arguments in field order.
        """
        fields = asdict(self)
        if self._space_snapshot is not None:
            space = self._finite_space
            fields["space"] = space
            fields["_space_snapshot"] = replace(self._space_snapshot, source=space)
        return type(self), tuple(fields.values())

    def _initialize_finite_space(self, dataset_snapshot: bytes) -> None:
        """Validate a new finite space or reuse its worker snapshot.

        Apply current recipe validation to legacy pickle arguments.

        Args:
            dataset_snapshot: Encoded recipe for this generator.
        """
        previous = self._space_snapshot
        context = (self.seed, self.split, dataset_snapshot)
        if isinstance(previous, bytes):
            # Pickles from the first finite generator store the encoded space.
            encoded = previous
        elif previous is not None and previous.source is self.space:
            if previous.context == context:
                return
            encoded = previous.encoded
        else:
            encoded = deterministic_msgpack(self.space)
        force_setattr(
            self, "_space_snapshot", _FiniteSpaceSnapshot(self.space, encoded, context)
        )
        dataset = decode_dataset_snapshot(dataset_snapshot)
        for space in self._presets.values() or (self._finite_space,):
            dataset.validate_space(space)
            validate_rules(space, assigned_instances=self._has_instance_quota)
        self._validate_overlap_placement()
        self._validate_dataset_appearance()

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

    @cached_property
    def _dataset(self) -> DatasetSettings | None:
        """Decode the immutable settings snapshot for this generator."""
        if self.dataset_snapshot is None:
            return None
        return decode_dataset_snapshot(self.dataset_snapshot)

    @cached_property
    def _has_instance_quota(self) -> bool:
        """Return whether a dataset quota controls the instances selector."""
        return self._dataset is not None and any(
            quota.name == "instances" for quota in self._dataset.quotas
        )

    @cached_property
    def _finite_space(self) -> SplitSpace:
        """Read the same immutable split input in the parent and workers."""
        if self._space_snapshot is None:
            return self.space
        return decode(self._space_snapshot.encoded, type=SplitSpace)

    @cached_property
    def _presets(self) -> dict[str, SplitSpace]:
        """Return compiled preset spaces shared within a worker."""
        if self._space_snapshot is None or self.dataset_snapshot is None:
            return {}
        return _preset_spaces(self._space_snapshot.encoded, self.dataset_snapshot)

    def _validate_overlap_placement(self) -> None:
        """Check the selected scenes that can violate placement constraints."""
        dataset = self._dataset
        if (
            dataset is None
            or not dataset.count
            or dataset.overlap is None
            or not any(rule.placement is not None for rule in dataset.overlap.rules)
        ):
            return
        spaces = self._presets or {"": self._finite_space}
        held_out = {
            name
            for name, space in spaces.items()
            if space.require or space.exclude or space.provenance is not None
        }
        constrained = held_out | {
            name
            for name, space in spaces.items()
            if any(scale.kind != "linear" for scale in space.y_scales)
        }
        if not constrained:
            return
        for index in range(dataset.count):
            labels = self.assignment(index)
            name = labels.get("preset", "")
            if name not in constrained:
                continue
            rule = overlap_rule(labels, dataset.overlap)
            if rule is None or rule.placement is None:
                continue
            scene = self._dataset_scene(
                SampleKey(self.seed, self.split, index), spaces[name], labels
            )
            if len(scene.curves) < 2:
                continue
            if name in held_out:
                raise ValueError(
                    "Overlap placement cannot change a held-out sampling space"
                )
            validate_placement_axis(scene.y_scale.kind)

    def _validate_dataset_appearance(self) -> None:
        """Check guaranteed pool requirements before rendering or writing."""
        assignments = self._assignments
        if (
            self._dataset is None
            or not self._dataset.appearance
            or not self._dataset.count
        ):
            return
        if assignments:
            groups = {
                tuple(sorted(self.assignment(index).items()))
                for index in range(len(assignments))
            }
        else:
            groups = {(("preset", name),) for name in self._presets} or {()}
        limited = {}
        for group in groups:
            labels = dict(group)
            space = self._dataset_space(labels)
            maximum = int(labels.get("instances", space.instances[1]))
            if space.scene_case in ("crossing", "overlap"):
                maximum = max(2, maximum)
            rule = appearance_for(labels, self._dataset.appearance)
            try:
                validate_capacity(space, rule, maximum)
            except ValueError:
                limited[group] = rule
        if not limited:
            return
        # Conditional selectors can reduce the count or choose a different
        # palette. Resolve the actual scenes only when a pool may be too small.
        for index in range(self._dataset.count):
            labels = self.assignment(index)
            group = tuple(sorted(labels.items()))
            if group in limited:
                space = self._dataset_space(labels)
                scene = self._dataset_scene(
                    SampleKey(self.seed, self.split, index), space, labels
                )
                validate_capacity(
                    space, limited[group], len(scene.curves), style=scene.style
                )

    @cached_property
    def _assignments(self) -> tuple[dict[str, str], ...]:
        """Return finite quota assignments in index order."""
        if self._dataset is None:
            return ()
        return allocate(self._dataset, SampleKey(self.seed, self.split, 0))

    @cached_property
    def _preset_weights(self) -> tuple[tuple[str, ...], tuple[float, ...]]:
        """Return preset labels and normalized weights in name order."""
        if self._dataset is None:
            return (), ()
        names = tuple(sorted(self._dataset.presets))
        total = sum(self._dataset.presets[name].weight for name in names)
        return names, tuple(
            self._dataset.presets[name].weight / total for name in names
        )

    def assignment(self, index: int) -> dict[str, str]:
        """Return the quota labels and selected preset for an index."""
        key = SampleKey(self.seed, self.split, index)
        if self._dataset is None:
            return {}
        if index >= self._dataset.count:
            raise IndexError(index)
        labels = self._assignments[index].copy() if self._assignments else {}
        if self._presets:
            names, probabilities = self._preset_weights
            selected = key.rng("dataset", "preset").choice(len(names), p=probabilities)
            labels["preset"] = names[int(selected)]
        return labels

    def resolve_count(self, count: int | None = None) -> int:
        """Return the finite count and verify any explicit count agrees."""
        if count is None:
            if self._dataset is None:
                raise ValueError("Specify a count when dataset settings are absent")
            return self._dataset.count
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("Count must be a nonnegative integer")
        if self._dataset is not None and count != self._dataset.count:
            raise ValueError(
                f"Count must equal the configured dataset count {self._dataset.count}"
            )
        return count

    def _dataset_space(self, labels: dict[str, str]) -> SplitSpace:
        """Return the selected preset or the common space."""
        return (
            self._presets[labels["preset"]]
            if "preset" in labels
            else self._finite_space
        )

    def _dataset_scene(
        self,
        key: SampleKey,
        space: SplitSpace,
        labels: dict[str, str],
        *,
        curve_attempt: int = 0,
    ) -> Scene:
        """Sample the finite scene with the assigned instance selector."""
        return sample_scene(
            key,
            space,
            instances=labels.get("instances"),
            assigned_instances=self._has_instance_quota,
            curve_attempt=curve_attempt,
        )

    @cached_property
    def _dataset_identity(self) -> str:
        """Return the finite sample identity without annotation settings."""
        settings = self.settings()
        del settings["profile"]
        return identity_digest(settings)

    def scene(self, index: int) -> Scene:
        """Return the resolved scene, with measurement if configured.

        Args:
            index: Zero-based sample index.

        Returns:
            The resolved scene selected for this index.
        """
        if self._reservation is not None:
            return self._reserved_sample(index, self._reservation)[0]
        key = SampleKey(self.seed, self.split, index)
        if self._dataset is None:
            return sample_scene(key, self.space)
        if self._dataset.overlap is not None:
            result = self.dataset_result(index)
            selected = scene_from_spec(result.spec)
            content = result.spec.content
            selected.rejections = content.rejections
            selected.draw_trace = content.draw_trace
            selected.quality = next(
                (
                    tier
                    for tier in self._dataset_space(result.labels).quality
                    if tier.name == content.quality
                ),
                None,
            )
            return selected
        labels = self.assignment(index)
        return self._dataset_scene(key, self._dataset_space(labels), labels)

    def spec(self, index: int, *, subset: str | None = None) -> SampleSpec:
        """Resolve one sample, with measurement if configured.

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
        key = SampleKey(self.seed, self.split, index)
        if self._dataset is None:
            return resolve(key, self.space)
        return self.dataset_result(index).spec

    def dataset_result(self, index: int) -> DatasetResult:
        """Return the finite spec and its assignment and measurement outcome."""
        if self._dataset is None:
            raise ValueError("Dataset results require a finite dataset configuration")
        key = SampleKey(self.seed, self.split, index)
        labels = self.assignment(index)
        space = self._dataset_space(labels)
        overlap = self._dataset.overlap
        rule = overlap_rule(labels, overlap)

        scene = self._dataset_scene(key, space, labels)
        spec = resolve(key, space, scene=scene)
        if self._dataset.appearance:
            spec = apply_appearance(spec, key, labels, self._dataset.appearance, space)
        spec = replace(
            spec,
            config_hash=identity_digest([spec.config_hash, self._dataset_identity]),
        )
        if overlap is None or rule is None:
            return DatasetResult(spec, labels)

        def candidate(attempt: int) -> SampleSpec:
            retry = self._dataset_scene(key, space, labels, curve_attempt=attempt)
            content = content_spec(retry, space)
            if (
                content.size,
                content.x_scale,
                content.y_scale,
                len(content.curves),
                retry.style,
                content.draw_trace,
            ) != (
                spec.content.size,
                spec.content.x_scale,
                spec.content.y_scale,
                len(spec.content.curves),
                spec.appearance.style,
                spec.content.draw_trace,
            ):
                raise SampleRejection(
                    "Overlap retry changed the template layout or selectors"
                )
            return replace(spec, content=content)

        return select_overlap(
            spec, candidate, labels, overlap, rule, key, self.font_assets
        )

    @property
    def font_assets(self) -> FontRegistry:
        """Return the local replay font registry."""
        return dict(self._finite_space.drawing.font_files)

    def settings(self) -> dict[str, Any]:
        """Return archive settings with font digests and reservation version.

        Returns:
            Archive settings with custom font digests in place of paths.
        """
        settings: dict[str, Any] = {
            "seed": self.seed,
            "split": self.split,
            "profile": to_builtins(self.profile),
            "subset": self.subset,
        }
        if self._dataset is not None:
            settings["dataset"] = to_builtins(self._dataset)
            settings["dataset_version"] = 2
            if self._dataset.overlap is not None:
                from .fields.overlap import measurement_backend

                settings["overlap_backend"] = measurement_backend()
        space = space_settings(self._finite_space, include_font_paths=False)
        registry = self.font_assets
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
            font_assets=self.font_assets,
            retain_paths=retain_paths,
        )


@lru_cache(maxsize=4)
def _preset_spaces(
    space_snapshot: bytes, dataset_snapshot: bytes
) -> dict[str, SplitSpace]:
    """Compile preset overlays once per immutable configuration in a worker."""
    from .config.loader import preset_space

    base = decode(space_snapshot, type=SplitSpace)
    return {
        name: preset_space(base, preset.space, f"dataset.presets.{name}.space")
        for name, preset in decode_dataset_snapshot(dataset_snapshot).presets.items()
    }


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
        if isinstance(source, Generator):
            source.resolve_count(count)
        self.source = source
        self.count = count
        self.transform = transform

    @overload
    @staticmethod
    def online(
        generator: Generator | Config,
        count: int | None = None,
        transform: None = None,
        *,
        split: str | None = None,
    ) -> Dataset[Sample]: ...

    @overload
    @staticmethod
    def online(
        generator: Generator | Config,
        count: int | None,
        transform: Callable[[Sample], T],
        *,
        split: str | None = None,
    ) -> Dataset[T]: ...

    @overload
    @staticmethod
    def online(
        generator: Generator | Config,
        *,
        transform: Callable[[Sample], T],
        split: str | None = None,
    ) -> Dataset[T]: ...

    @staticmethod
    def online(
        generator: Generator | Config,
        count: int | None = None,
        transform: Callable[[Sample], T] | None = None,
        *,
        split: str | None = None,
    ) -> Dataset[Sample] | Dataset[T]:
        """Return a finite view over an online generator.

        Call it as `Dataset.online(generator, count)`, or as
        `Dataset.online(config, count, split=...)`, which builds the generator
        of one split from a `Config`.

        Args:
            generator: Source that resolves and renders charts by sample index,
                or a `Config` that builds the generator of `split`. The
                parameter keeps the name `generator` for both forms.
            count: Number of samples or observations to process.
            transform: Mapping or callable applied to the supplied data or
                sample.
            split: Split to build from a config. Omit to use `train`.

        Returns:
            A finite view over an online generator.

        Raises:
            ValueError: A split was given with a generator, which has its own.
        """
        if isinstance(generator, Generator):
            if split is not None:
                raise ValueError(
                    "split applies only to a Config; a Generator has its own split"
                )
        else:
            generator = generator.generator(split=split or "train")
        count = generator.resolve_count(count)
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

    @property
    def split(self) -> str:
        """Return the split name of the source.

        Returns:
            The split that the source draws its charts from.
        """
        return self.source.split

    @property
    def identity(self) -> str:
        """Return the digest that identifies the source configuration.

        A generator digests its settings, which include its split. An archive
        returns its stored configuration digest. A generator and an archive
        written from it therefore have different identities.

        Returns:
            The hexadecimal identity digest of the source.
        """
        from .storage.shards.reader import ShardArchive

        if isinstance(self.source, Generator):
            return identity_digest(self.source.settings())
        if isinstance(self.source, ShardArchive):
            return self.source.manifest.configuration
        return self.source.configuration

    def source_size(self, index: int) -> tuple[int, int]:
        """Return a chart's width and height before the dataset's transform.

        A generator resolves the chart's spec without rendering it. An archive
        reads the chart, and a spec-only archive renders it.

        Args:
            index: Zero-based sample index.

        Returns:
            The width and height in pixels.
        """
        source = self.source
        if isinstance(source, Generator):
            return source.spec(index).content.size
        height, width = source[index].image.shape[:2]
        return width, height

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
