"""Effective generation settings and split selection."""

from __future__ import annotations

from typing import TYPE_CHECKING

from msgspec import Struct, field, to_builtins

from ..sample.records import Profile
from .settings import SplitSpace, space_settings

if TYPE_CHECKING:
    from ..dataset import Generator


type Table = dict[str, object]


class Config(Struct, frozen=True):
    """Common generation settings with overrides for named splits.

    Attributes:
        space: Common sampling and drawing settings.
        splits: Effective sampling spaces keyed by split name.
        profile: Annotation profile used to select generated targets.
        seed: Root seed string for deterministic samples.
        quotas: Explicit sample count overrides keyed by subset.
    """

    space: SplitSpace
    splits: dict[str, SplitSpace]
    profile: Profile
    seed: str
    quotas: dict[str, int] = field(default_factory=dict)

    def document(self, *, include_font_paths: bool = True) -> Table:
        """Return the effective config in the overlay format.

        Args:
            include_font_paths: Keep local font paths when true. Keep only their
                names otherwise.

        Returns:
            The effective settings in the overlay format.
        """
        values: Table = to_builtins(self)
        common = space_settings(self.space, include_font_paths=include_font_paths)
        splits = {}
        for name, space in self.splits.items():
            settings = space_settings(space, include_font_paths=include_font_paths)
            if "distributions" in common and "distributions" not in settings:
                # The split resets the common settings to the packaged bounds.
                settings["distributions"] = to_builtins(space.distributions)
            splits[name] = settings
        values["space"] = common
        values["splits"] = splits
        return values

    def space_for(self, split: str) -> SplitSpace:
        """Return the generation settings for one split.

        Args:
            split: Name of the generation or evaluation split.

        Returns:
            The generation settings for one split.

        Raises:
            ValueError: The named split is absent from a config with explicit
                splits.
        """
        if self.splits and split not in self.splits:
            raise ValueError(f"Configuration does not define split {split!r}")
        return self.splits.get(split, self.space)

    def generator(
        self,
        *,
        seed: str | None = None,
        split: str = "train",
        subset: str | None = None,
    ) -> Generator:
        """Build a generator for a split in the resolved configuration.

        Args:
            seed: Root seed string. Omit to use the loaded config seed.
            split: Name of the generation or evaluation split.
            subset: Named evaluation reservation or selector.

        Returns:
            An indexed generator for the selected split and profile.

        Raises:
            ValueError: The split, subset, or sampling rules are invalid.
        """
        from ..dataset import Generator

        space = self.space_for(split)
        if subset is not None:
            from ..split.quotas import get_subset

            reservation = get_subset(split, subset)
            subset = reservation.name
        return Generator(
            self.seed if seed is None else seed, split, space, self.profile, subset
        )
