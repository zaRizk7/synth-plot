"""Effective generation settings and split selection."""

from __future__ import annotations

from typing import TYPE_CHECKING

from msgspec import Struct, field, to_builtins

from ..sample.records import Profile
from ..sample.types import RootSeed
from ..utils.digest import byte_sha256
from ..utils.serialization import deterministic_msgpack
from .dataset import DatasetSettings
from .settings import SplitSpace, space_settings
from .types import CommonSpace, Table, TargetProfile, _Quotas, _Splits

if TYPE_CHECKING:
    from ..dataset import Generator


def _mark_replacements(common: Table, split: Table) -> None:
    """Keep removed inherited keys removed when a split is exported.

    Args:
        common: Serialized common settings.
        split: Serialized effective split settings to update in place.
    """
    for key, value in split.items():
        inherited = common.get(key)
        if isinstance(value, dict) and isinstance(inherited, dict):
            if inherited.keys() - value.keys():
                value["replace"] = True
            else:
                _mark_replacements(inherited, value)


class Config(Struct, frozen=True):
    """Common generation settings with overrides for named splits."""

    space: CommonSpace[SplitSpace]
    splits: _Splits[SplitSpace]
    profile: TargetProfile[Profile]
    seed: RootSeed
    quotas: _Quotas = field(default_factory=dict)

    dataset: DatasetSettings | None = None

    def document(self, *, include_font_paths: bool = True) -> Table:
        """Return the effective config in the overlay format.

        Args:
            include_font_paths: Keep local font paths when true. Keep only their
                names otherwise.

        Returns:
            The effective settings in the overlay format.
        """
        values: Table = to_builtins(self)
        if self.dataset is None:
            del values["dataset"]
        common = space_settings(self.space, include_font_paths=include_font_paths)
        splits = {}
        for name, space in self.splits.items():
            settings = space_settings(space, include_font_paths=include_font_paths)
            _mark_replacements(common, settings)
            splits[name] = settings
        values["space"] = common
        values["splits"] = splits
        return values

    def fingerprint(self) -> str:
        """Hash the effective configuration without local font paths.

        Returns:
            The hexadecimal SHA-256 digest of the effective settings.
        """
        return byte_sha256(
            deterministic_msgpack(self.document(include_font_paths=False))
        )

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
        return Generator(
            self.seed if seed is None else seed,
            split,
            space,
            self.profile,
            subset,
            None if self.dataset is None else deterministic_msgpack(self.dataset),
        )
