"""Load typed generation settings from TOML and JSON overlays.

Use load_config to apply workspace overlays and command-line overrides. Use
write_starter to copy the documented packaged defaults into a new TOML file.
"""

import tomllib
from collections.abc import Sequence
from pathlib import Path

from msgspec import Struct, ValidationError, convert, field, to_builtins
from msgspec.json import decode as decode_json
from msgspec.structs import fields

from .dataset import Generator
from .defaults import GENERATION_DEFAULTS, GENERATION_FILE
from .fields import select_fields
from .model import (
    AxisScale,
    Choice,
    Draw,
    Drawing,
    Holdout,
    Observation,
    Profile,
    QualityTier,
    SamplingDistributions,
    SplitSpace,
    space_settings,
)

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
        space = self.space_for(split)
        if subset is not None:
            from .split.quotas import get_subset

            reservation = get_subset(split, subset)
            subset = reservation.name
        return Generator(
            self.seed if seed is None else seed, split, space, self.profile, subset
        )


def merge_tables(base: Table, overlay: Table, path: str) -> Table:
    """Merge tables in order and replace arrays as a unit.

    Args:
        base: Existing data to which the change applies.
        overlay: Values to apply after the base values.
        path: Dotted location used for errors in nested tables.

    Returns:
        A new table with the merged options.

    Raises:
        ValueError: A table uses a non-Boolean replace flag.
    """
    replace = overlay.get("replace", False)
    if not isinstance(replace, bool):
        raise ValueError(f"{path}.replace must be a boolean")
    merged = {} if replace else base.copy()
    for key, value in overlay.items():
        if key == "replace":
            continue
        previous = merged.get(key)
        merged[key] = (
            merge_tables(
                previous if isinstance(previous, dict) else {}, value, f"{path}.{key}"
            )
            if isinstance(value, dict)
            else value
        )
    return merged


def decode_record[T](record: type[T], value: object, path: str) -> T:
    """Validate the keys and types of a configuration record.

    Args:
        record: Msgspec struct type to construct.
        value: Table with the values for the struct fields.
        path: Dotted location to include in validation errors.

    Returns:
        A validated instance of the requested struct type.

    Raises:
        TypeError: The requested type is not a msgspec struct.
        ValueError: An unknown, missing, or invalid value prevents decoding.
    """
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a table")
    if not issubclass(record, Struct):
        raise TypeError("Configuration record types must be msgspec structs")
    allowed = {field.name for field in fields(record)}
    if extra := value.keys() - allowed:
        raise ValueError(f"Unknown configuration key {path}.{sorted(extra)[0]}")
    try:
        return convert(value, type=record)
    except ValidationError as exc:
        message, _, location = str(exc).partition(" - at `$")
        location = location.removesuffix("`")
        raise ValueError(f"{path}{location}: {message}") from exc
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def decode_space(table: Table, path: str) -> SplitSpace:
    """Validate split options, including nested scale and holdout records.

    Args:
        table: Generation options for one split.
        path: Dotted location of this split in the configuration.

    Returns:
        Typed settings with packaged defaults for omitted fields.

    Raises:
        ValueError: The table contains unsupported or invalid split settings.
    """
    values = table.copy()
    joint = values.pop("joint", None)
    if joint is not None:
        if not isinstance(joint, list):
            raise ValueError(f"{path}.joint must be an array of tables")
        choices = values.get("choices", [])
        if not isinstance(choices, list):
            raise ValueError(f"{path}.choices must be an array")
        adapted = []
        for index, item in enumerate(joint):
            if not isinstance(item, dict):
                raise ValueError(f"{path}.joint[{index}] must be a table")
            option = item.copy()
            for name in ("values", "when"):
                if isinstance(option.get(name), dict):
                    option[name] = list(option[name].items())
            adapted.append(option)
        values["choices"] = choices + adapted
    for key, record in (
        ("x_scales", AxisScale),
        ("y_scales", AxisScale),
        ("choices", Choice),
        ("draws", Draw),
        ("require", Holdout),
        ("exclude", Holdout),
        ("quality", QualityTier),
    ):
        if key not in values:
            continue
        items = values[key]
        if not isinstance(items, list):
            raise ValueError(f"{path}.{key} must be an array")
        values[key] = [
            decode_record(record, item, f"{path}.{key}[{index}]")
            for index, item in enumerate(items)
        ]
    for key, settings_type in (("drawing", Drawing), ("observation", Observation)):
        if key not in values:
            continue
        options = values[key]
        if not isinstance(options, dict):
            raise ValueError(f"{path}.{key} must be a table")
        values[key] = decode_record(
            settings_type, GENERATION_DEFAULTS["space"][key] | options, f"{path}.{key}"
        )
    if "distributions" in values:
        options = values["distributions"]
        if not isinstance(options, dict):
            raise ValueError(f"{path}.distributions must be a table")
        values["distributions"] = decode_record(
            SamplingDistributions,
            merge_tables(
                GENERATION_DEFAULTS["space"]["distributions"],
                options,
                f"{path}.distributions",
            ),
            f"{path}.distributions",
        )
    return decode_record(SplitSpace, values, path)


def _resolve_overlay_fonts(document: Table, directory: Path) -> None:
    """Resolve registered font paths in place against the declaring file.

    Args:
        document: Configuration table to read or update.
        directory: Directory in which to resolve relative paths.
    """
    splits = document.get("splits")
    spaces = splits.values() if isinstance(splits, dict) else ()
    for space in (document.get("space"), *spaces):
        drawing = space.get("drawing") if isinstance(space, dict) else None
        files = drawing.get("font_files") if isinstance(drawing, dict) else None
        if isinstance(files, dict):
            for name, filename in files.items():
                if name != "replace" and isinstance(filename, str):
                    files[name] = str((directory / filename).resolve())


def load_config(*overlays: str | Path, settings: Sequence[str] = ()) -> Config:
    """Read ordered configuration overlays on top of the packaged defaults.

    Args:
        settings: Ordered dotted key=value overrides applied after the files.
        *overlays: Paths of TOML or JSON overlays, from lowest to highest
            priority.

    Returns:
        The effective configuration for all named splits and the common space.

    Raises:
        ValueError: An overlay or command-line override contains invalid
            settings.
        OSError: A configuration file cannot be read.
    """
    document: Table = {}
    for filename in overlays:
        path = Path(filename)
        overlay = (
            tomllib.loads(path.read_text(encoding="utf-8"))
            if path.suffix.lower() == ".toml"
            else decode_json(path.read_bytes())
        )
        if not isinstance(overlay, dict):
            raise ValueError(f"{path} must contain a configuration table")
        _resolve_overlay_fonts(overlay, path.absolute().parent)
        document = merge_tables(document, overlay, str(path))
    for setting in settings:
        key, equals, raw = setting.partition("=")
        keys = key.split(".")
        if not equals or any(not name or name == "replace" for name in keys):
            raise ValueError(f"Expected a dotted key=value setting, got {setting!r}")
        if raw == "null":
            value: object = None
        else:
            try:
                value = tomllib.loads(f"value = {raw}")["value"]
            except tomllib.TOMLDecodeError:
                value = raw
        option: Table = {keys[-1]: value}
        for name in reversed(keys[:-1]):
            option = {name: option}
        _resolve_overlay_fonts(option, Path.cwd())
        document = merge_tables(document, option, "--set")
    if extra := document.keys() - {"space", "splits", "profile", "seed", "quotas"}:
        raise ValueError(f"Unknown configuration key {sorted(extra)[0]}")
    seed = document.get("seed", GENERATION_DEFAULTS["seed"])
    if not isinstance(seed, str):
        raise ValueError("seed must be a string")
    quotas = document.get("quotas", {})
    if not isinstance(quotas, dict) or any(
        type(value) is not int or value < 0 for value in quotas.values()
    ):
        raise ValueError("quotas must map subset names to nonnegative integers")
    if quotas:
        from .split.quotas import get_subset

        for name in quotas:
            get_subset(name.split("/", 1)[0], name)
    common = document.get("space", {})
    if not isinstance(common, dict):
        raise ValueError("space must be a table")
    splits = document.get("splits", {})
    if not isinstance(splits, dict):
        raise ValueError("splits must be a table")
    resolved = {}
    for name, options in splits.items():
        if not isinstance(options, dict):
            raise ValueError(f"splits.{name} must be a table")
        resolved[name] = decode_space(
            merge_tables(common, options, f"splits.{name}"), f"splits.{name}"
        )
    profile = decode_record(Profile, document.get("profile", {}), "profile")
    select_fields(profile)
    return Config(
        decode_space(common, "space"),
        resolved,
        profile,
        seed,
        quotas,
    )


def write_starter(path: Path) -> None:
    """Write an editable overlay from the same TOML that supplies loader defaults.

    Args:
        path: New path with a .toml suffix.

    Raises:
        ValueError: The output path does not have a .toml suffix.
        FileExistsError: The output file already exists.
    """
    if path.suffix.lower() != ".toml":
        raise ValueError("The starter config path must end in .toml")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(GENERATION_FILE.read_text(encoding="utf-8"))


def generator_from_json(path: str | Path, *, seed: str, split: str) -> Generator:
    """Build a generator from an existing JSON configuration file.

    Args:
        path: Path to the JSON configuration file.
        seed: Root seed string.
        split: Name of the generation or evaluation split.

    Returns:
        A generator for the named split and explicit root seed.

    Raises:
        ValueError: The requested split is missing or the settings are invalid.
    """
    config = load_config(path)
    if split not in config.splits:
        raise ValueError(f"Configuration does not define split {split!r}")
    return config.generator(seed=seed, split=split)
