"""Load and validate generation settings from TOML and JSON overlays."""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from msgspec import Struct, ValidationError, convert
from msgspec.json import decode as decode_json
from msgspec.structs import fields

from ..sample.coordinates import AxisScale
from ..sample.records import Profile
from .dataset import DatasetSettings
from .defaults import GENERATION_DEFAULTS, GENERATION_FILE
from .records import Config
from .settings import (
    Choice,
    Draw,
    Drawing,
    Holdout,
    Observation,
    QualityTier,
    SamplingDistributions,
    SplitSpace,
    space_settings,
)
from .types import Table

if TYPE_CHECKING:
    from ..dataset import Generator


def merge_tables(
    base: Table,
    overlay: Table,
    path: str,
    *,
    defer_splits: bool = False,
    split_depth: int | None = None,
    preset_level: int = -1,
) -> Table:
    """Merge tables in order and replace arrays as a unit.

    Args:
        base: Existing data to which the change applies.
        overlay: Values to apply after the base values.
        path: Dotted location used for errors in nested tables.
        defer_splits: Keep nested replacement markers for split inheritance.
        split_depth: Remaining levels before an inherited space field.
        preset_level: Traversal level for dataset preset overlays.

    Returns:
        A new table with the merged options.

    Raises:
        ValueError: A table uses a non-Boolean replace flag.
    """
    replace = overlay.get("replace", False)
    if not isinstance(replace, bool):
        raise ValueError(f"{path}.replace must be a boolean")
    preserve_replace = split_depth == 0
    merged = {} if replace else base.copy()
    if preserve_replace and replace:
        merged["replace"] = True
    elif not preserve_replace:
        merged.pop("replace", None)
    for key, value in overlay.items():
        if key == "replace":
            continue
        previous = merged.get(key)
        preset_child = (
            0
            if defer_splits and key == "dataset"
            else 1
            if preset_level == 0 and key == "presets"
            else 2
            if preset_level == 1
            else -1
        )
        merged[key] = (
            merge_tables(
                previous if isinstance(previous, dict) else {},
                value,
                f"{path}.{key}",
                split_depth=1
                if defer_splits and key == "splits"
                else 0
                if preset_level == 2 and key == "space"
                else None
                if split_depth is None
                else max(0, split_depth - 1),
                preset_level=preset_child,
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


def _adapt_joint_choices(values: Table, path: str) -> None:
    """Merge legacy joint entries into the typed choice input table."""
    joint = values.pop("joint", None)
    if joint is not None:
        if not isinstance(joint, list):
            raise ValueError(f"{path}.joint must be an array of tables")
        choices = values.get("choices", [])
        if not isinstance(choices, (list, tuple)):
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
        values["choices"] = [*choices, *adapted]


def _decode_record_lists(values: Table, path: str) -> None:
    """Decode lists of nested scale, selection, and quality records."""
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
        if not isinstance(items, (list, tuple)):
            raise ValueError(f"{path}.{key} must be an array")
        values[key] = [
            decode_record(record, item, f"{path}.{key}[{index}]")
            for index, item in enumerate(items)
        ]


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
    _adapt_joint_choices(values, path)
    _decode_record_lists(values, path)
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


def _resolve_overlay_paths(document: Table, directory: Path) -> None:
    """Resolve font and preset paths in place against the declaring file.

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

    dataset = document.get("dataset")
    presets = dataset.get("presets") if isinstance(dataset, dict) else None
    if isinstance(presets, dict):
        for preset in presets.values():
            if isinstance(preset, dict) and isinstance(preset.get("path"), str):
                preset["path"] = str((directory / preset["path"]).resolve())


def read_overlay(path: Path) -> Table:
    """Read a TOML or JSON table from disk.

    Args:
        path: File to read. A `.toml` suffix selects TOML, any other JSON.

    Returns:
        The top-level table of the file.

    Raises:
        ValueError: The file does not contain a table.
    """
    raw = (
        tomllib.loads(path.read_text(encoding="utf-8"))
        if path.suffix.lower() == ".toml"
        else decode_json(path.read_bytes())
    )
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a configuration table")
    return raw


def _decode_dataset(raw: object) -> DatasetSettings | None:
    """Expand preset files into self-contained settings before decoding."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("dataset must be a table")
    document = raw.copy()
    presets = document.get("presets", {})
    if not isinstance(presets, dict):
        raise ValueError("dataset.presets must be a table")
    expanded = {}
    for name, preset in presets.items():
        location = f"dataset.presets.{name}"
        if not isinstance(preset, dict):
            raise ValueError(f"{location} must be a table")
        values = preset.copy()
        filename = values.pop("path", None)
        if filename is not None:
            if not isinstance(filename, str) or not filename:
                raise ValueError(f"{location}.path must be a file path")
            overlay = read_overlay(Path(filename))
            if overlay.keys() != {"space"} or not isinstance(overlay["space"], dict):
                raise ValueError(
                    f"{location}.path must name an overlay with one space table"
                )
            inline = values.get("space", {})
            if not isinstance(inline, dict):
                raise ValueError(f"{location}.space must be a table")
            values["space"] = merge_tables(
                merge_tables({}, overlay["space"], location, split_depth=0),
                inline,
                location,
                split_depth=0,
            )
        expanded[name] = values
    document["presets"] = expanded
    return decode_record(DatasetSettings, document, "dataset")


def preset_space(base: SplitSpace, overlay: Table, path: str) -> SplitSpace:
    """Apply a dataset preset to an effective split space."""
    inherited = space_settings(base)
    if "joint" in overlay:
        inherited.pop("choices", None)
    merged = merge_tables(inherited, overlay, path)
    drawing = merged.get("drawing", {})
    if base.drawing.font_files and isinstance(drawing, dict):
        merged["drawing"] = drawing | {"font_files": base.drawing.font_files}
    return decode_space(merged, path)


def command_line_overlay(setting: str) -> Table:
    """Expand one dotted command-line setting into an overlay.

    The value is parsed as a TOML value, `null` becomes None, and any other
    text is kept as a string.

    Args:
        setting: Text in the form `dotted.key=value`.

    Returns:
        A nested table containing the setting.

    Raises:
        ValueError: The setting has no `=`, an empty key part, or a key
            named `replace`.
    """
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
    _resolve_overlay_paths(option, Path.cwd())
    return option


def _decode_quotas(quotas: object) -> dict[str, int]:
    """Check counts and resolve the names of reserved subsets.

    Returns:
        The validated subset counts.
    """
    if not isinstance(quotas, dict) or any(
        type(value) is not int or value < 0 for value in quotas.values()
    ):
        raise ValueError("quotas must map subset names to nonnegative integers")
    if quotas:
        from ..split.quotas import get_subset

        for name in quotas:
            get_subset(name.split("/", 1)[0], name)
    return quotas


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
        overlay = read_overlay(path)
        _resolve_overlay_paths(overlay, path.absolute().parent)
        document = merge_tables(document, overlay, str(path), defer_splits=True)
    for setting in settings:
        option = command_line_overlay(setting)
        document = merge_tables(document, option, "--set", defer_splits=True)
    if extra := document.keys() - {
        "space",
        "splits",
        "profile",
        "seed",
        "quotas",
        "dataset",
    }:
        raise ValueError(f"Unknown configuration key {sorted(extra)[0]}")
    seed = document.get("seed", GENERATION_DEFAULTS["seed"])
    if not isinstance(seed, str):
        raise ValueError("seed must be a string")
    quotas = _decode_quotas(document.get("quotas", {}))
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
    from ..fields import select_fields

    select_fields(profile)
    return Config(
        decode_space(common, "space"),
        resolved,
        profile,
        seed,
        quotas,
        _decode_dataset(document.get("dataset")),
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
