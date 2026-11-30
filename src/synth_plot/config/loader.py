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
) -> Table:
    """Merge tables in order and replace arrays as a unit.

    Args:
        base: Existing data to which the change applies.
        overlay: Values to apply after the base values.
        path: Dotted location used for errors in nested tables.
        defer_splits: Keep nested replacement markers for split inheritance.
        split_depth: Remaining levels before an inherited split field.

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
        merged[key] = (
            merge_tables(
                previous if isinstance(previous, dict) else {},
                value,
                f"{path}.{key}",
                split_depth=2
                if defer_splits and key == "splits"
                else None
                if split_depth is None
                else max(0, split_depth - 1),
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
        document = merge_tables(document, overlay, str(path), defer_splits=True)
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
        document = merge_tables(document, option, "--set", defer_splits=True)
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
        from ..split.quotas import get_subset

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
    from ..fields import select_fields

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
