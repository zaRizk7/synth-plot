"""Load typed generation settings from TOML and JSON overlays."""

import json
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import msgspec

from .dataset import Generator
from .defaults import GENERATION_DEFAULTS
from .model import (
    AxisScale,
    Choice,
    Draw,
    Drawing,
    Holdout,
    Observation,
    Profile,
    QualityTier,
    SplitSpace,
    space_settings,
)

type Table = dict[str, object]


@dataclass(frozen=True)
class Config:
    """Common generation settings with overrides for named splits."""

    space: SplitSpace
    splits: dict[str, SplitSpace]
    profile: Profile
    seed: str
    quotas: dict[str, int] = field(default_factory=dict)

    def document(self, *, include_font_paths: bool = True) -> Table:
        """Return the effective config in the overlay format."""
        values = asdict(self)
        values["space"] = space_settings(
            self.space, include_font_paths=include_font_paths
        )
        values["splits"] = {
            name: space_settings(space, include_font_paths=include_font_paths)
            for name, space in self.splits.items()
        }
        return values

    def space_for(self, split: str) -> SplitSpace:
        """Return the generation settings for one split."""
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
        """Build a generator for a split in the resolved configuration."""
        space = self.space_for(split)
        if subset is not None:
            from .split import get_subset

            reservation = get_subset(split, subset)
            subset = reservation.name
        return Generator(
            self.seed if seed is None else seed, split, space, self.profile, subset
        )


def merge_tables(base: Table, overlay: Table, path: str) -> Table:
    """Merge tables in order and replace arrays as a unit."""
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
    """Validate the keys and types of a configuration record."""
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a table")
    if not is_dataclass(record):
        raise TypeError("Configuration record types must be dataclasses")
    allowed = {field.name for field in fields(record)}
    if extra := value.keys() - allowed:
        raise ValueError(f"Unknown configuration key {path}.{sorted(extra)[0]}")
    try:
        return msgspec.convert(value, type=record)
    except msgspec.ValidationError as exc:
        message, _, location = str(exc).partition(" - at `$")
        location = location.removesuffix("`")
        raise ValueError(f"{path}{location}: {message}") from exc
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def decode_space(table: Table, path: str) -> SplitSpace:
    """Validate split options, including nested scale and holdout records."""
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
    return decode_record(SplitSpace, values, path)


def _resolve_overlay_fonts(document: Table, directory: Path) -> None:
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
    """Read ordered configuration overlays on top of the packaged defaults."""
    document: Table = {}
    for filename in overlays:
        path = Path(filename)
        source = path.read_text(encoding="utf-8")
        overlay = (
            tomllib.loads(source)
            if path.suffix.lower() == ".toml"
            else json.loads(source)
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
        from .split import get_subset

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
    return Config(
        decode_space(common, "space"),
        resolved,
        decode_record(Profile, document.get("profile", {}), "profile"),
        seed,
        quotas,
    )


def generator_from_json(path: str | Path, *, seed: str, split: str) -> Generator:
    """Build a generator from an existing JSON configuration file."""
    config = load_config(path)
    if split not in config.splits:
        raise ValueError(f"Configuration does not define split {split!r}")
    return config.generator(seed=seed, split=split)
