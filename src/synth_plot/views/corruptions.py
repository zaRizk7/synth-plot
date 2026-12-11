"""Build paired views with configured corruptions and counterfactuals."""

from __future__ import annotations

from functools import cache

import numpy as np
from msgspec import Struct, convert
from msgspec.structs import replace

from ..config.types import FontRegistry
from ..fields import RETAINED_PATH_FIELDS
from ..fields.landmarks import update_landmarks
from ..fields.masks import VISIBLE_FIELDS
from ..render.effects import photometric
from ..sample.records import Profile, Sample
from ..spec.records import (
    SampleSpec,
)
from ..spec.replay import make_sample
from ..utils.digest import byte_sha256
from ..utils.resources import bundled_toml
from ..utils.serialization import deterministic_msgpack
from .transforms import (
    Warp,
    _rebuild_dense_fields,
    _visibility,
    chain_document,
    warp_sample,
)
from .types import (
    _BootstrapDraws,
    _Family,
    _ImageFloor,
    _Kind,
    _Levels,
    _Report,
    _Scenarios,
    _Severity,
    _Split,
    _Version,
    _VisibilityFloor,
)


class Family(Struct, frozen=True):
    """Five severity settings for a corruption family."""

    split: _Split
    levels: _Levels


class ReportSettings(Struct, frozen=True):
    """Controls for the packaged robustness evaluation protocol."""

    bootstrap_draws: _BootstrapDraws
    image_floor: _ImageFloor
    visibility_floor: _VisibilityFloor


class Catalog(Struct, frozen=True):
    """Packaged corruption families, evaluation settings, and capture scenarios."""

    version: _Version
    family: _Family[Family]
    scenarios: _Scenarios
    report: _Report[ReportSettings]


@cache
def catalog() -> Catalog:
    """Read configured severities, partitions, and capture scenarios.

    Returns:
        The validated corruption protocol, including per-severity settings.
    """
    return convert(bundled_toml("configs/default/corruptions.toml"), type=Catalog)


class Step(Struct, frozen=True):
    """One corruption family at an integer severity from one to five."""

    kind: _Kind
    severity: _Severity

    def __post_init__(self) -> None:
        """Validate the family name and severity.

        Raises:
            ValueError: The corruption family or its severity is unsupported.
        """
        if self.kind not in catalog().family:
            raise ValueError(f"Unknown corruption family {self.kind}")
        if not 1 <= self.severity <= 5:
            raise ValueError("Corruption severity must be from one to five")


def _occlusion_region(
    shape: tuple[int, int], fraction: float, rng: np.random.Generator
) -> tuple[slice, slice]:
    """Sample the same foreground box for the image and target layers.

    Returns:
        Row and column slices for the foreground box.
    """
    height, width = shape
    box_width = max(1, int(width * fraction))
    box_height = max(1, int(height * fraction))
    left = int(rng.integers(max(1, width - box_width + 1)))
    top = int(rng.integers(max(1, height - box_height + 1)))
    return slice(top, top + box_height), slice(left, left + box_width)


def _occlude(
    sample: Sample, fraction: float, rng: np.random.Generator, profile: Profile
) -> Sample:
    """Apply a sampled foreground box and update affected targets.

    Args:
        sample: Chart image and its aligned annotations.
        fraction: Requested fraction of the image area covered by the occlusion.
        rng: Random generator reserved for this operation.
        profile: Field settings for rebuilding existing targets.

    Returns:
        The modified sample with an updated visibility layer.
    """
    height, width = sample.image.shape[:2]
    region = _occlusion_region((height, width), fraction, rng)
    image = sample.image.copy()
    image[region] = 245
    occluded = np.zeros((height, width), dtype=bool)
    occluded[region] = True
    hidden = sample.target_paths is not None
    instances = [
        _visibility(item, (height, width), occluded)
        for item in sample.paths_for_targets
    ]
    dense = _rebuild_dense_fields(sample.maps, instances, (height, width), profile)
    maps = {
        name: dense[name] if name in dense else sample.maps[name]
        for name in sample.maps
    }
    for name in VISIBLE_FIELDS:
        if name in maps:
            layer = maps[name].copy()
            layer[..., occluded] = 0
            maps[name] = layer
    if "occluded_coverage" in maps:
        coverage = maps.get("coverage", sample.target_coverage)
        if coverage is None:
            raise ValueError("Occluded coverage requires retained source coverage")
        layer = maps["occluded_coverage"].copy()
        layer[..., occluded] = coverage[..., occluded]
        maps["occluded_coverage"] = layer
    metadata = dict(sample.metadata)
    update_landmarks(
        instances,
        (height, width),
        maps.keys(),
        profile.landmark_sigma,
        maps,
        metadata,
        records="landmarks" in metadata,
    )
    return replace(
        sample,
        image=image,
        instances=[] if hidden else instances,
        maps=maps,
        metadata=metadata,
        target_paths=instances if hidden else None,
        target_profile=profile
        if sample.target_profile is not None
        or not RETAINED_PATH_FIELDS.isdisjoint(maps)
        else None,
    )


def _apply_step(
    view: Sample,
    kind: _Kind,
    magnitude: float,
    entropy: int,
    profile: Profile,
) -> tuple[Sample, Warp | None]:
    """Apply one corruption and return its geometric mapping if it has one.

    Returns:
        The transformed sample and any source-to-output warp.
    """
    if kind == "occlusion":
        rng = np.random.Generator(np.random.PCG64DXSM(entropy))
        return _occlude(view, magnitude, rng, profile), None
    if kind in ("shift", "thumbnail"):
        height, width = view.image.shape[:2]
        if kind == "shift":
            warp = Warp(
                (1, 1), (width * magnitude, height * magnitude), (width, height)
            )
        else:
            warp = Warp(
                (magnitude, magnitude),
                (0, 0),
                (max(1, round(width * magnitude)), max(1, round(height * magnitude))),
            )
        return warp_sample(view, warp, profile=profile), warp
    if kind == "brightness":
        image = np.clip(np.rint(view.image * magnitude), 0, 255).astype(np.uint8)
    else:
        image = photometric(
            view.image,
            blur=magnitude if kind == "blur" else 0,
            noise=magnitude if kind == "noise" else 0,
            noise_seed=entropy,
            jpeg_quality=round(magnitude) if kind == "jpeg" else None,
        )
    return replace(view, image=image), None


def view_pair(
    sample: Sample,
    steps: tuple[Step, ...],
    *,
    epoch: int | None = None,
    profile: Profile | None = None,
) -> tuple[Sample, Sample]:
    """Return the base chart and an independently identified derived view.

    Args:
        sample: Chart image and its aligned annotations.
        steps: Ordered corruption steps applied to the derived view.
        epoch: Nonnegative epoch number used in deterministic ordering.
        profile: Field settings for rebuilding existing targets.

    Returns:
        The base chart and an independently identified derived view.

    Raises:
        ValueError: The sample ID is absent or the epoch is negative.
    """
    identifier = sample.metadata.get("sample_id")
    if not isinstance(identifier, str):
        raise ValueError("A base sample ID is required")
    if epoch is not None and epoch < 0:
        raise ValueError("Epoch must be nonnegative")
    configuration = catalog()
    payload = [identifier, epoch, configuration.version, steps]
    view_id = byte_sha256(deterministic_msgpack(payload))
    view = sample
    active = profile or sample.target_profile or Profile()
    warps: list[Warp] = []
    occurrences: dict[Step, int] = {}
    for step in steps:
        magnitude = configuration.family[step.kind].levels[step.severity - 1]
        occurrence = occurrences.get(step, 0)
        occurrences[step] = occurrence + 1
        entropy = int(
            byte_sha256(
                deterministic_msgpack(
                    [identifier, epoch, configuration.version, step, occurrence]
                )
            ),
            16,
        )
        view, warp = _apply_step(view, step.kind, magnitude, entropy, active)
        if warp is not None:
            warps.append(warp)
    metadata = dict(view.metadata)
    if not warps:
        metadata.pop("warp", None)
    else:
        height, width = sample.image.shape[:2]
        metadata["warp"] = chain_document(
            [(warp, False) for warp in warps], (width, height)
        )
    metadata.update(
        {
            "sample_id": view_id,
            "base_sample_id": identifier,
            "view_protocol_version": configuration.version,
            "epoch": epoch,
            "view": [{"kind": step.kind, "severity": step.severity} for step in steps],
            "image_digest": byte_sha256(view.image.tobytes()),
        }
    )
    return sample, replace(view, metadata=metadata)


def counterfactual(
    spec: SampleSpec,
    *,
    palette: tuple[str, ...] | None = None,
    markers: tuple[str, ...] | None = None,
    draw_order: tuple[int, ...] | None = None,
    legend_order: tuple[int, ...] | None = None,
    profile: Profile | None = None,
    font_assets: FontRegistry | None = None,
) -> Sample:
    """Change series paint while retaining observations and instance IDs.

    Args:
        spec: Resolved specification for one chart.
        palette: Optional replacement sequence of series colors.
        markers: Optional replacement sequence of series markers.
        draw_order: Desired draw order as one-based instance IDs.
        legend_order: Desired legend order as one-based instance IDs.
        profile: Controls which targets to compute and return.
        font_assets: Registry that maps custom font names to local TTF or OTF
            files.

    Returns:
        A sample with the same data and a new appearance.
    """
    strokes = tuple(
        replace(
            stroke,
            color=palette[index % len(palette)] if palette else stroke.color,
            marker=markers[index % len(markers)] if markers else stroke.marker,
        )
        for index, stroke in enumerate(spec.appearance.strokes)
    )
    appearance = replace(
        spec.appearance,
        strokes=strokes,
        draw_order=draw_order,
        legend_order=legend_order,
    )
    changed = make_sample(
        replace(spec, appearance=appearance),
        profile=profile,
        font_assets=font_assets,
    )
    changed.metadata["base_sample_id"] = spec.sample_id
    return changed
