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
    BASE_SCHEMA_VERSION,
    SPEC_SCHEMA_VERSION,
    SampleSpec,
)
from ..spec.replay import make_sample
from ..utils.digest import byte_sha256
from ..utils.resources import bundled_toml
from ..utils.serialization import deterministic_msgpack
from .transforms import Warp, _rebuild_dense_fields, _visibility, warp_sample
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


class Catalogue(Struct, frozen=True):
    """Packaged corruption families, evaluation settings, and capture scenarios."""

    version: _Version
    family: _Family[Family]
    scenarios: _Scenarios
    report: _Report[ReportSettings]


@cache
def catalogue() -> Catalogue:
    """Read configured severities, partitions, and capture scenarios.

    Returns:
        The validated corruption protocol, including per-severity settings.
    """
    return convert(bundled_toml("configs/default/corruptions.toml"), type=Catalogue)


class Step(Struct, frozen=True):
    """One corruption family at an integer severity from one to five."""

    kind: _Kind
    severity: _Severity

    def __post_init__(self) -> None:
        """Validate the family name and severity.

        Raises:
            ValueError: The corruption family or its severity is unsupported.
        """
        if self.kind not in catalogue().family:
            raise ValueError(f"Unknown corruption family {self.kind}")
        if not 1 <= self.severity <= 5:
            raise ValueError("Corruption severity must be from one to five")


def _occlude(
    sample: Sample, fraction: float, rng: np.random.Generator, profile: Profile
) -> Sample:
    """Apply a sampled foreground box and update affected targets.

    Args:
        sample: Chart image and its aligned annotations.
        fraction: Requested fraction of the image area covered by the occlusion.
        rng: Random generator reserved for this operation.
        profile: Controls which targets to compute and return.

    Returns:
        The modified sample with an updated visibility layer.
    """
    height, width = sample.image.shape[:2]
    box_width = max(1, int(width * fraction))
    box_height = max(1, int(height * fraction))
    left = int(rng.integers(max(1, width - box_width + 1)))
    top = int(rng.integers(max(1, height - box_height + 1)))
    box = (slice(top, top + box_height), slice(left, left + box_width))
    image = sample.image.copy()
    image[box] = 245
    occluded = np.zeros((height, width), dtype=bool)
    occluded[box] = True
    hidden = sample.target_paths is not None
    instances = [
        _visibility(item, (height, width), occluded)
        for item in (
            sample.target_paths if sample.target_paths is not None else sample.instances
        )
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
        instances, (height, width), maps.keys(), profile.landmark_sigma, maps, metadata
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
        profile: Controls which targets to compute and return.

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
    configuration = catalogue()
    payload = [identifier, epoch, configuration.version, steps]
    view_id = byte_sha256(deterministic_msgpack(payload))
    view = sample
    active = profile or sample.target_profile or Profile()
    for index, step in enumerate(steps):
        magnitude = configuration.family[step.kind].levels[step.severity - 1]
        entropy = int(byte_sha256(deterministic_msgpack([payload, index])), 16)
        if step.kind == "occlusion":
            view = _occlude(
                view,
                magnitude,
                np.random.Generator(np.random.PCG64DXSM(entropy)),
                active,
            )
        elif step.kind in ("shift", "thumbnail"):
            height, width = view.image.shape[:2]
            if step.kind == "shift":
                warp = Warp(
                    (1, 1), (width * magnitude, height * magnitude), (width, height)
                )
            else:
                warp = Warp(
                    (magnitude, magnitude),
                    (0, 0),
                    (
                        max(1, round(width * magnitude)),
                        max(1, round(height * magnitude)),
                    ),
                )
            view = warp_sample(view, warp, profile=active)
        elif step.kind == "brightness":
            image = np.clip(np.rint(view.image * magnitude), 0, 255).astype(np.uint8)
            view = replace(view, image=image)
        else:
            view = replace(
                view,
                image=photometric(
                    view.image,
                    blur=magnitude if step.kind == "blur" else 0,
                    noise=magnitude if step.kind == "noise" else 0,
                    noise_seed=entropy,
                    jpeg_quality=round(magnitude) if step.kind == "jpeg" else None,
                ),
            )
    metadata = dict(view.metadata)
    metadata.update(
        {
            "sample_id": view_id,
            "base_sample_id": identifier,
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
        replace(
            spec,
            schema_version=SPEC_SCHEMA_VERSION
            if spec.font_asset
            else BASE_SCHEMA_VERSION,
            semantics_version=max("0.3", spec.semantics_version),
            appearance=appearance,
        ),
        profile=profile,
        font_assets=font_assets,
    )
    changed.metadata["base_sample_id"] = spec.sample_id
    return changed
