"""Generate deterministic geometric and photometric views of one chart.

Use view_pair for paired corruption measurements and warp_sample to transform
the image and targets together.
"""

from __future__ import annotations

import tomllib
from functools import cache
from typing import Literal, cast

import msgspec
import numpy as np
from PIL import Image

from .archive_files import byte_sha256
from .defaults import resource
from .effects import photometric
from .fields.masks import segmentation
from .fields.paths import DENSE_FIELDS, nearest_segments
from .font_assets import FontRegistry
from .model import JSON, Array, Instance, Points, Profile, Sample
from .spec import (
    BASE_SCHEMA_VERSION,
    SPEC_SCHEMA_VERSION,
    SampleSpec,
    canonical_bytes,
    make_sample,
)

type Kind = Literal[
    "blur", "noise", "brightness", "shift", "jpeg", "occlusion", "thumbnail"
]


class Family(msgspec.Struct, frozen=True):
    """Five severity settings for a corruption family.

    Attributes:
        split: Name of the sample split.
        levels: Parameter settings for the five increasing severity levels.
    """

    split: Literal["train", "validation", "test"]
    levels: tuple[float, float, float, float, float]


class ReportSettings(msgspec.Struct, frozen=True):
    """Controls for the packaged robustness evaluation protocol.

    Attributes:
        bootstrap_draws: Number of bootstrap resamples per measured condition.
        image_floor: Lower image similarity bound used in condition scoring.
        visibility_floor: Lower visible geometry bound used in condition
            scoring.
    """

    bootstrap_draws: int
    image_floor: float
    visibility_floor: float


class Catalogue(msgspec.Struct, frozen=True):
    """Packaged corruption families, evaluation settings, and capture scenarios.

    Attributes:
        version: Version of this record or reference format.
        family: Corruption settings keyed by family name.
        scenarios: Named combinations of corruption steps.
        report: Settings shared across the evaluated conditions.
    """

    version: int
    family: dict[Kind, Family]
    scenarios: dict[str, tuple[Kind, ...]]
    report: ReportSettings


@cache
def catalogue() -> Catalogue:
    """Read configured severities, partitions, and capture scenarios.

    Returns:
        The validated corruption protocol, including per-severity settings.
    """
    payload = resource("configs/default/corruptions.toml")
    return msgspec.convert(tomllib.loads(payload.read_text()), type=Catalogue)


class Step(msgspec.Struct, frozen=True):
    """One corruption family at an integer severity from one to five.

    Attributes:
        kind: Identifier of the transform, distribution, or corruption.
        severity: Severity from one to five.
    """

    kind: Kind
    severity: int

    def __post_init__(self) -> None:
        """Validate the family name and severity.

        Raises:
            ValueError: The corruption family or its severity is unsupported.
        """
        if self.kind not in catalogue().family:
            raise ValueError(f"Unknown corruption family {self.kind}")
        if not 1 <= self.severity <= 5:
            raise ValueError("Corruption severity must be from one to five")


class Warp(msgspec.Struct, frozen=True):
    """Axis-aligned affine transform in pixel-edge coordinates.

    Attributes:
        scale: Scale factors for the x and y image coordinates.
        offset: Source offset in the units of the enclosing record.
        size: Dimensions or indexed length in the units of the enclosing record.
    """

    scale: tuple[float, float]
    offset: tuple[float, float]
    size: tuple[int, int]

    def __post_init__(self) -> None:
        """Validate the affine matrix and output dimensions.

        Raises:
            ValueError: A warp needs finite coefficients, nonzero scale and
                positive dimensions.
        """
        if (
            not np.isfinite((*self.scale, *self.offset)).all()
            or 0 in self.scale
            or min(self.size) < 1
        ):
            raise ValueError(
                "A warp needs finite coefficients, nonzero scale and positive dimensions"
            )

    def points(self, coords: Points) -> Points:
        """Map source image coordinates to output image coordinates.

        Args:
            coords: Source image coordinates to transform.

        Returns:
            The transformed positions in top-left output image coordinates.
        """
        return coords * self.scale + self.offset

    def inverse(self, size: tuple[int, int]) -> Warp:
        """Return the output-to-source transform for a source canvas.

        Args:
            size: Dimensions as (width, height) unless specified otherwise.

        Returns:
            The output-to-source transform for a source canvas.
        """
        sx, sy = self.scale
        dx, dy = self.offset
        return Warp((1 / sx, 1 / sy), (-dx / sx, -dy / sy), size)


def _geometry_json(value: JSON, warp: Warp, name: str = "") -> JSON:
    """Transform pixel geometry in the annotation associated with a field name.

    Args:
        value: JSON annotation value that may contain image geometry.
        warp: Affine source-to-output mapping and output dimensions.
        name: Annotation field name used to identify coordinate values.

    Returns:
        The transformed annotation data.
    """
    if isinstance(value, dict):
        return {key: _geometry_json(item, warp, key) for key, item in value.items()}
    if isinstance(value, list):
        if name == "paths_image":
            return [_geometry_json(path, warp, "locations_image") for path in value]
        if name in ("image", "locations_image", "axes", "box") and value:
            points = np.asarray(value, dtype=float)
            if name in ("axes", "box"):
                box = warp.points(points.reshape(2, 2))
                return [*box.min(axis=0).tolist(), *box.max(axis=0).tolist()]
            if points.ndim == 1 or points.shape[-1] == 2:
                return cast(JSON, warp.points(points).tolist())
        return [_geometry_json(item, warp) for item in value]
    return value


def _visibility(
    item: Instance, image_shape: tuple[int, int], occlusion: Array | None = None
) -> Instance:
    """Update instance visibility against the output canvas and occlusion.

    Args:
        item: One record or instance to convert.
        image_shape: Image dimensions in array order.
        occlusion: Raster mask of pixels occluded by the applied effect.

    Returns:
        The instance with updated visibility, clipping, and ambiguity.
    """
    height, width = image_shape
    x, y = item.path_image.T
    clipped = item.clipped | (x < 0) | (x >= width) | (y < 0) | (y >= height)
    visibility = np.where(clipped, 0, item.visibility)
    if occlusion is not None:
        visible = np.flatnonzero(~clipped)
        visibility[visible] *= ~occlusion[
            y[visible].astype(int), x[visible].astype(int)
        ]
    return msgspec.structs.replace(
        item,
        clipped=clipped,
        visibility=visibility,
        visible=(visibility > 0.05) & ~clipped,
        ambiguous=item.ambiguous & ~clipped,
    )


def _update_vectors(
    maps: dict[str, Array],
    instances: list[Instance],
    shape: tuple[int, int],
    profile: Profile,
) -> None:
    """Rebuild geometric fields from transformed instance paths.

    Args:
        maps: Target maps to update with geometry from the warped paths.
        instances: Chart series or the requested number of series.
        shape: Raster height and width, in array order.
        profile: Controls which targets to compute and return.
    """
    selected = set(maps).intersection(DENSE_FIELDS)
    if selected and instances:
        dense = nearest_segments(
            instances, shape, profile.field_radius, profile.affinity_steps
        )
        maps.update({name: dense[name] for name in selected})


def warp_sample(
    sample: Sample, warp: Warp, *, profile: Profile | None = None
) -> Sample:
    """Transform pixels, points, maps, boxes and coordinate mappings together.

    Args:
        sample: Chart image and its aligned annotations.
        warp: Affine source-to-output mapping and output dimensions.
        profile: Controls which targets to compute and return.

    Returns:
        A chart whose image and annotations share the new coordinate system.
    """
    width, height = warp.size
    old_height, old_width = sample.image.shape[:2]
    inverse = warp.inverse((old_width, old_height))
    image = Image.fromarray(sample.image)
    matrix = (
        inverse.scale[0],
        0,
        inverse.offset[0],
        0,
        inverse.scale[1],
        inverse.offset[1],
    )
    warped = np.asarray(
        image.transform(
            warp.size,
            Image.Transform.AFFINE,
            matrix,
            resample=Image.Resampling.BILINEAR,
            fillcolor=(255, 255, 255),
        )
    )
    x = np.floor(
        (np.arange(width) + 0.5) * inverse.scale[0] + inverse.offset[0]
    ).astype(int)
    y = np.floor(
        (np.arange(height) + 0.5) * inverse.scale[1] + inverse.offset[1]
    ).astype(int)
    valid = ((0 <= y) & (y < old_height))[:, None] & ((0 <= x) & (x < old_width))[
        None, :
    ]
    rows = np.clip(y, 0, old_height - 1)
    cols = np.clip(x, 0, old_width - 1)
    mapped = {}
    for name, values in sample.maps.items():
        channels_last = name in ("offset", "tangent", "affinity")
        spatial = np.moveaxis(values, -1, 0) if channels_last else values
        target = spatial[..., rows[:, None], cols]
        target[..., ~valid] = np.inf if name == "distance" else 0
        mapped[name] = np.moveaxis(target, 0, -1) if channels_last else target
    instances = [
        _visibility(
            msgspec.structs.replace(
                item,
                observations_image=warp.points(item.observations_image),
                path_image=warp.points(item.path_image),
            ),
            (height, width),
        )
        for item in sample.instances
    ]
    _update_vectors(mapped, instances, (height, width), profile or Profile())
    base_frame = sample.coordinates
    bounds = base_frame.plot_bounds
    frame = msgspec.structs.replace(
        base_frame,
        scale=(
            base_frame.scale[0] * warp.scale[0],
            base_frame.scale[1] * warp.scale[1],
        ),
        offset=(
            base_frame.offset[0] * warp.scale[0] + warp.offset[0],
            base_frame.offset[1] * warp.scale[1] + warp.offset[1],
        ),
        plot_bounds=None
        if bounds is None
        else (
            bounds[0] * warp.scale[0] + warp.offset[0],
            bounds[1] * warp.scale[1] + warp.offset[1],
            bounds[2] * warp.scale[0] + warp.offset[0],
            bounds[3] * warp.scale[1] + warp.offset[1],
        ),
    )
    metadata = {
        key: _geometry_json(value, warp, key) for key, value in sample.metadata.items()
    }
    metadata["size"] = [width, height]
    chart = metadata.get("anatomy")
    if isinstance(chart, dict):
        chart.update(
            {"pixel_scale": list(frame.scale), "pixel_offset": list(frame.offset)}
        )
    metadata["warp"] = {
        "scale": list(warp.scale),
        "offset": list(warp.offset),
        "size": list(warp.size),
    }
    if isinstance(source_id := sample.metadata.get("sample_id"), str):
        metadata["base_sample_id"] = source_id
        metadata["sample_id"] = byte_sha256(
            canonical_bytes([source_id, metadata["warp"]])
        )
    return Sample(warped, instances, mapped, metadata, frame)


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
    maps = dict(sample.maps)
    if "visible_coverage" in maps and "coverage" in maps:
        coverage = maps["visible_coverage"].copy()
        coverage[:, occluded] = 0
        original_order = sample.metadata.get("draw_order")
        order = (
            tuple(int(str(identifier)) - 1 for identifier in original_order)
            if isinstance(original_order, list)
            else None
        )
        maps.update(segmentation(maps["coverage"], coverage, set(maps), order))
    else:
        for name in (
            "binary",
            "semantic",
            "instance",
            "panoptic",
            "soft",
            "visible_multilabel",
        ):
            if name in maps:
                layer = maps[name].copy()
                layer[..., occluded] = 0
                maps[name] = layer
    instances = [
        _visibility(item, (height, width), occluded) for item in sample.instances
    ]
    _update_vectors(maps, instances, (height, width), profile)
    return msgspec.structs.replace(sample, image=image, instances=instances, maps=maps)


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
    view_id = byte_sha256(canonical_bytes(payload))
    view = sample
    active = profile or Profile()
    for index, step in enumerate(steps):
        magnitude = configuration.family[step.kind].levels[step.severity - 1]
        entropy = int(byte_sha256(canonical_bytes([payload, index])), 16)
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
            view = msgspec.structs.replace(view, image=image)
        else:
            view = msgspec.structs.replace(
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
    return sample, msgspec.structs.replace(view, metadata=metadata)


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
        msgspec.structs.replace(
            stroke,
            color=palette[index % len(palette)] if palette else stroke.color,
            marker=markers[index % len(markers)] if markers else stroke.marker,
        )
        for index, stroke in enumerate(spec.appearance.strokes)
    )
    appearance = msgspec.structs.replace(
        spec.appearance,
        strokes=strokes,
        draw_order=draw_order,
        legend_order=legend_order,
    )
    changed = make_sample(
        msgspec.structs.replace(
            spec,
            schema_version=SPEC_SCHEMA_VERSION
            if spec.font_asset
            else BASE_SCHEMA_VERSION,
            semantics_version="0.3",
            appearance=appearance,
        ),
        profile=profile,
        font_assets=font_assets,
    )
    changed.metadata["base_sample_id"] = spec.sample_id
    return changed
