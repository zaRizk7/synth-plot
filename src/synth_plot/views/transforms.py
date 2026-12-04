"""Warp sample images and their geometry together."""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import numpy as np
from msgspec import Struct
from msgspec.structs import replace
from PIL import Image

from ..fields import RETAINED_PATH_FIELDS
from ..fields.landmarks import update_landmarks
from ..fields.paths import DENSE_FIELDS, nearest_segments
from ..sample.records import Instance, Profile, Sample
from ..sample.types import JSON, Array, Box, Points
from ..utils.digest import byte_sha256
from ..utils.serialization import deterministic_msgpack
from .types import _Offset, _Scale, _Size


class Warp(Struct, frozen=True):
    """Axis-aligned affine transform in pixel-edge coordinates."""

    scale: _Scale
    offset: _Offset
    size: _Size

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

    def box(self, bounds: Box) -> Box:
        """Map and order the edges of a box in the output image.

        Args:
            bounds: Source edges in left, top, right, bottom order.

        Returns:
            Output edges in the same order, including after reflection.
        """
        left, top, right, bottom = bounds
        sx, sy = self.scale
        dx, dy = self.offset
        x0, x1 = left * sx + dx, right * sx + dx
        y0, y1 = top * sy + dy, bottom * sy + dy
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

    def then(self, following: Warp) -> Warp:
        """Compose this transform with the next source-to-output transform.

        Args:
            following: Transform from this output to the final image.

        Returns:
            A mapping from the first input frame to the final output frame.
        """
        sx, sy = self.scale
        dx, dy = self.offset
        fx, fy = following.scale
        ox, oy = following.offset
        return Warp((sx * fx, sy * fy), (dx * fx + ox, dy * fy + oy), following.size)

    def document(self) -> dict[str, JSON]:
        """Encode this mapping for a sample's metadata.

        Returns:
            Affine scale, offset, and output size in axis order.
        """
        return {
            "scale": list(self.scale),
            "offset": list(self.offset),
            "size": list(self.size),
        }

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
            if name in ("axes", "box"):
                left, top, right, bottom = np.asarray(value, dtype=float).reshape(4)
                return list(
                    warp.box((float(left), float(top), float(right), float(bottom)))
                )
            points = np.asarray(value, dtype=float)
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
    return replace(
        item,
        clipped=clipped,
        visibility=visibility,
        visible=(visibility > 0.05) & ~clipped,
        ambiguous=item.ambiguous & ~clipped,
    )


def _rebuild_dense_fields(
    targets: Iterable[str],
    instances: list[Instance],
    shape: tuple[int, int],
    profile: Profile,
) -> dict[str, Array]:
    """Rebuild geometric fields from transformed instance paths.

    Args:
        targets: Available target names on the source sample.
        instances: Transformed instance paths and visibility.
        shape: Raster height and width, in array order.
        profile: Overrides field radius, affinity steps, and landmark sigma.
            The warp preserves the source target set.

    Returns:
        Dense fields on the output grid.

    Raises:
        ValueError: Dense targets require retained instance paths.
    """
    selected = set(targets).intersection(DENSE_FIELDS)
    if not selected:
        return {}
    if not instances:
        raise ValueError("Dense target transforms require retained instance paths")
    return nearest_segments(
        instances,
        shape,
        profile.field_radius,
        profile.affinity_steps,
        requested=selected,
    )


def _resample_spatial(
    values: Array,
    rows: Array,
    cols: Array,
    valid: Array,
) -> Array:
    """Resample a spatial array on the output pixel-center grid.

    Args:
        values: Source field.
        rows: Source row indices for the output grid.
        cols: Source column indices for the output grid.
        valid: Mask of output pixels inside the source canvas.

    Returns:
        Field values on the output grid.
    """
    target = values[..., rows[:, None], cols]
    target[..., ~valid] = 0
    return target


def warp_sample(
    sample: Sample, warp: Warp, *, profile: Profile | None = None
) -> Sample:
    """Transform pixels, points, maps, boxes and coordinate mappings together.

    Args:
        sample: Chart image and its aligned annotations.
        warp: Affine source-to-output mapping and output dimensions.
        profile: Overrides field radius, affinity steps, and landmark sigma.
            The warp preserves the source target set.

    Returns:
        A chart whose image and annotations share the new coordinate system.

    Raises:
        ValueError: Dense targets require retained instance paths.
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

    instances = [
        _visibility(
            replace(
                item,
                observations_image=warp.points(item.observations_image),
                path_image=warp.points(item.path_image),
            ),
            (height, width),
        )
        for item in sample.paths_for_targets
    ]
    active = profile or sample.target_profile or Profile()
    dense = _rebuild_dense_fields(sample.maps, instances, (height, width), active)
    mapped = {
        name: dense[name]
        if name in dense
        else _resample_spatial(sample.maps[name], rows, cols, valid)
        for name in sample.maps
    }
    base_frame = sample.coordinates
    bounds = base_frame.plot_bounds
    frame = replace(
        base_frame,
        scale=(
            base_frame.scale[0] * warp.scale[0],
            base_frame.scale[1] * warp.scale[1],
        ),
        offset=(
            base_frame.offset[0] * warp.scale[0] + warp.offset[0],
            base_frame.offset[1] * warp.scale[1] + warp.offset[1],
        ),
        plot_bounds=None if bounds is None else warp.box(bounds),
    )
    metadata = {
        key: _geometry_json(value, warp, key) for key, value in sample.metadata.items()
    }
    update_landmarks(
        instances,
        (height, width),
        mapped.keys(),
        active.landmark_sigma,
        mapped,
        metadata,
    )
    metadata["size"] = [width, height]
    chart = metadata.get("anatomy")
    if isinstance(chart, dict):
        chart.update(
            {"pixel_scale": list(frame.scale), "pixel_offset": list(frame.offset)}
        )
    warp_document: JSON = {**warp.document()}
    metadata["warp"] = warp_document
    if "image_digest" in metadata:
        metadata["image_digest"] = byte_sha256(warped.tobytes())
    if isinstance(source_id := sample.metadata.get("sample_id"), str):
        metadata["base_sample_id"] = source_id
        metadata["sample_id"] = byte_sha256(
            deterministic_msgpack([source_id, metadata["warp"]])
        )
    hidden = sample.target_paths is not None
    return Sample(
        warped,
        [] if hidden else instances,
        mapped,
        metadata,
        frame,
        target_paths=instances if hidden else None,
        target_coverage=None
        if sample.target_coverage is None
        else _resample_spatial(sample.target_coverage, rows, cols, valid),
        target_profile=active
        if sample.target_profile is not None
        or not RETAINED_PATH_FIELDS.isdisjoint(mapped)
        else None,
    )
