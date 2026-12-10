"""Warp sample images and their geometry together."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from copy import deepcopy
from typing import Any, cast

import numpy as np
from msgspec import Struct, convert
from msgspec.structs import replace
from PIL import Image

from ..fields import RETAINED_PATH_FIELDS
from ..fields.landmarks import update_landmarks
from ..fields.paths import DENSE_FIELDS, nearest_segments
from ..sample.coordinates import Coordinates
from ..sample.localization import Anatomy, Landmark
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


def _box_json(value: Any, warp: Warp) -> list[JSON]:
    """Map a stored image-edge box and keep its edge order.

    Args:
        value: Edges in left, top, right, bottom order.
        warp: Affine source-to-output mapping and output dimensions.

    Returns:
        The output edges in the same order.
    """
    left, top, right, bottom = (float(edge) for edge in value)
    return list(warp.box((left, top, right, bottom)))


def _points_json(value: Any, warp: Warp) -> JSON:
    """Map one stored image point or an ordered list of points.

    Args:
        value: An `(x, y)` pair or a list of pairs in image pixels.
        warp: Affine source-to-output mapping and output dimensions.

    Returns:
        The output coordinates with the same nesting.
    """
    points = np.asarray(value, dtype=float)
    return cast(JSON, warp.points(points).tolist()) if points.size else []


def _warp_anatomy(chart: Any, warp: Warp) -> None:
    """Map the drawn boxes and foreground paths of a copied anatomy record.

    Args:
        chart: Anatomy record to update in place.
        warp: Affine source-to-output mapping and output dimensions.
    """
    convert(chart, Anatomy)
    chart["axes"] = _box_json(chart["axes"], warp)
    records = [*chart["text"].values(), *chart["x_ticks"], *chart["y_ticks"]]
    if (legend := chart.get("legend")) is not None:
        records.extend((legend, *legend["entries"]))
    for record in records:
        record["box"] = _box_json(record["box"], warp)
    for item in chart.get("distractors", ()):
        item["paths_image"] = [_points_json(path, warp) for path in item["paths_image"]]


def _warp_landmarks(records: Any, warp: Warp) -> None:
    """Map copied landmark records and hide those outside the output canvas.

    Args:
        records: Landmark records to update in place.
        warp: Affine source-to-output mapping and output dimensions.
    """
    convert(records, tuple[Landmark, ...])
    width, height = warp.size
    for record in records:
        x, y = warp.points(np.asarray(record["image"], dtype=float)).tolist()
        record["image"] = [x, y]
        record["visible"] = (
            bool(record["visible"]) and 0 <= x < width and 0 <= y < height
        )


def _warp_relationships(records: Any, warp: Warp) -> None:
    """Map copied series relationships so they describe the warped image.

    Ink-overlap `pixels` become an area estimate scaled by `|sx * sy|`. Crossing
    and touching locations move with the warp, only those inside the output
    canvas stay, and `count` follows them. Records left without locations are
    removed.

    Args:
        records: Relationship records to update in place.
        warp: Affine source-to-output mapping and output dimensions.
    """
    width, height = warp.size
    area = abs(warp.scale[0] * warp.scale[1])
    kept = []
    for record in records:
        if record["kind"] == "ink_overlap":
            record["pixels"] = round(record["pixels"] * area)
        elif "locations_image" in record:
            points = warp.points(
                np.asarray(record["locations_image"], dtype=float).reshape(-1, 2)
            )
            x, y = points.T
            points = points[(x >= 0) & (x < width) & (y >= 0) & (y < height)]
            if not len(points):
                continue
            record["locations_image"] = points.tolist()
            record["count"] = len(points)
        kept.append(record)
    records[:] = kept


_OWNED_GEOMETRY: dict[str, Callable[[Any, Warp], None]] = {
    "anatomy": _warp_anatomy,
    "landmarks": _warp_landmarks,
    "relationships": _warp_relationships,
}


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


def _warp_raster(source: Array, warp: Warp) -> tuple[Array, Array, Array, Array]:
    """Resample the image and calculate nearest indices for categorical maps.

    Returns:
        RGB pixels, source rows and columns, and the inside-canvas mask.
    """
    width, height = warp.size
    old_height, old_width = source.shape[:2]
    inverse = warp.inverse((old_width, old_height))
    image = Image.fromarray(source)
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
    return warped, rows, cols, valid


def _warp_geometry(sample: Sample, warp: Warp) -> tuple[list[Instance], Coordinates]:
    """Map source paths and the coordinate frame to the output canvas.

    Returns:
        The transformed instances and data-to-image coordinates.
    """
    width, height = warp.size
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
    return instances, frame


def _warp_metadata(
    sample: Sample, warp: Warp, frame: Coordinates, warped: Array
) -> dict[str, JSON]:
    """Transform annotation geometry and record the source-to-output mapping.

    Returns:
        New metadata for the transformed frame.
    """
    metadata = deepcopy(sample.metadata)
    for key, transform in _OWNED_GEOMETRY.items():
        if metadata.get(key) is not None:
            transform(metadata[key], warp)
    width, height = warp.size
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
    return metadata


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
    warped, rows, cols, valid = _warp_raster(sample.image, warp)
    instances, frame = _warp_geometry(sample, warp)
    active = profile or sample.target_profile or Profile()
    dense = _rebuild_dense_fields(sample.maps, instances, (height, width), active)
    mapped = {
        name: dense[name]
        if name in dense
        else _resample_spatial(sample.maps[name], rows, cols, valid)
        for name in sample.maps
    }
    metadata = _warp_metadata(sample, warp, frame, warped)
    update_landmarks(
        instances,
        (height, width),
        mapped.keys(),
        active.landmark_sigma,
        mapped,
        metadata,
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
