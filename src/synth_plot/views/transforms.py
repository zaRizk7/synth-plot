"""Warp sample images and their geometry together."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable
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
from .types import _Offset, _Scale, _Size, _StepFlag

# Chart weight at which a pixel counts as showing the chart. It is a float64 so
# that comparing it with the float32 weight plane does not round it to float32.
_FULL_WEIGHT = np.float64(1 - 1e-6)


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

    def coordinates(self, frame: Coordinates) -> Coordinates:
        """Place a chart's data-to-image frame and its plot bounds.

        Args:
            frame: Coordinates of the chart in source pixels.

        Returns:
            Coordinates in output pixels.
        """
        bounds = frame.plot_bounds
        return replace(
            frame,
            scale=(frame.scale[0] * self.scale[0], frame.scale[1] * self.scale[1]),
            offset=(
                frame.offset[0] * self.scale[0] + self.offset[0],
                frame.offset[1] * self.scale[1] + self.offset[1],
            ),
            plot_bounds=None if bounds is None else self.box(bounds),
        )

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

    def document(self, source: tuple[int, int] | None = None) -> dict[str, JSON]:
        """Encode this mapping for a sample's metadata.

        Args:
            source: Width and height of the chart this mapping starts from.

        Returns:
            Affine scale, offset, and output size in axis order, and the
            source size when given.
        """
        document: dict[str, JSON] = {
            "scale": list(self.scale),
            "offset": list(self.offset),
            "size": list(self.size),
        }
        if source is not None:
            document["source"] = list(source)
        return document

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


def _centres(warp: Warp, source: tuple[int, int]) -> tuple[Array, Array, Array]:
    """Map output pixel centers to source pixels.

    Args:
        warp: Affine source-to-output mapping and output dimensions.
        source: Source width and height.

    Returns:
        Unclipped source columns and rows of the output centers, and the mask
        of output pixels whose center falls inside the source canvas.
    """
    width, height = warp.size
    old_width, old_height = source
    inverse = warp.inverse(source)
    x = np.floor(
        (np.arange(width) + 0.5) * inverse.scale[0] + inverse.offset[0]
    ).astype(int)
    y = np.floor(
        (np.arange(height) + 0.5) * inverse.scale[1] + inverse.offset[1]
    ).astype(int)
    valid = ((0 <= y) & (y < old_height))[:, None] & ((0 <= x) & (x < old_width))[
        None, :
    ]
    return x, y, valid


def _antialiased_content(
    warp: Warp, source: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Place the resized chart on the output canvas.

    Args:
        warp: Affine source-to-output mapping and output dimensions.
        source: Source width and height.

    Returns:
        Left and top edges, then width and height, in output pixels.

    Raises:
        ValueError: An antialiased warp needs positive scales, integer offsets,
            and a whole number of pixels, at least one, for the source size
            times each scale.
    """
    if min(warp.scale) <= 0 or not all(float(o).is_integer() for o in warp.offset):
        raise ValueError(
            "An antialiased warp needs positive scales and integer offsets"
        )
    sizes = []
    for axis, length, scale in zip("xy", source, warp.scale, strict=True):
        size = length * scale
        if round(size) < 1 or not math.isclose(
            size, round(size), rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError(
                "An antialiased warp needs a whole-pixel content size of at least "
                f"one pixel, but the {axis} axis gives {length} * {scale!r} = "
                f"{size!r} pixels"
            )
        sizes.append(round(size))
    return int(warp.offset[0]), int(warp.offset[1]), sizes[0], sizes[1]


def _resized(
    image: Image.Image,
    warp: Warp,
    resample: Image.Resampling,
    fill: float | tuple[int, int, int],
) -> Image.Image:
    """Resize an image to the content rectangle of a warp and pad the rest.

    Args:
        image: An RGB image, or a float plane when the fill is a number.
        warp: Affine source-to-output mapping and output dimensions, with the
            whole-pixel content that an antialiased warp needs.
        resample: Filter that resizes the content.
        fill: Value of the pixels outside the content rectangle.

    Returns:
        The image on the warp's output canvas.
    """
    left, top, width, height = _antialiased_content(warp, image.size)
    canvas = Image.new(image.mode, warp.size, fill)
    canvas.paste(image.resize((width, height), resample), (left, top))
    return canvas


def _nearest_resampler(
    x: Array, y: Array, valid: Array, source: tuple[int, int]
) -> Callable[[Array], Array]:
    """Build a nearest-pixel resampler from source columns and rows.

    Args:
        x: Source column of each output column. It may lie outside the source.
        y: Source row of each output row. It may lie outside the source.
        valid: `(height, width)` mask of the output pixels whose source pixel
            exists. Every other output pixel is zero.
        source: Source width and height, which clip the indices.

    Returns:
        A function from a source array, with rows and columns on its last two
        axes, to the output grid.
    """
    rows = np.clip(y, 0, source[1] - 1)
    cols = np.clip(x, 0, source[0] - 1)
    return lambda values: _resample_spatial(values, rows, cols, valid)


def _resampler(
    warp: Warp, source: tuple[int, int], antialias: bool
) -> Callable[[Array], Array]:
    """Build the resampler that moves source maps onto the output grid.

    Args:
        warp: Affine source-to-output mapping and output dimensions.
        source: Source width and height.
        antialias: Average floating maps over source pixels, so thin lines
            survive a reduction. Other maps use the nearest source pixel.

    Returns:
        A function from a source array to the output grid.
    """
    if not antialias:
        return _nearest_resampler(*_centres(warp, source), source)
    left, top, width, height = _antialiased_content(warp, source)
    x = np.floor((np.arange(warp.size[0]) - left + 0.5) * source[0] / width).astype(int)
    y = np.floor((np.arange(warp.size[1]) - top + 0.5) * source[1] / height).astype(int)
    valid = ((0 <= y) & (y < source[1]))[:, None] & ((0 <= x) & (x < source[0]))[
        None, :
    ]
    nearest = _nearest_resampler(x, y, valid, source)

    def resample(values: Array) -> Array:
        """Average a floating map over the content rectangle, or take the nearest."""
        if not np.issubdtype(values.dtype, np.floating):
            return nearest(values)
        planes = values.reshape(-1, *values.shape[-2:]).astype(np.float32)
        averaged = np.empty((len(planes), warp.size[1], warp.size[0]), np.float32)
        for index, plane in enumerate(planes):
            averaged[index] = np.asarray(
                _resized(Image.fromarray(plane), warp, Image.Resampling.BOX, 0.0)
            )
        shape = (*values.shape[:-2], warp.size[1], warp.size[0])
        return averaged.reshape(shape).astype(values.dtype)

    return resample


def _bilinear(
    image: Image.Image, warp: Warp, fill: float | tuple[int, int, int]
) -> Image.Image:
    """Resample an image with the affine bilinear transform of a warp.

    This is the one place that samples a source canvas without an area filter.
    Pixels whose center maps outside the canvas take the fill color.

    Args:
        image: An RGB image, or a float plane when the fill is a number.
        warp: Affine source-to-output mapping and output dimensions.
        fill: Value of the pixels that map outside the canvas.

    Returns:
        The image on the warp's output canvas.
    """
    inverse = warp.inverse(image.size)
    matrix = (
        inverse.scale[0],
        0,
        inverse.offset[0],
        0,
        inverse.scale[1],
        inverse.offset[1],
    )
    return image.transform(
        warp.size,
        Image.Transform.AFFINE,
        matrix,
        resample=Image.Resampling.BILINEAR,
        fillcolor=fill,
    )


def _sampled(
    image: Image.Image,
    warp: Warp,
    antialias: bool,
    fill: float | tuple[int, int, int],
) -> Image.Image:
    """Resample an image with the sampler that a warp step records.

    The chart and the plane of weights that marks its pixels both go through
    this one function, so that they cannot disagree about the filter.

    Args:
        image: An RGB image, or a float plane when the fill is a number.
        warp: Affine source-to-output mapping and output dimensions.
        antialias: Resize into the content rectangle with the bilinear filter
            instead of sampling the affine at the output pixel centers.
        fill: Value of the pixels that the chart does not reach.

    Returns:
        The image on the warp's output canvas.
    """
    if antialias:
        return _resized(image, warp, Image.Resampling.BILINEAR, fill)
    return _bilinear(image, warp, fill)


def _warp_raster(
    source: Array, warp: Warp, *, antialias: bool, fill: tuple[int, int, int]
) -> tuple[Array, Callable[[Array], Array]]:
    """Resample the image and build the resampler for the maps.

    Args:
        source: RGB pixels.
        warp: Affine source-to-output mapping and output dimensions.
        antialias: Resize the image with an area-aware filter.
        fill: Color of the pixels outside the source canvas.

    Returns:
        RGB pixels and a function that resamples a source map.
    """
    old_height, old_width = source.shape[:2]
    resampler = _resampler(warp, (old_width, old_height), antialias)
    warped = _sampled(Image.fromarray(source), warp, antialias, fill)
    return np.asarray(warped), resampler


def valid_region(sample: Sample) -> Array:
    """Mark the pixels that show the chart that was warped.

    A plane of ones at the recorded source size goes through each recorded
    step with the sampler that the image used there and a fill of zero. A pixel
    is valid when its chart weight is at least `1 - 1e-6`, so a fill
    contribution below one millionth is ignored.

    Args:
        sample: A chart, with or without a recorded warp.

    Returns:
        A boolean array in image shape. A chart without a recorded source is
        valid everywhere.
    """
    if (recorded := _recorded_warp(sample)) is None:
        return np.ones(sample.image.shape[:2], dtype=bool)
    source = convert(recorded["source"], tuple[int, int])
    weight = Image.fromarray(np.ones(source[::-1], dtype=np.float32))
    for step, antialias in _recorded_steps(recorded):
        weight = _sampled(weight, step, antialias, 0.0)
    return np.asarray(weight) >= _FULL_WEIGHT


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
    return instances, warp.coordinates(sample.coordinates)


def _recorded_warp(sample: Sample) -> dict[str, JSON] | None:
    """Read the warp that produced a sample, if it names its source.

    Args:
        sample: A chart, with or without a recorded warp.

    Returns:
        The recorded warp document, or None.
    """
    recorded = sample.metadata.get("warp")
    if isinstance(recorded, dict) and "source" in recorded:
        return recorded
    return None


def _recorded_steps(recorded: dict[str, JSON]) -> list[tuple[Warp, bool]]:
    """Read the steps of a recorded warp chain.

    Returns:
        Each step's warp and whether the image was resized with an antialiased
        filter, in order. A step without the flag was sampled bilinearly. A
        record without steps is one bilinear step.

    Raises:
        ValidationError: The steps are not an array of warp records, a step
            holds an invalid affine, or a flag is not a bool.
    """
    steps = recorded.get("steps")
    if steps is None:
        return [(convert(recorded, Warp), False)]
    warps = convert(steps, list[Warp])
    flags = convert(steps, list[_StepFlag])
    return [(warp, flag.antialias) for warp, flag in zip(warps, flags, strict=True)]


def _composed(steps: list[Warp]) -> Warp:
    """Compose a chain of warps into one source-to-output mapping.

    Args:
        steps: Warps in the order they were applied, at least one.

    Returns:
        The affine from the first step's input to the last step's output.
    """
    composed = steps[0]
    for step in steps[1:]:
        composed = composed.then(step)
    return composed


def _step_document(warp: Warp, antialias: bool) -> dict[str, JSON]:
    """Record one step of a warp chain.

    Args:
        warp: Affine source-to-output mapping and output dimensions.
        antialias: Whether the step resized the image with an antialiased
            filter.

    Returns:
        The affine and output size, and `"antialias": true` for a step that
        resized the image with an antialiased filter. A bilinear step has no
        flag, so its document stays what it was before the flag existed.
    """
    return {**warp.document(), **({"antialias": True} if antialias else {})}


def chain_document(
    steps: list[tuple[Warp, bool]], source: tuple[int, int]
) -> dict[str, JSON]:
    """Record a chain of warps from a source chart.

    Args:
        steps: Warps in the order they were applied, at least one, each with
            whether its image was resized with an antialiased filter.
        source: Width and height of the chart that the first step warps.

    Returns:
        The composed affine, output size, and source size, with each step's
        affine and output size under `steps`. An antialiased step also holds
        `"antialias": true`, and every other step is bilinear.
    """
    document = _composed([warp for warp, _ in steps]).document(source)
    document["steps"] = [_step_document(warp, antialias) for warp, antialias in steps]
    return document


def _chained_document(sample: Sample, warp: Warp, antialias: bool) -> dict[str, JSON]:
    """Record a warp after any warp that produced the sample.

    Args:
        sample: The chart being warped.
        warp: Affine source-to-output mapping and output dimensions.
        antialias: Whether the image was resized with an antialiased filter.

    Returns:
        A mapping from the first chart in the chain to the output, with the
        first chart's size and every step. A recorded warp without a source
        starts a new chain.
    """
    if (recorded := _recorded_warp(sample)) is not None:
        source = convert(recorded["source"], tuple[int, int])
        return chain_document([*_recorded_steps(recorded), (warp, antialias)], source)
    height, width = sample.image.shape[:2]
    return chain_document([(warp, antialias)], (width, height))


def _warp_metadata(
    sample: Sample, warp: Warp, frame: Coordinates, warped: Array, *, antialias: bool
) -> dict[str, JSON]:
    """Transform annotation geometry and record the source-to-output mapping.

    Args:
        sample: The chart being warped.
        warp: Affine source-to-output mapping and output dimensions.
        frame: Coordinate mapping of the warped chart.
        warped: Warped RGB pixels, which set the image digest when the chart
            stores one.
        antialias: Whether the image was resized with an antialiased filter.
            It enters the new `sample_id`.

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
    metadata["warp"] = _chained_document(sample, warp, antialias)
    if "image_digest" in metadata:
        metadata["image_digest"] = byte_sha256(warped.tobytes())
    if isinstance(source_id := sample.metadata.get("sample_id"), str):
        first = sample.metadata.get("base_sample_id")
        chained = _recorded_warp(sample) is not None and isinstance(first, str)
        metadata["base_sample_id"] = first if chained else source_id
        metadata["sample_id"] = byte_sha256(
            deterministic_msgpack([source_id, _step_document(warp, antialias)])
        )
    return metadata


def warp_sample(
    sample: Sample,
    warp: Warp,
    *,
    profile: Profile | None = None,
    maps: Collection[str] | None = None,
    antialias: bool = False,
    fill: tuple[int, int, int] = (255, 255, 255),
) -> Sample:
    """Transform pixels, points, maps, boxes and coordinate mappings together.

    Metadata geometry always follows the warp. A sample that already records a
    warp with a source keeps that source, and its recorded warp composes with
    this one, so `base_sample_id` stays the first chart in the chain.

    Args:
        sample: Chart image and its aligned annotations.
        warp: Affine source-to-output mapping and output dimensions.
        profile: Overrides field radius, affinity steps, and landmark sigma.
            The warp preserves the source target set.
        maps: Names of the maps to carry over. None carries every map.
        antialias: Resize with area-aware filters so thin lines survive a
            reduction. Floating maps and the target coverage are averaged and
            other maps use the nearest pixel. This needs positive scales,
            integer offsets, and a source size times each scale that is a
            whole number of at least one pixel, so the content rectangle is
            exact. The step is recorded with `"antialias": true`, and
            `valid_region` replays it with the same filter, so it counts a
            pixel as valid when its chart weight is at least `1 - 1e-6`.
        fill: Color of the output pixels outside the source canvas.

    Returns:
        A chart whose image and annotations share the new coordinate system.

    Raises:
        ValueError: Dense targets require retained instance paths, or an
            antialiased warp has a negative scale, a fractional offset, or a
            content size that is not a whole number of at least one pixel.
    """
    width, height = warp.size
    warped, resample = _warp_raster(sample.image, warp, antialias=antialias, fill=fill)
    instances, frame = _warp_geometry(sample, warp)
    active = profile or sample.target_profile or Profile()
    names = [name for name in sample.maps if maps is None or name in maps]
    dense = _rebuild_dense_fields(names, instances, (height, width), active)
    mapped = {
        name: dense[name] if name in dense else resample(sample.maps[name])
        for name in names
    }
    metadata = _warp_metadata(sample, warp, frame, warped, antialias=antialias)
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
        else resample(sample.target_coverage),
        target_profile=active
        if sample.target_profile is not None
        or not RETAINED_PATH_FIELDS.isdisjoint(mapped)
        else None,
    )
