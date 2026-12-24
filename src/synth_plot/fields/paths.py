"""Sample native paths and measure their nearest segments and intersections.

Use densify_path to preserve disconnected runs. Use nearest_segments to project
pixel centers onto those runs.
"""

from collections.abc import Iterator, Set
from itertools import combinations

import numpy as np

from ..sample.records import Instance
from ..sample.types import JSON, Array, Points

DENSE_FIELDS = ("distance", "offset", "tangent", "field_instance", "affinity")


MAX_PATH_POINTS = 2_000_000


class PathPointLimitError(ValueError):
    """Densification would exceed the supplied point limit."""


def _visible_segments(item: Instance) -> tuple[Points, Points]:
    """Collect eligible edges and isolated visible points in stable order.

    Returns:
        Segment starts and displacements.

    Raises:
        ValueError: A path point, visibility flag, or edge is invalid.
    """
    points, edges = item.path_image, item.edges
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Expected path points with shape (count, 2)")
    if item.visible.shape != (len(points),):
        raise ValueError("Expected one visibility flag per path point")
    if (
        edges.ndim != 2
        or edges.shape[1] != 2
        or not np.issubdtype(edges.dtype, np.integer)
    ):
        raise ValueError("Expected path edges with two integer indices per row")
    if edges.size and (edges.min() < 0 or edges.max() >= len(points)):
        raise ValueError("A path edge index is outside the path")
    edges = edges[item.visible[edges].all(axis=1)]
    isolated = item.visible.copy()
    isolated[edges.ravel()] = False
    ids = np.flatnonzero(isolated)
    starts = points[np.concatenate((edges[:, 0], ids))]
    ends = points[np.concatenate((edges[:, 1], ids))]
    return starts, ends - starts


def _projection_offsets(
    radius: float, delta: Points, shape: tuple[int, int]
) -> tuple[Array, Array]:
    """Build the candidate pixel window around a segment origin.

    Returns:
        Flattened row and column offsets in raster order.
    """
    height, width = shape
    extent = min(int(np.ceil(radius + np.max(np.abs(delta)))), max(shape))
    dy, dx = np.mgrid[
        -min(extent, height) : min(extent, height) + 1,
        -min(extent, width) : min(extent, width) + 1,
    ]
    return dy.ravel(), dx.ravel()


def _segment_projections(
    points: Points,
    delta: Points,
    dy: Array,
    dx: Array,
) -> tuple[Array, Array, Array, Array]:
    """Project candidate pixel centers onto each segment in a chunk.

    Returns:
        Candidate rows, columns, and offsets to the closest point.
    """
    base = np.floor(points).astype(int)
    col = base[:, 0, None] + dx
    row = base[:, 1, None] + dy
    off_x = points[:, 0, None] - (col + 0.5)
    off_y = points[:, 1, None] - (row + 0.5)
    vx, vy = delta.T[:, :, None]
    length2 = vx**2 + vy**2
    fraction = np.clip(
        -(off_x * vx + off_y * vy) / np.where(length2 == 0, 1, length2), 0, 1
    )
    off_x += fraction * vx
    off_y += fraction * vy
    return row, col, off_x, off_y


def _nearest_projections(
    row: Array, col: Array, off_x: Array, off_y: Array, radius: float, distance: Array
) -> tuple[Array, Array, Array]:
    """Select the closest in-bounds candidate for each pixel.

    Returns:
        Segment indices, pixel-window indices, and distances for improvements.
    """
    height, width = distance.shape
    squared = off_x**2 + off_y**2
    pi, di = np.nonzero(
        (row >= 0)
        & (row < height)
        & (col >= 0)
        & (col < width)
        & (squared <= radius**2)
    )
    dist = np.sqrt(squared[pi, di]).astype(np.float32)
    cells = row[pi, di] * width + col[pi, di]
    order = np.lexsort((dist, cells))
    if not len(order):
        return pi, di, dist
    best = order[np.concatenate(([True], np.diff(cells[order]) != 0))]
    best = best[dist[best] < distance.ravel()[cells[best]]]
    return pi[best], di[best], dist[best]


def _project_segments(
    starts: Points, delta: Points, radius: float, distance: Array
) -> Iterator[tuple[Array, Array, Array, Array, Array, Array]]:
    """Find closer projections on image pixels, one bounded chunk at a time.

    Yields:
        Row, column, distance, segment index, and x and y offsets.
    """
    if not len(starts):
        return
    dy, dx = _projection_offsets(radius, delta, distance.shape)
    chunk_size = max(1, 100_000 // len(dx))
    for start in range(0, len(starts), chunk_size):
        chunk = slice(start, start + chunk_size)
        row, col, off_x, off_y = _segment_projections(
            starts[chunk], delta[chunk], dy, dx
        )
        pi, di, dist = _nearest_projections(row, col, off_x, off_y, radius, distance)
        if len(dist):
            yield (
                row[pi, di],
                col[pi, di],
                dist,
                start + pi,
                off_x[pi, di],
                off_y[pi, di],
            )


def step_slices(
    step: tuple[int, int], shape: tuple[int, int]
) -> tuple[tuple[slice, slice], tuple[slice, slice]] | None:
    """Locate the grid cells whose step lands inside the grid.

    Args:
        step: Displacement as (dx, dy) in cells.
        shape: Grid height and width.

    Returns:
        The row and column slices of those cells, then of the cells their
        step lands on, or None when every step leaves the grid.
    """
    dx, dy = step
    height, width = shape
    left, right = max(0, -dx), min(width, width - dx)
    top, bottom = max(0, -dy), min(height, height - dy)
    if left >= right or top >= bottom:
        return None
    cells = (slice(top, bottom), slice(left, right))
    return cells, (slice(top + dy, bottom + dy), slice(left + dx, right + dx))


def _path_affinity(owner: Array, steps: tuple[tuple[int, int], ...]) -> Array:
    """Mark displaced pixels that share a non-background series ID.

    Returns:
        One Boolean channel for each displacement.
    """
    affinity = np.zeros((*owner.shape, len(steps)), dtype=bool)
    for index, step in enumerate(steps):
        slices = step_slices(step, owner.shape)
        if slices is not None:
            cells, landed = slices
            first, second = owner[cells], owner[landed]
            affinity[(*cells, index)] = (first != 0) & (first == second)
    return affinity


def nearest_segments(
    instances: list[Instance],
    shape: tuple[int, int],
    radius: float,
    steps: tuple[tuple[int, int], ...] = ((1, 0), (0, 1)),
    *,
    requested: Set[str] | None = None,
) -> dict[str, Array]:
    """Project pixel centers onto visible segments within a finite radius.

    A visible point with no eligible edge remains eligible as a point.

    Args:
        instances: Chart series whose visible paths provide the geometry.
        shape: Raster height and width, in array order.
        radius: Maximum distance from a path in pixels.
        steps: Affinity displacements as (dx, dy) pixel offsets.
        requested: Dense fields to return. None requests all fields.

    Returns:
        Requested geometric fields on the image grid.

    Raises:
        ValueError: A field name, path point, visibility flag, or edge is invalid.
    """
    selected = set(DENSE_FIELDS) if requested is None else requested
    if selected - set(DENSE_FIELDS):
        raise ValueError("Unknown dense target field")
    if not selected:
        return {}
    fields = {"distance": np.full(shape, np.inf, dtype=np.float32)}
    for name in ("offset", "tangent"):
        if name in selected:
            fields[name] = np.zeros((*shape, 2), dtype=np.float32)
    if not selected.isdisjoint(("field_instance", "affinity")):
        fields["field_instance"] = np.zeros(shape, dtype=np.uint16)
    for item in instances:
        _update_projection_fields(item, radius, fields)
    if "affinity" in selected:
        fields["affinity"] = _path_affinity(fields["field_instance"], steps)
    return {name: fields[name] for name in DENSE_FIELDS if name in selected}


def _update_projection_fields(
    item: Instance, radius: float, fields: dict[str, Array]
) -> None:
    """Update requested fields when this series is closer to a pixel."""
    starts, delta = _visible_segments(item)
    distance = fields["distance"]
    tangents = fields.get("tangent")
    direction = (
        delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-10)
        if tangents is not None
        else None
    )
    for rows, cols, dist, indices, dx, dy in _project_segments(
        starts, delta, radius, distance
    ):
        distance[rows, cols] = dist
        if "offset" in fields:
            fields["offset"][rows, cols] = np.column_stack((dx, dy))
        if tangents is not None and direction is not None:
            tangents[rows, cols] = direction[indices]
        if "field_instance" in fields:
            fields["field_instance"][rows, cols] = item.id


def densify_path(
    vertices: Points, step: float, *, max_points: int | None = None
) -> tuple[Points, np.ndarray]:
    """Resample a display-space path without linking its separate runs.

    Args:
        vertices: Path coordinates, including separators between disconnected
            runs.
        step: Spacing in pixels between resampled path points.
        max_points: Optional limit on the total resampled points per path.

    Returns:
        A tuple of resampled points and index pairs for connected segments.

    Raises:
        PathPointLimitError: Resampling would exceed the supplied point limit.
    """
    if max_points is not None:
        starts, stops = path_segments(vertices)
        count = int(np.isfinite(vertices).all(axis=1).sum()) - len(starts)
        for start, stop in zip(starts, stops, strict=True):
            distance = float(np.linalg.norm(stop - start))
            if (
                step <= 0
                or not np.isfinite(step)
                or distance > step * (max_points - count)
            ):
                raise PathPointLimitError("Densification exceeds the path point limit")
            count += max(1, int(np.ceil(distance / step)))
        if count > max_points:
            raise PathPointLimitError("Densification exceeds the path point limit")
    runs = []
    edges = []
    previous = None
    length = 0
    for vertex in vertices:
        if not np.all(np.isfinite(vertex)):
            previous = None
            continue
        if previous is None:
            runs.append(vertex[None, :])
            length += 1
        else:
            count = max(1, int(np.ceil(np.linalg.norm(vertex - previous) / step)))
            fractions = np.arange(1, count + 1)[:, None] / count
            runs.append(previous + (vertex - previous) * fractions)
            edges.append(np.arange(length - 1, length + count - 1, dtype=np.int64))
            length += count
        previous = vertex
    if not runs:
        return np.empty((0, 2)), np.empty((0, 2), dtype=np.int64)
    sources = np.concatenate(edges) if edges else np.empty(0, dtype=np.int64)
    return np.concatenate(runs), np.column_stack((sources, sources + 1))


def path_segments(path: Points) -> tuple[Points, Points]:
    """Return paired endpoints of consecutive finite vertices.

    Args:
        path: Path vertices with non-finite separators between runs.

    Returns:
        Paired endpoints of consecutive finite vertices.
    """
    finite = np.all(np.isfinite(path), axis=1)
    valid = finite[:-1] & finite[1:]
    return path[:-1][valid], path[1:][valid]


def _shared_intervals(
    first: tuple[Points, Points],
    second: tuple[Points, Points],
) -> Iterator[tuple[float, float, Points, Points]]:
    """Walk ordered segments and interpolate on each shared x interval.

    Yields:
        Interval endpoints and each curve's values at those endpoints.
    """
    p0, p1 = first
    q0, q1 = second
    i = j = 0
    while i < len(p0) and j < len(q0):
        x0 = max(p0[i, 0], q0[j, 0])
        x1 = min(p1[i, 0], q1[j, 0])
        if x1 > x0:
            u = np.array([x0, x1])
            left = np.interp(u, [p0[i, 0], p1[i, 0]], [p0[i, 1], p1[i, 1]])
            right = np.interp(u, [q0[j, 0], q1[j, 0]], [q0[j, 1], q1[j, 1]])
            yield float(x0), float(x1), left, right
        advance_a = p1[i, 0] <= q1[j, 0]
        advance_b = q1[j, 0] <= p1[i, 0]
        i += int(advance_a)
        j += int(advance_b)


def _path_contacts(
    first: tuple[Points, Points],
    second: tuple[Points, Points],
) -> tuple[list[list[float]], list[list[float]], bool]:
    """Classify intersections of two paths in increasing x order.

    Returns:
        Crossing points, touching points, and whether segments coincide.
    """
    crossings: list[list[float]] = []
    touches: list[list[float]] = []
    coincident = False
    last_x = -np.inf
    incoming = 0.0
    for x0, x1, left, right in _shared_intervals(first, second):
        d0, d1 = left - right
        d0 = 0.0 if abs(d0) < 1e-8 else float(d0)
        d1 = 0.0 if abs(d1) < 1e-8 else float(d1)
        if d0 * d1 < 0:
            fraction = d0 / (d0 - d1)
            crossings.append(
                [
                    float(x0 + fraction * (x1 - x0)),
                    float(left[0] + fraction * (left[1] - left[0])),
                ]
            )
        elif d0 == 0 and d1 == 0:
            coincident = True
        elif d0 == 0 and x0 == last_x and incoming:
            locations = crossings if incoming * d1 < 0 else touches
            locations.append([float(x0), float(left[0])])
        incoming = d0 if d1 == 0 else 0.0
        last_x = x1
    return crossings, touches, coincident


def path_relationships(
    paths: list[Points], masks: np.ndarray, *, vertical: bool = False
) -> list[JSON]:
    """Describe overlap, crossings, and touches between series in image space.

    Args:
        paths: Paths in series index order.
        masks: Pixel masks in series index order.
        vertical: Use the vertical-time axis orientation when true.

    Returns:
        JSON records of series overlaps, touches, and crossings.
    """
    segments = []
    for path in paths:
        first, last = path_segments(path[:, ::-1] if vertical else path)
        if len(first) and first[0, 0] > last[-1, 0]:
            first, last = last[::-1], first[::-1]
        segments.append((first, last))
    relations: list[JSON] = []
    for a, b in combinations(range(len(paths)), 2):
        shared = int(np.count_nonzero((masks[a] > 0) & (masks[b] > 0)))
        if shared:
            relations.append(
                {
                    "source": a + 1,
                    "target": b + 1,
                    "kind": "ink_overlap",
                    "pixels": shared,
                }
            )

        crossings, touches, coincident = _path_contacts(segments[a], segments[b])
        for kind, locations in (("crosses", crossings), ("touches", touches)):
            if locations:
                relations.append(
                    {
                        "source": a + 1,
                        "target": b + 1,
                        "kind": kind,
                        "count": len(locations),
                        "locations_image": [
                            list[JSON](point[::-1] if vertical else point)
                            for point in locations
                        ],
                    }
                )
        if coincident:
            relations.append(
                {"source": a + 1, "target": b + 1, "kind": "coincident_segment"}
            )
    return relations
