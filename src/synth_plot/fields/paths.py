"""Sample native paths and measure their nearest segments and intersections.

Use densify_path to preserve disconnected runs. Use nearest_segments to project
pixel centers onto those runs.
"""

from collections.abc import Set
from itertools import combinations

import numpy as np

from ..sample.records import Instance
from ..sample.types import JSON, Array, Points

DENSE_FIELDS = ("distance", "offset", "tangent", "field_instance", "affinity")


MAX_PATH_POINTS = 2_000_000


class PathPointLimitError(ValueError):
    """Densification would exceed the supplied point limit."""


def _path_affinity(owner: Array, steps: tuple[tuple[int, int], ...]) -> Array:
    """Mark displaced pixels that share a non-background series ID.

    Returns:
        One Boolean channel for each displacement.
    """
    height, width = owner.shape
    affinity = np.zeros((*owner.shape, len(steps)), dtype=bool)
    for index, (x, y) in enumerate(steps):
        left, right = max(0, -x), min(width, width - x)
        top, bottom = max(0, -y), min(height, height - y)
        if left < right and top < bottom:
            first = owner[top:bottom, left:right]
            second = owner[top + y : bottom + y, left + x : right + x]
            affinity[top:bottom, left:right, index] = (first != 0) & (first == second)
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
    height, width = shape
    fields = {"distance": np.full(shape, np.inf, dtype=np.float32)}
    for name in ("offset", "tangent"):
        if name in selected:
            fields[name] = np.zeros((*shape, 2), dtype=np.float32)
    if not selected.isdisjoint(("field_instance", "affinity")):
        fields["field_instance"] = np.zeros(shape, dtype=np.uint16)
    distance = fields["distance"]
    offsets = fields.get("offset")
    tangents = fields.get("tangent")
    owner = fields.get("field_instance")
    for item in instances:
        points = item.path_image
        edges = item.edges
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
        delta = ends - starts
        direction = (
            delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-10)
            if tangents is not None
            else None
        )
        if not len(starts):
            continue
        extent = min(int(np.ceil(radius + np.max(np.abs(delta)))), max(shape))
        dy, dx = np.mgrid[
            -min(extent, height) : min(extent, height) + 1,
            -min(extent, width) : min(extent, width) + 1,
        ]
        dx, dy = dx.ravel(), dy.ravel()
        chunk_size = max(1, 100_000 // len(dx))
        for start in range(0, len(starts), chunk_size):
            chunk = slice(start, start + chunk_size)
            points = starts[chunk]
            base = np.floor(points).astype(int)
            col = base[:, 0, None] + dx
            row = base[:, 1, None] + dy
            off_x = points[:, 0, None] - (col + 0.5)
            off_y = points[:, 1, None] - (row + 0.5)
            vx, vy = delta[chunk].T[:, :, None]
            length2 = vx**2 + vy**2
            fraction = np.clip(
                -(off_x * vx + off_y * vy) / np.where(length2 == 0, 1, length2),
                0,
                1,
            )
            off_x += fraction * vx
            off_y += fraction * vy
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
                continue
            best = order[np.concatenate(([True], np.diff(cells[order]) != 0))]
            best = best[dist[best] < distance.ravel()[cells[best]]]
            pp, dd = pi[best], di[best]
            rr, cc = row[pp, dd], col[pp, dd]
            distance[rr, cc] = dist[best]
            if offsets is not None:
                offsets[rr, cc] = np.column_stack((off_x[pp, dd], off_y[pp, dd]))
            if tangents is not None and direction is not None:
                tangents[rr, cc] = direction[start + pp]
            if owner is not None:
                owner[rr, cc] = item.id
    if "affinity" in selected:
        fields["affinity"] = _path_affinity(fields["field_instance"], steps)
    return {name: fields[name] for name in DENSE_FIELDS if name in selected}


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

        p0, p1 = segments[a]
        q0, q1 = segments[b]
        i = j = 0
        last_x = -np.inf
        incoming = 0.0
        crossings: list[JSON] = []
        touches: list[JSON] = []
        coincident = False
        while i < len(p0) and j < len(q0):
            x0 = max(p0[i, 0], q0[j, 0])
            x1 = min(p1[i, 0], q1[j, 0])
            if x1 > x0:
                u = np.array([x0, x1])
                left = np.interp(u, [p0[i, 0], p1[i, 0]], [p0[i, 1], p1[i, 1]])
                right = np.interp(u, [q0[j, 0], q1[j, 0]], [q0[j, 1], q1[j, 1]])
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
            advance_a = p1[i, 0] <= q1[j, 0]
            advance_b = q1[j, 0] <= p1[i, 0]
            i += int(advance_a)
            j += int(advance_b)
        for kind, locations in (("crosses", crossings), ("touches", touches)):
            if vertical:
                locations = [
                    point[::-1] if isinstance(point, list) else point
                    for point in locations
                ]
            if locations:
                relations.append(
                    {
                        "source": a + 1,
                        "target": b + 1,
                        "kind": kind,
                        "count": len(locations),
                        "locations_image": locations,
                    }
                )
        if coincident:
            relations.append(
                {"source": a + 1, "target": b + 1, "kind": "coincident_segment"}
            )
    return relations
