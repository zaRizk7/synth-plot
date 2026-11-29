"""Spatial targets on the image pixel grid."""

from itertools import combinations

import numpy as np

from .model import JSON, Array, Instance, Points


def segmentation(
    coverage: np.ndarray, visible: np.ndarray, center: np.ndarray, unclipped: np.ndarray
) -> dict[str, Array]:
    multilabel = coverage > 0
    occupancy = visible > 0
    instance = np.zeros(occupancy.shape[1:], dtype=np.uint16)
    for index, layer in enumerate(occupancy, 1):
        instance[layer] = index
    binary = instance > 0
    return {
        "binary": binary,
        "semantic": binary.astype(np.uint8),
        "instance": instance,
        "panoptic": np.where(binary, instance.astype(np.uint32) + (1 << 16), 0),
        "amodal": multilabel,
        "unclipped": unclipped > 0,
        "multilabel": multilabel.copy(),
        "visible_multilabel": occupancy,
        "coverage": coverage,
        "visible_coverage": visible,
        "occluded_coverage": np.maximum(coverage - visible, 0),
        "ambiguous": np.count_nonzero(multilabel, axis=0) > 1,
        "centerline": center > 0,
    }


def geometric_fields(
    instances: list[Instance], shape: tuple[int, int], radius: float
) -> dict[str, Array]:
    """Find the nearest sampled centerline point inside a finite pixel radius."""
    height, width = shape
    distance = np.full(shape, np.inf, dtype=np.float32)
    offsets = np.zeros((*shape, 2), dtype=np.float32)
    tangents = np.zeros_like(offsets)
    owner = np.zeros(shape, dtype=np.uint16)
    extent = min(int(np.ceil(radius)), max(shape))
    dy, dx = np.mgrid[
        -min(extent, height) : min(extent, height) + 1,
        -min(extent, width) : min(extent, width) + 1,
    ]
    dx, dy = dx.ravel(), dy.ravel()
    for item in instances:
        direction = np.zeros_like(item.path_image)
        edges = item.edges
        delta = item.path_image[edges[:, 1]] - item.path_image[edges[:, 0]]
        np.add.at(direction, edges[:, 0], delta)
        np.add.at(direction, edges[:, 1], delta)
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-10)
        candidates = np.flatnonzero(item.visible)
        # Bound the temporary candidate grid even for a large image or radius.
        chunk_size = max(1, 200_000 // len(dx))
        for chunk in range(0, len(candidates), chunk_size):
            ids = candidates[chunk : chunk + chunk_size]
            points = item.path_image[ids]
            base = np.floor(points).astype(int)
            col = base[:, 0, None] + dx
            row = base[:, 1, None] + dy
            off_x = points[:, 0, None] - (col + 0.5)
            off_y = points[:, 1, None] - (row + 0.5)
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
            offsets[rr, cc] = np.column_stack((off_x[pp, dd], off_y[pp, dd]))
            tangents[rr, cc] = direction[ids[pp]]
            owner[rr, cc] = item.id
    affinity = np.zeros((*shape, 2), dtype=bool)
    affinity[:, :-1, 0] = (owner[:, :-1] != 0) & (owner[:, :-1] == owner[:, 1:])
    affinity[:-1, :, 1] = (owner[:-1, :] != 0) & (owner[:-1, :] == owner[1:, :])
    return {
        "distance": distance,
        "offset": offsets,
        "tangent": tangents,
        "field_instance": owner,
        "affinity": affinity,
    }


def densify_path(vertices: Points, step: float) -> tuple[Points, np.ndarray]:
    """Resample a display-space path without linking its separate runs."""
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


def landmark_fields(
    instances: list[Instance], shape: tuple[int, int]
) -> tuple[list[JSON], np.ndarray]:
    """Mark visible endpoints and global extrema on the pixel grid."""
    height, width = shape
    labels: list[JSON] = []
    raster = np.zeros((len(instances), height, width), dtype=np.uint8)
    for item in instances:
        if not len(item.path_data):
            continue
        ys = item.path_data[:, 1]
        for kind, index, bit in (
            ("start", 0, 1),
            ("end", len(ys) - 1, 2),
            ("minimum", int(np.argmin(ys)), 4),
            ("maximum", int(np.argmax(ys)), 8),
        ):
            x, y = item.path_image[index]
            labels.append(
                {
                    "instance": item.id,
                    "kind": kind,
                    "index": index,
                    "image": [float(x), float(y)],
                    "visible": bool(item.visible[index]),
                }
            )
            if item.visible[index] and 0 <= x < width and 0 <= y < height:
                raster[item.id - 1, int(y), int(x)] |= bit
    return labels, raster


def path_segments(path: Points) -> tuple[Points, Points]:
    """Return paired endpoints of consecutive finite vertices."""
    finite = np.all(np.isfinite(path), axis=1)
    valid = finite[:-1] & finite[1:]
    return path[:-1][valid], path[1:][valid]


def path_relationships(paths: list[Points], masks: np.ndarray) -> list[JSON]:
    """Describe overlap, crossings, and touches between series in image space."""
    segments = [path_segments(path) for path in paths]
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
        # Sweep the straight native segments in increasing x order.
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
