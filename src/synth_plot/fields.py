"""Spatial targets on the image pixel grid."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from .model import JSON, Array, Instance, Points, Profile, Tier

if TYPE_CHECKING:
    from .render.layers import RenderResult
    from .sampling import Curve, Scene
    from .spec import SampleSpec


def segmentation(
    coverage: np.ndarray,
    visible: np.ndarray | None,
    requested: set[str],
    order: tuple[int, ...] | None = None,
) -> dict[str, Array]:
    maps: dict[str, Array] = {}
    if "coverage" in requested:
        maps["coverage"] = coverage
    for name in ("amodal", "multilabel"):
        if name in requested:
            maps[name] = coverage > 0
    if "ambiguous" in requested:
        maps["ambiguous"] = np.count_nonzero(coverage, axis=0) > 1
    if visible is None:
        return maps
    if "visible_coverage" in requested:
        maps["visible_coverage"] = visible
    if "occluded_coverage" in requested:
        maps["occluded_coverage"] = np.maximum(coverage - visible, 0)
    if "soft" in requested:
        maps["soft"] = visible.sum(axis=0)
    if "visible_multilabel" in requested:
        maps["visible_multilabel"] = visible > 0
    if requested.intersection(("binary", "semantic", "instance", "panoptic")):
        instance = np.zeros(coverage.shape[1:], dtype=np.uint16)
        # Higher IDs are painted later and win ties.
        for index in range(len(visible)) if order is None else order:
            instance[visible[index] > 0] = index + 1
        binary = instance > 0
        if "binary" in requested:
            maps["binary"] = binary
        if "semantic" in requested:
            maps["semantic"] = binary.astype(np.uint8)
        if "instance" in requested:
            maps["instance"] = instance
        if "panoptic" in requested:
            maps["panoptic"] = np.where(
                binary, instance.astype(np.uint32) + (1 << 16), 0
            )
    return maps


def nearest_segments(
    instances: list[Instance],
    shape: tuple[int, int],
    radius: float,
    steps: tuple[tuple[int, int], ...] = ((1, 0), (0, 1)),
    *,
    exact: bool = True,
) -> dict[str, Array]:
    """Project pixel centers onto eligible segments within a finite radius.

    A segment is eligible when both endpoints are visible. A visible point
    with no eligible edge remains eligible as a point.
    """
    height, width = shape
    distance = np.full(shape, np.inf, dtype=np.float32)
    offsets = np.zeros((*shape, 2), dtype=np.float32)
    tangents = np.zeros_like(offsets)
    owner = np.zeros(shape, dtype=np.uint16)
    for item in instances:
        points = item.path_image
        if exact:
            edges = item.edges[item.visible[item.edges].all(axis=1)]
            isolated = item.visible.copy()
            isolated[edges.ravel()] = False
            ids = np.flatnonzero(isolated)
            starts = points[np.concatenate((edges[:, 0], ids))]
            ends = points[np.concatenate((edges[:, 1], ids))]
            delta = ends - starts
            direction = delta / np.maximum(
                np.linalg.norm(delta, axis=1, keepdims=True), 1e-10
            )
        else:
            edges = item.edges
            delta = points[edges[:, 1]] - points[edges[:, 0]]
            direction = np.zeros_like(points)
            np.add.at(direction, edges[:, 0], delta)
            np.add.at(direction, edges[:, 1], delta)
            direction /= np.maximum(
                np.linalg.norm(direction, axis=1, keepdims=True), 1e-10
            )
            starts = points[item.visible]
            direction = direction[item.visible]
            delta = np.zeros_like(starts)
        if not len(starts):
            continue
        extent = min(int(np.ceil(radius + np.max(np.abs(delta)))), max(shape))
        dy, dx = np.mgrid[
            -min(extent, height) : min(extent, height) + 1,
            -min(extent, width) : min(extent, width) + 1,
        ]
        dx, dy = dx.ravel(), dy.ravel()
        # Bound temporary arrays for large images and radii.
        chunk_size = max(1, 100_000 // len(dx))
        for start in range(0, len(starts), chunk_size):
            chunk = slice(start, start + chunk_size)
            points = starts[chunk]
            base = np.floor(points).astype(int)
            col = base[:, 0, None] + dx
            row = base[:, 1, None] + dy
            off_x = points[:, 0, None] - (col + 0.5)
            off_y = points[:, 1, None] - (row + 0.5)
            if exact:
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
            offsets[rr, cc] = np.column_stack((off_x[pp, dd], off_y[pp, dd]))
            tangents[rr, cc] = direction[start + pp]
            owner[rr, cc] = item.id
    affinity = np.zeros((*shape, len(steps)), dtype=bool)
    for index, (x, y) in enumerate(steps):
        left, right = max(0, -x), min(width, width - x)
        top, bottom = max(0, -y), min(height, height - y)
        if left < right and top < bottom:
            first = owner[top:bottom, left:right]
            second = owner[top + y : bottom + y, left + x : right + x]
            affinity[top:bottom, left:right, index] = (first != 0) & (first == second)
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


def path_relationships(
    paths: list[Points], masks: np.ndarray, *, vertical: bool = False
) -> list[JSON]:
    """Describe overlap, crossings, and touches between series in image space."""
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


def _attributes(
    curve: Curve, observations: Points, mathematics: bool, stroke: dict[str, JSON]
) -> dict[str, JSON]:
    y = observations[curve.observed, 1]
    attributes: dict[str, JSON] = {
        "sampling": curve.sampling,
        "count": len(y),
        "domain": [float(curve.x[0]), float(curve.x[-1])],
        "mean": float(y.mean()),
        "standard_deviation": float(y.std()),
        "observed_range": [float(y.min()), float(y.max())],
        "stroke": stroke,
        "error_bars": curve.errorbar,
        "uncertainty_band": curve.band,
    }
    if mathematics:
        x = curve.x
        derivatives = (curve.evaluate(x + 1e-5) - curve.evaluate(x - 1e-5)) / 2e-5
        branches: list[Points] = []
        curve.expression.evaluate(curve.normalize(x, 1e-5), branches)
        other: list[Points] = []
        curve.expression.evaluate(curve.normalize(x, -1e-5), other)
        valid = np.ones(x.shape, dtype=bool)
        for left, right in zip(branches, other, strict=True):
            valid &= left == right
        attributes.update(
            {
                "expression": curve.expression.metadata(),
                "composition": curve.expression.structure(),
                "amplitude": curve.amplitude,
                "offset": curve.offset,
                "gap": list(curve.gap) if curve.gap else None,
                "nodes": len(curve.expression.nodes()),
                "derivative": [
                    float(value) if ok else None
                    for value, ok in zip(derivatives, valid, strict=True)
                ],
                "uncertainty": curve.uncertainty
                if curve.errorbar or curve.band
                else None,
                "missing_count": int(np.count_nonzero(~curve.observed)),
            }
        )
    return attributes


_MASKS = (
    "binary",
    "semantic",
    "instance",
    "panoptic",
    "amodal",
    "unclipped",
    "multilabel",
    "visible_multilabel",
    "coverage",
    "visible_coverage",
    "occluded_coverage",
    "ambiguous",
    "centerline",
    "geometric_coverage",
    "soft",
)
_DENSE = ("distance", "offset", "tangent", "field_instance", "affinity")
FIELD_TIERS: dict[str, Tier] = {
    **dict.fromkeys(
        (*_MASKS, *_DENSE, "points", "landmark", "landmark_heatmap"), "derived"
    ),
    **dict.fromkeys(
        ("ambiguous", "occluded_coverage", "visible_multilabel"), "ambiguous"
    ),
    "anatomy": "observable",
    "mathematics": "privileged",
}
FIELD_DEPENDENCIES = {
    **dict.fromkeys(_MASKS, ("masks",)),
    **dict.fromkeys(
        (*_DENSE, "landmark", "landmark_heatmap", "points", "mathematics"), ("paths",)
    ),
    "masks": ("ink",),
    "paths": ("ink",),
}


def select_fields(
    profile: Profile, *, legacy: bool = False
) -> tuple[set[str], set[str]]:
    """Select output fields and resolve their prerequisites."""
    requested = (
        set(profile.targets)
        if profile.targets is not None
        else {
            name
            for enabled, names in (
                (profile.points, ("points",)),
                (profile.anatomy, ("anatomy",)),
                (profile.mathematics, ("mathematics",)),
                (profile.masks, _MASKS),
                (profile.fields, _DENSE),
                (profile.landmarks, ("landmark",)),
            )
            if enabled
            for name in names
        }
    )
    if unknown := requested - FIELD_TIERS.keys():
        raise ValueError(f"Unknown target fields: {', '.join(sorted(unknown))}")
    if legacy:
        requested.difference_update(("geometric_coverage", "soft", "landmark_heatmap"))
    if profile.tiers is not None:
        requested = {name for name in requested if FIELD_TIERS[name] in profile.tiers}
    resolved: set[str] = set()
    visiting: set[str] = set()

    def visit(name: str) -> None:
        if name in visiting:
            raise ValueError(f"Target dependency cycle at {name}")
        if name in resolved:
            return
        visiting.add(name)
        for dependency in FIELD_DEPENDENCIES.get(name, ()):
            visit(dependency)
        visiting.remove(name)
        resolved.add(name)

    for name in requested:
        visit(name)
    return requested, resolved


def derive_targets(
    scene: Scene,
    spec: SampleSpec,
    render: RenderResult,
    profile: Profile,
    requested: set[str],
    dependencies: set[str],
) -> tuple[list[Instance], dict[str, Array], dict[str, JSON]]:
    """Derive requested targets from native paths and isolated artist alpha."""
    metadata = render.metadata
    if spec.semantics_version > "0.1":
        metadata["field_tiers"] = {
            name: FIELD_TIERS[name] for name in sorted(requested)
        }
    ink, front = render.ink, render.front
    if ink is None or front is None:
        return [], {}, metadata
    height, width = render.image.shape[:2]
    paths = "paths" in dependencies
    vertical = spec.content.presentation == "vertical_time"
    transmittance = front
    visible_ink = (
        np.empty_like(ink)
        if requested.intersection(
            (
                "binary",
                "semantic",
                "instance",
                "panoptic",
                "visible_multilabel",
                "visible_coverage",
                "occluded_coverage",
                "soft",
            )
        )
        else None
    )
    instances = []
    overlap = np.count_nonzero(ink, axis=0) > 1 if paths else None
    bounds = render.coordinates.plot_bounds if paths else None
    for index in reversed(render.draw_order):
        if visible_ink is not None:
            visible_ink[index] = ink[index] * transmittance
        if overlap is not None and bounds is not None:
            left, bottom, right, top = bounds
            curve = scene.curves[index]
            points, edges = densify_path(render.vertices[index], spec.sample_step)
            px, py = points.T
            clipped = (
                (px < max(0, left))
                | (px >= min(width, right))
                | (py < max(0, top))
                | (py >= min(height, bottom))
            )
            row = np.clip(np.floor(py).astype(int), 0, height - 1)
            col = np.clip(np.floor(px).astype(int), 0, width - 1)
            weight = np.where(clipped, 0, transmittance[row, col])
            attributes = _attributes(
                curve,
                render.observations[index][:, ::-1]
                if vertical
                else render.observations[index],
                "mathematics" in requested,
                render.strokes[index],
            )
            if spec.semantics_version >= "0.3" and "mathematics" in requested:
                attributes["expression_analysis"] = curve.expression.analysis()
                if curve.noise is not None:
                    attributes["latent_values"] = curve.evaluate(curve.x).tolist()
                if curve.uncertainty_upper is not None and (
                    curve.band or curve.errorbar
                ):
                    attributes["uncertainty_upper"] = curve.uncertainty_upper
            if spec.semantics_version > "0.1":
                gap = np.zeros(curve.breaks.shape, dtype=bool)
                if curve.gap is not None:
                    u = curve.normalize(curve.x)
                    gap = (u[:-1] < curve.gap[1]) & (u[1:] > curve.gap[0])
                attributes["break_reasons"] = [
                    "gap"
                    if interval
                    else "discontinuity"
                    if jump
                    else "missing"
                    if missing
                    else None
                    for interval, jump, missing in zip(
                        gap,
                        curve.breaks,
                        ~curve.observed[:-1] | ~curve.observed[1:],
                        strict=True,
                    )
                ]
            instances.append(
                Instance(
                    id=index + 1,
                    observations_data=render.observations[index],
                    observations_image=render.observations_image[index],
                    observed=curve.observed,
                    path_data=render.coordinates.to_data(points),
                    path_image=points,
                    edges=edges,
                    visible=(~clipped) & (weight > 0.05),
                    clipped=clipped,
                    ambiguous=(~clipped) & overlap[row, col],
                    visibility=weight,
                    observation_count=len(curve.observed),
                    attributes=attributes,
                )
            )
        transmittance *= 1 - ink[index]
    instances.sort(key=lambda item: item.id)
    maps = segmentation(ink, visible_ink, requested, render.draw_order)
    if render.center is not None:
        maps["centerline"] = render.center
    if render.unclipped is not None:
        maps["unclipped"] = render.unclipped
    if render.geometric is not None:
        maps["geometric_coverage"] = render.geometric
    if "mathematics" in requested:
        paint = spec.appearance
        _, x_quantity, x_unit, y_quantity, y_unit = paint.labels
        if vertical:
            x_quantity, y_quantity, x_unit, y_unit = (
                y_quantity,
                x_quantity,
                y_unit,
                x_unit,
            )
        metadata["relationships"] = path_relationships(
            render.vertices, ink, vertical=vertical
        )
        metadata["quantities"] = {
            "x": {"name": x_quantity, "unit": x_unit},
            "y": {"name": y_quantity, "unit": y_unit},
        }
        graph: list[JSON] = [
            {"source": "axes", "target": f"series:{item.id}", "kind": "contains"}
            for item in instances
        ]
        graph.extend(
            {"source": "axes", "target": label, "kind": "has_label"}
            for label in ("title", "x_label", "y_label")
        )
        if (
            paint.legend_location is not None
            and spec.content.presentation != "sparkline"
        ):
            graph.extend(
                {
                    "source": f"legend:{place}",
                    "target": f"series:{identifier}",
                    "kind": "labels",
                }
                for place, identifier in enumerate(
                    paint.legend_order or tuple(item.id for item in instances), 1
                )
            )
        if paint.annotation is not None and spec.content.presentation != "sparkline":
            graph.append({"source": "axes", "target": "annotation", "kind": "contains"})
        metadata["scene_graph"] = graph
    if requested.intersection(_DENSE):
        maps.update(
            nearest_segments(
                instances,
                (height, width),
                profile.field_radius,
                profile.affinity_steps,
                exact=spec.semantics_version > "0.1",
            )
        )
    if requested.intersection(("landmark", "landmark_heatmap")):
        labels, raster = landmark_fields(instances, (height, width))
        if "landmark" in requested:
            metadata["landmarks"], maps["landmark"] = labels, raster
        if "landmark_heatmap" in requested:
            heatmaps = np.zeros((len(instances), 4, height, width), dtype=np.float32)
            sigma = profile.landmark_sigma
            radius = min(int(np.ceil(3 * sigma)), max(height, width))
            bits = (1, 2, 4, 8)
            for series, layer in enumerate(raster):
                for channel, bit in enumerate(bits):
                    for row, col in np.argwhere(layer & bit):
                        top, bottom = (
                            max(0, row - radius),
                            min(height, row + radius + 1),
                        )
                        left, right = max(0, col - radius), min(width, col + radius + 1)
                        y, x = np.ogrid[top:bottom, left:right]
                        heatmaps[series, channel, top:bottom, left:right] = np.exp(
                            -((x - col) ** 2 + (y - row) ** 2) / (2 * sigma**2)
                        )
            maps["landmark_heatmap"] = heatmaps
    if "points" not in requested and (
        profile.targets is None or "mathematics" in requested
    ):
        metadata["instances"] = [
            {"id": item.id, **item.attributes} for item in instances
        ]
    if "points" not in requested:
        instances = []
    return (
        instances,
        {name: array for name, array in maps.items() if name in requested},
        metadata,
    )
