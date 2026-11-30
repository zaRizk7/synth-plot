"""Select spatial targets and assemble the requested maps and metadata.

Use derive_targets after rendering a resolved chart. It uses the profile to
select outputs and the renderer's native paths and coverage to build them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..sample.records import Instance, Profile
from ..sample.types import JSON, Array, Tier
from .instances import derive_instance
from .landmarks import landmark_fields, landmark_heatmaps
from .masks import segmentation as segmentation
from .paths import DENSE_FIELDS, nearest_segments, path_relationships
from .paths import densify_path as densify_path
from .paths import path_segments as path_segments

if TYPE_CHECKING:
    from ..render.layers import RenderResult
    from ..sampling import Scene
    from ..spec.records import SampleSpec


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
FIELD_TIERS: dict[str, Tier] = {
    **dict.fromkeys(
        (*_MASKS, *DENSE_FIELDS, "points", "landmark", "landmark_heatmap"), "derived"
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
        (*DENSE_FIELDS, "landmark", "landmark_heatmap", "points", "mathematics"),
        ("paths",),
    ),
    "masks": ("ink",),
    "paths": ("ink",),
}


def select_fields(
    profile: Profile, *, legacy: bool = False
) -> tuple[set[str], set[str]]:
    """Select output fields and resolve their prerequisites.

    Args:
        profile: Controls which targets to compute and return.
        legacy: Use the legacy target set for an older specification when true.

    Returns:
        A tuple of requested fields and their full dependency set.

    Raises:
        ValueError: A selected target or annotation tier is invalid.
    """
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
                (profile.fields, DENSE_FIELDS),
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
        """Add a field and its prerequisites to the resolved set.

        Raises:
            ValueError: The dependencies for the field contain a cycle.
        """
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


def _composite_instances(
    scene: Scene,
    spec: SampleSpec,
    render: RenderResult,
    ink: Array,
    front: Array,
    requested: set[str],
    dependencies: set[str],
) -> tuple[list[Instance], Array | None]:
    """Derive instances against foreground coverage in paint order.

    Args:
        scene: Chart layout and sampled curves.
        spec: Resolved specification for one chart.
        render: Native image, coordinate mapping, and raster layers.
        ink: Per-instance visible artist coverage in image space.
        front: Foreground occluder coverage indexed by image position.
        requested: Names of the requested output fields.
        dependencies: Additional intermediate targets required by the requested
            fields.

    Returns:
        The instance list and optional visible coverage layers.
    """
    paths = "paths" in dependencies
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
    instances: list[Instance] = []
    overlap = np.count_nonzero(ink, axis=0) > 1 if paths else None
    bounds = render.coordinates.plot_bounds if paths else None
    for index in reversed(render.draw_order):
        if visible_ink is not None:
            visible_ink[index] = ink[index] * transmittance
        if overlap is not None and bounds is not None:
            instances.append(
                derive_instance(
                    scene,
                    spec,
                    render,
                    index,
                    bounds,
                    overlap,
                    transmittance,
                    requested,
                )
            )
        transmittance *= 1 - ink[index]
    instances.sort(key=lambda item: item.id)
    return instances, visible_ink


def _describe_scene(
    spec: SampleSpec,
    render: RenderResult,
    ink: Array,
    instances: list[Instance],
    metadata: dict[str, JSON],
) -> None:
    """Add scene relationships and native anatomy to the metadata in place.

    Args:
        spec: Resolved specification for one chart.
        render: Native image, coordinate mapping, and raster layers.
        ink: Per-instance visible artist coverage in image space.
        instances: Chart series or the requested number of series.
        metadata: Metadata dictionary to update in place.
    """
    vertical = spec.content.presentation == "vertical_time"
    paint = spec.appearance
    _, x_quantity, x_unit, y_quantity, y_unit = paint.axis_labels(vertical=vertical)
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
    if paint.legend_location is not None and spec.content.presentation != "sparkline":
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


def derive_targets(
    scene: Scene,
    spec: SampleSpec,
    render: RenderResult,
    profile: Profile,
    requested: set[str],
    dependencies: set[str],
) -> tuple[list[Instance], dict[str, Array], dict[str, JSON]]:
    """Derive requested targets from native paths and isolated artist alpha.

    Args:
        scene: Chart layout and sampled curves.
        spec: Resolved specification for one chart.
        render: Native image, coordinate mapping, and raster layers.
        profile: Annotation profile that controls field radii and offsets.
        requested: Names of the requested output fields.
        dependencies: Additional intermediate targets required by the requested
            fields.

    Returns:
        A tuple of instances, target maps keyed by name, and chart metadata.
    """
    metadata = render.metadata
    if spec.semantics_version > "0.1":
        metadata["field_tiers"] = {
            name: FIELD_TIERS[name] for name in sorted(requested)
        }
    ink, front = render.ink, render.front
    if ink is None or front is None:
        return [], {}, metadata
    height, width = render.image.shape[:2]
    instances, visible_ink = _composite_instances(
        scene, spec, render, ink, front, requested, dependencies
    )
    maps = segmentation(ink, visible_ink, requested, render.draw_order)
    if render.center is not None:
        maps["centerline"] = render.center
    if render.unclipped is not None:
        maps["unclipped"] = render.unclipped
    if render.geometric is not None:
        maps["geometric_coverage"] = render.geometric
    if "mathematics" in requested:
        _describe_scene(spec, render, ink, instances, metadata)
    if requested.intersection(DENSE_FIELDS):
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
            maps["landmark_heatmap"] = landmark_heatmaps(
                raster, (height, width), profile.landmark_sigma
            )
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
