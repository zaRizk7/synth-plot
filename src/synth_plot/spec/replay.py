"""Render resolved sample specifications and assemble their targets."""

from __future__ import annotations

from ..config.types import FontRegistry
from ..sample.records import Profile, Sample
from ..sample.types import JSON
from ..sampling import Scene, build_scene
from .records import (
    ARCHIVE_SCHEMA,
    SampleSpec,
    validate_versions,
)


def make_sample(
    spec: SampleSpec,
    *,
    profile: Profile | None = None,
    font_assets: FontRegistry | None = None,
    retain_paths: bool = False,
) -> Sample:
    """Build a chart and requested targets from a resolved specification.

    Args:
        spec: Resolved specification for one chart.
        profile: Controls which targets to compute and return.
        font_assets: Registry that maps custom font names to local TTF or OTF
            files.
        retain_paths: Keep paths available for downstream measurements even
            when the selected targets do not need them.

    Returns:
        The RGB image and annotations selected by the profile.

    Raises:
        ValueError: The spec version or its resolved settings cannot be
            replayed.
    """
    from ..fields import RETAINED_PATH_FIELDS, derive_targets, select_fields
    from ..render import render

    validate_versions(spec.schema_version, spec.semantics_version)
    identifier = spec.sample_id
    scene = scene_from_spec(spec)
    profile = profile or Profile()
    requested, dependencies = select_fields(profile)
    extra_paths = retain_paths and "paths" not in dependencies
    if extra_paths:
        dependencies.update(("paths", "ink"))
    rendered = render(
        scene,
        spec,
        layers="ink" in dependencies,
        centerline="centerline" in requested,
        unclipped="unclipped" in requested,
        geometric="geometric_coverage" in requested,
        anatomy=bool(requested.intersection(("anatomy", "mathematics"))),
        font_assets=font_assets,
    )
    instances, maps, metadata = derive_targets(
        scene, spec, rendered, profile, requested, dependencies
    )
    if extra_paths and "instances" in metadata:
        metadata["instances"] = []
    _describe_sample(spec, scene, identifier, requested, metadata)
    needs_paths = retain_paths or not requested.isdisjoint(RETAINED_PATH_FIELDS)
    points = "points" in requested
    return Sample(
        rendered.image,
        instances if points else [],
        {name: array for name, array in maps.items() if name in requested},
        metadata,
        rendered.coordinates,
        target_paths=instances if needs_paths and not points else None,
        target_coverage=rendered.ink
        if "occluded_coverage" in requested and "coverage" not in requested
        else None,
        target_profile=profile if needs_paths else None,
    )


def scene_from_spec(spec: SampleSpec) -> Scene:
    """Return the renderer's scene for a resolved specification."""
    content = spec.content
    return build_scene(
        spec.appearance.style,
        content.size,
        content.x_scale,
        content.y_scale,
        [curve.build() for curve in content.curves],
    )


def _describe_sample(
    spec: SampleSpec,
    scene: Scene,
    identifier: str,
    requested: set[str],
    metadata: dict[str, JSON],
) -> None:
    """Attach the requested replay and chart metadata to the sample.

    Args:
        spec: Resolved specification for one chart.
        scene: Chart layout and sampled curves.
        identifier: Stable sample identifier derived from the encoded spec.
        requested: Names of the requested output fields.
        metadata: Metadata dictionary to update in place.
    """
    from ..sampling.complexity import difficulty

    content = spec.content
    metadata.update(
        {
            "schema": ARCHIVE_SCHEMA,
            "spec_format": spec.spec_format,
            "spec_schema_version": spec.schema_version,
            "semantics_version": spec.semantics_version,
            "index": spec.index,
            "split": spec.split,
            "subset": spec.subset,
            "sample_id": identifier,
            "config_hash": spec.config_hash,
            "geometry": scene.geometry,
            "provenance": scene.provenance,
            "curve_provenance": [curve.provenance() for curve in scene.curves],
            "evidence": {
                "observable": ["image", "anatomy.text", "anatomy.legend"],
                "derived": [
                    "observations_image",
                    "path_image",
                    "coordinates",
                    "maps",
                    "landmarks",
                ],
                "ambiguous": ["ambiguous", "visible_multilabel", "occluded_coverage"],
                "privileged": [
                    "observations_data",
                    "path_data",
                    "expression",
                    "derivative",
                    "relationships",
                    "provenance",
                ],
            },
        }
    )
    metadata["difficulty"] = difficulty(spec)
    metadata["quality"] = content.quality
    metadata["presentation"] = content.presentation
    metadata["scene_case"] = content.scene_case
    metadata["intentional_aliasing"] = content.scene_case == "aliased_peak"
    metadata["rejections"] = dict(content.rejections)
    if content.draw_trace:
        metadata["draw_trace"] = dict(content.draw_trace)
    _describe_reservation(spec, requested, metadata)


def _describe_reservation(
    spec: SampleSpec,
    requested: set[str],
    metadata: dict[str, JSON],
) -> None:
    """Attach the frozen evaluation tags and reference distance when required.

    Args:
        spec: Resolved specification for one chart.
        requested: Names of the requested output fields.
        metadata: Metadata dictionary to update in place.
    """
    content = spec.content
    if spec.subset is None or "/" not in spec.subset:
        return
    from ..split.quotas import get_subset
    from ..split.reference import training_distance

    reservation = get_subset(spec.split, spec.subset).for_index(spec.index)
    metadata.update(reservation.metadata())
    metadata["ood_distance"] = training_distance(spec)
    annotations: list[JSON] = list(sorted(requested))
    trace: dict[str, JSON] = {
        "content": [curve.expression.name for curve in content.curves],
        "appearance": spec.appearance.style,
        "annotation": annotations,
    }
    trace.update(dict(content.draw_trace))
    metadata["draw_trace"] = trace
