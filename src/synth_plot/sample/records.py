"""Rendered samples and profiles that select their targets."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from msgspec import Struct, field
from numpy.typing import NDArray

from ..config.defaults import generation_default
from .coordinates import Coordinates
from .types import JSON, Array, Points, Tier


class Profile(Struct, frozen=True):
    """Select targets and set the resolution of geometric fields.

    Attributes:
        points: Include continuous point clouds.
        anatomy: Include native chart anatomy and artist bounds.
        mathematics: Include the latent expression and its analysis.
        masks: Include rendered segmentation targets.
        fields: Include geometric target fields.
        field_radius: Maximum field distance from a path in pixels.
        landmarks: Include visible endpoints and extrema.
        affinity_steps: Pixel displacements as (dx, dy) for the affinity fields.
        landmark_sigma: Gaussian standard deviation in pixels for landmark
            heatmaps.
        targets: Explicit target names, if used instead of the feature flags.
        tiers: Annotation tiers selected for output, if specified.
    """

    points: bool = generation_default("profile", "points", bool)
    anatomy: bool = generation_default("profile", "anatomy", bool)
    mathematics: bool = generation_default("profile", "mathematics", bool)
    masks: bool = generation_default("profile", "masks", bool)
    fields: bool = generation_default("profile", "fields", bool)
    field_radius: float = generation_default("profile", "field_radius", float)
    landmarks: bool = generation_default("profile", "landmarks", bool)

    affinity_steps: tuple[tuple[int, int], ...] = generation_default(
        "profile", "affinity_steps", tuple[tuple[int, int], ...]
    )
    landmark_sigma: float = generation_default("profile", "landmark_sigma", float)
    targets: tuple[str, ...] | None = None
    tiers: tuple[Tier, ...] | None = None

    def __post_init__(self) -> None:
        """Validate target names and field settings.

        Raises:
            ValueError: Field resolution, affinity offsets, or landmark settings
                are invalid.
        """
        if not np.isfinite(self.field_radius) or self.field_radius <= 0:
            raise ValueError("field_radius must be positive and finite")
        if not np.isfinite(self.landmark_sigma) or self.landmark_sigma <= 0:
            raise ValueError("landmark_sigma must be positive and finite")
        if not self.affinity_steps or (0, 0) in self.affinity_steps:
            raise ValueError("affinity_steps must contain nonzero offsets")


class Instance(Struct):
    """Observed points, native paths, and visibility for one series.

    Attributes:
        id: One-based series ID within the sample.
        observations_data: Original observation positions in data coordinates.
        observations_image: Original observation positions in top-left image
            coordinates.
        observed: Boolean flags for measurements that remain after dropout.
        path_data: Resampled native path in data coordinates.
        path_image: Resampled native path in top-left image coordinates.
        edges: Index pairs that connect consecutive retained path points.
        visible: Boolean flags for path points visible in the rendered chart.
        clipped: Boolean flags for path points outside the plot limits.
        ambiguous: Boolean flags for path points shared by multiple series.
        visibility: Fraction of each path point visible after foreground
            coverage.
        observation_count: Number of original observations before dropout.
        attributes: Additional per-series annotations and provenance.
    """

    id: int
    observations_data: Points
    observations_image: Points
    observed: NDArray[np.bool_]
    path_data: Points
    path_image: Points
    edges: NDArray[np.int64]
    visible: NDArray[np.bool_]
    clipped: NDArray[np.bool_]
    ambiguous: NDArray[np.bool_]
    visibility: NDArray[np.float32]
    observation_count: int = 0
    attributes: dict[str, JSON] = field(default_factory=dict)

    @property
    def occluded(self) -> NDArray[np.bool_]:
        """A mask for points inside the plot below the visibility threshold.

        Returns:
            A Boolean mask for path points inside the plot and below the
            visibility threshold.
        """
        return ~self.clipped & ~self.visible


class Sample(Struct):
    """An RGB chart with aligned targets and a data-to-image transform.

    Attributes:
        image: RGB image array in (height, width, channel) order.
        instances: Series instances in original series index order.
        maps: Target arrays keyed by name.
        metadata: Sample, renderer, or evaluation metadata.
        coordinates: Coordinate mapping or transform for the sample.
    """

    image: NDArray[np.uint8]
    instances: list[Instance]
    maps: Mapping[str, Array]
    metadata: dict[str, JSON]
    coordinates: Coordinates

    def to_image(self, data: Points) -> Points:
        """Return image coordinates for data points in the chart.

        Args:
            data: Data to transform or write.

        Returns:
            Image coordinates for data points in the chart.
        """
        return self.coordinates.to_image(data)

    def to_data(self, image: Points) -> Points:
        """Return data coordinates for image points in the chart.

        Args:
            image: Top-left image-coordinate (x, y) pairs.

        Returns:
            Data coordinates for image points in the chart.
        """
        return self.coordinates.to_data(image)
