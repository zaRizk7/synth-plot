"""Rendered samples and profiles that select their targets."""

from __future__ import annotations

import numpy as np
from msgspec import Struct, convert, field
from numpy.typing import NDArray

from ..config.defaults import generation_default
from . import types as field_types
from .coordinates import Coordinates
from .localization import Anatomy, Landmark
from .types import Points, SeriesId

INSTANCE_ARRAYS = (
    "observations_data",
    "observations_image",
    "observed",
    "path_data",
    "path_image",
    "edges",
    "visible",
    "clipped",
    "ambiguous",
    "visibility",
)


class Profile(Struct, frozen=True):
    """Select targets and set the resolution of geometric fields."""

    points: field_types._Points = generation_default("profile", "points", bool)
    anatomy: field_types._Anatomy = generation_default("profile", "anatomy", bool)
    mathematics: field_types._Mathematics = generation_default(
        "profile", "mathematics", bool
    )
    masks: field_types._Masks = generation_default("profile", "masks", bool)
    fields: field_types._Fields = generation_default("profile", "fields", bool)
    field_radius: field_types._FieldRadius = generation_default(
        "profile", "field_radius", float
    )
    landmarks: field_types._Landmarks = generation_default("profile", "landmarks", bool)

    affinity_steps: field_types._AffinitySteps = generation_default(
        "profile", "affinity_steps", tuple[tuple[int, int], ...]
    )
    landmark_sigma: field_types._LandmarkSigma = generation_default(
        "profile", "landmark_sigma", float
    )
    targets: field_types._Targets = None
    tiers: field_types._Tiers = None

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
    """Observed points, native paths, and visibility for one series."""

    id: SeriesId
    observations_data: field_types._ObservationsData
    observations_image: field_types._ObservationsImage
    observed: field_types._Observed
    path_data: field_types._PathData
    path_image: field_types._PathImage
    edges: field_types._Edges
    visible: field_types._Visible
    clipped: field_types._Clipped
    ambiguous: field_types._Ambiguous
    visibility: field_types._Visibility
    observation_count: field_types._ObservationCount = 0
    attributes: field_types._Attributes = field(default_factory=dict)

    @property
    def occluded(self) -> NDArray[np.bool_]:
        """A mask for points inside the plot below the visibility threshold.

        Returns:
            A Boolean mask for path points inside the plot and below the
            visibility threshold.
        """
        return ~self.clipped & ~self.visible


class Sample(Struct):
    """An RGB chart with aligned targets and a data-to-image transform."""

    image: field_types._Image
    instances: field_types._Instances[Instance]
    maps: field_types._Maps
    metadata: field_types._Metadata
    coordinates: field_types._Coordinates[Coordinates]
    target_paths: field_types._TargetPaths[Instance] = None
    target_coverage: field_types._TargetCoverage = None
    target_profile: field_types._TargetProfile[Profile] = None

    @property
    def anatomy(self) -> Anatomy | None:
        """Read the drawn anatomy, if requested.

        Returns:
            Typed anatomy in the current image frame, or None if unavailable.
        """
        raw = self.metadata.get("anatomy")
        return None if raw is None else convert(raw, Anatomy)

    @property
    def landmarks(self) -> tuple[Landmark, ...] | None:
        """Read the landmark records, including invisible points.

        Returns:
            Typed records in the current image frame, or None if unavailable.
        """
        raw = self.metadata.get("landmarks")
        return None if raw is None else convert(raw, tuple[Landmark, ...])

    @property
    def paths_for_targets(self) -> list[Instance]:
        """Return the paths available to derive targets.

        Returns:
            Retained paths when present, otherwise the public instances.
        """
        return self.instances if self.target_paths is None else self.target_paths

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
