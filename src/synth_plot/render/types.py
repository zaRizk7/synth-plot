"""Field types for rendered artists and coverage layers."""

from typing import Annotated

import numpy as np
from matplotlib.collections import Collection
from matplotlib.lines import Line2D

from ..sample.types import JSON, Points
from ..utils.metadata import describe_field

type _Lines = Annotated[
    list[Line2D],
    describe_field("Rendered line artists in series order."),
]
type _Original = Annotated[
    list[Points],
    describe_field("Original observation coordinates in data units."),
]
type _ArtistsVertices = Annotated[
    list[Points],
    describe_field("Plotted path vertices in data units, including breaks."),
]
type _Distractors = Annotated[
    list[tuple[str, int, Collection]],
    describe_field("Foreground artists such as legends, labels, and occluders."),
]
type _Image = Annotated[
    np.ndarray,
    describe_field("RGB image array in (height, width, channel) order."),
]
type _Coordinates[T] = Annotated[
    T,
    describe_field("Mapping between data and image coordinates."),
]
type _Metadata = Annotated[
    dict[str, JSON],
    describe_field("Geometry and artist information captured during rendering."),
]
type _Observations = Annotated[
    list[Points],
    describe_field("Original observations in data coordinates."),
]
type _ObservationsImage = Annotated[
    list[Points],
    describe_field("Original observation positions in top-left image coordinates."),
]
type _LayersVertices = Annotated[
    list[Points],
    describe_field("Native path vertices in top-left image coordinates."),
]
type _Strokes = Annotated[
    list[dict[str, JSON]],
    describe_field("Resolved strokes in series index order."),
]
type _DrawOrder = Annotated[
    tuple[int, ...],
    describe_field("One-based instance IDs in paint order."),
]
type _Front = Annotated[
    np.ndarray | None,
    describe_field("Coverage from foreground artists that occlude the series."),
]
type _Ink = Annotated[
    np.ndarray | None,
    describe_field("Per-series coverage from rendered line artists."),
]
type _Geometric = Annotated[
    np.ndarray | None,
    describe_field("Per-series continuous path coverage."),
]
type _Center = Annotated[
    np.ndarray | None,
    describe_field("Per-series centerline coverage."),
]
type _Unclipped = Annotated[
    np.ndarray | None,
    describe_field("Coverage from artists without plot clipping."),
]
