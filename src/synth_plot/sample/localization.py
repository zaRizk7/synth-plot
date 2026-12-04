"""Typed access to chart geometry stored in sample metadata."""

from msgspec import Struct

from . import types as field_types
from .types import Box, ImagePoint, LandmarkKind, SeriesId


class TextBox(Struct, frozen=True):
    """Drawn text and its image-edge box `(left, top, right, bottom)`."""

    text: field_types._ArtistText
    box: Box


class Tick(TextBox, frozen=True):
    """Drawn tick label with its position in axis data units."""

    value: field_types._TickValue


class LegendEntry(TextBox, frozen=True):
    """Drawn legend label associated with a one-based series ID."""

    instance: SeriesId


class Legend(Struct, frozen=True):
    """Legend box in image-edge coordinates and entries in display order."""

    box: Box
    entries: field_types._LegendEntries[LegendEntry]


class Distractor(Struct, frozen=True):
    """Foreground geometry in top-left image-edge coordinates."""

    kind: field_types._ArtistKind
    instance: SeriesId
    paths_image: field_types._ArtistPaths


class Anatomy(Struct, frozen=True):
    """Drawn chart geometry. Missing artists are absent from its collections.

    Boxes use `(left, top, right, bottom)` edges in pixels. Limits use axis
    data units. The pixel scale and offset use the sample coordinate frame.
    """

    axes: Box
    text: field_types._ArtistTextMap[TextBox]
    x_limits: field_types._AxisLimits
    y_limits: field_types._AxisLimits
    pixel_scale: field_types._Scale
    pixel_offset: field_types._Offset
    x_ticks: field_types._TickLabels[Tick]
    y_ticks: field_types._TickLabels[Tick]
    legend: field_types._LegendBox[Legend] = None
    distractors: field_types._DistractorArtists[Distractor] = ()


class Landmark(Struct, frozen=True):
    """One series landmark in continuous top-left image-edge coordinates.

    A record can be present while its path point is invisible.
    """

    instance: SeriesId
    kind: LandmarkKind
    index: field_types._LandmarkIndex
    image: ImagePoint
    visible: field_types._LandmarkVisible
