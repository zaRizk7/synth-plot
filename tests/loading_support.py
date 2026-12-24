"""Build charts, loader definitions, and frame contexts for the loading tests."""

import numpy as np
from msgspec import Struct
from msgspec.structs import replace

from synth_plot.config import load_config
from synth_plot.loading import Item, Loading, Size
from synth_plot.loading.frames import FrameContext
from synth_plot.loading.geometry import place
from synth_plot.sample.records import Sample
from synth_plot.views.transforms import warp_sample


def chart(
    *settings: str,
    index: int = 0,
    seed: str = "loading",
    size: tuple[int, int] = (384, 256),
) -> Sample:
    """Render one chart through the configuration entry point, without quality tiers.

    Args:
        *settings: Extra dotted `key=value` settings, such as
            `space.reverse_x=true`.
        index: Index of the chart in the generator.
        seed: Root seed of the generator.
        size: Chart width and height in pixels.

    Returns:
        The rendered chart with every stored map of the packaged profile.
    """
    width, height = size
    config = load_config(
        settings=(f"space.sizes=[[{width},{height}]]", "space.quality=[]", *settings)
    )
    return config.generator(seed=seed)[index]


def empty_chart() -> Sample:
    """Return `chart()` with no series.

    Returns:
        The chart without instances or retained paths, with its coverage and
        visible coverage sliced to zero series and no curve provenance.
    """
    sample = chart()
    maps = {
        **sample.maps,
        **{name: sample.maps[name][:0] for name in ("coverage", "visible_coverage")},
    }
    metadata = {**sample.metadata, "curve_provenance": []}
    return replace(
        sample, instances=[], target_paths=None, maps=maps, metadata=metadata
    )


def loading(**table: object) -> Loading:
    """Build a definition from a plain table on top of the packaged defaults.

    Args:
        **table: Top-level keys of the loader definition.

    Returns:
        The resolved loader definition.
    """
    return Loading.load(table=table)


def frame_context(
    size: tuple[int, int] = (1437, 808), *, canvas: tuple[int, int] | None = None
) -> FrameContext:
    """Letterbox one chart into 512 by 512 pixels and describe its frames.

    Args:
        size: Chart width and height in pixels.
        canvas: Padded batch width and height, or None outside a batch.

    Returns:
        The placement with the chart's plot box and coordinates in output pixels.
    """
    transform = place(
        size, Size(512, 512), loading(geometry={"mode": "letterbox"}).geometry
    )
    placed = warp_sample(chart(size=size), transform.warp)
    return FrameContext(
        transform, placed.coordinates.plot_bounds, placed.coordinates, canvas
    )


def assert_items_equal(left: Item, right: Item) -> None:
    """Check that two items hold the same arrays, records, and placement exactly.

    Args:
        left: First prepared chart.
        right: Second prepared chart.
    """
    _assert_same(left, right, "item")


def _assert_same(left: object, right: object, path: str) -> None:
    """Compare arrays by dtype and value, structs field by field, and the rest by ==."""
    if isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray) and left.dtype == right.dtype, path
        np.testing.assert_array_equal(left, right, err_msg=path, strict=True)
    elif isinstance(left, Struct):
        assert type(left) is type(right), path
        for name in left.__struct_fields__:
            _assert_same(getattr(left, name), getattr(right, name), f"{path}.{name}")
    elif isinstance(left, dict):
        assert isinstance(right, dict) and list(left) == list(right), path
        for key, value in left.items():
            _assert_same(value, right[key], f"{path}[{key!r}]")
    else:
        assert left == right, path
