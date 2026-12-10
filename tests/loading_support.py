"""Build charts, loader definitions, and frame contexts for the loading tests."""

from synth_plot.config import load_config
from synth_plot.loading import Loading, Size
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
