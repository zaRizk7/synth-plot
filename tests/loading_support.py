"""Build charts and loader definitions for the loading tests."""

from synth_plot.config import load_config
from synth_plot.loading import Loading
from synth_plot.sample.records import Sample


def chart(
    index: int = 0,
    *settings: str,
    seed: str = "loading",
    size: tuple[int, int] = (384, 256),
) -> Sample:
    """Render one chart through the configuration entry point, without quality tiers.

    Args:
        index: Index of the chart in the generator.
        *settings: Extra dotted `key=value` settings, such as
            `space.reverse_x=true`.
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
