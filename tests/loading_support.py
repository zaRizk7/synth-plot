"""Build charts, loader definitions, and frame contexts for the loading tests."""

from msgspec.structs import replace

from synth_plot.config import load_config
from synth_plot.loading import Loading
from synth_plot.sample.records import Sample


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
