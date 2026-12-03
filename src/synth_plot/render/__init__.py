"""Draw resolved charts and capture native geometry with Agg.

Use render with a resolved scene and specification. Request the isolated
coverage or chart anatomy needed for downstream targets.
"""

from threading import RLock

import numpy as np

from ..config.types import FontRegistry
from ..sample.types import JSON
from ..sampling import Scene
from ..spec.records import SampleSpec
from .agg import Figure, FigureCanvasAgg, chart_image, font_path, font_properties, mpl
from .agg import renderer_versions as renderer_versions
from .artists import draw_annotation, draw_legend, draw_occluder, draw_series
from .axes import draw_fitted, set_limits, set_scales, style_axes
from .geometry import capture_anatomy, coordinates_from_axes, native_points
from .layers import RenderResult as RenderResult
from .layers import capture_layers

_RENDER_LOCK = RLock()


def _series_order(
    curve_count: int,
    draw_order: tuple[int, ...] | None,
    legend_order: tuple[int, ...] | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Translate ordered instance IDs to zero-based artist indices.

    Args:
        curve_count: Number of plotted curves.
        draw_order: One-based draw order. None uses series order.
        legend_order: One-based legend order. None uses series order.

    Returns:
        A tuple of zero-based draw and legend orders.

    Raises:
        ValueError: Series order must be a permutation of instance IDs.
    """
    default_order = tuple(range(curve_count))
    orderings = []
    for order in (draw_order, legend_order):
        indices = (
            default_order if order is None else tuple(index - 1 for index in order)
        )
        if tuple(sorted(indices)) != default_order:
            raise ValueError("Series order must be a permutation of instance IDs")
        orderings.append(indices)
    return orderings[0], orderings[1]


def _render(
    scene: Scene,
    spec: SampleSpec,
    *,
    layers: bool,
    centerline: bool,
    unclipped: bool,
    geometric: bool,
    anatomy: bool,
    font_assets: FontRegistry | None = None,
    paths_only: bool = False,
) -> RenderResult:
    """Draw the figure, capture requested layers, and clear the figure afterward.

    Args:
        scene: Chart layout and sampled curves.
        spec: Resolved specification for one chart.
        layers: Capture isolated raster layers when true.
        centerline: Capture centerline coverage when true.
        unclipped: Capture original geometry or ink beyond the visible plot when
            true.
        geometric: Capture the continuous geometric coverage layer when true.
        anatomy: Capture native chart anatomy when true.
        font_assets: Registry that maps custom font names to local TTF or OTF
            files.

    Returns:
        Rendered pixels and requested native geometry and layers.
    """
    width, height = scene.size
    paint = spec.appearance
    vertical = spec.content.presentation == "vertical_time"
    sparkline = spec.content.presentation == "sparkline"
    x_scale, y_scale = (
        (scene.y_scale, scene.x_scale) if vertical else (scene.x_scale, scene.y_scale)
    )
    draw_indices, legend_indices = _series_order(
        len(scene.curves), paint.draw_order, paint.legend_order
    )
    zorders = {index: 3 + place for place, index in enumerate(draw_indices)}
    dpi = paint.dpi
    figure = Figure(
        figsize=((width + 0.01) / dpi, (height + 0.01) / dpi),
        dpi=dpi,
        facecolor=paint.background,
        layout=None,
    )
    canvas = FigureCanvasAgg(figure)
    try:
        ax = figure.add_axes(paint.axes, facecolor=paint.panel)
        set_scales(ax, x_scale, y_scale)
        font_file = font_path(spec, font_assets)
        font_settings = font_properties(paint.font, font_file)
        style_axes(
            ax,
            paint,
            vertical=vertical,
            sparkline=sparkline,
            font_file=font_file,
            font_settings=font_settings,
        )
        artists = draw_series(ax, scene, paint, zorders, vertical=vertical)
        set_limits(
            ax,
            x_scale,
            y_scale,
            paint.x_limits,
            vertical=vertical,
            reverse_x=spec.content.reverse_x,
            reverse_y=spec.content.reverse_y,
        )
        legend = draw_legend(
            ax, artists.lines, legend_indices, paint, font_file, sparkline=sparkline
        )
        rectangle = draw_occluder(ax, paint)
        annotation = draw_annotation(ax, paint, font_settings, sparkline=sparkline)
        draw_fitted(canvas, ax, width, height)
        image = (
            np.empty((0, 0, 3), dtype=np.uint8)
            if paths_only
            else chart_image(canvas, spec.effects)
        )
        coordinates = coordinates_from_axes(x_scale, y_scale, ax, height)
        metadata: dict[str, JSON] = {
            "style": scene.style,
            "dpi": dpi,
            **(
                {
                    "font_asset": spec.font_asset.name
                    if spec.font_asset
                    else font_file.name
                }
                if font_file is not None
                else {}
            ),
            "size": [width, height],
            "complexity": scene.complexity,
        }
        if paint.draw_order is not None:
            metadata["draw_order"] = list(paint.draw_order)
        if paint.legend_order is not None:
            metadata["legend_order"] = list(paint.legend_order)
        if anatomy:
            metadata["anatomy"] = capture_anatomy(
                ax,
                legend,
                annotation,
                coordinates,
                canvas.get_renderer(),
                height,
                legend_indices,
                artists.distractors,
            )
        result = RenderResult(
            image, coordinates, metadata, [], [], [], [], draw_indices
        )
        if paths_only:
            result.vertices = [
                native_points(path, ax.transData, height) for path in artists.vertices
            ]
        elif layers:
            foreground = [
                artist
                for artist in (legend, rectangle, annotation)
                if artist is not None
            ]
            capture_layers(
                result,
                ax,
                artists,
                foreground,
                dpi,
                centerline=centerline,
                unclipped=unclipped,
                geometric=geometric,
            )
        return result
    finally:
        figure.clear()


def render(
    scene: Scene,
    spec: SampleSpec,
    *,
    layers: bool,
    centerline: bool,
    unclipped: bool,
    geometric: bool,
    anatomy: bool,
    font_assets: FontRegistry | None = None,
    paths_only: bool = False,
) -> RenderResult:
    """Draw a resolved chart and extract native geometry and requested layers.

    Args:
        scene: Chart layout and sampled curves.
        spec: Resolved specification for one chart.
        layers: Capture isolated raster layers when true.
        centerline: Capture centerline coverage when true.
        unclipped: Capture original geometry or ink beyond the visible plot when
            true.
        geometric: Capture the continuous geometric coverage layer when true.
        anatomy: Capture native chart anatomy when true.
        font_assets: Registry that maps custom font names to local TTF or OTF
            files.

    Returns:
        Image, transform, native geometry, and the requested isolated layers.
    """
    settings = dict(mpl.rcParamsDefault)
    settings.pop("backend", None)
    settings["path.simplify"] = False
    with _RENDER_LOCK, mpl.rc_context(settings):
        return _render(
            scene,
            spec,
            layers=layers,
            centerline=centerline,
            unclipped=unclipped,
            geometric=geometric,
            anatomy=anatomy,
            font_assets=font_assets,
            paths_only=paths_only,
        )
