"""Draw resolved charts and capture native geometry with Agg."""

from threading import RLock

from ..font_assets import FontRegistry
from ..model import JSON
from ..sampling import Scene
from ..spec import SampleSpec
from .agg import Figure, FigureCanvasAgg, chart_image, font_path, font_properties, mpl
from .agg import renderer_versions as renderer_versions
from .artists import draw_annotation, draw_legend, draw_occluder, draw_series
from .axes import draw_fitted, set_limits, set_scales, style_axes
from .geometry import capture_anatomy, coordinates_from_axes
from .layers import RenderResult as RenderResult
from .layers import capture_layers


def _series_order(
    curve_count: int,
    draw_order: tuple[int, ...] | None,
    legend_order: tuple[int, ...] | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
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
) -> RenderResult:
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
        image = chart_image(canvas, spec.effects)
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
                include_distractors=spec.semantics_version > "0.1",
            )
        result = RenderResult(
            image, coordinates, metadata, [], [], [], [], draw_indices
        )
        if layers:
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


_RENDER_LOCK = RLock()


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
) -> RenderResult:
    """Draw a resolved chart and extract native geometry and requested layers."""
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
        )
