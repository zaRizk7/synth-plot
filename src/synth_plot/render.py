"""Render chart artists and replay their native paths for spatial labels."""

from __future__ import annotations

import atexit
import os
import sys
from copy import copy
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

import numpy as np

from .defaults import resource
from .effects import photometric
from .font_assets import DEFAULT_FONTS, FontAsset, FontRegistry, font_bytes
from .model import JSON, AxisScale, Coordinates, Points
from .sampling import Curve, Scene
from .spec import Effects, SampleSpec

# Matplotlib reads its configuration at import. Preserve the caller's
# environment and use a private cache when this adapter imports it first.
_mpl_directory = None
_prior_mpl_directory = None
if "matplotlib" not in sys.modules:
    _mpl_directory = TemporaryDirectory(prefix="synth-plot-mpl-")
    atexit.register(_mpl_directory.cleanup)
    _prior_mpl_directory = os.environ.get("MPLCONFIGDIR")
    os.environ["MPLCONFIGDIR"] = _mpl_directory.name
try:
    if _mpl_directory is not None:
        for asset in resource("assets/fonts").iterdir():
            if asset.name.startswith("fontlist-v"):
                (Path(_mpl_directory.name) / asset.name).write_bytes(asset.read_bytes())
    import matplotlib as mpl
    from matplotlib import ft2font
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
    from matplotlib.collections import Collection
    from matplotlib.colors import to_hex
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties
    from matplotlib.legend import Legend
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.text import Text
    from matplotlib.transforms import Transform

    mpl.get_cachedir()
finally:
    if _mpl_directory is not None:
        if _prior_mpl_directory is None:
            os.environ.pop("MPLCONFIGDIR", None)
        else:
            os.environ["MPLCONFIGDIR"] = _prior_mpl_directory


def renderer_versions() -> tuple[str, str]:
    """Return the Agg and FreeType versions for archive identity checks."""
    return mpl.__version__, ft2font.__freetype_version__


@dataclass
class RenderResult:
    image: np.ndarray
    coordinates: Coordinates
    metadata: dict[str, JSON]
    observations: list[Points]
    observations_image: list[Points]
    vertices: list[Points]
    strokes: list[dict[str, JSON]]
    draw_order: tuple[int, ...]
    front: np.ndarray | None = None
    ink: np.ndarray | None = None
    geometric: np.ndarray | None = None
    center: np.ndarray | None = None
    unclipped: np.ndarray | None = None


def _packaged_font(name: str) -> Path:
    filename = DEFAULT_FONTS.get(name)
    if filename is None:
        raise ValueError(f"Unknown packaged font {name!r}")
    return Path(mpl.get_data_path()) / "fonts" / "ttf" / filename


@cache
def _custom_font_directory() -> Path:
    directory = TemporaryDirectory(prefix="synth-plot-fonts-")
    atexit.register(directory.cleanup)
    return Path(directory.name)


def _custom_font(asset: FontAsset, registry: FontRegistry | None) -> Path:
    data = font_bytes(asset.name, registry or {})
    digest = sha256(data).hexdigest()
    if digest != asset.sha256:
        raise ValueError(f"File digest does not match custom font {asset.name!r}")
    # FreeType caches faces by filename. Use an immutable copy per digest.
    path = _custom_font_directory() / digest
    if not path.exists():
        path.write_bytes(data)
        try:
            ft2font.FT2Font(path)
        except RuntimeError as exc:
            path.unlink(missing_ok=True)
            raise ValueError(f"Invalid font file for {asset.name!r}") from exc
    return path


def _box(artist: Artist, renderer: RendererAgg, height: int) -> list[JSON]:
    bounds = artist.get_window_extent(renderer)
    return [
        float(bounds.x0),
        float(height - bounds.y1),
        float(bounds.x1),
        float(height - bounds.y0),
    ]


def _raster(artist: Artist, layer: RendererAgg) -> np.ndarray:
    layer.clear()
    artist.draw(layer)
    return np.asarray(layer.buffer_rgba())[:, :, 3].astype(np.float32) / 255


def _draw_fitted(canvas: FigureCanvasAgg, ax: Axes, width: int, height: int) -> None:
    canvas.draw()
    pixels = ax.get_tightbbox(canvas.get_renderer())
    if pixels is None:
        return
    padding = 3.0
    left = max(0.0, padding - pixels.x0) / width
    bottom = max(0.0, padding - pixels.y0) / height
    right = max(0.0, pixels.x1 - width + padding) / width
    top = max(0.0, pixels.y1 - height + padding) / height
    if left or bottom or right or top:
        panel = ax.get_position()
        if panel.width - left - right >= 0.20 and panel.height - bottom - top >= 0.20:
            ax.set_position(
                (
                    panel.x0 + left,
                    panel.y0 + bottom,
                    panel.width - left - right,
                    panel.height - bottom - top,
                )
            )
            canvas.draw()


def _chart_image(canvas: FigureCanvasAgg, effects: Effects) -> np.ndarray:
    image = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    return photometric(
        image,
        blur=effects.blur,
        noise=effects.noise,
        noise_seed=int(effects.noise_seed, 16),
        jpeg_quality=effects.jpeg_quality,
    )


def _line_data(curve: Curve) -> tuple[Points, Points]:
    observations = np.column_stack((curve.x, curve.values()))
    path = []
    for k, point in enumerate(observations):
        if curve.observed[k]:
            path.append(point)
        if k < len(curve.breaks) and (
            curve.breaks[k] or not curve.observed[k] or not curve.observed[k + 1]
        ):
            path.append([np.nan, np.nan])
    return observations, np.asarray(path, dtype=float)


def _native_points(data: Points, transform: Transform, height: int) -> Points:
    points = transform.transform(data)
    points[:, 1] = height - points[:, 1]
    return points


def _coordinates(
    x_scale: AxisScale, y_scale: AxisScale, ax: Axes, height: int
) -> Coordinates:
    display = ax.transData.get_affine().get_matrix()
    return Coordinates(
        x_scale,
        y_scale,
        (float(display[0, 0]), -float(display[1, 1])),
        (float(display[0, 2]), float(height - display[1, 2])),
        (
            float(ax.bbox.x0),
            float(height - ax.bbox.y0),
            float(ax.bbox.x1),
            float(height - ax.bbox.y1),
        ),
    )


def _tick(text: Text, location: float, renderer: RendererAgg, height: int) -> JSON:
    return {
        "value": float(location),
        "text": text.get_text(),
        "box": _box(text, renderer, height),
    }


def _anatomy(
    ax: Axes,
    legend: Legend | None,
    annotation: Text | None,
    coordinates: Coordinates,
    renderer: RendererAgg,
    height: int,
    legend_order: tuple[int, ...],
) -> dict[str, JSON]:
    labels = {
        "title": ax.title,
        "x_label": ax.xaxis.label,
        "y_label": ax.yaxis.label,
        "x_offset": ax.xaxis.offsetText,
        "y_offset": ax.yaxis.offsetText,
    }
    if annotation is not None:
        labels["annotation"] = annotation
    anatomy: dict[str, JSON] = {
        "axes": _box(ax, renderer, height),
        "text": {
            name: {"text": artist.get_text(), "box": _box(artist, renderer, height)}
            for name, artist in labels.items()
            if ax.axison and artist.get_text()
        },
        "x_limits": [float(value) for value in ax.get_xlim()],
        "y_limits": [float(value) for value in ax.get_ylim()],
        "pixel_scale": list(coordinates.scale),
        "pixel_offset": list(coordinates.offset),
    }
    for key, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        lower, upper = sorted(axis.get_view_interval())
        anatomy[f"{key}_ticks"] = [
            _tick(tick.label1, tick.get_loc(), renderer, height)
            for tick in axis.get_major_ticks()
            if ax.axison
            and lower <= tick.get_loc() <= upper
            and tick.label1.get_text()
            and tick.label1.get_visible()
        ]
    if legend is not None:
        anatomy["legend"] = {
            "box": _box(legend, renderer, height),
            "entries": [
                {
                    "text": text.get_text(),
                    "box": _box(text, renderer, height),
                    "instance": index + 1,
                }
                for index, text in zip(legend_order, legend.get_texts(), strict=True)
            ],
        }
    return anatomy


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
    default_order = tuple(range(len(scene.curves)))
    orderings = []
    for order in (paint.draw_order, paint.legend_order):
        indices = (
            default_order if order is None else tuple(index - 1 for index in order)
        )
        if tuple(sorted(indices)) != default_order:
            raise ValueError("Series order must be a permutation of instance IDs")
        orderings.append(indices)
    draw_indices, legend_indices = orderings
    zorders = {index: 3 + place for place, index in enumerate(draw_indices)}
    dpi = paint.dpi
    figure = Figure(
        figsize=((width + 0.01) / dpi, (height + 0.01) / dpi),
        dpi=dpi,
        facecolor=paint.background,
        layout=None,
    )
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_axes(paint.axes, facecolor=paint.panel)
    for name, scale in (("x", x_scale), ("y", y_scale)):
        setter = getattr(ax, f"set_{name}scale")
        if scale.kind == "date":
            getattr(ax, f"{name}axis_date")()
        elif scale.kind in ("linear", "log"):
            setter(scale.kind)
        elif scale.kind == "symlog":
            setter("symlog", linthresh=scale.linthresh)
        else:
            setter("function", functions=(scale.forward, scale.inverse))
    font, font_size = paint.font, paint.font_size
    font_file: Path | None
    if spec.font_asset is not None:
        if spec.font_asset.name != font:
            raise ValueError("Custom font name does not match its reference")
        font_file = _custom_font(spec.font_asset, font_assets)
    else:
        font_file = _packaged_font(font) if spec.semantics_version >= "0.3" else None
    font_settings = (
        {"fontfamily": font}
        if font_file is None
        else {
            "fontproperties": FontProperties(fname=font_file),
        }
    )
    title, x_quantity, x_unit, y_quantity, y_unit = paint.labels
    if vertical:
        x_quantity, y_quantity, x_unit, y_unit = y_quantity, x_quantity, y_unit, x_unit
    x_label = x_quantity if x_unit == "1" else f"{x_quantity} ({x_unit})"
    y_label = y_quantity if y_unit == "1" else f"{y_quantity} ({y_unit})"
    for label in (ax.set_title(title), ax.set_xlabel(x_label), ax.set_ylabel(y_label)):
        label.set(**font_settings, fontsize=font_size, color=paint.ink)
    ax.tick_params(colors=paint.ink, labelsize=max(4, font_size - 1), direction="out")
    if font_file is not None:
        tick_font = FontProperties(fname=font_file, size=max(4, font_size - 1))
        for axis in (ax.xaxis, ax.yaxis):
            for label in (*axis.get_ticklabels(), axis.get_offset_text()):
                label.set_fontproperties(tick_font)
    for spine in ax.spines.values():
        spine.set_color(paint.ink)
    if not paint.frame:
        ax.spines[["top", "right"]].set_visible(False)
    if paint.grid_axis != "none":
        ax.grid(
            axis=paint.grid_axis,
            linewidth=paint.grid_width,
            color=paint.grid_color,
            linestyle=paint.grid_style,
        )
    if sparkline:
        ax.set_axis_off()
    ax.set_axisbelow(True)
    lines: list[Line2D] = []
    original: list[Points] = []
    vertices: list[Points] = []
    distractors: list[tuple[str, int, Collection]] = []
    for i, (curve, stroke) in enumerate(zip(scene.curves, paint.strokes, strict=True)):
        data, path = _line_data(curve)
        original.append(data[:, ::-1] if vertical else data)
        vertices.append(path[:, ::-1] if vertical else path)
        if curve.band or curve.errorbar:
            lower = np.full(len(path), curve.uncertainty)
            upper = np.full(len(path), curve.uncertainty_upper or curve.uncertainty)
            if scene.y_scale.kind in ("log", "logit"):
                lower = np.minimum(lower, paint.log_uncertainty_limit * path[:, 1])
                if scene.y_scale.kind == "logit":
                    upper = np.minimum(
                        upper, paint.log_uncertainty_limit * (1 - path[:, 1])
                    )
                else:
                    upper = np.minimum(upper, paint.log_uncertainty_limit * path[:, 1])
            if curve.band:
                fill_band = ax.fill_betweenx if vertical else ax.fill_between
                band = fill_band(
                    path[:, 0],
                    path[:, 1] - lower,
                    path[:, 1] + upper,
                    alpha=paint.band_alpha,
                    color=stroke.color,
                    linewidth=0,
                    zorder=1,
                )
                distractors.append(("band_edge", i + 1, band))
            if curve.errorbar:
                # Error bars appear only on observed points.
                low_error = np.full(len(data), curve.uncertainty)
                high_error = np.full(
                    len(data), curve.uncertainty_upper or curve.uncertainty
                )
                if scene.y_scale.kind in ("log", "logit"):
                    low_error = np.minimum(
                        low_error, paint.log_uncertainty_limit * data[:, 1]
                    )
                    if scene.y_scale.kind == "logit":
                        high_error = np.minimum(
                            high_error, paint.log_uncertainty_limit * (1 - data[:, 1])
                        )
                    else:
                        high_error = np.minimum(
                            high_error, paint.log_uncertainty_limit * data[:, 1]
                        )
                errors = np.vstack((low_error, high_error))[:, curve.observed]
                observed_x, observed_y = data[curve.observed].T
                bars = ax.errorbar(
                    observed_y if vertical else observed_x,
                    observed_x if vertical else observed_y,
                    xerr=errors if vertical else None,
                    yerr=None if vertical else errors,
                    fmt="none",
                    color=stroke.color,
                    alpha=paint.errorbar_alpha,
                    linewidth=paint.errorbar_width,
                    errorevery=paint.errorbar_stride,
                    capsize=paint.errorbar_cap_size,
                    zorder=2,
                )
                distractors.extend(
                    ("error_bar", i + 1, artist) for artist in bars.lines[2]
                )
        (line,) = ax.plot(
            *vertices[-1].T,
            color=stroke.color,
            linestyle=stroke.style,
            marker=stroke.marker,
            markersize=stroke.marker_size,
            linewidth=stroke.width,
            alpha=stroke.alpha,
            antialiased=stroke.antialias,
            snap=False,
            label=f"Series {i + 1}",
            zorder=zorders[i],
        )
        lines.append(line)
    # A function scale has no domain-aware autoscaling. The inverse of exp
    # requires positive input even when Matplotlib adds a margin.
    for name, scale, limits in (
        ("x", x_scale, ax.dataLim.intervalx),
        ("y", y_scale, ax.dataLim.intervaly),
    ):
        if scale.kind == "logit":
            low, high = scale.forward(np.asarray(limits))
            margin = 0.05 * (high - low) if high != low else 0.1
            bounds = scale.inverse(np.array([low - margin, high + margin]))
            getattr(ax, f"set_{name}lim")(*bounds)
        elif scale.kind == "exponential":
            low, high = scale.forward(np.asarray(limits))
            margin = max(0.05 * (high - low), 0.01 * low)
            bounds = scale.inverse(
                np.array([max(low / 2, low - margin), high + margin])
            )
            getattr(ax, f"set_{name}lim")(*bounds)
    if paint.x_limits is not None:
        limit_time = ax.set_ylim if vertical else ax.set_xlim
        limit_time(*paint.x_limits)
    if spec.content.reverse_x:
        ax.invert_xaxis()
    if spec.content.reverse_y:
        ax.invert_yaxis()
    legend = None
    occluders: list[Artist] = []
    if paint.legend_location is not None and not sparkline:
        legend = ax.legend(
            handles=[lines[index] for index in legend_indices],
            loc=paint.legend_location,
            fontsize=max(4, font_size - 2),
            facecolor=paint.panel,
            labelcolor=paint.ink,
            framealpha=paint.legend_alpha,
            prop=(
                {"family": font, "size": font_size - 2}
                if font_file is None
                else FontProperties(fname=font_file, size=max(4, font_size - 2))
            ),
        )
        legend.set_zorder(100_000)
        occluders.append(legend)
    if paint.occluder is not None:
        left, bottom, width_fraction, height_fraction = paint.occluder
        rect = Rectangle(
            (left, bottom),
            width_fraction,
            height_fraction,
            color=paint.background,
            alpha=paint.occluder_alpha,
            zorder=100_001,
            transform=ax.transAxes,
        )
        ax.add_patch(rect)
        occluders.append(rect)
    annotation = None
    if paint.annotation is not None and not sparkline:
        annotation = ax.text(
            *paint.annotation_position,
            paint.annotation,
            transform=ax.transAxes,
            fontsize=max(4, font_size - 2),
            color=paint.ink,
            zorder=100_002,
        )
        annotation.set(**font_settings)
        occluders.append(annotation)
    _draw_fitted(canvas, ax, width, height)
    image = _chart_image(canvas, spec.effects)
    coordinates = _coordinates(x_scale, y_scale, ax, height)
    metadata: dict[str, JSON] = {
        "style": scene.style,
        "dpi": dpi,
        **(
            {"font_asset": spec.font_asset.name if spec.font_asset else font_file.name}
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
    renderer = canvas.get_renderer()
    if anatomy:
        chart = _anatomy(
            ax, legend, annotation, coordinates, renderer, height, legend_indices
        )
        if spec.semantics_version > "0.1":
            chart["distractors"] = [
                {
                    "kind": kind,
                    "instance": instance,
                    "paths_image": [
                        _native_points(
                            np.asarray(path.vertices, dtype=float),
                            artist.get_transform(),
                            height,
                        ).tolist()
                        for path in artist.get_paths()
                    ],
                }
                for kind, instance, artist in distractors
            ]
        metadata["anatomy"] = chart
    result = RenderResult(image, coordinates, metadata, [], [], [], [], draw_indices)
    if layers:
        result.observations = original
        result.observations_image = [
            _native_points(points, ax.transData, height) for points in original
        ]
        result.vertices = [
            _native_points(path, ax.transData, height) for path in vertices
        ]
        result.strokes = [
            {
                "color": to_hex(line.get_color()),
                "width_pt": line.get_linewidth(),
                "line_style": str(line.get_linestyle()),
                "marker": str(line.get_marker()),
                "opacity": line.get_alpha(),
            }
            for line in lines
        ]
        layer = RendererAgg(width, height, dpi)
        shape = (len(lines), height, width)
        result.ink = np.empty(shape, dtype=np.float32)
        result.front = np.ones((height, width), dtype=np.float32)
        for artist in occluders:
            result.front *= 1 - _raster(artist, layer)
        if centerline:
            result.center = np.empty(shape, dtype=bool)
        if unclipped:
            result.unclipped = np.empty(shape, dtype=bool)
        if geometric:
            result.geometric = np.empty(shape, dtype=np.float32)
        for index, line in enumerate(lines):
            result.ink[index] = _raster(line, layer)
            if result.geometric is not None:
                proxy = copy(line)
                proxy.set_alpha(1)
                result.geometric[index] = _raster(proxy, layer)
            if result.unclipped is not None:
                proxy = copy(line)
                proxy.set_clip_on(False)
                result.unclipped[index] = _raster(proxy, layer) > 0
            if result.center is not None:
                proxy = copy(line)
                proxy.set(
                    clip_on=True,
                    linewidth=72 / dpi,
                    linestyle="-",
                    alpha=1,
                    marker="None",
                )
                result.center[index] = _raster(proxy, layer) > 0
    figure.clear()
    return result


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
