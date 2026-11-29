"""Render chart artists and replay their native paths for spatial labels."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from io import BytesIO
from threading import RLock

import matplotlib as mpl
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.collections import Collection
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Transform
from PIL import Image, ImageFilter

from .model import JSON, Coordinates, Points
from .sampling import Curve, Scene
from .spec import Effects, SampleSpec


@dataclass
class RenderResult:
    image: np.ndarray
    coordinates: Coordinates
    metadata: dict[str, JSON]
    observations: list[Points]
    observations_image: list[Points]
    vertices: list[Points]
    strokes: list[dict[str, JSON]]
    front: np.ndarray | None = None
    ink: np.ndarray | None = None
    geometric: np.ndarray | None = None
    center: np.ndarray | None = None
    unclipped: np.ndarray | None = None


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
    if effects.blur:
        image = np.asarray(
            Image.fromarray(image).filter(ImageFilter.GaussianBlur(effects.blur))
        )
    if effects.noise:
        rng = np.random.Generator(np.random.PCG64DXSM(int(effects.noise_seed, 16)))
        image = np.clip(
            np.rint(image + rng.normal(0, effects.noise, image.shape)), 0, 255
        ).astype(np.uint8)
    if effects.jpeg_quality is not None:
        with BytesIO() as buffer:
            Image.fromarray(image).save(
                buffer, format="JPEG", quality=effects.jpeg_quality
            )
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                image = np.array(decoded.convert("RGB"))
    return image


def _line_data(curve: Curve) -> tuple[Points, Points]:
    observations = np.column_stack((curve.x, curve.evaluate(curve.x)))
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


def _coordinates(scene: Scene, ax: Axes, height: int) -> Coordinates:
    display = ax.transData.get_affine().get_matrix()
    return Coordinates(
        scene.x_scale,
        scene.y_scale,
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
            if artist.get_text()
        },
        "x_limits": list(ax.get_xlim()),
        "y_limits": list(ax.get_ylim()),
        "pixel_scale": list(coordinates.scale),
        "pixel_offset": list(coordinates.offset),
    }
    for key, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
        lower, upper = sorted(axis.get_view_interval())
        anatomy[f"{key}_ticks"] = [
            _tick(tick.label1, tick.get_loc(), renderer, height)
            for tick in axis.get_major_ticks()
            if lower <= tick.get_loc() <= upper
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
                    "instance": i,
                }
                for i, text in enumerate(legend.get_texts(), 1)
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
) -> RenderResult:
    width, height = scene.size
    paint = spec.appearance
    dpi = paint.dpi
    figure = Figure(
        figsize=((width + 0.01) / dpi, (height + 0.01) / dpi),
        dpi=dpi,
        facecolor=paint.background,
        layout=None,
    )
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_axes(paint.axes, facecolor=paint.panel)
    for name, scale in (("x", scene.x_scale), ("y", scene.y_scale)):
        setter = getattr(ax, f"set_{name}scale")
        if scale.kind in ("linear", "log"):
            setter(scale.kind)
        elif scale.kind == "symlog":
            setter("symlog", linthresh=scale.linthresh)
        else:
            setter("function", functions=(scale.forward, scale.inverse))
    font, font_size = paint.font, paint.font_size
    title, x_quantity, x_unit, y_quantity, y_unit = paint.labels
    x_label = x_quantity if x_unit == "1" else f"{x_quantity} ({x_unit})"
    y_label = y_quantity if y_unit == "1" else f"{y_quantity} ({y_unit})"
    for label in (ax.set_title(title), ax.set_xlabel(x_label), ax.set_ylabel(y_label)):
        label.set(fontfamily=font, fontsize=font_size, color=paint.ink)
    ax.tick_params(colors=paint.ink, labelsize=max(4, font_size - 1), direction="out")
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
    ax.set_axisbelow(True)
    lines: list[Line2D] = []
    original: list[Points] = []
    vertices: list[Points] = []
    distractors: list[tuple[str, int, Collection]] = []
    for i, (curve, stroke) in enumerate(zip(scene.curves, paint.strokes, strict=True)):
        data, path = _line_data(curve)
        original.append(data)
        vertices.append(path)
        if curve.band or curve.errorbar:
            error = curve.uncertainty
            if scene.y_scale.kind == "log":
                error = np.minimum(error, paint.log_uncertainty_limit * path[:, 1])
            if curve.band:
                band = ax.fill_between(
                    path[:, 0],
                    path[:, 1] - error,
                    path[:, 1] + error,
                    alpha=paint.band_alpha,
                    color=stroke.color,
                    linewidth=0,
                    zorder=1,
                )
                distractors.append(("band_edge", i + 1, band))
            if curve.errorbar:
                # Error bars appear only on observed points.
                error_array = np.full(len(data), curve.uncertainty)
                if scene.y_scale.kind == "log":
                    error_array = np.minimum(
                        error_array, paint.log_uncertainty_limit * data[:, 1]
                    )
                bars = ax.errorbar(
                    *data[curve.observed].T,
                    yerr=error_array[curve.observed],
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
            *path.T,
            color=stroke.color,
            linestyle=stroke.style,
            marker=stroke.marker,
            markersize=stroke.marker_size,
            linewidth=stroke.width,
            alpha=stroke.alpha,
            antialiased=stroke.antialias,
            snap=False,
            label=f"Series {i + 1}",
            zorder=3 + i,
        )
        lines.append(line)
    # A function scale has no domain-aware autoscaling. The inverse of exp
    # requires positive input even when Matplotlib adds a margin.
    for name, scale, limits in (
        ("x", scene.x_scale, ax.dataLim.intervalx),
        ("y", scene.y_scale, ax.dataLim.intervaly),
    ):
        if scale.kind == "exponential":
            low, high = scale.forward(np.asarray(limits))
            margin = max(0.05 * (high - low), 0.01 * low)
            bounds = scale.inverse(
                np.array([max(low / 2, low - margin), high + margin])
            )
            getattr(ax, f"set_{name}lim")(*bounds)
    if paint.x_limits is not None:
        ax.set_xlim(*paint.x_limits)
    if spec.content.reverse_x:
        ax.invert_xaxis()
    if spec.content.reverse_y:
        ax.invert_yaxis()
    legend = None
    occluders: list[Artist] = []
    if paint.legend_location is not None:
        legend = ax.legend(
            loc=paint.legend_location,
            fontsize=max(4, font_size - 2),
            facecolor=paint.panel,
            labelcolor=paint.ink,
            framealpha=paint.legend_alpha,
            prop={"family": font, "size": font_size - 2},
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
    if paint.annotation is not None:
        annotation = ax.text(
            *paint.annotation_position,
            paint.annotation,
            transform=ax.transAxes,
            fontsize=max(4, font_size - 2),
            fontfamily=font,
            color=paint.ink,
            zorder=100_002,
        )
        occluders.append(annotation)
    _draw_fitted(canvas, ax, width, height)
    image = _chart_image(canvas, spec.effects)
    coordinates = _coordinates(scene, ax, height)
    metadata: dict[str, JSON] = {
        "style": scene.style,
        "dpi": dpi,
        "size": [width, height],
        "complexity": scene.complexity,
    }
    renderer = canvas.get_renderer()
    if anatomy:
        chart = _anatomy(ax, legend, annotation, coordinates, renderer, height)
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
    result = RenderResult(image, coordinates, metadata, [], [], [], [])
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
        )
