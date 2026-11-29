"""Render chart artists and replay their native paths for spatial labels."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from io import BytesIO
from threading import RLock
from typing import Literal

import matplotlib as mpl
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Transform
from numpy.random import Generator as Random
from PIL import Image, ImageFilter

from .fields import (
    densify_path,
    geometric_fields,
    landmark_fields,
    path_relationships,
    segmentation,
)
from .model import JSON, Array, Coordinates, Instance, Points, Profile, SplitSpace
from .sampling import Curve, Scene


@dataclass(frozen=True)
class Theme:
    background: str
    panel: str
    ink: str
    grid: str
    palette: tuple[str, ...]
    font: str = "DejaVu Sans"
    frame: bool = False
    grid_axis: Literal["both", "x", "y", "none"] = "both"
    grid_style: str = "-"


THEMES = {
    "matplotlib": Theme(
        "white",
        "white",
        "#252525",
        "#dddddd",
        ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"),
        frame=True,
    ),
    "seaborn": Theme(
        "white",
        "#eaeaf2",
        "#282831",
        "white",
        ("#4c72b0", "#dd8452", "#55a868", "#c44e52"),
    ),
    "ggplot2": Theme(
        "white",
        "#ebebeb",
        "#323232",
        "white",
        ("#f8766d", "#7cae00", "#00bfc4", "#c77cff"),
    ),
    "base-r": Theme(
        "white",
        "white",
        "black",
        "#dedede",
        ("#171717", "#e31a1c", "#2c7e3e", "#214ddd"),
        "DejaVu Serif",
        True,
        "none",
    ),
    "matlab": Theme(
        "white",
        "white",
        "#262626",
        "#dedede",
        ("#0072bd", "#d95319", "#edb120", "#7e2f8e"),
        frame=True,
        grid_style=":",
    ),
    "plotly": Theme(
        "white",
        "#e5ecf6",
        "#2a3f5f",
        "white",
        ("#636efa", "#ef553b", "#00cc96", "#ab63fa"),
    ),
    "altair": Theme(
        "white",
        "white",
        "#333333",
        "#eeeeee",
        ("#4c78a8", "#f58518", "#54a24b", "#e45756"),
        grid_axis="y",
    ),
    "bokeh": Theme(
        "white",
        "white",
        "#444444",
        "#e5e5e5",
        ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"),
        grid_style="--",
    ),
    "dark": Theme(
        "#181b23",
        "#20242d",
        "#f5f5f5",
        "#484d5a",
        ("#61b7f5", "#ff8765", "#79d990", "#ef96d1"),
    ),
}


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


def _chart_image(canvas: FigureCanvasAgg, rng: Random, space: SplitSpace) -> np.ndarray:
    image = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    blur = rng.uniform(*space.blur)
    if blur:
        image = np.asarray(
            Image.fromarray(image).filter(ImageFilter.GaussianBlur(blur))
        )
    noise = rng.uniform(*space.noise)
    if noise:
        image = np.clip(
            np.rint(image + rng.normal(0, noise, image.shape)), 0, 255
        ).astype(np.uint8)
    if space.jpeg_quality is not None:
        with BytesIO() as buffer:
            Image.fromarray(image).save(
                buffer,
                format="JPEG",
                quality=int(
                    rng.integers(space.jpeg_quality[0], space.jpeg_quality[1] + 1)
                ),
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
    )


def _attributes(
    curve: Curve, observations: Points, profile: Profile, line: Line2D
) -> dict[str, JSON]:
    y = observations[curve.observed, 1]
    attributes: dict[str, JSON] = {
        "sampling": curve.sampling,
        "count": len(y),
        "domain": [float(curve.x[0]), float(curve.x[-1])],
        "mean": float(y.mean()),
        "standard_deviation": float(y.std()),
        "observed_range": [float(y.min()), float(y.max())],
        "stroke": {
            "color": to_hex(line.get_color()),
            "width_pt": line.get_linewidth(),
            "line_style": str(line.get_linestyle()),
            "marker": str(line.get_marker()),
            "opacity": line.get_alpha(),
        },
        "error_bars": curve.errorbar,
        "uncertainty_band": curve.band,
    }
    if profile.mathematics:
        x = curve.x
        derivatives = (curve.evaluate(x + 1e-5) - curve.evaluate(x - 1e-5)) / 2e-5
        branches: list[Points] = []
        curve.expression.evaluate((x - 0.1 + 1e-5) / 0.9, branches)
        other: list[Points] = []
        curve.expression.evaluate((x - 0.1 - 1e-5) / 0.9, other)
        valid = np.ones(x.shape, dtype=bool)
        for left, right in zip(branches, other, strict=True):
            valid &= left == right
        attributes.update(
            {
                "expression": curve.expression.metadata(),
                "composition": curve.expression.structure(),
                "amplitude": curve.amplitude,
                "offset": curve.offset,
                "gap": list(curve.gap) if curve.gap else None,
                "nodes": len(curve.expression.nodes()),
                "derivative": [
                    float(value) if ok else None
                    for value, ok in zip(derivatives, valid, strict=True)
                ],
                "uncertainty": curve.uncertainty
                if curve.errorbar or curve.band
                else None,
                "missing_count": int(np.count_nonzero(~curve.observed)),
            }
        )
    return attributes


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
    scene: Scene, space: SplitSpace, profile: Profile, rng: Random
) -> tuple[np.ndarray, list[Instance], dict[str, Array], dict[str, JSON], Coordinates]:
    width, height = scene.size
    theme = THEMES[scene.style]
    dpi = 100.0
    figure = Figure(
        figsize=((width + 0.01) / dpi, (height + 0.01) / dpi),
        dpi=dpi,
        facecolor=theme.background,
        layout=None,
    )
    canvas = FigureCanvasAgg(figure)
    left, bottom = rng.uniform(0.13, 0.20), rng.uniform(0.15, 0.22)
    ax = figure.add_axes(
        (left, bottom, 0.95 - left, 0.85 - bottom), facecolor=theme.panel
    )
    for name, scale in (("x", scene.x_scale), ("y", scene.y_scale)):
        setter = getattr(ax, f"set_{name}scale")
        if scale.kind in ("linear", "log"):
            setter(scale.kind)
        elif scale.kind == "symlog":
            setter("symlog", linthresh=scale.linthresh)
        else:
            setter("function", functions=(scale.forward, scale.inverse))
    font = str(rng.choice((theme.font, theme.font, "DejaVu Serif", "DejaVu Sans Mono")))
    font_size = min(float(rng.uniform(7, 10)), min(width, height) / 16)
    title, x_quantity, x_unit, y_quantity, y_unit = (
        ("Response profile", "Position", "m", "Displacement", "mm"),
        ("Signal over time", "Time", "s", "Voltage", "V"),
        ("Trial results", "Input", "1", "Response", "1"),
    )[int(rng.integers(3))]
    x_label = x_quantity if x_unit == "1" else f"{x_quantity} ({x_unit})"
    y_label = y_quantity if y_unit == "1" else f"{y_quantity} ({y_unit})"
    for label in (ax.set_title(title), ax.set_xlabel(x_label), ax.set_ylabel(y_label)):
        label.set(fontfamily=font, fontsize=font_size, color=theme.ink)
    ax.tick_params(colors=theme.ink, labelsize=max(4, font_size - 1), direction="out")
    for spine in ax.spines.values():
        spine.set_color(theme.ink)
    if not theme.frame:
        ax.spines[["top", "right"]].set_visible(False)
    if theme.grid_axis != "none" and rng.random() < 0.85:
        ax.grid(
            axis=theme.grid_axis,
            linewidth=0.65,
            color=theme.grid,
            linestyle=theme.grid_style,
        )
    ax.set_axisbelow(True)
    lines: list[Line2D] = []
    original: list[Points] = []
    vertices: list[Points] = []
    for i, curve in enumerate(scene.curves):
        data, path = _line_data(curve)
        original.append(data)
        vertices.append(path)
        color = theme.palette[
            (i + rng.integers(len(theme.palette))) % len(theme.palette)
        ]
        style = str(rng.choice(("-", "-", "-", "--", "-.", ":")))
        marker = str(rng.choice(("None", "None", "None", ".", "o", "s", "^", "x")))
        if not np.any(
            np.all(np.isfinite(path[:-1]), axis=1)
            & np.all(np.isfinite(path[1:]), axis=1)
        ):
            marker = "o" if marker == "None" else marker
        if curve.band or curve.errorbar:
            error = curve.uncertainty
            if scene.y_scale.kind == "log":
                error = np.minimum(error, 0.4 * path[:, 1])
            if curve.band:
                ax.fill_between(
                    path[:, 0],
                    path[:, 1] - error,
                    path[:, 1] + error,
                    alpha=0.19,
                    color=color,
                    linewidth=0,
                    zorder=1,
                )
            if curve.errorbar:
                # Error bars appear only on observed points.
                error_array = np.full(len(data), curve.uncertainty)
                if scene.y_scale.kind == "log":
                    error_array = np.minimum(error_array, 0.4 * data[:, 1])
                ax.errorbar(
                    *data[curve.observed].T,
                    yerr=error_array[curve.observed],
                    fmt="none",
                    color=color,
                    alpha=0.55,
                    linewidth=0.7,
                    errorevery=3,
                    capsize=1.5,
                    zorder=2,
                )
        (line,) = ax.plot(
            *path.T,
            color=color,
            linestyle=style,
            marker=marker,
            markersize=float(rng.uniform(2, 4)),
            linewidth=float(rng.uniform(0.8, 2.7)),
            alpha=float(rng.choice((1.0, 1.0, 1.0, 0.82, 0.62))),
            antialiased=bool(rng.choice(space.antialias)),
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
    if rng.random() < space.clip_rate:
        ax.set_xlim(float(rng.uniform(0.12, 0.26)), float(rng.uniform(0.76, 0.94)))
    legend = None
    occluders: list[Artist] = []
    if rng.random() < 0.71:
        legend = ax.legend(
            loc=("upper right", "upper left", "lower right")[int(rng.integers(3))],
            fontsize=max(4, font_size - 2),
            facecolor=theme.panel,
            labelcolor=theme.ink,
            framealpha=0.92,
            prop={"family": font, "size": font_size - 2},
        )
        legend.set_zorder(100_000)
        occluders.append(legend)
    if rng.random() < space.occlusion_rate:
        rect = Rectangle(
            (rng.uniform(0.24, 0.66), rng.uniform(0.18, 0.62)),
            rng.uniform(0.12, 0.26),
            rng.uniform(0.08, 0.20),
            color=theme.background,
            alpha=0.98,
            zorder=100_001,
            transform=ax.transAxes,
        )
        ax.add_patch(rect)
        occluders.append(rect)
    annotation = None
    if rng.random() < 0.33:
        annotation = ax.text(
            0.42,
            0.72,
            "Reference",
            transform=ax.transAxes,
            fontsize=max(4, font_size - 2),
            fontfamily=font,
            color=theme.ink,
            zorder=100_002,
        )
        occluders.append(annotation)
    _draw_fitted(canvas, ax, width, height)
    image = _chart_image(canvas, rng, space)
    coordinates = _coordinates(scene, ax, height)
    metadata: dict[str, JSON] = {
        "style": scene.style,
        "size": [width, height],
        "complexity": scene.complexity,
    }
    renderer = canvas.get_renderer()
    if profile.anatomy:
        metadata["anatomy"] = _anatomy(
            ax, legend, annotation, coordinates, renderer, height
        )
    need_paths = (
        profile.points or profile.fields or profile.landmarks or profile.mathematics
    )
    if not (need_paths or profile.masks):
        figure.clear()
        return image, [], {}, metadata, coordinates
    layer = RendererAgg(width, height, dpi)
    shape = (len(lines), height, width)
    coverage = np.empty(shape, dtype=np.float32)
    visibility = np.empty_like(coverage)
    center = np.empty(shape, dtype=np.float32) if profile.masks else None
    unclipped = np.empty_like(coverage) if profile.masks else None
    transmittance = np.ones((height, width), dtype=np.float32)
    for artist in occluders:
        transmittance *= 1 - _raster(artist, layer)
    # Record transmittance separately from direct ink. A dashed line can have a
    # visible geometric center between dashes without contributing any ink.
    path_visibility = np.empty_like(coverage) if need_paths else None
    for i in reversed(range(len(lines))):
        line = lines[i]
        ink = _raster(line, layer)
        coverage[i] = ink
        visibility[i] = ink * transmittance
        if path_visibility is not None:
            path_visibility[i] = transmittance
        transmittance *= 1 - ink
        if center is not None and unclipped is not None:
            proxy = copy(line)
            proxy.set_clip_on(False)
            unclipped[i] = _raster(proxy, layer)
            proxy.set(
                clip_on=True, linewidth=72 / dpi, linestyle="-", alpha=1, marker="None"
            )
            center[i] = _raster(proxy, layer)
    maps = (
        segmentation(coverage, visibility, center, unclipped)
        if (center is not None and unclipped is not None)
        else {}
    )
    instances: list[Instance] = []
    image_vertices = [_native_points(path, ax.transData, height) for path in vertices]
    canvas_box = ax.bbox
    if path_visibility is not None:
        overlap = np.count_nonzero(coverage > 0, axis=0) > 1
        for i, curve in enumerate(scene.curves):
            points, edges = densify_path(image_vertices[i], space.sample_step)
            px, py = points.T
            clipped = (
                (px < canvas_box.x0)
                | (px >= canvas_box.x1)
                | (py < height - canvas_box.y1)
                | (py >= height - canvas_box.y0)
                | (px < 0)
                | (px >= width)
                | (py < 0)
                | (py >= height)
            )
            row = np.clip(np.floor(py).astype(int), 0, height - 1)
            col = np.clip(np.floor(px).astype(int), 0, width - 1)
            weight = np.where(clipped, 0, path_visibility[i, row, col])
            instances.append(
                Instance(
                    id=i + 1,
                    observations_data=original[i],
                    observations_image=_native_points(
                        original[i], ax.transData, height
                    ),
                    observed=curve.observed,
                    path_data=coordinates.to_data(points),
                    path_image=points,
                    edges=edges,
                    visible=(~clipped) & (weight > 0.05),
                    clipped=clipped,
                    ambiguous=(~clipped) & overlap[row, col],
                    visibility=weight,
                    observation_count=len(curve.observed),
                    attributes=_attributes(curve, original[i], profile, lines[i]),
                )
            )
    if profile.mathematics:
        metadata["relationships"] = path_relationships(image_vertices, coverage)
        metadata["quantities"] = {
            "x": {"name": x_quantity, "unit": x_unit},
            "y": {"name": y_quantity, "unit": y_unit},
        }
        graph: list[JSON] = [
            {"source": "axes", "target": f"series:{i + 1}", "kind": "contains"}
            for i in range(len(lines))
        ]
        graph.extend(
            {"source": "axes", "target": label, "kind": "has_label"}
            for label in ("title", "x_label", "y_label")
        )
        if legend is not None:
            graph.extend(
                {
                    "source": f"legend:{i + 1}",
                    "target": f"series:{i + 1}",
                    "kind": "labels",
                }
                for i in range(len(lines))
            )
        if annotation is not None:
            graph.append({"source": "axes", "target": "annotation", "kind": "contains"})
        metadata["scene_graph"] = graph
    if profile.fields:
        maps.update(geometric_fields(instances, (height, width), profile.field_radius))
    if profile.landmarks:
        metadata["landmarks"], maps["landmark"] = landmark_fields(
            instances, (height, width)
        )
    if not profile.points:
        metadata["instances"] = [
            {"id": item.id, **item.attributes} for item in instances
        ]
        instances = []
    figure.clear()
    return image, instances, maps, metadata, coordinates


_RENDER_LOCK = RLock()


def render(
    scene: Scene, space: SplitSpace, profile: Profile, rng: Random
) -> tuple[np.ndarray, list[Instance], dict[str, Array], dict[str, JSON], Coordinates]:
    settings = dict(mpl.rcParamsDefault)
    settings.pop("backend", None)
    settings["path.simplify"] = False
    with _RENDER_LOCK, mpl.rc_context(settings):
        return _render(scene, space, profile, rng)
