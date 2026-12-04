"""Initialize Agg and resolve explicit font files.

Initialize the renderer before drawing any chart. Resolve a custom font by its
digest before handing its local path to Matplotlib. Matplotlib reads its
configuration directory during import. Supply a private cache for a fresh
import and restore the caller's environment afterward.
"""

import atexit
import os
import re
import sys
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import numpy as np

from ..config.fonts import DEFAULT_FONTS, FontAsset, font_bytes
from ..config.types import FontRegistry
from ..spec.records import Effects, SampleSpec
from ..utils.digest import byte_sha256
from ..utils.resources import resource
from .effects import photometric

__all__ = [
    "Figure",
    "FigureCanvasAgg",
    "FontProperties",
    "chart_image",
    "font_path",
    "font_properties",
    "mpl",
    "renderer_versions",
]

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
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvasAgg
    from matplotlib.figure import Figure as Figure
    from matplotlib.font_manager import FontProperties as FontProperties

    mpl.get_cachedir()
finally:
    if _mpl_directory is not None:
        if _prior_mpl_directory is None:
            os.environ.pop("MPLCONFIGDIR", None)
        else:
            os.environ["MPLCONFIGDIR"] = _prior_mpl_directory


def renderer_versions() -> tuple[str, str]:
    """Return the Agg and FreeType versions for archive identity checks.

    Returns:
        The Agg and FreeType versions for archive identity checks.
    """
    return mpl.__version__, ft2font.__freetype_version__


def _packaged_font(name: str) -> Path:
    """Return the path to a supported packaged font.

    Args:
        name: Supported packaged font family name.

    Returns:
        The path to a supported packaged font.

    Raises:
        ValueError: The name does not identify a packaged font.
    """
    filename = DEFAULT_FONTS.get(name)
    if filename is None:
        raise ValueError(f"Unknown packaged font {name!r}")
    return Path(mpl.get_data_path()) / "fonts" / "ttf" / filename


@cache
def _custom_font_directory() -> Path:
    """Return the directory used for copies of custom fonts.

    Returns:
        The directory used for copies of custom fonts.
    """
    directory = TemporaryDirectory(prefix="synth-plot-fonts-")
    atexit.register(directory.cleanup)
    return Path(directory.name)


def _custom_font(asset: FontAsset, registry: FontRegistry | None) -> Path:
    """Verify the registry entry and return its digest-named cached path.

    FreeType caches font faces by filename. Each digest gets its own path.

    Args:
        asset: Stored custom font name and digest.
        registry: Mapping of registered font names to local font paths.

    Returns:
        Path to the local digest-named copy of the font file.

    Raises:
        ValueError: The supplied font bytes differ from the digest or are
            invalid.
    """
    data = font_bytes(asset.name, registry or {})
    digest = byte_sha256(data)
    if digest != asset.sha256:
        raise ValueError(f"File digest does not match custom font {asset.name!r}")
    path = _custom_font_directory() / digest
    if not path.exists():
        path.write_bytes(data)
        try:
            ft2font.FT2Font(path)
        except RuntimeError as exc:
            path.unlink(missing_ok=True)
            raise ValueError(f"Invalid font file for {asset.name!r}") from exc
    return path


def font_path(spec: SampleSpec, registry: FontRegistry | None) -> Path | None:
    """Find the explicit font file for the resolved specification.

    Args:
        spec: Resolved specification for one chart.
        registry: Mapping of registered font names to local font paths.

    Returns:
        Explicit packaged or custom font path, or None for ordinary font lookup.

    Raises:
        ValueError: A resolved custom font does not match its stored name or
            digest.
    """
    name = spec.appearance.font
    if spec.font_asset is not None:
        if spec.font_asset.name != name:
            raise ValueError("Custom font name does not match its reference")
        return _custom_font(spec.font_asset, registry)
    return _packaged_font(name)


def font_properties(name: str, path: Path | None) -> dict[str, Any]:
    """Return Matplotlib properties for one chart label.

    Args:
        name: Resolved font family name.
        path: Explicit font path, or None to use the default font lookup.

    Returns:
        Matplotlib properties for one chart label.
    """
    if path is None:
        return {"fontfamily": name}
    return {"fontproperties": FontProperties(fname=path)}


def chart_image(canvas: FigureCanvasAgg, effects: Effects) -> np.ndarray:
    """Read the Agg canvas and apply the resolved pixel effects.

    Args:
        canvas: Agg canvas that owns the chart.
        effects: Resolved blur, noise, and JPEG settings.

    Returns:
        RGB pixels with the requested photometric effects applied.
    """
    image = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
    return photometric(
        image,
        blur=effects.blur,
        noise=effects.noise,
        noise_seed=int(effects.noise_seed, 16),
        jpeg_quality=effects.jpeg_quality,
    )


def validate_paint(
    palette: tuple[str, ...] | None,
    styles: Iterable[str] | None,
    markers: tuple[str, ...] | None,
) -> None:
    """Check that Agg can interpret the requested color, style, and marker names."""
    for color in palette or ():
        line_color_identity(color)
    for style in styles or ():
        stroke_identity(style, "None")
    for marker in markers or ():
        stroke_identity("-", marker)


def line_color_identity(color: str) -> tuple[float, float, float, float]:
    """Resolve line color with the Agg default cycle and opacity override.

    Args:
        color: Matplotlib color name, value, or cycle alias.

    Returns:
        The normalized RGBA channels.
    """
    if re.fullmatch(r"C[0-9]+", color):
        cycle = mpl.rcParamsDefault["axes.prop_cycle"].by_key().get("color", ["k"])
        color = cycle[int(color[1:]) % len(cycle)]
    return mpl.colors.to_rgba(color, alpha=1)


@cache
def stroke_identity(style: str, marker: str) -> tuple[str, str]:
    """Return the canonical Agg line style and marker names."""
    from matplotlib.lines import Line2D

    line = Line2D([], [], linestyle=cast(Any, style), marker=marker)
    marker_name = str(line.get_marker())
    return (
        str(line.get_linestyle()),
        "None"
        if not marker_name.strip() or marker_name.lower() == "none"
        else marker_name,
    )
