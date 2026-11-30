"""Initialize Agg and resolve explicit font files.

Initialize the renderer before drawing any chart. Resolve a custom font by its
digest before handing its local path to Matplotlib.
"""

import atexit
import os
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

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
    return _packaged_font(name) if spec.semantics_version >= "0.3" else None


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
