"""Renderer identity shared by archive formats."""

from __future__ import annotations

import platform
from importlib.metadata import version

import numpy as np
from PIL import __version__ as pillow_version

from ..render import renderer_versions

RENDERER = [
    version("synth-plot"),
    platform.python_version(),
    platform.system(),
    platform.machine(),
    renderer_versions()[0],
    np.__version__,
    pillow_version,
    renderer_versions()[1],
]
