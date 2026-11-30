"""Instance arrays and renderer identity shared by archive formats."""

from __future__ import annotations

import platform
from importlib.metadata import version

import numpy as np
from PIL import __version__ as pillow_version

from ..render import renderer_versions

INSTANCE_ARRAYS = (
    "observations_data",
    "observations_image",
    "observed",
    "path_data",
    "path_image",
    "edges",
    "visible",
    "clipped",
    "ambiguous",
    "visibility",
)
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
