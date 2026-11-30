"""Build the fixed render and target reference for the lock in use.

Run uv run --locked poe golden-update on the reference environment after an
intentional renderer or target change.
"""

import hashlib
import platform
import sys
from pathlib import Path
from typing import TypedDict

import matplotlib
import numpy as np
from matplotlib import ft2font
from PIL import __version__ as pillow_version

from synth_plot import Generator, SplitSpace
from synth_plot.spec import SEMANTICS_VERSION
from synth_plot.utils.serialization import pretty_json


class RenderReference(TypedDict):
    """Platform identifiers and hashes for the fixed renderer fixture.

    Attributes:
        platform: Operating system and machine architecture of the reference.
        renderer: Renderer version information required for replay.
        versions: Render semantics version and NumPy version.
        sample_id: Digest of the canonical resolved sample specification.
        image: Rendered RGB image, or member that stores it in an archive index.
        maps: Target arrays keyed by name.
    """

    platform: list[str]
    renderer: list[str]
    versions: tuple[int, str]
    sample_id: str
    image: str
    maps: dict[str, str]


def reference() -> RenderReference:
    """Render the fixed fixture and return its identity and target hashes.

    Returns:
        Renderer versions and hashes of the fixed fixture.
    """
    source = Generator("render-reference", space=SplitSpace(sizes=((192, 128),)))
    sample = source[0]
    sample_id = sample.metadata["sample_id"]
    assert isinstance(sample_id, str)
    return {
        "platform": [platform.system(), platform.machine()],
        "renderer": [
            matplotlib.__version__,
            ft2font.__freetype_version__,
            pillow_version,
        ],
        "versions": (SEMANTICS_VERSION, np.__version__),
        "sample_id": sample_id,
        "image": hashlib.sha256(sample.image.tobytes()).hexdigest(),
        "maps": {
            name: hashlib.sha256(array.tobytes()).hexdigest()
            for name, array in sorted(sample.maps.items())
        },
    }


if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes(pretty_json(reference()) + b"\n")
