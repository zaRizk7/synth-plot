"""Build the fixed render and target reference for the lock in use."""

import hashlib
import json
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


class RenderReference(TypedDict):
    platform: list[str]
    renderer: list[str]
    versions: tuple[int, str]
    sample_id: str
    image: str
    maps: dict[str, str]


def reference() -> RenderReference:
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
    Path(sys.argv[1]).write_text(
        json.dumps(reference(), indent=2) + "\n", encoding="utf-8"
    )
