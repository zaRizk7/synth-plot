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
from msgspec.structs import replace
from PIL import __version__ as pillow_version

from synth_plot import Generator, SplitSpace
from synth_plot.spec import SEMANTICS_VERSION
from synth_plot.utils.serialization import pretty_json

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE_FILES = {
    ("Darwin", "arm64"): FIXTURES / "render-reference.json",
    ("Linux", "x86_64"): FIXTURES / "render-reference-linux-x86_64.json",
}


def reference_path() -> Path | None:
    """Find the checked render reference for this platform.

    Returns:
        The reference path, or None for a platform without a fixture.
    """
    return REFERENCE_FILES.get((platform.system(), platform.machine()))


class RenderReference(TypedDict):
    """Platform identifiers and hashes for the fixed renderer fixture.

    Attributes:
        platform: Operating system and machine architecture of the reference.
        renderer: Renderer version information required for replay.
        versions: Render semantics version and NumPy version.
        sample_id: Digest in the schema 0.8 reference encoding.
        image: Rendered RGB image, or member that stores it in an archive index.
        maps: Target arrays keyed by name.
    """

    platform: list[str]
    renderer: list[str]
    versions: tuple[str, str]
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
    sample_id = replace(source.spec(0), schema_version="0.8").sample_id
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
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else reference_path()
    if output is None:
        raise SystemExit(
            "This platform has no tracked render reference. Supply an output path."
        )
    output.write_bytes(pretty_json(reference()) + b"\n")
