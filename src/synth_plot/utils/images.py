"""Encode PNG files and decode RGB pixel arrays."""

from io import BytesIO

import numpy as np
from numpy.typing import NDArray
from PIL import Image


def encode_png(image: Image.Image) -> bytes:
    """Encode an image with Pillow's default PNG settings.

    Args:
        image: Image to encode.

    Returns:
        PNG file bytes.
    """
    with BytesIO() as stream:
        image.save(stream, format="PNG")
        return stream.getvalue()


def decode_rgb(payload: bytes) -> NDArray[np.uint8]:
    """Decode image bytes into a writable RGB array.

    Args:
        payload: Encoded image file.

    Returns:
        RGB pixels in row, column, and channel order.
    """
    with Image.open(BytesIO(payload)) as image:
        return np.array(image.convert("RGB"))
