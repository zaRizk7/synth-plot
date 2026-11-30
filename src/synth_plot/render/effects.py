"""Photometric changes that leave image coordinates fixed.

Use photometric for post-render blur, seeded channel noise, and optional JPEG
encoding.
"""

from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter

from ..sample.types import Array


def photometric(
    image: Array,
    *,
    blur: float = 0,
    noise: float = 0,
    noise_seed: int = 0,
    jpeg_quality: int | None = None,
) -> Array:
    """Apply blur, channel noise and JPEG encoding to the same pixel grid.

    Args:
        image: RGB pixel array with the origin at the top left.
        blur: Gaussian blur radius in pixels.
        noise: Channel noise standard deviation in 8-bit channel levels.
        noise_seed: Hexadecimal seed used for channel noise.
        jpeg_quality: Optional JPEG quality from 1 to 100.

    Returns:
        An RGB image on the input pixel grid.
    """
    if blur:
        image = np.asarray(
            Image.fromarray(image).filter(ImageFilter.GaussianBlur(blur))
        )
    if noise:
        rng = np.random.Generator(np.random.PCG64DXSM(noise_seed))
        image = np.clip(
            np.rint(image + rng.normal(0, noise, image.shape)), 0, 255
        ).astype(np.uint8)
    if jpeg_quality is not None:
        with BytesIO() as encoded:
            Image.fromarray(image).save(encoded, format="JPEG", quality=jpeg_quality)
            encoded.seek(0)
            with Image.open(encoded) as decoded:
                image = np.array(decoded.convert("RGB"))
    return image
