"""Write a standalone report with image-space annotation overlays.

Use inspect_samples to write a self-contained gallery of filtered samples with
native paths drawn over their images.
"""

import base64
from collections.abc import Iterable
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw

from ..sample.records import Sample
from ..utils.images import encode_png


def _gallery_card(sample: Sample) -> str:
    """Draw native path annotations and encode a standalone image card.

    Returns:
        HTML for the image and its caption.
    """
    metadata = sample.metadata
    image = Image.fromarray(sample.image).convert("RGB")
    overlay = ImageDraw.Draw(image)
    chart = metadata.get("anatomy")
    if (
        isinstance(chart, dict)
        and isinstance(bounds := chart.get("axes"), list)
        and len(bounds) == 4
    ):
        overlay.rectangle(
            tuple(float(str(value)) for value in bounds), outline="#00e0ff"
        )
    for instance in sample.instances:
        for start, stop in instance.edges:
            if instance.visible[start] and instance.visible[stop]:
                ends = [
                    tuple(float(value) for value in instance.path_image[index])
                    for index in (start, stop)
                ]
                overlay.line(ends, fill="#ff00bb", width=1)
    encoded = base64.b64encode(encode_png(image)).decode("ascii")
    label = escape(
        f"{metadata.get('split')} · {metadata.get('style')} · {metadata.get('index')}"
    )
    return f'<figure><img alt="{label}" src="data:image/png;base64,{encoded}"><figcaption>{label}</figcaption></figure>'


def inspect_samples(
    samples: Iterable[Sample],
    output: Path,
    *,
    limit: int = 12,
    style: str | None = None,
    split: str | None = None,
    difficulty: int | None = None,
    reason: str | None = None,
) -> int:
    """Write a compact gallery of charts with matching metadata.

    Args:
        samples: Samples in the order consumed by the operation.
        output: Path at which to write the result.
        limit: Maximum number of items to process. Where optional, omit for all
            items.
        style: Plot style name or filter.
        split: Name of the generation or evaluation split.
        difficulty: Filter on the calibrated difficulty level when supplied.
        reason: Rejection reason to include in the inspection filter when
            supplied.

    Returns:
        Number of matching samples written to the gallery.

    Raises:
        ValueError: The maximum gallery size is less than one.
    """
    if limit < 1:
        raise ValueError("Inspection limit must be positive")
    cards = []
    for sample in samples:
        metadata = sample.metadata
        if (style is not None and style != metadata.get("style")) or (
            split is not None and split != metadata.get("split")
        ):
            continue
        level = metadata.get("difficulty")
        if difficulty is not None and (
            not isinstance(level, dict) or level.get("level") != difficulty
        ):
            continue
        reasons = metadata.get("rejections")
        if reason is not None and (
            not isinstance(reasons, dict) or reason not in reasons
        ):
            continue
        cards.append(_gallery_card(sample))
        if len(cards) >= limit:
            break
    with output.open("x", encoding="utf-8") as stream:
        stream.write(
            '<!doctype html><meta charset="utf-8"><title>Synth-plot inspection</title>'
            "<style>body{font:16px system-ui;margin:2rem}main{display:grid;gap:1rem;"
            "grid-template-columns:repeat(auto-fit,minmax(240px,1fr))}figure{margin:0}img{max-width:100%}</style>"
            "<h1>Chart inspection</h1><main>" + "".join(cards) + "</main>"
        )
    return len(cards)
