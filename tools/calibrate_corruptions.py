"""Measure corruption severity against a fixed training prefix.

Run with the metrics extra and write the generated report under
reports/calibration.
"""

from pathlib import Path

import numpy as np
import typer

from synth_plot import Generator, Profile, SplitSpace
from synth_plot.eval import similarity
from synth_plot.utils.serialization import pretty_json
from synth_plot.views import Step, catalogue, view_pair


def main(output: Path) -> None:
    """Write the measured corruption calibration report.

    Args:
        output: Path at which to write the result.
    """
    settings = catalogue()
    seed = "corruption-training-calibration"
    profile = Profile(targets=())
    generator = Generator(seed, space=SplitSpace(sizes=((192, 128),)), profile=profile)
    samples = [generator[index] for index in range(12)]
    medians = {}
    for name in settings.family:
        medians[name] = [
            float(
                np.median(
                    [
                        similarity(
                            sample,
                            view_pair(sample, (Step(name, level),), profile=profile)[1],
                        )
                        for sample in samples
                    ]
                )
            )
            for level in range(1, 6)
        ]
    result = {
        "version": settings.version,
        "seed": seed,
        "count": len(samples),
        "size": [192, 128],
        "sample_ids": [sample.metadata["sample_id"] for sample in samples],
        "median_ssim": medians,
    }
    output.write_bytes(pretty_json(result) + b"\n")


if __name__ == "__main__":
    typer.run(main)
