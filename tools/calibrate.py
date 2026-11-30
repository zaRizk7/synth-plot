"""Calibrate difficulty on a frozen prefix of the training namespace.

Run this tool to write a candidate complexity reference for the existing
training prefix.
"""

from pathlib import Path

import numpy as np
import typer

from synth_plot import Generator
from synth_plot.sampling.complexity import components, score
from synth_plot.spec import SEMANTICS_VERSION
from synth_plot.utils.digest import identity_digest
from synth_plot.utils.serialization import pretty_json


def main(output: Path) -> None:
    """Write complexity cutoffs computed from the training sample pool.

    Args:
        output: Path at which to write the result.
    """
    seed = "difficulty-reference-v1"
    source = Generator(seed)
    specs = [source.spec(index) for index in range(256)]
    scores = np.array([score(components(spec)) for spec in specs])
    payload = {
        "version": 1,
        "semantics_version": SEMANTICS_VERSION,
        "seed": seed,
        "split": source.split,
        "count": len(specs),
        "config_hash": specs[0].config_hash,
        "prefix_hash": identity_digest([spec.sample_id for spec in specs]),
        "cutoffs": np.quantile(scores, [0.2, 0.4, 0.6, 0.8]).tolist(),
    }
    output.write_bytes(pretty_json(payload) + b"\n")


if __name__ == "__main__":
    typer.run(main)
