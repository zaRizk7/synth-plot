"""Calibrate difficulty on a frozen prefix of the training namespace."""

import json
import sys
from pathlib import Path

import numpy as np

from synth_plot import Generator
from synth_plot.complexity import components, score
from synth_plot.sampling import digest
from synth_plot.spec import SEMANTICS_VERSION


def main(output: Path) -> None:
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
        "prefix_hash": digest([spec.sample_id for spec in specs]),
        "cutoffs": np.quantile(scores, [0.2, 0.4, 0.6, 0.8]).tolist(),
    }
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
