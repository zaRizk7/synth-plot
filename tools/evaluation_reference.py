"""Build the fixed training feature prefix for evaluation distances.

Run this tool to regenerate the fixed comparison rows from the training specs
and write them to an explicit path.
"""

import sys
from pathlib import Path

from msgspec.json import encode as encode_json
from msgspec.json import format as format_json

from synth_plot.config import load_config
from synth_plot.split.reference import TrainingReference, reference_row


def main(output: Path) -> None:
    """Write the frozen training comparison rows to a JSON file.

    Args:
        output: Path at which to write the result.
    """
    seed = "evaluation-training-reference-v1"
    source = load_config(settings=(f"seed={seed}",)).generator(subset="train/id")
    specs = [source.spec(index) for index in range(64)]
    reference = TrainingReference(
        1,
        seed,
        tuple(spec.sample_id for spec in specs),
        tuple(reference_row(spec) for spec in specs),
    )
    output.write_bytes(format_json(encode_json(reference), indent=2) + b"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
