"""Check installed CLI and API replay parity in a temporary working directory."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

REPLAY = """
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import synth_plot
from synth_plot import Dataset
from synth_plot.config import load_config
from synth_plot.sample.fingerprints import annotation_digest

print(f"Python {sys.version.split()[0]}, synth-plot {version('synth-plot')}", flush=True)
assert Path(synth_plot.__file__).is_relative_to(sys.prefix), synth_plot.__file__
expected = int(sys.argv[1])
archive = Dataset.offline("samples")
assert len(archive) == expected, f"Expected {expected} samples, found {len(archive)}"
source = load_config(settings=tuple(sys.argv[2:])).generator(seed="skill-smoke")
for index in range(len(archive)):
    online, offline = source[index], archive[index]
    assert online.metadata["sample_id"] == offline.metadata["sample_id"]
    np.testing.assert_array_equal(online.image, offline.image)
    assert annotation_digest(online) == annotation_digest(offline)
print(f"IDs, pixels, and annotations match for {len(archive)} samples")
"""


def main() -> None:
    """Generate a spec archive with the installed CLI and check its replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("cli", type=Path)
    parser.add_argument("--expected-count", type=int, default=2)
    args = parser.parse_args()
    settings = ("space.sizes=[[192,128]]", "space.quality=[]")
    with TemporaryDirectory() as directory:
        python = args.python.absolute()
        scripts = subprocess.check_output(
            [
                python,
                "-I",
                "-c",
                'import sysconfig; print(sysconfig.get_path("scripts"))',
            ],
            cwd=directory,
            text=True,
        ).strip()
        expected_cli = Path(scripts) / (
            "synth-plot.exe" if os.name == "nt" else "synth-plot"
        )
        if args.cli.absolute().resolve() != expected_cli.resolve():
            parser.error(
                "CLI must be the entry point from the supplied Python environment"
            )
        cli_env = {
            name: value
            for name, value in os.environ.items()
            if not name.upper().startswith("PYTHON")
        }
        cli_env.update(PYTHONNOUSERSITE="1", PYTHONSAFEPATH="1")
        subprocess.run(
            [args.cli.absolute(), "--help"], cwd=directory, env=cli_env, check=True
        )
        subprocess.run(
            [
                args.cli.absolute(),
                "generate",
                "samples",
                "--seed",
                "skill-smoke",
                "--count",
                "2",
                "--format",
                "spec",
                "--set",
                settings[0],
                "--set",
                settings[1],
            ],
            cwd=directory,
            env=cli_env,
            check=True,
        )
        subprocess.run(
            [
                python,
                "-I",
                "-c",
                REPLAY,
                str(args.expected_count),
                *settings,
            ],
            cwd=directory,
            check=True,
        )


if __name__ == "__main__":
    main()
