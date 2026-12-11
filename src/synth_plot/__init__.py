"""Synthetic scientific line plots and spatial training annotations.

Use Generator for online charts or Dataset for unified online and archive
access. Import the optional PyTorch adapter from synth_plot.torch.
"""

from importlib.metadata import version

from .config.loader import load_config
from .config.settings import Choice, Holdout, SplitSpace
from .dataset import SCHEMA, Dataset, Generator
from .loading.definition import Loading
from .sample.coordinates import AxisScale, Coordinates
from .sample.records import Instance, Profile, Sample
from .spec.records import SampleSpec
from .spec.replay import make_sample
from .spec.resolution import resolve_sample
from .storage.archive import audit_splits
from .storage.bundles import write_dataset

__version__ = version("synth-plot")

__all__ = [
    "SCHEMA",
    "AxisScale",
    "Choice",
    "Coordinates",
    "Dataset",
    "Generator",
    "Holdout",
    "Instance",
    "Loading",
    "Profile",
    "Sample",
    "SampleSpec",
    "SplitSpace",
    "audit_splits",
    "load_config",
    "make_sample",
    "resolve_sample",
    "write_dataset",
]
