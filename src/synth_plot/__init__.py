"""Synthetic scientific line plots and spatial training annotations.

Use Generator for online charts or Dataset for unified online and archive
access. Import the optional adapters only when PyTorch is available.
"""

from importlib.metadata import version
from importlib.util import find_spec

from .dataset import SCHEMA, Dataset, Generator
from .model import (
    AxisScale,
    Choice,
    Coordinates,
    Holdout,
    Instance,
    Profile,
    Sample,
    SplitSpace,
)
from .spec import SampleSpec, make_sample, resolve_sample
from .storage import audit_splits, write_dataset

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
    "Profile",
    "Sample",
    "SampleSpec",
    "SplitSpace",
    "audit_splits",
    "make_sample",
    "resolve_sample",
    "write_dataset",
]


def __getattr__(name: str) -> object:
    """Load the optional PyTorch API when a public name is first accessed.

    Args:
        name: Public attribute requested from the package.

    Returns:
        The requested PyTorch class or collation function.

    Raises:
        AttributeError: The name is unavailable, including optional names when
            PyTorch is absent.
    """
    if name in ("Batch", "TorchDataset", "collate") and find_spec("torch") is not None:
        from . import torch

        return getattr(torch, name)
    raise AttributeError(name)
