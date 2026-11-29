"""Synthetic scientific line plots and spatial training annotations."""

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
    if name in ("Batch", "TorchDataset", "collate") and find_spec("torch") is not None:
        from . import torch

        return getattr(torch, name)
    raise AttributeError(name)
