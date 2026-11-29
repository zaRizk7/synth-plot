"""Synthetic scientific line plots and spatial training annotations."""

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
from .storage import audit_splits, write_dataset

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
    "SplitSpace",
    "audit_splits",
    "write_dataset",
]


def __getattr__(name: str) -> object:
    if name in ("Batch", "TorchDataset", "collate") and find_spec("torch") is not None:
        from . import torch

        return getattr(torch, name)
    raise AttributeError(name)
