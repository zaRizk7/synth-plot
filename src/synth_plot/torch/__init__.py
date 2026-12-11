"""Optional PyTorch adapter. Import this module after installing the torch extra."""

from importlib.util import find_spec

if find_spec("torch") is None:
    raise ImportError("Install synth-plot[torch] to use the PyTorch adapter")

from .batch import Batch as Batch
from .batch import Chart as Chart
from .batch import SeriesView as SeriesView
from .collation import Collate as Collate
from .loader import Loader as Loader
from .loader import build_loader as build_loader
from .sampler import EpochSampler as EpochSampler
from .sampler import SizedBatchSampler as SizedBatchSampler
