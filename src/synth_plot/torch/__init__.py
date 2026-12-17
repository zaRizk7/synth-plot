"""Optional PyTorch adapter. Import this module after installing the torch extra.

Call `Loading.loader`, or build_loader, for a Loader of one split in one call.
The parts stay public for custom loops. Collate pads Prepared charts of one
split into a Batch of the fields that the split loads, and a Chart or its
series can be selected from the batch. convert_boxes changes box layouts and
encodes box deltas against a reference box. EpochSampler orders the charts of an
epoch across replicas, and SizedBatchSampler batches them with their sizes.
"""

from importlib.util import find_spec

if find_spec("torch") is None:
    raise ImportError("Install synth-plot[torch] to use the PyTorch adapter")

from ..utils.boxes import convert_boxes as convert_boxes
from ..utils.types import BoxCoding as BoxCoding
from . import boxes as boxes
from .batch import Batch as Batch
from .batch import Chart as Chart
from .batch import SeriesView as SeriesView
from .collation import Collate as Collate
from .loader import Loader as Loader
from .loader import build_loader as build_loader
from .sampler import EpochSampler as EpochSampler
from .sampler import SizedBatchSampler as SizedBatchSampler
