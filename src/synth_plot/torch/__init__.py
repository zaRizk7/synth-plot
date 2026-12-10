"""Optional PyTorch adapter. Import this module after installing the torch extra.

Use Collate as the DataLoader collation function of Prepared charts. It pads
the charts of one split into a Batch of the fields that the split loads, and
select a Chart or its series from the batch. Use
EpochSampler for a deterministic epoch order across replicas.
"""

from importlib.util import find_spec

if find_spec("torch") is None:
    raise ImportError("Install synth-plot[torch] to use the PyTorch adapter")

from .collate import Batch as Batch
from .collate import Chart as Chart
from .collate import Collate as Collate
from .collate import SeriesView as SeriesView
from .sampler import EpochSampler as EpochSampler
