"""Array and annotation value types shared by the sample pipeline."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

type Array = NDArray[Any]
type Points = NDArray[np.float64]
type JSON = None | bool | int | float | str | list[JSON] | dict[str, JSON]
type Tier = Literal["observable", "derived", "ambiguous", "privileged"]
