"""Derive stable sample identities and independent random streams.

Use a SampleKey with an ordered path to create a random stream specific to one
draw. The same address reproduces the same stream.
"""

import hashlib

import numpy as np
from msgspec import Struct
from numpy.random import Generator as Random

from ..serialization import legacy_json


def digest(value: object) -> str:
    """Return the stable digest of a JSON-compatible key.

    Args:
        value: JSON-compatible data to fingerprint.

    Returns:
        The stable digest of a JSON-compatible key.
    """
    payload = legacy_json(value, sort_keys=True, compact=True)
    return hashlib.blake2b(payload, digest_size=20, person=b"synth-plot-v1").hexdigest()


class SampleKey(Struct, frozen=True):
    """Seed and address for the independent random streams of one candidate.

    Attributes:
        seed: Root seed string for deterministic samples.
        split: Name of the sample split.
        index: Zero-based sample index within its split or reservation.
        subset: Named evaluation reservation, if one is selected.
        attempt: Retry number for a reserved sample.
    """

    seed: str
    split: str
    index: int
    subset: str | None = None
    attempt: int = 0

    def __post_init__(self) -> None:
        """Check that indexed sample coordinates are valid.

        Raises:
            IndexError: The index is not a nonnegative integer.
        """
        if (
            not isinstance(self.index, int)
            or isinstance(self.index, bool)
            or self.index < 0
        ):
            raise IndexError(self.index)

    def entropy(self, *path: str | int) -> str:
        """Return a stable hexadecimal seed for a named substream.

        Args:
            *path: Ordered names and indices that identify a random substream.

        Returns:
            A stable hexadecimal seed for a named substream.
        """
        if self.attempt:
            path = ("reservation", self.attempt, *path)
        payload = legacy_json((self.seed, self.split, self.subset, self.index, path))
        return hashlib.blake2b(
            payload, digest_size=16, person=b"synth-plot-node"
        ).hexdigest()

    def rng(self, *path: str | int) -> Random:
        """Return an independent random generator for a named substream.

        Args:
            *path: Ordered names and indices that identify a random substream.

        Returns:
            An independent random generator for a named substream.
        """
        return Random(np.random.PCG64DXSM(int(self.entropy(*path), 16)))
