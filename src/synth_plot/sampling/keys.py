"""Derive stable sample identities and independent random streams."""

import hashlib

import msgspec
import numpy as np
from numpy.random import Generator as Random

from ..serialization import legacy_json


def digest(value: object) -> str:
    payload = legacy_json(value, sort_keys=True, compact=True)
    return hashlib.blake2b(payload, digest_size=20, person=b"synth-plot-v1").hexdigest()


class SampleKey(msgspec.Struct, frozen=True):
    seed: str
    split: str
    index: int
    subset: str | None = None
    attempt: int = 0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.index, int)
            or isinstance(self.index, bool)
            or self.index < 0
        ):
            raise IndexError(self.index)

    def entropy(self, *path: str | int) -> str:
        if self.attempt:
            path = ("reservation", self.attempt, *path)
        payload = legacy_json((self.seed, self.split, self.subset, self.index, path))
        return hashlib.blake2b(
            payload, digest_size=16, person=b"synth-plot-node"
        ).hexdigest()

    def rng(self, *path: str | int) -> Random:
        return Random(np.random.PCG64DXSM(int(self.entropy(*path), 16)))
