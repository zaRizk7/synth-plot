"""Run jobs in index order with bounded process submissions."""

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context


def ordered_spawn[J, T](
    operation: Callable[[J], T], jobs: Iterable[J], workers: int
) -> Iterator[T]:
    """Yield results in input order. Use spawn when workers exceed one."""
    if type(workers) is not int or workers < 1:
        raise ValueError("Workers must be a positive integer")
    if workers == 1:
        yield from map(operation, jobs)
        return
    pending = iter(jobs)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        while batch := tuple(islice(pending, workers * 4)):
            yield from pool.map(operation, batch)
