"""Run jobs in index order with bounded process submissions.

Use ordered_spawn when result order must match job order in both serial and
parallel runs.
"""

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context


def ordered_spawn[J, T](
    operation: Callable[[J], T], jobs: Iterable[J], workers: int
) -> Iterator[T]:
    """Yield results in input order. Use spawn when workers exceed one.

    Args:
        operation: Callable applied to each job.
        jobs: Ordered input records for the callable.
        workers: Number of worker processes. Use one for serial execution.

    Yields:
        The result of applying the operation to each job, in input order.

    Raises:
        ValueError: The worker count is less than one.
    """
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
