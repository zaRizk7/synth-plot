"""Copy or download verified dataset release files."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPSConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol
from urllib.parse import quote, urlsplit

from ..utils.digest import file_sha256
from .records import ReleaseKey
from .verify import _checksums, verify_release


class _Readable(Protocol):
    """Common read interface for local files and HTTPS responses."""

    def read(self, size: int = -1, /) -> bytes:
        """Return up to size bytes, or read to the end when size is negative."""
        ...


@contextmanager
def _release_file(source: str, name: str) -> Iterator[_Readable]:
    """Open a local or HTTPS release file for streaming.

    Args:
        source: Local release directory or HTTPS release URL.
        name: Safe path to a member relative to the release root.

    Yields:
        An open binary reader for one release file.

    Raises:
        OSError: The remote response length does not match the expected file
            size.
        ValueError: The member path is unsafe or the source is neither local nor
            HTTPS.
    """
    folder = Path(source)
    if folder.is_dir():
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"Unsafe release path {name!r}")
        with path.open("rb") as stream:
            yield stream
        return
    url = urlsplit(source)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username
        or url.query
        or url.fragment
    ):
        raise ValueError("Use a local directory or an HTTPS release directory")
    connection = HTTPSConnection(url.hostname, url.port, timeout=60)
    try:
        endpoint = f"{url.path.rstrip('/')}/{quote(name)}"
        connection.request("GET", endpoint)
        with connection.getresponse() as response:
            if response.status != 200:
                raise OSError(
                    f"Release download failed for {name} with HTTP {response.status}"
                )
            yield response
    finally:
        connection.close()


def fetch_release(source: str, output: Path) -> ReleaseKey:
    """Download or copy files, then publish the verified directory locally.

    Args:
        source: Local release directory or HTTPS release URL.
        output: Path at which to write the result.

    Returns:
        The verified key for the copied release.

    Raises:
        FileExistsError: The output directory already exists.
        ValueError: The source or its checksums fail validation.
    """
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(
        prefix=".synth-plot-fetch-", dir=output.parent
    ) as temporary:
        root = Path(temporary)
        with _release_file(source, "SHA256SUMS") as stream:
            raw = stream.read(16 * 1024 * 1024 + 1)
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("Release checksum list is too large")
        for name, expected in _checksums(raw.decode("utf-8")).items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with _release_file(source, name) as stream, path.open("xb") as target:
                shutil.copyfileobj(stream, target)
            if file_sha256(path) != expected:
                raise ValueError(f"Checksum mismatch for {name}")
        (root / "SHA256SUMS").write_bytes(raw)
        key = verify_release(root)
        root.rename(output)
    return key
