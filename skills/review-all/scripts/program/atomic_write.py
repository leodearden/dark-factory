"""A run-home file replaced whole: staged beside it, then moved over it, so a reader never sees half of it."""
from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

MODE = 0o644


@contextlib.contextmanager
def replacing(path: Path, data: bytes) -> Iterator[None]:
    """*data* staged beside *path*, which it replaces when the block completes; a block that raises
    leaves *path* as it was and nothing staged."""
    handle, staged = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.')
    try:
        with os.fdopen(handle, 'wb') as out:
            out.write(data)
        os.chmod(staged, MODE)
        yield
        os.replace(staged, path)
    except BaseException:
        Path(staged).unlink(missing_ok=True)
        raise


def write(path: Path, data: bytes) -> None:
    """*path* replaced whole by *data*; its directory must exist."""
    with replacing(path, data):
        pass
