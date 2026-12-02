"""The directory fused-memory keeps its own data files in, outside any store's config."""

from __future__ import annotations

import os
from pathlib import Path

DATA_DIR_ENV = 'DARK_FACTORY_DATA_DIR'


def dark_factory_data_dir() -> Path:
    """``$DARK_FACTORY_DATA_DIR``, else ``data`` relative to the process CWD.

    The shared systemd server runs from the repo root, so its default is the repo's ``data/``.
    """
    return Path(os.getenv(DATA_DIR_ENV, 'data'))
