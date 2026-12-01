"""Where a relative fused-memory data path is anchored: the checkout this package was imported from, never the process CWD (task 5462)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fused_memory.config.schema import FusedMemoryConfig


def holds_fused_memory_checkout(root: Path) -> bool:
    return (root / 'fused-memory' / 'pyproject.toml').is_file()


#: config -> fused_memory -> src -> fused-memory -> checkout; holds only for an editable install.
CHECKOUT_ROOT: Path = Path(__file__).resolve().parents[4]
#: Read once at import, so anchoring a path does no filesystem I/O (INV-8).
ANCHOR_HOLDS_CHECKOUT: bool = holds_fused_memory_checkout(CHECKOUT_ROOT)


def anchor_at_checkout(path: str) -> str:
    if os.path.isabs(path):
        return path
    if not ANCHOR_HOLDS_CHECKOUT:
        raise RuntimeError(
            f'cannot anchor relative data path {path!r}: {str(CHECKOUT_ROOT)!r} holds no '
            'fused-memory/ checkout (a non-editable install?); configure it as an absolute path'
        )
    return str(CHECKOUT_ROOT / path)


def resolve_data_dir(config: FusedMemoryConfig) -> Path:
    """The server's absolute reconciliation data dir: ``reconciliation.data_dir`` when reconciliation is configured, else ``<checkout>/data``.

    It holds the reconciliation-family stores: journal, ledger, event buffer,
    tickets, curator and report state, write journal, topic clusters and the
    markup residue spool.
    """
    return Path(anchor_at_checkout(config.reconciliation.data_dir if config.reconciliation else 'data'))
