"""Where link-heal's operator scripts find their config, ledger directory, project root
and census in production.

Every script that writes through link-heal's run lock takes the lock in
:func:`config_ledger_dir`, so two such scripts exclude each other only while
both derive that directory from here.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

from fused_memory.backends.mem0_client import Mem0Backend
from fused_memory.config.schema import FusedMemoryConfig, TaskmasterConfig
from fused_memory.maintenance._utils import override_config_path
from fused_memory.maintenance.link_heal_store import LinkCensus, QdrantLinkCensus


def load_config(config_path: str | None) -> FusedMemoryConfig:
    """The config as its file reads now; ``$CONFIG_PATH`` when *config_path* is None."""
    with override_config_path(config_path):
        return FusedMemoryConfig()


def config_ledger_dir(config: FusedMemoryConfig) -> Path:
    """The directory link-heal's ledgers and run lock live in."""
    return Path(config.reconciliation.data_dir).resolve()


def home_project_root(config: FusedMemoryConfig) -> Path:
    """The fused-memory server's own project root, absolute."""
    taskmaster = config.taskmaster or TaskmasterConfig()
    return Path(taskmaster.project_root).expanduser().resolve()


@contextlib.asynccontextmanager
async def qdrant_census(config: FusedMemoryConfig) -> AsyncIterator[LinkCensus]:
    """The linked-record census over the configured Qdrant, closed on exit."""
    backend = Mem0Backend(config)
    try:
        yield QdrantLinkCensus(backend, config.mem0.collection_prefix)
    finally:
        await backend.close()


def utc_now() -> datetime:
    return datetime.now(UTC)
