"""Builders for driving services/episode_identity.py::EpisodeIdentityReconciler through run()."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from _fm_helpers import install_identity_mocks
from fused_memory.services.episode_identity import EpisodeIdentityReconciler, ReconcileStats

from fused_memory.services.write_journal import WriteJournal
from fused_memory.utils.referent_resolution import ReferentSet

#: Every backend method an identity pass awaits.
BACKEND_METHODS: tuple[str, ...] = (
    'bulk_remove_edges',
    'update_edge',
    'get_valid_edges_for_node',
    'find_entity_nodes_by_name_substring',
    'get_nodes_by_exact_name',
    'count_foreign_relationships',
    '_resolve_or_create_entity',
    'merge_entities',
    'rename_entity_node',
    'ensure_entity_node',
    'reassign_edge',
    'refresh_entity_summary',
    'delete_entity',
)


def quiet_graphiti() -> MagicMock:
    """A Graphiti double holding a real identity lock whose every read answers empty.

    On it each pass no-ops unless its own input shape triggers it, so a test
    overrides only the stubs it pins.
    """
    graphiti = MagicMock()
    install_identity_mocks(graphiti)
    graphiti.bulk_remove_edges = AsyncMock(return_value=0)
    graphiti.update_edge = AsyncMock(return_value=None)
    graphiti.get_valid_edges_for_node = AsyncMock(return_value=[])
    graphiti.find_entity_nodes_by_name_substring = AsyncMock(return_value=[])
    graphiti.get_nodes_by_exact_name = AsyncMock(return_value=[])
    graphiti.count_foreign_relationships = AsyncMock(return_value=0)
    graphiti.merge_entities = AsyncMock(return_value={})
    graphiti.rename_entity_node = AsyncMock(return_value={})
    graphiti.ensure_entity_node = AsyncMock()
    graphiti.reassign_edge = AsyncMock()
    graphiti.refresh_entity_summary = AsyncMock()
    graphiti.delete_entity = AsyncMock()
    return graphiti


def awaited_backend_methods(graphiti: MagicMock) -> list[str]:
    """The names in BACKEND_METHODS that *graphiti* has had awaited."""
    return [name for name in BACKEND_METHODS if getattr(graphiti, name).await_count]


def build_reconciler(
    graphiti: MagicMock,
    *,
    write_journal: Any = None,
    known_projects: Mapping[str, str] | None = None,
    taskmaster: Any = None,
    **kw: Any,
) -> EpisodeIdentityReconciler:
    """A reconciler over *graphiti*; the journal defaults to a spec'd AsyncMock, the projects to {}."""
    return EpisodeIdentityReconciler(
        graphiti=graphiti,
        write_journal=AsyncMock(spec=WriteJournal) if write_journal is None else write_journal,
        known_projects={} if known_projects is None else known_projects,
        taskmaster=taskmaster,
        **kw,
    )


async def run_locked(
    reconciler: EpisodeIdentityReconciler,
    graphiti: MagicMock,
    result: Any,
    *,
    group_id: str,
    referents: ReferentSet = (),
    ambiguous: ReferentSet | None = None,
    content: str = '',
    referent_source: str = 'derived',
) -> ReconcileStats:
    """Await ``reconciler.run`` inside ``graphiti.identity_lock(group_id)``, as the write path does."""
    async with graphiti.identity_lock(group_id, timeout=None):
        return await reconciler.run(
            result,
            group_id=group_id,
            referents=referents,
            ambiguous=ambiguous,
            content=content,
            referent_source=referent_source,
        )
