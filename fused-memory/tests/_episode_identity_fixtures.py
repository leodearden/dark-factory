"""Builders for driving services/episode_identity.py::EpisodeIdentityReconciler through run()."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from _fm_helpers import MockAddEpisodeResult, MockEdge, MockNode, install_identity_mocks

from fused_memory.services.episode_identity import EpisodeIdentityReconciler, ReconcileStats
from fused_memory.services.write_journal import WriteJournal
from fused_memory.utils.canonical_labels import Referent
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
    graphiti.add_episode = AsyncMock(return_value=None)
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


#: The GraphitiBackend writes a referent repair would await. The edge dedup's
#: bulk_remove_edges and the emptied-node cleanup's delete_entity also mutate
#: the graph inside run(), but are not repairs, so they are left out.
REPAIR_WRITE_PRIMITIVES: tuple[str, ...] = (
    'merge_entities',
    'rename_entity_node',
    'update_edge',
    'reassign_edge',
    'ensure_entity_node',
    'refresh_entity_summary',
    'add_episode',
)


def assert_never_repaired(graphiti: MagicMock) -> None:
    """No repair write of *graphiti* was awaited."""
    for name in REPAIR_WRITE_PRIMITIVES:
        getattr(graphiti, name).assert_not_awaited()


def edge(uuid: str = 'e1', *, fact: str = '', source: str = 'n-src', target: str = 'n-tgt') -> MockEdge:
    return MockEdge(fact=fact, uuid=uuid, source_node_uuid=source, target_node_uuid=target)


def episode_result(edges, nodes, *, episode_uuid: str | None = None) -> MockAddEpisodeResult:
    """An add_episode result carrying *edges* and *nodes* on ``.edges`` only.

    ``entity_edges`` is emptied so a test can tell which attribute was read.
    """
    result = MockAddEpisodeResult(edges=list(edges), nodes=list(nodes))
    result.entity_edges = []
    if episode_uuid is not None:
        result.episode = SimpleNamespace(uuid=episode_uuid)
    return result


@dataclass(frozen=True)
class EpisodeShape:
    """Edges and nodes that make the verification pass record known findings, and the referents they need."""

    edges: tuple[MockEdge, ...]
    nodes: tuple[MockNode, ...]
    referents: tuple[Referent, ...]


def task_node(number: str, *, project_id: str = '') -> MockNode:
    """The node 'Task N' (or 'project:N') with uuid 'n-N' (or 'n-project-N')."""
    if project_id:
        return MockNode(name=f'{project_id}:{number}', uuid=f'n-{project_id}-{number}')
    return MockNode(name=f'Task {number}', uuid=f'n-{number}')


def _subject_node(edge_uuid: str) -> MockNode:
    return MockNode(name=f'deploy pipeline {edge_uuid}', uuid=f'n-x-{edge_uuid}')


def misattached_task_edge(
    edge_uuid: str = 'e1',
    *,
    which_end: str = 'source',
    landed: str = '3129',
    intended: str | Referent = '3127',
    fact: str = 'the deploy pipeline was retried',
) -> EpisodeShape:
    """One edge whose *which_end* sits on 'Task <landed>' while the write declares only *intended*.

    Verification records one resolvable set-membership finding on that end
    whose target is *intended*. With the default *fact*, which cites no task,
    the target comes from the whole declared set.
    """
    target = intended if isinstance(intended, Referent) else Referent(number=intended)
    landed_node = task_node(landed)
    other = _subject_node(edge_uuid)
    source, tgt = (landed_node, other) if which_end == 'source' else (other, landed_node)
    return EpisodeShape(
        edges=(edge(edge_uuid, fact=fact, source=source.uuid, target=tgt.uuid),),
        nodes=(landed_node, other),
        referents=(target,),
    )


def correctly_attached_edge(edge_uuid: str = 'e1', *, task: str = '3127') -> EpisodeShape:
    """One edge on 'Task <task>' with *task* declared: verification checks an endpoint and finds nothing."""
    task_end = task_node(task)
    other = _subject_node(edge_uuid)
    return EpisodeShape(
        edges=(edge(edge_uuid, fact='the deploy pipeline was retried',
                    source=task_end.uuid, target=other.uuid),),
        nodes=(task_end, other),
        referents=(Referent(number=task),),
    )


def misattached_pairing_edge(
    edge_uuid: str = 'e1', *, landed: str = '3074', cited: str = '3075',
) -> EpisodeShape:
    """Both tasks declared, and the fact names *cited* while the edge sits on *landed*.

    Verification records one resolvable per-edge-pairing finding whose target
    is *cited*, a target the fact itself cites.
    """
    landed_node = task_node(landed)
    other = _subject_node(edge_uuid)
    return EpisodeShape(
        edges=(edge(edge_uuid, fact=f'Task {cited} blocks the merge lane',
                    source=landed_node.uuid, target=other.uuid),),
        nodes=(landed_node, other),
        referents=(Referent(number=landed), Referent(number=cited)),
    )


def unary_fact_on_the_other_end(
    edge_uuid: str = 'e1', *, named: str = '2519', landed: str = '2520',
) -> EpisodeShape:
    """An edge from 'Task <named>' to 'Task <landed>' whose fact names only *named*.

    Verification records one UNRESOLVABLE set-membership finding on the target
    end: the only candidate is the edge's other endpoint.
    """
    named_node, landed_node = task_node(named), task_node(landed)
    return EpisodeShape(
        edges=(edge(edge_uuid, fact=f'Task {named} was completed',
                    source=named_node.uuid, target=landed_node.uuid),),
        nodes=(named_node, landed_node),
        referents=(Referent(number=named),),
    )


def both_ends_misattached(
    edge_uuid: str = 'e1', *, source: str = '2520', target: str = '2521', intended: str = '2519',
) -> EpisodeShape:
    """An edge between two undeclared tasks while the write declares only *intended*.

    Verification records a resolvable set-membership finding on BOTH ends,
    each targeting *intended*: the degenerate shape. *source* equal to
    *target* makes the edge a self-loop on one node.
    """
    source_node, target_node = task_node(source), task_node(target)
    nodes = (source_node,) if source == target else (source_node, target_node)
    return EpisodeShape(
        edges=(edge(edge_uuid, fact='the deploy pipeline was retried',
                    source=source_node.uuid, target=target_node.uuid),),
        nodes=nodes,
        referents=(Referent(number=intended),),
    )


#: The live junk referent: a host:port the derivation read as a qualified task.
JUNK_REFERENT = Referent(number='6379', project_id='redis')


def junk_fallback_edge(
    edge_uuid: str = 'e1', *, landed: str = '1251', declared: Referent = JUNK_REFERENT,
) -> EpisodeShape:
    """A paraphrased fact citing no task on 'Task <landed>', with only *declared* declared.

    Verification nominates *declared* from the whole-set fallback.
    """
    return misattached_task_edge(
        edge_uuid, landed=landed, intended=declared,
        fact='The deploy pipeline was retried.',
    )


def one_episode(
    *shapes: EpisodeShape, episode_uuid: str | None = None,
) -> tuple[MockAddEpisodeResult, ReferentSet]:
    """One add_episode result carrying every shape, and the union of their referents."""
    nodes: dict[str, MockNode] = {}
    referents: dict[Referent, None] = {}
    edges: list[MockEdge] = []
    for shape in shapes:
        edges.extend(shape.edges)
        for node in shape.nodes:
            nodes.setdefault(node.uuid, node)
        for referent in shape.referents:
            referents[referent] = None
    return (
        episode_result(edges, nodes.values(), episode_uuid=episode_uuid),
        tuple(referents),
    )


def task_nodes_exist(*numbers: str) -> AsyncMock:
    """A ``get_nodes_by_exact_name`` answering one row for 'Task N' of each *number*, else none."""
    known = {f'Task {number}': f'n-{number}' for number in numbers}

    async def lookup(name: str, *, group_id: str) -> list[dict[str, str]]:
        return [{'uuid': known[name]}] if name in known else []

    return AsyncMock(side_effect=lookup)
