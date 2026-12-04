"""The entity types fused-memory hands graphiti, and that they reach graphiti's dedupe prompt.

What is pinned here is deterministic: the Task type's description reaches the
``dedupe_nodes.nodes`` prompt that decides whether an extracted task node is
merged into an existing one. What the LLM then decides is not asserted; that is
measured live after merge (ticket tkt_0RXPS3X6RA2NEE5XC0CCARS72H).

Groups (b) and (c) run the INSTALLED graphiti_core resolver, the same call
``Graphiti.add_episode`` makes, because the contract relied on lives there.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.nodes import EntityNode
from graphiti_core.prompts.prompt_helpers import to_prompt_json
from graphiti_core.search.search_config import SearchResults
from graphiti_core.utils.maintenance import node_operations
from graphiti_core.utils.ontology_utils.entity_types_utils import validate_entity_types
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.backends.graphiti_entity_types import TaskEntity, entity_types_for
from fused_memory.utils.canonical_labels import KIND_LABELS, Referent

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

TASK_LABEL = KIND_LABELS['task']
DEDUPE_PROMPT = 'dedupe_nodes.nodes'
CORPUS_REPORT = (
    Path(__file__).resolve().parents[2]
    / 'docs' / 'wrong-binding-edge-sweep-2026-08-27' / 'report.json'
)


class TestModuleContract:
    def test_no_referents_means_no_entity_types(self):
        assert entity_types_for(()) is None

    def test_a_local_task_referent_gets_the_task_type(self):
        assert entity_types_for((Referent(number='6164'),)) == {TASK_LABEL: TaskEntity}

    def test_a_foreign_task_referent_gets_the_task_type(self):
        foreign = Referent(number='605', project_id='reify')
        assert entity_types_for((foreign,)) == {TASK_LABEL: TaskEntity}

    def test_each_call_returns_a_fresh_dict(self):
        first = entity_types_for((Referent(number='1'),))
        assert first is not None
        first.clear()
        assert entity_types_for((Referent(number='1'),)) == {TASK_LABEL: TaskEntity}

    def test_graphiti_accepts_the_task_type(self):
        assert validate_entity_types({TASK_LABEL: TaskEntity})

    def test_task_type_has_no_fields_so_graphiti_spends_no_attribute_call_per_task_node(self):
        assert TaskEntity.model_fields == {}

    def test_task_type_carries_a_description(self):
        assert (TaskEntity.__doc__ or '').strip()


class _CapturingLLM:
    """Records each prompt graphiti sends and answers 'no duplicate' for id 0."""

    def __init__(self) -> None:
        self.calls: list[tuple[str | None, str]] = []

    async def generate_response(self, messages, response_model=None, prompt_name=None, **_kw) -> dict[str, Any]:
        self.calls.append((prompt_name, '\n'.join(message.content for message in messages)))
        return {'entity_resolutions': [{'id': 0, 'name': '', 'duplicate_name': ''}]}


@pytest.fixture
def no_graph_search(monkeypatch):
    async def _empty_search(**_kw) -> SearchResults:
        return SearchResults()

    monkeypatch.setattr(node_operations, 'search', _empty_search, raising=True)


def _rendered_description() -> str:
    return to_prompt_json(TaskEntity.__doc__)[1:-1]


async def _dedupe_prompt_for(
    extracted_name: str,
    candidate_name: str,
    *,
    group_id: str,
    entity_types: dict | None,
) -> list[tuple[str | None, str]]:
    llm = _CapturingLLM()
    await node_operations.resolve_extracted_nodes(
        GraphitiClients.model_construct(llm_client=llm),
        [EntityNode(name=extracted_name, group_id=group_id, labels=['Entity', TASK_LABEL])],
        entity_types=entity_types,
        existing_nodes_override=[EntityNode(name=candidate_name, group_id=group_id, labels=['Entity'])],
    )
    return llm.calls


class TestUpstreamReach:
    @pytest.mark.asyncio
    async def test_task_description_reaches_the_dedupe_prompt_for_the_specimen(self, no_graph_search):
        calls = await _dedupe_prompt_for(
            'Task 6164', 'Task 6165',
            group_id='dark_factory', entity_types=entity_types_for((Referent(number='6164'),)),
        )
        assert [name for name, _ in calls] == [DEDUPE_PROMPT]
        assert _rendered_description() in calls[0][1]

    @pytest.mark.asyncio
    async def test_control_without_entity_types_lacks_the_task_description(self, no_graph_search):
        calls = await _dedupe_prompt_for(
            'Task 6164', 'Task 6165', group_id='dark_factory', entity_types=None,
        )
        assert [name for name, _ in calls] == [DEDUPE_PROMPT]
        assert _rendered_description() not in calls[0][1]


def _corpus_pairs() -> list[tuple[str, str, str, str]]:
    findings = json.loads(CORPUS_REPORT.read_text())['findings']
    assert findings, f'{CORPUS_REPORT} carries no findings'
    pairs: list[tuple[str, str, str, str]] = []
    for finding in findings:
        assert finding['fact_referents'], f'finding {finding["edge_uuid"]} names no fact referent'
        for referent in finding['fact_referents']:
            pairs.append((finding['edge_uuid'], finding['graph'], referent, finding['node_name']))
    return pairs


class TestCorpusRegression:
    """Every wrong-binding pair task 4717 found is decided by the dedupe LLM, which sees the description."""

    @pytest.mark.asyncio
    async def test_every_corpus_pair_reaches_the_dedupe_prompt_with_the_task_description(self, no_graph_search):
        failures: list[str] = []
        for edge_uuid, graph, referent, node_name in _corpus_pairs():
            calls = await _dedupe_prompt_for(
                referent, node_name, group_id=graph, entity_types={TASK_LABEL: TaskEntity},
            )
            if [name for name, _ in calls] != [DEDUPE_PROMPT]:
                failures.append(f'{edge_uuid} ({referent!r} vs {node_name!r}): prompts {[n for n, _ in calls]}')
            elif _rendered_description() not in calls[0][1]:
                failures.append(f'{edge_uuid} ({referent!r} vs {node_name!r}): description absent')
        assert failures == []

    @pytest.mark.asyncio
    async def test_control_without_entity_types_never_carries_the_task_description(self, no_graph_search):
        carrying: list[str] = []
        for edge_uuid, graph, referent, node_name in _corpus_pairs():
            calls = await _dedupe_prompt_for(referent, node_name, group_id=graph, entity_types=None)
            if any(_rendered_description() in prompt for _, prompt in calls):
                carrying.append(f'{edge_uuid} ({referent!r} vs {node_name!r})')
        assert carrying == []
