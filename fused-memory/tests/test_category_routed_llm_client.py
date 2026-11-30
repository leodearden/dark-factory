"""CategoryRoutedLLMClient: which client a graphiti call lands on (task 9943).

The router is driven through its public surface with three recording
clients; nothing inside it is mocked. TestGraphitisOwnExtractionRidesTheRoute
drives graphiti_core's real extract_nodes, extract_edges and
extract_attributes_from_nodes through it, so a graphiti-core upgrade that
renames their prompts goes red here.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from _recording_llm_client import DECISIONS_PROMPTS, LUNA_PROMPTS, RecordingLLMClient
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.graphiti_types import GraphitiClients
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode
from graphiti_core.prompts.extract_edges import ExtractedEdges
from graphiti_core.prompts.extract_nodes import ExtractedEntities, SummarizedEntities
from graphiti_core.prompts.models import Message
from graphiti_core.tracer import NoOpTracer
from graphiti_core.utils.maintenance.edge_operations import extract_edges
from graphiti_core.utils.maintenance.node_operations import (
    extract_attributes_from_nodes,
    extract_nodes,
)
from pydantic import BaseModel

from fused_memory.backends.llm_clients import (
    CategoryRoutedLLMClient,
    PromptRoute,
    extraction_category_scope,
    wrapped_llm_clients,
)
from fused_memory.models.enums import MemoryCategory

_EXTRACTION = (
    'extract_nodes.extract_message',
    'extract_nodes.extract_text',
    'extract_nodes.extract_json',
    'extract_edges.edge',
)

_NOT_EXTRACTION = (
    'dedupe_edges.resolve_edge',
    'dedupe_nodes.nodes',
    'extract_nodes.extract_summaries_batch',
    'extract_nodes.extract_attributes',
    'extract_edges.extract_attributes',
    None,
)

_LUNA_LEAVES_ON_THE_DEFAULT = (
    'extract_nodes.extract_message',
    'extract_nodes.extract_json',
    'dedupe_edges.resolve_edge',
    'dedupe_nodes.nodes',
    'extract_nodes.extract_attributes',
    'extract_edges.extract_attributes',
    None,
)


class _Answer(BaseModel):
    name: str


@pytest.fixture
def default() -> RecordingLLMClient:
    return RecordingLLMClient('default')


@pytest.fixture
def route() -> RecordingLLMClient:
    return RecordingLLMClient('route')


@pytest.fixture
def luna() -> RecordingLLMClient:
    return RecordingLLMClient('luna')


@pytest.fixture
def router(
    default: RecordingLLMClient, route: RecordingLLMClient, luna: RecordingLLMClient,
) -> CategoryRoutedLLMClient:
    return CategoryRoutedLLMClient(default, {
        MemoryCategory.decisions_and_rationale: PromptRoute(route, DECISIONS_PROMPTS),
        MemoryCategory.entities_and_relations: PromptRoute(luna, LUNA_PROMPTS),
    })


async def _answered_by(router: CategoryRoutedLLMClient, prompt_name: str | None) -> str:
    result = await router.generate_response(
        [Message(role='user', content='x')], prompt_name=prompt_name,
    )
    return result['client']


class TestAScopedExtractionPromptRidesItsCategorysRoute:
    @pytest.mark.asyncio
    @pytest.mark.parametrize('prompt_name', _EXTRACTION)
    async def test_an_extraction_prompt_reaches_the_route(
        self, router: CategoryRoutedLLMClient, route: RecordingLLMClient, prompt_name: str,
    ) -> None:
        messages = [Message(role='user', content='the record')]
        with extraction_category_scope(MemoryCategory.decisions_and_rationale):
            result = await router.generate_response(
                messages, response_model=_Answer, max_tokens=123, group_id='g1', prompt_name=prompt_name,
            )

        assert result == {'client': 'route'}
        assert route.calls == [{
            'messages': messages, 'response_model': _Answer, 'max_tokens': 123,
            'model_size': ModelSize.medium, 'group_id': 'g1', 'prompt_name': prompt_name,
        }]

    @pytest.mark.asyncio
    @pytest.mark.parametrize('prompt_name', _NOT_EXTRACTION)
    async def test_any_other_prompt_stays_on_the_default(
        self, router: CategoryRoutedLLMClient, prompt_name: str | None,
    ) -> None:
        with extraction_category_scope(MemoryCategory.decisions_and_rationale):
            assert await _answered_by(router, prompt_name) == 'default'


class TestARouteCarriesOnlyTheNamedPrompts:
    @pytest.mark.asyncio
    @pytest.mark.parametrize('prompt_name', sorted(LUNA_PROMPTS))
    async def test_a_named_prompt_reaches_its_route(
        self, router: CategoryRoutedLLMClient, luna: RecordingLLMClient, prompt_name: str,
    ) -> None:
        messages = [Message(role='user', content='the record')]
        with extraction_category_scope(MemoryCategory.entities_and_relations):
            result = await router.generate_response(
                messages, response_model=_Answer, max_tokens=123, model_size=ModelSize.small,
                group_id='g1', prompt_name=prompt_name,
            )

        assert result == {'client': 'luna'}
        assert luna.calls == [{
            'messages': messages, 'response_model': _Answer, 'max_tokens': 123,
            'model_size': ModelSize.small, 'group_id': 'g1', 'prompt_name': prompt_name,
        }]

    @pytest.mark.asyncio
    @pytest.mark.parametrize('prompt_name', _LUNA_LEAVES_ON_THE_DEFAULT)
    async def test_a_prompt_it_does_not_name_stays_on_the_default(
        self, router: CategoryRoutedLLMClient, luna: RecordingLLMClient, prompt_name: str | None,
    ) -> None:
        with extraction_category_scope(MemoryCategory.entities_and_relations):
            assert await _answered_by(router, prompt_name) == 'default'

        assert luna.calls == []

    def test_a_route_naming_no_prompt_is_refused(self, route: RecordingLLMClient) -> None:
        with pytest.raises(ValueError):
            PromptRoute(route, frozenset())


class TestAnUnroutedCategoryStaysOnTheDefault:
    @pytest.mark.asyncio
    async def test_outside_any_scope(self, router: CategoryRoutedLLMClient) -> None:
        assert await _answered_by(router, 'extract_edges.edge') == 'default'

    @pytest.mark.asyncio
    @pytest.mark.parametrize('category', [MemoryCategory.temporal_facts, None])
    async def test_inside_a_scope_without_a_route(
        self, router: CategoryRoutedLLMClient, category: MemoryCategory | None,
    ) -> None:
        with extraction_category_scope(category):
            assert await _answered_by(router, 'extract_edges.edge') == 'default'


class TestTheScope:
    @pytest.mark.asyncio
    async def test_it_crosses_task_creation(self, router: CategoryRoutedLLMClient) -> None:
        with extraction_category_scope(MemoryCategory.decisions_and_rationale):
            answers = await asyncio.gather(
                _answered_by(router, 'extract_nodes.extract_text'),
                _answered_by(router, 'extract_edges.edge'),
            )

        assert answers == ['route', 'route']

    @pytest.mark.asyncio
    async def test_it_is_cleared_on_exit_and_nested_scopes_restore_the_outer(
        self, router: CategoryRoutedLLMClient,
    ) -> None:
        with extraction_category_scope(MemoryCategory.decisions_and_rationale):
            with extraction_category_scope(MemoryCategory.entities_and_relations):
                assert await _answered_by(router, 'extract_edges.edge') == 'luna'
            assert await _answered_by(router, 'extract_edges.edge') == 'route'

        assert await _answered_by(router, 'extract_edges.edge') == 'default'


class TestTheRoutersSurface:
    def test_set_tracer_reaches_every_inner_client(
        self, router: CategoryRoutedLLMClient, default: RecordingLLMClient,
        route: RecordingLLMClient, luna: RecordingLLMClient,
    ) -> None:
        tracer = NoOpTracer()

        router.set_tracer(tracer)

        assert default.tracers == [tracer]
        assert route.tracers == [tracer]
        assert luna.tracers == [tracer]

    def test_wrapped_clients_are_the_default_then_its_routes(
        self, router: CategoryRoutedLLMClient, default: RecordingLLMClient,
        route: RecordingLLMClient, luna: RecordingLLMClient,
    ) -> None:
        assert wrapped_llm_clients(router) == (default, route, luna)
        assert wrapped_llm_clients(default) == (default,)

    def test_it_presents_the_defaults_model_and_tracker(
        self, router: CategoryRoutedLLMClient, default: RecordingLLMClient,
    ) -> None:
        assert router.model == default.model
        assert router.token_tracker is default.token_tracker


_EXTRACTION_ANSWERS: dict[type[BaseModel], dict[str, Any]] = {
    ExtractedEntities: {'extracted_entities': [
        {'name': 'Alpha', 'entity_type_id': 0}, {'name': 'Beta', 'entity_type_id': 0},
    ]},
    ExtractedEdges: {'edges': [
        {'source_entity_name': 'Alpha', 'target_entity_name': 'Beta', 'relation_type': 'ADOPTS',
         'fact': 'Alpha adopts Beta'},
    ]},
}


def _episode(source: EpisodeType) -> EpisodicNode:
    at = datetime(2026, 11, 27, tzinfo=UTC)
    return EpisodicNode(
        name='ep', group_id='g', labels=[], source=source, content='Ruling: Alpha adopts Beta.',
        source_description='add_memory:decisions_and_rationale', created_at=at, valid_at=at,
    )


class TestGraphitisOwnExtractionRidesTheRoute:
    @pytest.mark.asyncio
    @pytest.mark.parametrize('source', [EpisodeType.message, EpisodeType.text, EpisodeType.json])
    async def test_both_stages_reach_the_route_and_none_the_default(self, source: EpisodeType) -> None:
        default, route = RecordingLLMClient('default'), RecordingLLMClient('route', _EXTRACTION_ANSWERS)
        router = CategoryRoutedLLMClient(default, {
            MemoryCategory.decisions_and_rationale: PromptRoute(route, DECISIONS_PROMPTS),
        })
        clients = GraphitiClients.model_construct(llm_client=router)
        episode = _episode(source)

        with extraction_category_scope(MemoryCategory.decisions_and_rationale):
            nodes = await extract_nodes(clients, episode, [], entity_types=None)
            edges = await extract_edges(clients, episode, nodes, [], {('Entity', 'Entity'): []}, group_id='g')

        assert route.response_models == [ExtractedEntities, ExtractedEdges]
        assert default.calls == []
        assert [edge.fact for edge in edges] == ['Alpha adopts Beta']

    @pytest.mark.asyncio
    async def test_the_summaries_prompt_reaches_a_route_naming_it(self) -> None:
        node = EntityNode(name='Alpha', group_id='g', labels=['Entity'], summary='')
        default = RecordingLLMClient('default')
        luna = RecordingLLMClient('luna', {
            SummarizedEntities: {'summaries': [{'name': node.name, 'summary': 'S'}]},
        })
        router = CategoryRoutedLLMClient(default, {
            MemoryCategory.entities_and_relations: PromptRoute(luna, LUNA_PROMPTS),
        })
        clients = GraphitiClients.model_construct(llm_client=router, embedder=_ZeroEmbedder())

        with extraction_category_scope(MemoryCategory.entities_and_relations):
            await extract_attributes_from_nodes(
                clients, [node], _episode(EpisodeType.text), entity_types=None, edges=[],
            )

        assert luna.prompt_names == ['extract_nodes.extract_summaries_batch']
        assert default.calls == []
        assert node.summary == 'S'


class _ZeroEmbedder(EmbedderClient):
    async def create(self, input_data: Any) -> list[float]:
        return [0.0]

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        return [[0.0] for _ in input_data_list]
