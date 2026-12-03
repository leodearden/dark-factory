"""Live proof that a configured local base_url actually RECEIVES the traffic.

Every other assertion in this task is on constructor kwargs, and kwarg
assertions structurally cannot detect the failure class this task exists to
prevent: a base_url accepted and then ignored, with traffic silently falling
back to api.openai.com (graphiti-#912). ``OpenAIEmbedderConfig`` is a pydantic
model with the default ``extra='ignore'`` — a misspelled kwarg is dropped
without a word — and both mem0 and the openai SDK fall back to
``OPENAI_BASE_URL`` / api.openai.com when unset. Only a real socket disproves
it.

Every test here points ``OPENAI_BASE_URL`` / ``OPENAI_API_BASE`` /
``OPENAI_API_URL`` at an unroutable sentinel, so any code path that falls back
to an env var (or to api.openai.com) fails LOUDLY with a connection error
instead of silently succeeding against the wrong host.

Deliberately NOT marked ``integration``: that marker is deselected by the
default ``-m 'not integration'`` addopts, and this signal must run in CI. These
tests need no external service — just loopback sockets on ephemeral ports, so
they are xdist-safe.

HAZARD compliance: no FalkorDriver / _MultiTenantFalkorDriver / Graphiti
construction, no real graph. The LLM path is exercised through the extracted
``build_llm_client`` seam, never ``initialize()``.
"""

import json
from typing import Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _mock_openai_server import mock_openai_server
from graphiti_core.prompts.models import Message
from pydantic import BaseModel, ValidationError

from fused_memory.backends.graphiti_client import build_llm_client
from fused_memory.config.schema import (
    EmbedderConfig,
    EmbedderProvidersConfig,
    FusedMemoryConfig,
    LLMConfig,
    LLMProvidersConfig,
    OpenAIProviderConfig,
)
from fused_memory.maintenance.reindex import run_reindex

# Unroutable: port 1 on loopback. Any fallback to an ambient env var lands here
# and fails loudly with a connection error rather than reaching a real host.
UNROUTABLE_SENTINEL = 'http://127.0.0.1:1/v1'

pytestmark = [pytest.mark.timeout(60), pytest.mark.medium]


class _Inner(BaseModel):
    name: str


class _Extraction(BaseModel):
    """Nested submodel → model_json_schema() emits $defs/$ref."""

    items: list[_Inner]


# ForceJsonObjectOpenAIGenericClient validates the payload against the
# response_model it stopped asking the server to enforce, so a mock reply must
# conform or the request is (correctly) re-prompted. Tests that count requests
# therefore serve this; the off-envelope path is asserted explicitly below.
VALID_EXTRACTION = json.dumps({'items': [{'name': 'Alice'}]})


@pytest.fixture
def no_ambient_openai_env(monkeypatch):
    """Point every ambient OpenAI endpoint var at the unroutable sentinel."""
    for var in ('OPENAI_BASE_URL', 'OPENAI_API_BASE', 'OPENAI_API_URL'):
        monkeypatch.setenv(var, UNROUTABLE_SENTINEL)
    monkeypatch.setenv('OPENAI_API_KEY', 'env-key-must-not-be-used')


def _config(
    llm_url: str,
    embedder_url: str,
    *,
    client_class: Literal['openai', 'openai_generic'] = 'openai_generic',
    structured_output_mode: Literal['auto', 'json_object'] = 'json_object',
) -> FusedMemoryConfig:
    """One config builder for every arm.

    ``client_class``/``structured_output_mode`` default to the local-endpoint
    arm this file was written for. The default (shipped) ``'openai'`` arm passes
    ``client_class='openai'`` with ``structured_output_mode='auto'`` — LLMConfig
    rejects ``'json_object'`` on that arm at construction, so the combination
    stays honest rather than being silently derived here.
    """
    return FusedMemoryConfig(
        llm=LLMConfig(
            provider='openai',
            client_class=client_class,
            structured_output_mode=structured_output_mode,
            model='mock-model',
            providers=LLMProvidersConfig(
                openai=OpenAIProviderConfig(api_key='test-key', api_url=llm_url),
            ),
        ),
        embedder=EmbedderConfig(
            provider='openai',
            model='mock-embedding-model',
            providers=EmbedderProvidersConfig(
                openai=OpenAIProviderConfig(api_key='test-key', api_url=embedder_url),
            ),
        ),
    )


class TestGraphitiLLMPathReachesConfiguredEndpoint:
    """Test A — the graphiti LLM client."""

    @pytest.mark.asyncio
    async def test_llm_request_lands_on_the_configured_local_endpoint(
        self, no_ambient_openai_env,
    ):
        with mock_openai_server() as server:
            server.chat_content = VALID_EXTRACTION
            cfg = _config(server.base_url, server.base_url)
            client = build_llm_client(cfg)
            assert client is not None

            await client.generate_response(
                [Message(role='user', content='Alice knows Bob.')],
                response_model=_Extraction,
            )

            chat_requests = server.requests_to('/chat/completions')
            assert len(chat_requests) == 1, (
                f'expected exactly one chat request on the configured endpoint, '
                f'got {[r["path"] for r in server.requests]}'
            )
            assert chat_requests[0]['method'] == 'POST'
            assert chat_requests[0]['headers'].get('Authorization') == 'Bearer test-key'

    @pytest.mark.asyncio
    async def test_forced_json_object_survives_a_real_round_trip(
        self, no_ambient_openai_env,
    ):
        """End-to-end proof of the forcing wrapper over real HTTP — not just a
        mocked create() kwarg. A response_model IS passed, yet the body on the
        wire asks for json_object."""
        with mock_openai_server() as server:
            server.chat_content = VALID_EXTRACTION
            cfg = _config(server.base_url, server.base_url)
            client = build_llm_client(cfg)
            assert client is not None

            await client.generate_response(
                [Message(role='user', content='Alice knows Bob.')],
                response_model=_Extraction,
            )

            body = server.requests_to('/chat/completions')[0]['json_body']
            assert body['response_format'] == {'type': 'json_object'}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('client_class', 'structured_output_mode', 'response_model'),
        [
            pytest.param('openai', 'auto', None, id='openai'),
            pytest.param('openai_generic', 'auto', _Extraction, id='openai_generic/auto'),
            pytest.param(
                'openai_generic', 'json_object', _Extraction, id='openai_generic/json_object',
            ),
        ],
    )
    async def test_configured_max_tokens_reaches_the_wire(
        self, no_ambient_openai_env, client_class, structured_output_mode, response_model,
    ):
        """The configured ``llm.max_tokens`` must leave the process on every
        OpenAI-shaped arm, which is why ``build_llm_client`` passes it as a
        ``max_tokens=`` constructor kwarg as well as on ``GraphitiLLMConfig``.

        ``graphiti_core/llm_client/client.py::LLMClient.__init__`` sets
        ``self.max_tokens`` from the config object. Then
        ``graphiti_core/llm_client/openai_base_client.py::BaseOpenAIClient.__init__``
        (the base of ``OpenAIClient``) and
        ``graphiti_core/llm_client/openai_generic_client.py::OpenAIGenericClient.__init__``
        each overwrite it from their own ``max_tokens`` constructor parameter,
        which carries an upstream default. Their ``_generate_response`` sends
        ``self.max_tokens``, so ``GraphitiLLMConfig(max_tokens=...)`` alone never
        reaches the wire: the constructor kwarg is the only lever.

        ``TokenRecordingOpenAIGenericClient`` forwards its constructor arguments
        to ``OpenAIGenericClient.__init__`` unchanged, and
        ``ForceJsonObjectOpenAIGenericClient`` overrides only
        ``_generate_response``, so one construction call serves both modes. Both
        modes are parametrized here so an arm that drifts goes red.

        A constructed-attribute assertion cannot catch a value that is accepted
        and then dropped, so this pins the recorded request body. The openai arm
        passes no ``response_model`` because its structured path calls
        ``/v1/responses``, which the mock does not serve; the same
        ``self.max_tokens`` feeds both paths. 2048 is distinct from the schema
        default and from upstream's.
        """
        with mock_openai_server() as server:
            server.chat_content = VALID_EXTRACTION
            cfg = _config(
                server.base_url,
                server.base_url,
                client_class=client_class,
                structured_output_mode=structured_output_mode,
            )
            cfg.llm.max_tokens = 2048
            client = build_llm_client(cfg)
            assert client is not None

            await client.generate_response(
                [Message(role='user', content='Alice knows Bob.')],
                response_model=response_model,
            )

            body = server.requests_to('/chat/completions')[0]['json_body']
            assert body['max_tokens'] == 2048

    @pytest.mark.asyncio
    async def test_auto_mode_sends_json_schema_over_the_wire(
        self, no_ambient_openai_env,
    ):
        """Control: with structured_output_mode='auto' the same live path sends
        json_schema, so the previous test is measuring the wrapper and not some
        incidental property of the client."""
        with mock_openai_server() as server:
            cfg = _config(server.base_url, server.base_url)
            cfg.llm.structured_output_mode = 'auto'
            client = build_llm_client(cfg)
            assert client is not None

            await client.generate_response(
                [Message(role='user', content='Alice knows Bob.')],
                response_model=_Extraction,
            )

            body = server.requests_to('/chat/completions')[0]['json_body']
            assert body['response_format']['type'] == 'json_schema'

    @pytest.mark.asyncio
    async def test_schema_travels_in_band_when_the_response_format_drops_it(
        self, no_ambient_openai_env,
    ):
        """Over real HTTP: forcing json_object must not leave the model blind.

        graphiti-core 0.28.2's prompts never name the response envelope — that
        came only from the json_schema response_format. This asserts on the
        bytes actually sent that the schema moved into the prompt rather than
        disappearing.
        """
        with mock_openai_server() as server:
            server.chat_content = VALID_EXTRACTION
            cfg = _config(server.base_url, server.base_url)
            client = build_llm_client(cfg)
            assert client is not None

            await client.generate_response(
                [Message(role='user', content='Alice knows Bob.')],
                response_model=_Extraction,
            )

            body = server.requests_to('/chat/completions')[0]['json_body']
            assert body['response_format'] == {'type': 'json_object'}
            prompt = body['messages'][-1]['content']
            assert 'items' in prompt and '$defs' in prompt, (
                'the envelope the response_format stopped enforcing must reach '
                f'the model in the prompt instead; got: {prompt!r}'
            )

    @pytest.mark.asyncio
    async def test_off_envelope_reply_is_re_prompted_then_fails_loudly(
        self, no_ambient_openai_env,
    ):
        """The silent-wrong-output guard, end to end.

        Under json_object the server enforces only "some valid JSON" — exactly
        what the llama.cpp arm returns when it ignores $ref/$defs. A conforming
        reply is not something we can assume, so the client checks, re-prompts
        via upstream's retry loop, and ultimately raises rather than handing
        off-envelope JSON to downstream ``.get()`` calls that read it as empty.
        """
        with mock_openai_server() as server:
            server.chat_content = '{"ok": true}'  # valid JSON, wrong shape
            cfg = _config(server.base_url, server.base_url)
            client = build_llm_client(cfg)
            assert client is not None

            with pytest.raises(ValidationError):
                await client.generate_response(
                    [Message(role='user', content='Alice knows Bob.')],
                    response_model=_Extraction,
                )

            chat_requests = server.requests_to('/chat/completions')
            assert len(chat_requests) > 1, 'expected a re-prompt before giving up'
            final_prompt = json.dumps(chat_requests[-1]['json_body']['messages'])
            assert 'previous response attempt was invalid' in final_prompt


class TestReindexEmbedderPathReachesConfiguredEndpoint:
    """Test B — the reindex embedder, with OpenAIEmbedderConfig/OpenAIEmbedder
    left REAL so the extra='ignore' silent-drop is actually exercised."""

    @pytest.mark.asyncio
    async def test_embedder_request_lands_on_the_configured_local_endpoint(
        self, no_ambient_openai_env, make_fake_maintenance_service,
    ):
        from fused_memory.maintenance.reindex import ReindexResult

        with mock_openai_server() as server:
            cfg = _config(server.base_url, server.base_url)

            mock_service = AsyncMock()
            mock_service.durable_queue = MagicMock()
            mock_service.graphiti = MagicMock()
            mock_result = {'reindex_result': ReindexResult(), 'replay_count': 0}

            with (
                patch(
                    'fused_memory.maintenance.reindex.maintenance_service',
                    side_effect=make_fake_maintenance_service(cfg, mock_service),
                ),
                patch('fused_memory.maintenance.reindex.ReindexManager') as mock_mgr_cls,
            ):
                # The REAL embedder run_reindex built is used while the run
                # still owns it: run_reindex closes it on the way out.
                async def embed_during_the_run(*_args, **_kwargs):
                    embedder = mock_mgr_cls.call_args.kwargs['embedder']
                    assert server.requests == [], 'no traffic expected before create()'
                    await embedder.create(['some stale content'])
                    return mock_result

                mock_mgr = MagicMock()
                mock_mgr.reindex_and_replay = AsyncMock(side_effect=embed_during_the_run)
                mock_mgr_cls.return_value = mock_mgr

                await run_reindex()

            embedding_requests = server.requests_to('/embeddings')
            assert len(embedding_requests) == 1, (
                f'expected exactly one embeddings request on the configured '
                f'endpoint, got {[r["path"] for r in server.requests]}'
            )
            assert embedding_requests[0]['method'] == 'POST'


class TestIndependentLLMAndEmbedderEndpoints:
    """Test C — the task's explicit requirement: per-block YAML values give
    genuinely independent endpoints, not one reused for both."""

    @pytest.mark.asyncio
    async def test_each_block_receives_only_its_own_traffic(
        self, no_ambient_openai_env, make_fake_maintenance_service,
    ):
        from fused_memory.maintenance.reindex import ReindexResult

        with mock_openai_server() as llm_server, mock_openai_server() as embedder_server:
            assert llm_server.base_url != embedder_server.base_url
            llm_server.chat_content = VALID_EXTRACTION
            cfg = _config(llm_server.base_url, embedder_server.base_url)

            client = build_llm_client(cfg)
            assert client is not None
            await client.generate_response(
                [Message(role='user', content='Alice knows Bob.')],
                response_model=_Extraction,
            )

            mock_service = AsyncMock()
            mock_service.durable_queue = MagicMock()
            mock_service.graphiti = MagicMock()
            mock_result = {'reindex_result': ReindexResult(), 'replay_count': 0}

            with (
                patch(
                    'fused_memory.maintenance.reindex.maintenance_service',
                    side_effect=make_fake_maintenance_service(cfg, mock_service),
                ),
                patch('fused_memory.maintenance.reindex.ReindexManager') as mock_mgr_cls,
            ):
                async def embed_during_the_run(*_args, **_kwargs):
                    await mock_mgr_cls.call_args.kwargs['embedder'].create(['stale'])
                    return mock_result

                mock_mgr = MagicMock()
                mock_mgr.reindex_and_replay = AsyncMock(side_effect=embed_during_the_run)
                mock_mgr_cls.return_value = mock_mgr
                await run_reindex()

            # Exact counts, not "contains" — a base_url that is plumbed but
            # ignored would show up as a server that saw nothing.
            assert len(llm_server.requests) == 1
            assert llm_server.requests[0]['path'].endswith('/chat/completions')
            assert len(embedder_server.requests) == 1
            assert embedder_server.requests[0]['path'].endswith('/embeddings')
