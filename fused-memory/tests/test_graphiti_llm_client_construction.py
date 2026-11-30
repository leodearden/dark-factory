"""Tests for ``build_llm_client`` — the driver-free graphiti LLM construction seam.

Every test here calls ``build_llm_client(cfg)`` DIRECTLY and never
``GraphitiBackend.initialize()``. That is deliberate HAZARD compliance, not
style: ``initialize()`` constructs ``_MultiTenantFalkorDriver`` ~50 lines after
the LLM block, and ``FalkorDriver.__init__`` fire-and-forgets
``build_indices_and_constraints()`` — which would create indices on a real
graph and destroy the protected no-index evidence owned by
``docs/prds/falkordb-index-provisioning.md``. Extracting the builder makes that
structurally unreachable from these tests rather than merely monkeypatched
away. No FalkorDriver, no Graphiti client, no real graph is touched here.
"""

import functools
import json
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _mock_openai_server import MockOpenAIServer, mock_openai_server, responses_body
from _recording_llm_client import (
    DECISIONS_PROMPTS,
    LUNA_MODEL,
    LUNA_PROMPTS,
    PLAN_KEY,
    ROUTE_MODEL,
    decisions_routed_to,
    luna_routed_to,
    scrub_ambient_openai_base_url,
)
from graphiti_core.llm_client import OpenAIClient
from graphiti_core.llm_client.config import LLMConfig as GraphitiLLMConfig
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.prompts.models import Message
from pydantic import BaseModel, ValidationError

import fused_memory.backends.graphiti_client as graphiti_client_module
from fused_memory.backends.graphiti_client import build_llm_client
from fused_memory.backends.llm_clients import (
    CategoryRoutedLLMClient,
    ExplicitEffortOpenAIClient,
    extraction_category_scope,
    wrapped_llm_clients,
)
from fused_memory.backends.llm_token_usage import LlmTokenUsage, measure_llm_tokens
from fused_memory.backends.sdk_client_lifecycle import close_wrapped_sdk_clients
from fused_memory.config.schema import AnthropicProviderConfig, FusedMemoryConfig, PlanRouteConfig
from fused_memory.models.enums import MemoryCategory
from fused_memory.services.plan_route import PlanRoute, PlanRouteSite


def _record_llm_config(monkeypatch) -> list[dict]:
    """Patch the module-level ``GraphitiLLMConfig`` with a recording wrapper.

    Returns the list that each construction's kwargs are appended to. The real
    class is still constructed and returned, so the client under test receives
    a genuine config object.
    """
    calls: list[dict] = []

    def recording_config(**kwargs):
        calls.append(kwargs)
        return GraphitiLLMConfig(**kwargs)

    monkeypatch.setattr(graphiti_client_module, 'GraphitiLLMConfig', recording_config)
    return calls


class TestBuildLLMClientDefaultOpenAIPath:
    """The shipped default: client_class='openai' → graphiti's OpenAIClient."""

    def test_returns_openai_client(self, mock_config, monkeypatch):
        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', lambda: None,
        )
        client = build_llm_client(mock_config)
        assert isinstance(client, OpenAIClient)

    def test_plumbs_configured_base_url(self, mock_config, monkeypatch):
        """The core gap this task closes.

        The embedder path (graphiti_client.py:533-538) and the reranker path
        (:584-589) have always passed ``base_url=cfg....providers.openai.api_url``;
        the LLM config at :502-508 never did. A configured LLM endpoint was
        therefore silently discarded in favour of the openai SDK default.
        """
        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', lambda: None,
        )
        mock_config.llm.providers.openai.api_url = 'https://llm.example.invalid/v1'
        calls = _record_llm_config(monkeypatch)

        build_llm_client(mock_config)

        assert len(calls) == 1
        assert calls[0]['base_url'] == 'https://llm.example.invalid/v1'

    def test_preserves_existing_llm_config_kwargs(self, mock_config, monkeypatch):
        """Behaviour preservation across the extraction: every kwarg that
        graphiti_client.py:502-508 passed today is still passed identically."""
        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', lambda: None,
        )
        mock_config.llm.model = 'gpt-4o-mini'
        mock_config.llm.max_tokens = 4096
        mock_config.llm.temperature = None  # exercises the `or 0.0` coercion
        calls = _record_llm_config(monkeypatch)

        build_llm_client(mock_config)

        assert calls[0]['api_key'] == 'test-key'
        assert calls[0]['model'] == 'gpt-4o-mini'
        assert calls[0]['small_model'] == 'gpt-4o-mini'
        assert calls[0]['temperature'] == 0.0
        assert calls[0]['max_tokens'] == 4096

    def test_passes_explicit_temperature_through(self, mock_config, monkeypatch):
        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', lambda: None,
        )
        mock_config.llm.temperature = 0.7
        calls = _record_llm_config(monkeypatch)

        build_llm_client(mock_config)

        assert calls[0]['temperature'] == 0.7

    def test_runs_responses_api_preflight(self, mock_config, monkeypatch):
        """The preflight (task 2053) must still run on the 'openai' arm — that
        arm builds OpenAIClient, which calls client.responses.create."""
        mock_preflight = MagicMock()
        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', mock_preflight,
        )

        build_llm_client(mock_config)

        mock_preflight.assert_called_once()

    def test_preflight_failure_propagates(self, mock_config, monkeypatch):
        """A failing preflight must abort construction, not be swallowed."""
        def sentinel_check():
            raise RuntimeError('PREFLIGHT_SENTINEL')

        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', sentinel_check,
        )

        with pytest.raises(RuntimeError, match='PREFLIGHT_SENTINEL'):
            build_llm_client(mock_config)

    def test_reports_when_it_overrides_an_ambient_base_url(
        self, mock_config, monkeypatch, caplog,
    ):
        """api_url has a non-None default, so base_url is now ALWAYS passed and
        config beats the openai SDK's OPENAI_BASE_URL fallback.

        Intended — but a site that routes through a gateway by exporting
        OPENAI_BASE_URL without setting OPENAI_API_URL has its traffic sent
        back to api.openai.com by this change. An egress and billing change
        must not be silent.
        """
        from fused_memory.config.env_precedence import reset_warning_cache

        reset_warning_cache()
        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', lambda: None,
        )
        monkeypatch.setenv('OPENAI_BASE_URL', 'https://gateway.example.invalid/v1')
        mock_config.llm.providers.openai.api_url = 'https://api.openai.com/v1'

        with caplog.at_level(logging.WARNING):
            build_llm_client(mock_config)
        reset_warning_cache()

        assert any(
            'OPENAI_BASE_URL' in r.message and 'https://api.openai.com/v1' in r.message
            for r in caplog.records
        ), [r.message for r in caplog.records]


class TestBuildLLMClientOpenAIGenericPath:
    """client_class='openai_generic' → graphiti's OpenAIGenericClient.

    Construction only — no request is issued, so the unroutable api_url below
    is never dialled.
    """

    @pytest.fixture
    def generic_config(self, mock_config):
        mock_config.llm.client_class = 'openai_generic'
        mock_config.llm.providers.openai.api_url = 'http://127.0.0.1:9/v1'
        return mock_config

    def test_returns_openai_generic_client(self, generic_config):
        client = build_llm_client(generic_config)
        assert isinstance(client, OpenAIGenericClient)

    def test_auto_mode_returns_stock_client_not_the_forcing_subclass(
        self, generic_config,
    ):
        """structured_output_mode defaults to 'auto' → stock upstream client."""
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        assert generic_config.llm.structured_output_mode == 'auto'
        client = build_llm_client(generic_config)
        assert isinstance(client, OpenAIGenericClient)
        assert not isinstance(client, ForceJsonObjectOpenAIGenericClient)

    def test_plumbs_base_url_and_preserves_other_kwargs(
        self, generic_config, monkeypatch,
    ):
        generic_config.llm.model = 'qwen3-30b-a3b'
        generic_config.llm.max_tokens = 8192
        generic_config.llm.temperature = 0.2
        calls = _record_llm_config(monkeypatch)

        build_llm_client(generic_config)

        assert calls[0]['base_url'] == 'http://127.0.0.1:9/v1'
        assert calls[0]['model'] == 'qwen3-30b-a3b'
        assert calls[0]['small_model'] == 'qwen3-30b-a3b'
        assert calls[0]['temperature'] == 0.2
        assert calls[0]['max_tokens'] == 8192
        assert calls[0]['api_key'] == 'test-key'

    def test_does_not_run_responses_api_preflight(self, generic_config, monkeypatch):
        """The preflight must NOT run on this arm.

        check_openai_responses_api guards graphiti's OpenAIClient, which calls
        client.responses.create. OpenAIGenericClient uses chat.completions and
        never touches that surface, so running the check here would abort a
        perfectly valid local-endpoint arm on an SDK requirement it does not
        have. A raising sentinel pins the ordering so it cannot silently
        regress.
        """
        def sentinel_check():
            raise RuntimeError('PREFLIGHT_SENTINEL')

        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', sentinel_check,
        )

        client = build_llm_client(generic_config)  # must NOT raise
        assert isinstance(client, OpenAIGenericClient)

    def test_missing_api_key_still_returns_none(self, generic_config):
        """The api_key guard is shared, not duplicated per client_class."""
        generic_config.llm.providers.openai.api_key = ''
        assert build_llm_client(generic_config) is None

    def test_does_not_hijack_the_anthropic_branch(self, generic_config, monkeypatch):
        """client_class selects among OpenAI-shaped clients ONLY."""
        from fused_memory.config.schema import AnthropicProviderConfig

        generic_config.llm.provider = 'anthropic'
        generic_config.llm.providers.anthropic = AnthropicProviderConfig(
            api_key='anthropic-test-key',
        )

        fake_anthropic_cls = MagicMock(name='AnthropicClient')
        with patch(
            'graphiti_core.llm_client.anthropic_client.AnthropicClient',
            fake_anthropic_cls,
        ):
            client = build_llm_client(generic_config)

        assert client is fake_anthropic_cls.return_value
        assert not isinstance(client, OpenAIGenericClient)


# Deliberately distinct from BOTH the fused-memory schema default (4096,
# config/schema.py) and graphiti-core's own DEFAULT_MAX_TOKENS, so a passing
# assertion below cannot be a coincidence of either. Nothing in this file pins
# upstream's literal default — a wheel bump that changes it must not turn these
# guards red.
MAX_TOKENS_SENTINEL = 2048

# Every arm of build_llm_client that reads cfg.llm.max_tokens. A listed arm
# rebuilt without the kwarg goes red here; a new arm is guarded only once it is
# added to this tuple, and an OpenAI-shaped one also to the parametrize list of
# test_local_endpoint_base_url_integration.py::TestGraphitiLLMPathReachesConfiguredEndpoint::test_configured_max_tokens_reaches_the_wire.
MAX_TOKENS_ARMS = (
    'openai',
    'openai_generic/auto',
    'openai_generic/json_object',
    'anthropic',
)


def _configure_arm(cfg, arm: str, monkeypatch) -> None:
    """Point ``cfg`` at one arm of ``build_llm_client``.

    Every arm builds a REAL client — no MagicMock class substitution. Both
    ``AsyncOpenAI`` and ``AsyncAnthropic`` construct network-free with a fake
    key, and asserting the constructed object's attribute rather than the
    constructor call's kwargs is what makes these guards survive a wheel bump
    that renames or drops the parameter.
    """
    if arm == 'anthropic':
        from fused_memory.config.schema import AnthropicProviderConfig

        cfg.llm.provider = 'anthropic'
        cfg.llm.providers.anthropic = AnthropicProviderConfig(
            api_key='anthropic-test-key',
        )
        return
    if arm == 'openai':
        # The Responses-API preflight guards an SDK surface, not this
        # assertion; stubbed exactly as every sibling default-arm test does.
        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', lambda: None,
        )
        return
    cfg.llm.client_class = 'openai_generic'
    # Unroutable — construction only, no request is ever issued.
    cfg.llm.providers.openai.api_url = 'http://127.0.0.1:9/v1'
    cfg.llm.structured_output_mode = arm.split('/')[1]


def _expected_client_class(arm: str) -> type:
    """Resolved lazily: ``build_llm_client`` imports the anthropic client inside
    its branch, and this file must not turn that into an import-time dependency.
    """
    if arm == 'anthropic':
        from graphiti_core.llm_client.anthropic_client import AnthropicClient

        return AnthropicClient
    if arm == 'openai_generic/json_object':
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        return ForceJsonObjectOpenAIGenericClient
    if arm == 'openai_generic/auto':
        from fused_memory.backends.llm_clients import TokenRecordingOpenAIGenericClient

        return TokenRecordingOpenAIGenericClient
    return OpenAIClient


class TestConfiguredMaxTokensReachesEveryArm:
    """``cfg.llm.max_tokens`` is ONE shared knob — every arm must honour it."""

    @pytest.mark.parametrize('arm', MAX_TOKENS_ARMS)
    def test_configured_max_tokens_reaches_the_constructed_client(
        self, mock_config, monkeypatch, arm,
    ):
        """The configured value must survive construction on EVERY arm.

        Why the OpenAI-shaped arms need the ``max_tokens=`` constructor kwarg:
        fused-memory/tests/test_local_endpoint_base_url_integration.py::TestGraphitiLLMPathReachesConfiguredEndpoint::test_configured_max_tokens_reaches_the_wire.

        The anthropic arm is already green — ``AnthropicClient.__init__``
        overrides ``config.max_tokens`` only when ``config is None``, so a
        passed config wins. It is covered here anyway as a drift guard: a future
        wheel adding the same unconditional override would go red instead of
        silently regressing a third arm.
        """
        _configure_arm(mock_config, arm, monkeypatch)
        mock_config.llm.max_tokens = MAX_TOKENS_SENTINEL

        client = build_llm_client(mock_config)

        assert client is not None
        assert type(client) is _expected_client_class(arm)
        assert client.max_tokens == MAX_TOKENS_SENTINEL

    @pytest.mark.parametrize('arm', MAX_TOKENS_ARMS)
    def test_construction_log_names_the_effective_max_tokens(
        self, mock_config, monkeypatch, caplog, arm,
    ):
        """The effective value must be observable in the startup log.

        Task 3864 changed the wire request of every existing shipped-config
        deployment on the default arm (16384 -> the configured value) with no
        error, no config edit and nothing else on the operator's side. Under
        this repo's loud-over-silent posture a silent wire change needs an
        observable record, and the cheapest correct one is the line that already
        runs at exactly this seam and already names provider/model/client class.

        Asserts only that some INFO record carries the substring ``max_tokens``
        and the VALUE — not an exact sentence — so the message stays rewordable.
        """
        _configure_arm(mock_config, arm, monkeypatch)
        mock_config.llm.max_tokens = MAX_TOKENS_SENTINEL

        with caplog.at_level(logging.INFO, logger=graphiti_client_module.__name__):
            build_llm_client(mock_config)

        infos = [r.message for r in caplog.records if r.levelno == logging.INFO]
        assert any(
            'max_tokens' in m and str(MAX_TOKENS_SENTINEL) in m for m in infos
        ), f'no INFO record named the effective max_tokens; got {infos}'


class _Inner(BaseModel):
    """Nested submodel — its presence is what makes model_json_schema() emit
    ``$defs``/``$ref``, which is the exact shape llama.cpp#21228 silently
    ignores."""

    name: str


class _Outer(BaseModel):
    items: list[_Inner]
    note: str


# A payload that satisfies _Outer. The wrapper validates what it stopped asking
# the server to enforce, so a response_model test needs a conforming reply —
# an off-envelope one is now a (deliberate) retry-then-raise, covered
# separately below.
_VALID_OUTER = json.dumps({'items': [{'name': 'Alice'}], 'note': 'n'})


def _fake_openai_client(content: str = _VALID_OUTER) -> MagicMock:
    """A stand-in for AsyncOpenAI, injected via OpenAIGenericClient(client=...).

    That constructor argument bypasses AsyncOpenAI construction entirely, so
    the client under test issues no network call.
    """
    message = MagicMock()
    message.content = content
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]

    fake = MagicMock()
    fake.chat.completions.create = AsyncMock(return_value=response)
    return fake


def _messages() -> list[Message]:
    return [
        Message(role='system', content='You extract entities.'),
        Message(role='user', content='Alice knows Bob.'),
    ]


class TestForceJsonObjectOpenAIGenericClient:
    """The json_object forcing wrapper.

    Driven through the client's own ``client=`` injection seam rather than the
    network — construction and request shaping only.
    """

    @pytest.mark.asyncio
    async def test_forces_json_object_despite_a_response_model(self):
        """The whole point: a response_model is passed, yet the request still
        asks for json_object."""
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        fake = _fake_openai_client()
        client = ForceJsonObjectOpenAIGenericClient(
            config=GraphitiLLMConfig(api_key='k', model='m'), client=fake,
        )

        await client.generate_response(_messages(), response_model=_Outer)

        kwargs = fake.chat.completions.create.call_args.kwargs
        assert kwargs['response_format'] == {'type': 'json_object'}

    @pytest.mark.asyncio
    async def test_stock_client_sends_json_schema_with_refs(self):
        """Control assertion — pins that the wrapper changes REAL upstream
        behaviour, and that the schema genuinely contains $defs/$ref.

        Without this, a future graphiti-core wheel that inlined the schema (or
        stopped using json_schema at all) would make the wrapper silently
        pointless while every other assertion here stayed green.
        """
        fake = _fake_openai_client()
        client = OpenAIGenericClient(
            config=GraphitiLLMConfig(api_key='k', model='m'), client=fake,
        )

        await client.generate_response(_messages(), response_model=_Outer)

        response_format = fake.chat.completions.create.call_args.kwargs['response_format']
        assert response_format['type'] == 'json_schema'
        schema = response_format['json_schema']['schema']
        assert '$defs' in schema, (
            'expected a nested-model schema to carry $defs — if upstream started '
            'inlining it, the forcing wrapper is no longer load-bearing'
        )
        assert '$ref' in json.dumps(schema)

    @pytest.mark.asyncio
    async def test_override_changes_only_the_format_and_the_inlined_schema(self):
        """Everything else the request carries is untouched by the override —
        so retry, tracing and model/temperature selection are unaffected. The
        two things that DO differ are the pair: response_format weakens to
        json_object, and the schema it stopped enforcing moves into the prompt.
        """
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        config = GraphitiLLMConfig(api_key='k', model='m', temperature=0.3)

        stock_fake = _fake_openai_client()
        forced_fake = _fake_openai_client()
        stock = OpenAIGenericClient(config=config, client=stock_fake)
        forced = ForceJsonObjectOpenAIGenericClient(config=config, client=forced_fake)

        await stock.generate_response(_messages(), response_model=_Outer)
        await forced.generate_response(_messages(), response_model=_Outer)

        stock_kwargs = dict(stock_fake.chat.completions.create.call_args.kwargs)
        forced_kwargs = dict(forced_fake.chat.completions.create.call_args.kwargs)
        stock_kwargs.pop('response_format')
        forced_kwargs.pop('response_format')

        stock_messages = stock_kwargs.pop('messages')
        forced_messages = forced_kwargs.pop('messages')
        assert stock_kwargs == forced_kwargs

        # Same conversation shape; only the final message grows a schema block.
        assert len(forced_messages) == len(stock_messages)
        assert forced_messages[:-1] == stock_messages[:-1]
        assert forced_messages[-1]['role'] == stock_messages[-1]['role']
        assert forced_messages[-1]['content'].startswith(stock_messages[-1]['content'])

    @pytest.mark.asyncio
    async def test_inlines_the_schema_the_response_format_no_longer_carries(self):
        """The compensation for dropping response_model.

        graphiti-core 0.28.2's stock prompts never name the response envelope
        or its field names — that came exclusively from the json_schema
        response_format. Forcing json_object without putting the schema
        somewhere would ask the model for "some valid JSON" and nothing more.
        """
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        fake = _fake_openai_client()
        client = ForceJsonObjectOpenAIGenericClient(
            config=GraphitiLLMConfig(api_key='k', model='m'), client=fake,
        )

        await client.generate_response(_messages(), response_model=_Outer)

        prompt = fake.chat.completions.create.call_args.kwargs['messages'][-1]['content']
        assert 'items' in prompt and 'note' in prompt, (
            'the envelope field names must reach the model in-band'
        )
        assert '$defs' in prompt and '_Inner' in prompt, (
            'the nested submodel definition must travel with the schema'
        )

    @pytest.mark.asyncio
    async def test_no_response_model_leaves_the_prompt_untouched(self):
        """Nothing to compensate for when upstream would already use
        json_object — the messages must go through verbatim."""
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        stock_fake = _fake_openai_client()
        forced_fake = _fake_openai_client()
        config = GraphitiLLMConfig(api_key='k', model='m')
        stock = OpenAIGenericClient(config=config, client=stock_fake)
        forced = ForceJsonObjectOpenAIGenericClient(config=config, client=forced_fake)

        await stock.generate_response(_messages())
        await forced.generate_response(_messages())

        assert (
            forced_fake.chat.completions.create.call_args.kwargs
            == stock_fake.chat.completions.create.call_args.kwargs
        )

    @pytest.mark.asyncio
    async def test_returns_the_parsed_payload(self):
        """A conforming response is still json.loads'd and returned normally —
        validation inspects it, it does not replace or coerce it."""
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        fake = _fake_openai_client(_VALID_OUTER)
        client = ForceJsonObjectOpenAIGenericClient(
            config=GraphitiLLMConfig(api_key='k', model='m'), client=fake,
        )

        result = await client.generate_response(_messages(), response_model=_Outer)

        assert result == {'items': [{'name': 'Alice'}], 'note': 'n'}

    @pytest.mark.asyncio
    async def test_off_envelope_json_raises_instead_of_being_returned(self):
        """The silent-wrong-output guard.

        Under json_object the server enforces only "some valid JSON". A
        well-formed but off-envelope payload used to sail straight through to
        downstream consumers — ``community_operations.py`` reads it with
        ``.get('summary', '')`` and degrades to empty strings with no error at
        all. Validating here converts that into a loud failure.
        """
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        fake = _fake_openai_client('{"ok": true}')  # valid JSON, wrong shape
        client = ForceJsonObjectOpenAIGenericClient(
            config=GraphitiLLMConfig(api_key='k', model='m'), client=fake,
        )

        with pytest.raises(ValidationError):
            await client.generate_response(_messages(), response_model=_Outer)

    @pytest.mark.asyncio
    async def test_off_envelope_json_is_re_prompted_before_it_fails(self):
        """A mismatch must reach upstream's retry loop, not bypass it.

        ``generate_response`` retries on any non-rate-limit, non-transport
        exception and appends the error text as a new user message. Raising
        from inside ``_generate_response`` is what buys that self-correction —
        validating one level up (or in the caller) would not.
        """
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        fake = _fake_openai_client('{"ok": true}')
        client = ForceJsonObjectOpenAIGenericClient(
            config=GraphitiLLMConfig(api_key='k', model='m'), client=fake,
        )

        with pytest.raises(ValidationError):
            await client.generate_response(_messages(), response_model=_Outer)

        assert fake.chat.completions.create.await_count > 1, (
            'expected upstream to re-prompt before giving up'
        )
        final_messages = fake.chat.completions.create.call_args.kwargs['messages']
        assert any(
            'previous response attempt was invalid' in m['content'] for m in final_messages
        ), 'the retry must carry the validation error back to the model'

    @pytest.mark.asyncio
    async def test_stock_client_returns_off_envelope_json_unchecked(self):
        """Control: the behaviour the wrapper deliberately diverges from.

        Pins that the validation above is OURS and not something upstream
        already did — if a future wheel starts validating, this goes red and
        the override can be reconsidered.
        """
        fake = _fake_openai_client('{"ok": true}')
        client = OpenAIGenericClient(
            config=GraphitiLLMConfig(api_key='k', model='m'), client=fake,
        )

        assert await client.generate_response(
            _messages(), response_model=_Outer,
        ) == {'ok': True}

    @pytest.mark.asyncio
    async def test_schema_is_not_restacked_across_retries(self):
        """The schema is appended to a COPY of the message list.

        Upstream re-calls ``_generate_response`` with the same list it appended
        its error message to. An in-place append here would stack one schema
        block per attempt, growing the prompt geometrically.
        """
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        fake = _fake_openai_client('{"ok": true}')
        client = ForceJsonObjectOpenAIGenericClient(
            config=GraphitiLLMConfig(api_key='k', model='m'), client=fake,
        )

        with pytest.raises(ValidationError):
            await client.generate_response(_messages(), response_model=_Outer)

        for call in fake.chat.completions.create.call_args_list:
            blob = json.dumps(call.kwargs['messages'])
            assert blob.count('JSON Schema:') == 1, (
                'the inlined schema must appear exactly once per request'
            )


class TestStructuredOutputModeSelection:
    """build_llm_client wiring for llm.structured_output_mode."""

    def test_json_object_mode_selects_the_forcing_subclass(self, mock_config):
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        mock_config.llm.client_class = 'openai_generic'
        mock_config.llm.structured_output_mode = 'json_object'

        client = build_llm_client(mock_config)

        assert isinstance(client, ForceJsonObjectOpenAIGenericClient)

    def test_auto_mode_selects_the_stock_client(self, mock_config):
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        mock_config.llm.client_class = 'openai_generic'
        mock_config.llm.structured_output_mode = 'auto'

        client = build_llm_client(mock_config)

        assert isinstance(client, OpenAIGenericClient)
        assert not isinstance(client, ForceJsonObjectOpenAIGenericClient)

    def test_mode_is_inert_but_LOUD_on_the_default_openai_arm(
        self, mock_config, monkeypatch, caplog,
    ):
        """structured_output_mode applies ONLY to the generic client — and says so.

        Inertness itself is correct (the mode has no meaning for OpenAIClient),
        but silent inertness is not: an operator who uncomments
        structured_output_mode without also setting client_class would get
        stock behaviour and no signal, then debug the llama.cpp $ref failure
        the knob was supposed to have fixed. LLMConfig rejects that combination
        at construction; this covers the post-construction mutation path, where
        pydantic does not re-validate.
        """
        from fused_memory.backends.llm_clients import ForceJsonObjectOpenAIGenericClient

        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', lambda: None,
        )
        mock_config.llm.client_class = 'openai'
        mock_config.llm.structured_output_mode = 'json_object'

        with caplog.at_level(logging.WARNING, logger=graphiti_client_module.__name__):
            client = build_llm_client(mock_config)

        assert isinstance(client, OpenAIClient)
        assert not isinstance(client, ForceJsonObjectOpenAIGenericClient)

        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            'structured_output_mode' in m and 'client_class' in m for m in warnings
        ), f'expected a warning naming BOTH knobs, got {warnings}'

    def test_no_warning_when_the_mode_is_actually_honoured(self, mock_config, caplog):
        """The warning must not cry wolf on the arm that does read the knob."""
        mock_config.llm.client_class = 'openai_generic'
        mock_config.llm.structured_output_mode = 'json_object'

        with caplog.at_level(logging.WARNING, logger=graphiti_client_module.__name__):
            build_llm_client(mock_config)

        assert not [
            r for r in caplog.records if 'structured_output_mode' in r.message
        ]

    def test_mode_is_inert_but_LOUD_on_the_anthropic_arm(self, mock_config, caplog):
        """The anthropic arm never reads the knob either."""
        from fused_memory.config.schema import AnthropicProviderConfig

        mock_config.llm.provider = 'anthropic'
        mock_config.llm.providers.anthropic = AnthropicProviderConfig(api_key='k')
        mock_config.llm.structured_output_mode = 'json_object'

        with (
            caplog.at_level(logging.WARNING, logger=graphiti_client_module.__name__),
            patch(
                'graphiti_core.llm_client.anthropic_client.AnthropicClient',
                MagicMock(name='AnthropicClient'),
            ),
        ):
            build_llm_client(mock_config)

        assert any('structured_output_mode' in r.message for r in caplog.records)


class TestBuildLLMClientBranchPreservation:
    """The non-openai-happy-path branches must survive the extraction intact."""

    def test_missing_api_key_returns_none(self, mock_config, monkeypatch):
        """No api_key → no client, and the preflight does not run either
        (review fix, task 2053: it must not run ahead of the api_key check)."""
        mock_config.llm.providers.openai.api_key = ''
        mock_preflight = MagicMock(side_effect=RuntimeError('PREFLIGHT_SENTINEL'))
        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', mock_preflight,
        )

        assert build_llm_client(mock_config) is None
        mock_preflight.assert_not_called()

    def test_none_provider_block_returns_none(self, mock_config, monkeypatch):
        mock_config.llm.providers.openai = None
        mock_preflight = MagicMock(side_effect=RuntimeError('PREFLIGHT_SENTINEL'))
        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', mock_preflight,
        )

        assert build_llm_client(mock_config) is None
        mock_preflight.assert_not_called()

    def test_anthropic_provider_builds_anthropic_client(self, mock_config, monkeypatch):
        """provider='anthropic' takes its own branch, with its own lazy import."""
        from fused_memory.config.schema import AnthropicProviderConfig

        mock_config.llm.provider = 'anthropic'
        mock_config.llm.providers.anthropic = AnthropicProviderConfig(
            api_key='anthropic-test-key',
        )
        mock_preflight = MagicMock(side_effect=RuntimeError('PREFLIGHT_SENTINEL'))
        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', mock_preflight,
        )

        fake_anthropic_cls = MagicMock(name='AnthropicClient')
        with patch(
            'graphiti_core.llm_client.anthropic_client.AnthropicClient',
            fake_anthropic_cls,
        ):
            client = build_llm_client(mock_config)

        assert client is fake_anthropic_cls.return_value
        # The OpenAI-only Responses preflight has no business on this branch.
        mock_preflight.assert_not_called()

    def test_anthropic_provider_without_api_key_returns_none(
        self, mock_config, monkeypatch,
    ):
        from fused_memory.config.schema import AnthropicProviderConfig

        mock_config.llm.provider = 'anthropic'
        mock_config.llm.providers.anthropic = AnthropicProviderConfig(api_key='')
        monkeypatch.setattr(
            graphiti_client_module, 'check_openai_responses_api', lambda: None,
        )

        assert build_llm_client(mock_config) is None


# --------------------------------------------------------------------------- #
# Extraction routes (task 9943)
# --------------------------------------------------------------------------- #

_DECISIONS = MemoryCategory.decisions_and_rationale


class _Item(BaseModel):
    name: str


_ITEM = json.dumps({'name': 'Alice'})


@dataclass
class _RouteRig:
    cfg: FusedMemoryConfig
    proxy: MockOpenAIServer
    api: MockOpenAIServer
    route: PlanRoute

    def gate(self) -> Any:
        return functools.partial(self.route.http_client_for, site=PlanRouteSite.GRAPHITI)

    def set_route(self, **changes: Any) -> None:
        route = self.cfg.llm.extraction_routes['decisions_and_rationale']
        self.cfg.llm.extraction_routes['decisions_and_rationale'] = route.model_copy(update=changes)

    def proxy_saw_nothing(self) -> bool:
        return self.proxy.requests == []

    def nothing_carried_the_route_model(self) -> bool:
        bodies = [r['json_body'] or {} for r in (*self.proxy.requests, *self.api.requests)]
        return all(body.get('model') != ROUTE_MODEL for body in bodies)


@pytest.fixture
def rig(mock_config, monkeypatch) -> Iterator[_RouteRig]:
    scrub_ambient_openai_base_url(monkeypatch)
    with mock_openai_server() as proxy, mock_openai_server() as api:
        for server, tokens in ((proxy, (30, 10)), (api, (5, 1))):
            server.set_response(
                '/responses', responses_body(_ITEM, input_tokens=tokens[0], output_tokens=tokens[1]),
            )
        mock_config.llm.model = 'gpt-4o-mini'
        mock_config.llm.providers.openai.api_url = api.base_url
        mock_config.llm.extraction_routes = decisions_routed_to(proxy.base_url)
        yield _RouteRig(mock_config, proxy, api, PlanRoute(PlanRouteConfig(proxy_url=proxy.base_url)))


@asynccontextmanager
async def _built(cfg: FusedMemoryConfig, **kwargs: Any) -> AsyncIterator[Any]:
    client = build_llm_client(cfg, **kwargs)
    try:
        yield client
    finally:
        await close_wrapped_sdk_clients(wrapped_llm_clients(client))


async def _call(client: Any, prompt_name: str) -> Any:
    return await client.generate_response(
        [Message(role='user', content='the record')], response_model=_Item, prompt_name=prompt_name,
    )


def _authorization(request: dict) -> str | None:
    return {k.lower(): v for k, v in request['headers'].items()}.get('authorization')


class TestAnExtractionRouteIsBuiltOnTheGatedPlanProxy:
    @pytest.mark.asyncio
    async def test_the_router_holds_an_effort_client_for_the_category(self, rig: _RouteRig) -> None:
        async with _built(rig.cfg, gated_http_client_for=rig.gate()) as client:
            assert isinstance(client, CategoryRoutedLLMClient)
            assert client.routes[_DECISIONS].prompt_names == DECISIONS_PROMPTS
            route = client.routes[_DECISIONS].client
            assert isinstance(route, ExplicitEffortOpenAIClient)
            assert (route.reasoning_effort, route.model, route.max_tokens) == (
                'low', ROUTE_MODEL, rig.cfg.llm.max_tokens,
            )
            assert type(client.default) is OpenAIClient
            assert client.default.model == 'gpt-4o-mini'

    @pytest.mark.asyncio
    async def test_a_scoped_extraction_call_lands_on_the_proxy_with_the_plan_key(
        self, rig: _RouteRig,
    ) -> None:
        async with _built(rig.cfg, gated_http_client_for=rig.gate()) as client:
            with extraction_category_scope(_DECISIONS):
                assert await _call(client, 'extract_edges.edge') == {'name': 'Alice'}

        [sent] = rig.proxy.requests_to('/responses')
        body = sent['json_body']
        assert body['model'] == ROUTE_MODEL
        assert body['reasoning'] == {'effort': 'low'}
        assert 'temperature' not in body
        assert _authorization(sent) == f'Bearer {PLAN_KEY}'
        assert rig.api.requests_to('/responses') == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize('scoped, prompt_name', [
        (True, 'dedupe_edges.resolve_edge'),
        (False, 'extract_edges.edge'),
    ])
    async def test_every_other_call_stays_on_the_api_key(
        self, rig: _RouteRig, scoped: bool, prompt_name: str,
    ) -> None:
        async with _built(rig.cfg, gated_http_client_for=rig.gate()) as client:
            if scoped:
                with extraction_category_scope(_DECISIONS):
                    await _call(client, prompt_name)
            else:
                await _call(client, prompt_name)

        [sent] = rig.api.requests_to('/responses')
        assert sent['json_body']['model'] == 'gpt-4o-mini'
        assert _authorization(sent) == 'Bearer test-key'
        assert rig.proxy_saw_nothing()

    @pytest.mark.asyncio
    async def test_the_active_route_is_logged_without_its_key(self, rig: _RouteRig, caplog) -> None:
        with caplog.at_level(logging.INFO, logger=graphiti_client_module.logger.name):
            async with _built(rig.cfg, gated_http_client_for=rig.gate()):
                pass

        [line] = [
            r.getMessage() for r in caplog.records
            if r.getMessage().startswith('Graphiti LLM:') and 'decisions_and_rationale' in r.getMessage()
        ]
        assert ROUTE_MODEL in line
        assert 'effort low' in line
        assert rig.proxy.base_url in line
        assert PLAN_KEY not in line

    @pytest.mark.asyncio
    async def test_each_clients_tokens_are_credited_to_its_model(self, rig: _RouteRig) -> None:
        async with _built(rig.cfg, gated_http_client_for=rig.gate()) as client, measure_llm_tokens(client) as m:
            with extraction_category_scope(_DECISIONS):
                await _call(client, 'extract_edges.edge')
                await _call(client, 'dedupe_edges.resolve_edge')

        assert m.by_model == {
            'gpt-4o-mini': LlmTokenUsage(5, 1, 1),
            ROUTE_MODEL: LlmTokenUsage(30, 10, 1),
        }


_ENTITIES = MemoryCategory.entities_and_relations
_SUMMARIES = 'extract_nodes.extract_summaries_batch'


async def _call_as_graphiti_does(client: Any, prompt_name: str) -> Any:
    """One call carrying *prompt_name* at the model size graphiti sends it with."""
    model_size = ModelSize.small if prompt_name == _SUMMARIES else ModelSize.medium
    return await client.generate_response(
        [Message(role='user', content='the record')], response_model=_Item,
        model_size=model_size, prompt_name=prompt_name,
    )


@pytest.fixture
def luna_rig(rig: _RouteRig) -> _RouteRig:
    rig.cfg.llm.extraction_routes.update(luna_routed_to(rig.proxy.base_url))
    return rig


class TestALunaRouteCarriesExactlyItsPrompts:
    @pytest.mark.asyncio
    @pytest.mark.parametrize('prompt_name', sorted(LUNA_PROMPTS))
    async def test_each_named_prompt_lands_on_the_proxy_as_luna(
        self, luna_rig: _RouteRig, prompt_name: str,
    ) -> None:
        async with _built(luna_rig.cfg, gated_http_client_for=luna_rig.gate()) as client:
            with extraction_category_scope(_ENTITIES):
                assert await _call_as_graphiti_does(client, prompt_name) == {'name': 'Alice'}

        [sent] = luna_rig.proxy.requests_to('/responses')
        body = sent['json_body']
        assert body['model'] == LUNA_MODEL
        assert body['reasoning'] == {'effort': 'low'}
        assert 'temperature' not in body
        assert 'verbosity' not in body.get('text', {})
        assert body['max_output_tokens'] == luna_rig.cfg.llm.max_tokens
        assert _authorization(sent) == f'Bearer {PLAN_KEY}'
        assert luna_rig.api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize('prompt_name', [
        'dedupe_edges.resolve_edge',
        'dedupe_nodes.nodes',
        'extract_nodes.extract_attributes',
        'extract_edges.extract_attributes',
    ])
    async def test_every_other_prompt_stays_on_the_api_key(
        self, luna_rig: _RouteRig, prompt_name: str,
    ) -> None:
        async with _built(luna_rig.cfg, gated_http_client_for=luna_rig.gate()) as client:
            with extraction_category_scope(_ENTITIES):
                await _call(client, prompt_name)

        [sent] = luna_rig.api.requests_to('/responses')
        assert sent['json_body']['model'] == 'gpt-4o-mini'
        assert _authorization(sent) == 'Bearer test-key'
        assert luna_rig.proxy_saw_nothing()

    @pytest.mark.asyncio
    async def test_each_clients_tokens_are_credited_to_its_model(self, luna_rig: _RouteRig) -> None:
        async with (
            _built(luna_rig.cfg, gated_http_client_for=luna_rig.gate()) as client,
            measure_llm_tokens(client) as m,
        ):
            with extraction_category_scope(_ENTITIES):
                await _call_as_graphiti_does(client, _SUMMARIES)
                await _call(client, 'dedupe_edges.resolve_edge')

        assert m.by_model == {
            'gpt-4o-mini': LlmTokenUsage(5, 1, 1),
            LUNA_MODEL: LlmTokenUsage(30, 10, 1),
        }

    @pytest.mark.asyncio
    async def test_the_route_is_logged_naming_its_prompts_without_its_key(
        self, luna_rig: _RouteRig, caplog,
    ) -> None:
        with caplog.at_level(logging.INFO, logger=graphiti_client_module.logger.name):
            async with _built(luna_rig.cfg, gated_http_client_for=luna_rig.gate()):
                pass

        [line] = [
            r.getMessage() for r in caplog.records
            if r.getMessage().startswith('Graphiti LLM:') and _ENTITIES.value in r.getMessage()
        ]
        assert LUNA_MODEL in line
        assert 'effort low' in line
        assert luna_rig.proxy.base_url in line
        for prompt_name in LUNA_PROMPTS:
            assert prompt_name in line
        assert PLAN_KEY not in line


def _route_warnings(caplog) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.WARNING and 'decisions_and_rationale' in r.getMessage()
    ]


class TestAnUnbuildableRouteIsOff:
    @staticmethod
    async def _assert_off(rig: _RouteRig, caplog, **kwargs: Any) -> None:
        with caplog.at_level(logging.WARNING, logger=graphiti_client_module.logger.name):
            async with _built(rig.cfg, **kwargs) as client:
                assert type(client) is OpenAIClient
                with extraction_category_scope(_DECISIONS):
                    await _call(client, 'extract_edges.edge')

        warnings = _route_warnings(caplog)
        assert len(warnings) == 1, warnings
        assert rig.proxy_saw_nothing()
        assert rig.nothing_carried_the_route_model()

    @pytest.mark.asyncio
    async def test_on_the_anthropic_arm(self, rig: _RouteRig, caplog) -> None:
        rig.cfg.llm.provider = 'anthropic'
        rig.cfg.llm.providers.anthropic = AnthropicProviderConfig(api_key='anthropic-test-key')

        with caplog.at_level(logging.WARNING, logger=graphiti_client_module.logger.name):
            async with _built(rig.cfg, gated_http_client_for=rig.gate()) as client:
                assert client is not None
                assert not isinstance(client, CategoryRoutedLLMClient)

        [warning] = _route_warnings(caplog)
        assert "'anthropic'" in warning
        assert rig.proxy_saw_nothing()

    @pytest.mark.asyncio
    async def test_when_the_gate_does_not_gate_the_routes_url(self, rig: _RouteRig, caplog) -> None:
        rig.set_route(api_url='http://127.0.0.1:9/v1')
        await self._assert_off(rig, caplog, gated_http_client_for=rig.gate())

    @pytest.mark.asyncio
    @pytest.mark.parametrize('unset', ['api_url', 'api_key'])
    async def test_without_its_url_or_key(self, rig: _RouteRig, caplog, unset: str) -> None:
        rig.set_route(**{unset: None})
        await self._assert_off(rig, caplog, gated_http_client_for=rig.gate())


class TestACallerWithoutAGateBuildsNoRoute:
    @pytest.mark.asyncio
    async def test_it_gets_the_default_client_and_no_route_log(self, rig: _RouteRig, caplog) -> None:
        with caplog.at_level(logging.DEBUG):
            async with _built(rig.cfg) as client:
                assert type(client) is OpenAIClient
                with extraction_category_scope(_DECISIONS):
                    await _call(client, 'extract_edges.edge')

        [sent] = rig.api.requests_to('/responses')
        assert sent['json_body']['model'] == 'gpt-4o-mini'
        assert rig.proxy_saw_nothing()
        assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []
        assert [r.getMessage() for r in caplog.records if 'is OFF' in r.getMessage()] == []


class TestARouteKeyMustBeAMemoryCategory:
    @pytest.mark.parametrize('gated', [True, False])
    @pytest.mark.parametrize('key', ['not_a_category'])
    def test_any_other_key_is_refused_by_name(self, rig: _RouteRig, key: str, gated: bool) -> None:
        route = rig.cfg.llm.extraction_routes.pop('decisions_and_rationale')
        rig.cfg.llm.extraction_routes[key] = route
        gate = {'gated_http_client_for': rig.gate()} if gated else {}

        with pytest.raises(ValueError, match=key):
            build_llm_client(rig.cfg, **gate)

    @pytest.mark.asyncio
    async def test_a_mem0_primary_category_builds_a_route(self, rig: _RouteRig) -> None:
        procedural = MemoryCategory.procedural_knowledge
        rig.cfg.llm.extraction_routes.update(luna_routed_to(rig.proxy.base_url, procedural.value))

        async with _built(rig.cfg, gated_http_client_for=rig.gate()) as client:
            assert isinstance(client, CategoryRoutedLLMClient)
            assert procedural in client.routes
            with extraction_category_scope(procedural):
                await _call(client, 'extract_edges.edge')

        [sent] = rig.proxy.requests_to('/responses')
        assert sent['json_body']['model'] == LUNA_MODEL
        assert rig.api.requests == []
