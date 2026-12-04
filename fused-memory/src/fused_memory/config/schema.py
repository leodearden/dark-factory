"""Configuration schemas with pydantic-settings and YAML support."""

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from shared.config_models import UsageCapConfig

from fused_memory.config.checkout_anchor import anchor_at_checkout
from fused_memory.config.overlay import (
    OVERLAY_ENV_VAR,
    PROVENANCE_FIELD,
    ConfigOverlayProvenance,
    load_overlay,
    merge_overlay,
)
from fused_memory.config.request_attempts import RequestAttemptsConfig
from fused_memory.config.retired_keys import drop_retired_keys
from fused_memory.live_workflow_thresholds import DEFAULT_MAX_WORKTREE_AGE_HOURS
from fused_memory.pack_bounds import PACK_MAX_ITEMS, PACK_MAX_UNION_KEYS

# The ONE topic-slug namespace (task 3198, PRD D4). Imported from the
# stdlib-only leaf, NOT from fused_memory.memory_metadata: that module
# imports backends.mem0_client, which imports THIS module at module scope,
# so the direct import raises (measured)
#   ImportError: cannot import name 'FusedMemoryConfig'
#                from 'fused_memory.config.schema'
# and would additionally make config loading require the mem0 SDK.
from fused_memory.topic_slug import (
    TOPIC_SLUG_MAX_LEN,
    TOPIC_SLUG_RE,
    is_valid_topic_slug,
)

# Config path used when the ``CONFIG_PATH`` env var is unset. Single-sourced here
# so both ``settings_customise_sources`` (the actual loader) and the reload_config
# MCP tool's ``config_path`` disposition field agree on the file actually read —
# otherwise the tool could report ``config_path=None`` while the reload silently
# read and applied leaves from this default file.
DEFAULT_CONFIG_PATH = 'config/config.yaml'

# Task 3049 amendment: ceiling (and default) for
# ReconciliationConfig.max_backlog_remediation_deferrals.
#
# Deferring the inline remediation pass is a THROUGHPUT lever, and it must not
# become an escalation-semantics change: a deferred cycle writes one completed
# run instead of two, so after D consecutive deferrals the cycle that finally
# remediates sees D deferred parents + this cycle's parent + this cycle's OWN
# remediation run (which completes and persists its stage reports before the
# escalation gate reads the count) = D + 2 completed runs re-flagging the
# finding.  Keeping D + 2 below
# reconciliation.harness._INTEGRITY_FINDING_RECURRENCE_THRESHOLD (= 4) — i.e.
# D <= 1 — keeps that counter meaning 'recurs DESPITE remediation'.  The
# un-deferred baseline is D = 0 → 2, so escalation still needs a second failed
# remediation, exactly as without this lever.
#
# Restated here rather than imported because config.schema must not import the
# reconciliation harness (which imports this module).  The derivation is pinned
# against the live harness constant by a runtime test in tests/test_harness.py,
# and the harness independently clamps to the same ceiling at the point of use.
MAX_BACKLOG_REMEDIATION_DEFERRALS_CEILING = 1


class YamlSettingsSource(PydanticBaseSettingsSource):
    """Custom settings source for loading from YAML files."""

    def __init__(self, settings_cls: type[BaseSettings], config_path: Path | None = None):
        super().__init__(settings_cls)
        self.config_path = config_path or Path('config.yaml')

    def _expand_env_vars(self, value: Any) -> Any:
        """Recursively expand environment variables in configuration values."""
        if isinstance(value, str):
            pattern = r'\$\{([^:}]+)(:([^}]*))?\}'

            def replacer(match):
                var_name = match.group(1)
                default_value = match.group(3) if match.group(3) is not None else ''
                return os.environ.get(var_name, default_value)

            full_match = re.fullmatch(pattern, value)
            if full_match:
                result = replacer(full_match)
                if isinstance(result, str):
                    lower_result = result.lower().strip()
                    if lower_result in ('true', '1', 'yes', 'on'):
                        return True
                    elif lower_result in ('false', '0', 'no', 'off'):
                        return False
                    elif lower_result == '':
                        return None
                return result
            else:
                return re.sub(pattern, replacer, value)
        elif isinstance(value, dict):
            return {k: self._expand_env_vars(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [self._expand_env_vars(item) for item in value]
        return value

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        # Resolution handled in __call__; satisfy abstract interface with no-op.
        return (None, field_name, False)

    def __call__(self) -> dict[str, Any]:
        base = self._load_base()
        overlay = load_overlay(os.environ, self.settings_cls)
        if overlay is None:
            return base
        merged = merge_overlay(base, self._expand(overlay.data, overlay.provenance.path))
        merged[PROVENANCE_FIELD] = overlay.provenance.model_dump()
        return merged

    def _load_base(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return {}
        try:
            with open(self.config_path, encoding='utf-8') as f:
                raw_config = yaml.safe_load(f) or {}
        except (yaml.YAMLError, OSError) as e:
            raise RuntimeError(f'Failed to load configuration from {self.config_path}: {e}') from e
        if isinstance(raw_config, dict) and PROVENANCE_FIELD in raw_config:
            raise _provenance_forged(str(self.config_path))
        return self._expand(raw_config, self.config_path)

    def _expand(self, raw_config: Any, source: Path | str) -> Any:
        try:
            return self._expand_env_vars(raw_config)
        except Exception as e:
            raise RuntimeError(
                f'Failed to expand environment variables in {source}: {e}'
            ) from e


def _provenance_forged(source: str) -> RuntimeError:
    return RuntimeError(
        f'{source} sets the reserved key {PROVENANCE_FIELD!r}. Only the loader writes '
        f'it, from the overlay {OVERLAY_ENV_VAR} names; remove it from {source}.'
    )


class _ProvenanceRefusingSource(PydanticBaseSettingsSource):
    """``inner``'s values, refused whole if they set the loader-only provenance field."""

    def __init__(self, inner: PydanticBaseSettingsSource, source: str) -> None:
        super().__init__(inner.settings_cls)
        self._inner = inner
        self._source = source

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        return self._inner.get_field_value(field, field_name)

    def __call__(self) -> dict[str, Any]:
        values = self._inner()
        if PROVENANCE_FIELD in values:
            raise _provenance_forged(self._source)
        return values


# --- Shared leaf normalisers ---

def blank_means_inherit(value: str | None) -> str | None:
    """None for a blank inheriting leaf, its one spelling of inherit.

    Validators apply it when a config is built, and resolvers again at use.
    """
    if value is None or not value.strip():
        return None
    return value


# --- Server ---

# Mirrors fused_memory.server.main._FORCE_EXIT_BUDGET and
# _SYSTEMD_TIMEOUT_STOP_SECS (survey finding D1). Duplicated here as literals
# rather than imported: main.py imports FusedMemoryConfig from this module, so
# importing main.py here would be circular. Parity with main.py's constants is
# enforced by TestShutdownBudgetArithmetic::test_schema_mirror_constants_match_main
# in tests/test_server_shutdown.py — update both sides together.
_MIRROR_FORCE_EXIT_BUDGET = 75.0
_MIRROR_SYSTEMD_TIMEOUT_STOP_SECS = 90.0


class ServerConfig(BaseModel):
    """Server configuration."""

    transport: Literal['http', 'stdio', 'sse'] = Field(default='http', description='Transport: http, stdio, or sse')
    host: str = Field(default='127.0.0.1', description='Bind host of the MCP and recon-report listeners (loopback by default)')
    port: int = Field(default=8002, description='Server port (canonical: 8002)')
    stateless_http: bool = Field(default=True, description='Stateless HTTP mode (no sessions)')
    json_response: bool = Field(default=False, description='JSON responses instead of SSE')
    keepalive_timeout: int = Field(default=30, description='HTTP keep-alive timeout in seconds')
    graceful_shutdown_timeout: int = Field(
        default=10,
        description=(
            'Bounds uvicorn.Server timeout_graceful_shutdown (seconds the server '
            'waits for in-flight connections to finish before forcing shutdown). '
            'Without this bound the wait is unbounded and _graceful_shutdown/the '
            'force-exit watchdog become unreachable. default + _FORCE_EXIT_BUDGET '
            '(75s) must stay under systemd TimeoutStopSec (90s) so the in-process '
            'watchdog provably fires before systemd SIGKILLs the cgroup.'
        ),
    )
    thread_warn_threshold: int = Field(
        default=60,
        description=(
            'Threshold above which thread_monitor emits a WARNING (with snapshot breakdown). '
            'Above the observed ~40-thread normal but low enough to flag a real leak quickly.'
        ),
    )
    loop_lag_warn_ms: int = Field(
        default=1000,
        description=(
            'Event-loop scheduling overshoot (ms) above which the on-loop heartbeat '
            '(server/background_loops.py::_loop_lag_monitor) emits a WARNING instead '
            'of an INFO line. Sits two '
            'orders of magnitude above the observed idle baseline (a few ms) and an '
            'order of magnitude below the 15-43s stalls of task 3778, so it neither '
            'cries wolf nor misses a real wedge. The complement to '
            'thread_warn_threshold: that one watches thread growth, this one watches '
            'whether the loop is still being scheduled at all. Not hot-reloadable '
            '(server/background_loops.py::start_loop_lag_monitor captures it by value '
            'at spawn, like '
            'thread_warn_threshold) — a tuned value takes effect at the next restart.'
        ),
    )
    recon_report_port: int = Field(
        default=8003,
        description='Second uvicorn port for the recon_report MCP namespace (PRD §12 OQ1)',
    )

    @model_validator(mode='after')
    def _validate_port_uniqueness(self) -> 'ServerConfig':
        """Ensure recon_report_port and port are distinct.

        If an operator misconfigures both to the same value the second uvicorn
        server fails to bind, asyncio.gather raises at startup, and the failure
        mode would be non-obvious.  Catching it at config-load time surfaces a
        clear error message immediately.
        """
        if self.recon_report_port == self.port:
            raise ValueError(
                f'recon_report_port ({self.recon_report_port}) must differ from '
                f'port ({self.port}): both uvicorn servers cannot bind to the same port.'
            )
        return self

    @model_validator(mode='after')
    def _validate_graceful_shutdown_timeout_budget(self) -> 'ServerConfig':
        """Fail fast on a graceful_shutdown_timeout that breaks the D1 shutdown
        budget invariant, instead of silently discovering it at systemd SIGKILL
        time.

        The bounded uvicorn graceful-shutdown wait runs BEFORE
        _shutdown_with_watchdog arms the force-exit timer, so worst-case
        shutdown is approximately graceful_shutdown_timeout + _FORCE_EXIT_BUDGET.
        That must stay strictly under systemd's TimeoutStopSec so the
        in-process force-exit watchdog provably fires before systemd SIGKILLs
        the cgroup (preserving exit-code control: exit 0 for operator stop).
        The default (10) satisfies this with 5s of margin; an operator
        override is otherwise unconstrained and could silently violate it.
        """
        if self.graceful_shutdown_timeout <= 0:
            raise ValueError(
                f'graceful_shutdown_timeout ({self.graceful_shutdown_timeout}) must '
                'be a positive number of seconds.'
            )
        budget = self.graceful_shutdown_timeout + _MIRROR_FORCE_EXIT_BUDGET
        if budget >= _MIRROR_SYSTEMD_TIMEOUT_STOP_SECS:
            raise ValueError(
                f'graceful_shutdown_timeout ({self.graceful_shutdown_timeout}) + '
                f'force-exit budget ({_MIRROR_FORCE_EXIT_BUDGET}s) = {budget}s, which '
                f'is not less than systemd TimeoutStopSec '
                f'({_MIRROR_SYSTEMD_TIMEOUT_STOP_SECS}s). systemd would SIGKILL the '
                'cgroup before the in-process force-exit watchdog fires, losing '
                'exit-code control. Lower graceful_shutdown_timeout so the sum stays '
                'under the systemd timeout.'
            )
        return self


# --- LLM ---

_RETIRED_OPENAI_PROVIDER_KEYS: frozenset[str] = frozenset({'organization_id'})


class OpenAIProviderConfig(BaseModel):
    api_key: str | None = None
    api_url: str = 'https://api.openai.com/v1'

    @model_validator(mode='before')
    @classmethod
    def _drop_retired_keys(cls, data: object) -> object:
        return drop_retired_keys(
            data,
            section='llm.providers.openai or embedder.providers.openai',
            retired=_RETIRED_OPENAI_PROVIDER_KEYS,
        )


class AnthropicProviderConfig(BaseModel):
    api_key: str | None = None
    api_url: str = 'https://api.anthropic.com'


class LLMProvidersConfig(BaseModel):
    openai: OpenAIProviderConfig | None = None
    anthropic: AnthropicProviderConfig | None = None


# The graphiti_core 0.28.2 prompts a route may carry (node_operations.py::_call_extraction_llm, edge_operations.py::extract_edges, node_operations.py::_process_summary_flight).
RoutedPromptName = Literal[
    'extract_nodes.extract_message',
    'extract_nodes.extract_text',
    'extract_nodes.extract_json',
    'extract_edges.edge',
    'extract_nodes.extract_summaries_batch',
]


class ExtractionRouteConfig(BaseModel):
    """One category's graphiti route: the prompts it carries, and the model, effort, endpoint and key they ride."""

    model_config = ConfigDict(extra='forbid')

    model: str = Field(description="Model the route's prompts are sent to.")
    reasoning_effort: Literal['low', 'medium', 'high'] = Field(
        description='reasoning.effort sent on every routed call, with no temperature.',
    )
    prompt_names: frozenset[RoutedPromptName] = Field(
        min_length=1,
        description='The graphiti prompt_names this route carries; every other prompt stays on llm.model.',
    )
    api_url: str | None = Field(
        default=None,
        description=(
            'Base URL of the route; it is built only when this is the plan proxy the plan-route gate '
            'gates and both api_url and api_key are set (graphiti_client.py::build_llm_client).'
        ),
    )
    api_key: str | None = Field(default=None, description='Bearer key for api_url; blank is unset.')

    @field_validator('api_url', 'api_key')
    @classmethod
    def _blank_is_unset(cls, value: str | None) -> str | None:
        return blank_means_inherit(value)


class LLMConfig(BaseModel):
    """LLM configuration — shared by both backends."""

    provider: Literal['openai', 'anthropic'] = Field(default='openai')
    model: str = Field(default='gpt-4o-mini')
    temperature: float | None = Field(default=None)

    # Output-token budget per LLM request. Authoritative on EVERY arm that
    # reads it: graphiti `client_class='openai'`, graphiti
    # `client_class='openai_generic'`, the graphiti anthropic arm, and mem0's
    # LLM (backends/mem0_client.py).
    #
    # Before task 3864 the default 'openai' arm silently substituted
    # graphiti-core's DEFAULT_MAX_TOKENS (16384) — the configured value was
    # accepted and dropped, because BaseOpenAIClient.__init__ re-assigns
    # self.max_tokens from its own parameter after super().__init__ had read it
    # off the config object. Only the constructor kwarg reaches the wire, and
    # backends/graphiti_client.py now passes it (as the generic arm has since
    # task 3715).
    #
    # The default stays 4096 DELIBERATELY. This is a SHARED knob: raising it to
    # match the old observed behaviour of one arm would silently raise the
    # anthropic arm and mem0 too, and Anthropic rejects a max_tokens above a
    # model's output ceiling with a hard 400 (claude-3-opus caps at 4096).
    #
    # Exhaustion is LOUD, not silent: graphiti's LLM client raises
    # `Output length exceeded max tokens <N>` (or a truncated body fails
    # json.loads), which graphiti retries and the durable queue then
    # dead-letters visibly. Remedy: raise this value and restart (llm.* is
    # restart-tier — absent from config/reload.py's RELOADABLE_FIELDS).
    max_tokens: int = Field(default=4096)
    providers: LLMProvidersConfig = Field(default_factory=LLMProvidersConfig)
    extraction_routes: dict[str, ExtractionRouteConfig] = Field(
        default_factory=dict,
        description=(
            'Keyed by a MemoryCategory value, validated where consumed '
            '(graphiti_client.py::build_llm_client): schema.py cannot import fused_memory.models '
            'without an import cycle.'
        ),
    )

    # Which graphiti-core LLM client to construct on the `provider='openai'`
    # branch (it does NOT affect the anthropic branch).
    #   'openai'         — graphiti's OpenAIClient, which drives the Responses
    #                      API (client.responses.create). The shipped default;
    #                      unchanged behaviour.
    #   'openai_generic' — graphiti's OpenAIGenericClient, which drives
    #                      chat.completions. Required for OpenAI-compatible
    #                      local endpoints (llama.cpp, vLLM, LM Studio, …),
    #                      which serve chat.completions but not the Responses
    #                      API. Selecting it also skips the
    #                      check_openai_responses_api() preflight, which guards
    #                      a surface this client never touches.
    client_class: Literal['openai', 'openai_generic'] = Field(default='openai')

    # Structured-output request mode. Applies ONLY when
    # client_class='openai_generic'; ignored on the 'openai' and anthropic arms.
    #   'auto'        — graphiti-core 0.28.2's stock, response_model-driven
    #                   selection: response_format is {'type': 'json_schema'}
    #                   when a response_model is passed, {'type': 'json_object'}
    #                   otherwise.
    #   'json_object' — force {'type': 'json_object'} unconditionally. Needed
    #                   for the llama.cpp MoE arm, which SILENTLY ignores
    #                   $ref/$defs in a json_schema response_format
    #                   (llama.cpp#21228) and so returns off-schema JSON with no
    #                   error. graphiti-core 0.28.2 ships no upstream knob for
    #                   this — mode is purely response_model-driven — which is
    #                   why we own the forcing wrapper
    #                   (backends/llm_clients.ForceJsonObjectOpenAIGenericClient).
    structured_output_mode: Literal['auto', 'json_object'] = Field(default='auto')

    @model_validator(mode='after')
    def _structured_output_mode_requires_the_generic_client(self):
        """Reject a structured_output_mode that no client would ever honour.

        ``structured_output_mode`` is read on exactly one arm of
        ``build_llm_client`` — the ``client_class='openai_generic'`` one. An
        operator who uncomments ``structured_output_mode: "json_object"`` in
        config.yaml but forgets ``client_class: "openai_generic"`` would
        otherwise get stock Responses-API behaviour with no warning, no log
        line and no error, and then debug the very llama.cpp $ref failure the
        knob was supposed to have fixed. Silent inertness is exactly what
        docs/legibility/design-invariants.md's no-silent-fail-soft forbids, so
        the mismatch is a hard config error.

        Note this only fires at CONSTRUCTION. pydantic does not re-run
        model validators on attribute assignment (``validate_assignment`` is
        off), so a config mutated after the fact — which is how tests and
        per-arm harnesses build variants — slips past. ``build_llm_client``
        carries the matching runtime warning for that path.
        """
        if self.structured_output_mode != 'auto' and self.client_class != 'openai_generic':
            raise ValueError(
                f"llm.structured_output_mode={self.structured_output_mode!r} requires "
                f"llm.client_class='openai_generic', but client_class is "
                f'{self.client_class!r}. The mode is read only when building '
                'graphiti-core\'s OpenAIGenericClient; on any other arm it would be '
                "silently ignored. Set client_class: 'openai_generic' alongside it, or "
                "leave structured_output_mode at its 'auto' default."
            )
        return self


# --- Embedder ---

class EmbedderProvidersConfig(BaseModel):
    openai: OpenAIProviderConfig | None = None


class EmbedderConfig(BaseModel):
    """Embedder configuration — shared by both backends."""

    provider: Literal['openai'] = Field(default='openai')
    model: str = Field(default='text-embedding-3-small')
    dimensions: int = Field(default=1536)
    providers: EmbedderProvidersConfig = Field(default_factory=EmbedderProvidersConfig)
    request_attempts: RequestAttemptsConfig = Field(
        default_factory=RequestAttemptsConfig,
        description=(
            'Per-attempt deadline and attempt count of every embedder client. '
            'FusedMemoryConfig rejects a schedule whose stalled ceiling reaches '
            'queue.backend_write_timeout_seconds. Read at client construction, '
            'so a change needs a restart.'
        ),
    )


# --- Graphiti backend ---

class FalkorServerAlarmConfig(BaseModel):
    """Cadence and patience of ``services/falkor_server_alarm.py``.

    Restart-only: absent from ``config/reload.py::RELOADABLE_FIELDS``, because
    the alarm captures these at construction.
    """

    check_interval_seconds: float = Field(
        default=60.0, gt=0,
        description='Seconds between two reads of the FalkorDB server identity and settings.',
    )
    unreadable_alarm_after_seconds: float = Field(
        default=600.0, gt=0,
        description=(
            'Seconds the reads must keep failing before an unreadable alarm files. '
            "A restart's LOADING window answers errors for its whole length: 165 s "
            "measured 2026-10-30 at that day's data size."
        ),
    )
    read_timeout_seconds: float = Field(
        default=10.0, gt=0,
        description='Bound on each read; a read that outlasts it counts as a read error.',
    )


class FalkorDBProviderConfig(BaseModel):
    uri: str = 'redis://localhost:6379'
    password: str | None = None
    # database is ignored in shared-server mode — graph name is derived from
    # group_id at request time.  Kept for backward-compat with existing configs.
    database: str | None = None
    expected_graph_timeout_ms: int = 30000
    socket_timeout_seconds: float = Field(
        default=130.0,
        description=(
            'Socket timeout of the FalkorDB connection. FusedMemoryConfig rejects '
            'a value not above both queue.backend_read_timeout_seconds and '
            'queue.backend_write_timeout_seconds, so a slow Cypher call fails on '
            'its named budget rather than on a socket error.'
        ),
    )
    server_alarm: FalkorServerAlarmConfig = Field(default_factory=FalkorServerAlarmConfig)


class GraphitiBackendConfig(BaseModel):
    """Graphiti / FalkorDB backend configuration."""

    provider: Literal['falkordb'] = Field(default='falkordb')
    falkordb: FalkorDBProviderConfig = Field(default_factory=FalkorDBProviderConfig)


# --- Mem0 backend ---

class Mem0BackendConfig(BaseModel):
    """Mem0 / Qdrant backend configuration."""

    qdrant_url: str = Field(default='http://localhost:6333')
    collection_prefix: str = Field(default='fused')
    persist_history: bool = Field(
        default=True,
        description=(
            'When False, mem0 keeps its change history in a private in-memory '
            'SQLite DB that dies with the instance, instead of the '
            'process-shared $MEM0_DIR/history.db. For tests and scratch runs, '
            'where the shared file is xdist-contended or read-only in the '
            'sandbox; leave it True in production, because out-of-band readers '
            'such as fused-memory/scripts/build_write_triage_v2_soak_baseline.py '
            'read the shared file. Restart-only: Mem0Backend reads it once, '
            'when it creates the instance for a project.'
        ),
    )


# --- Routing ---

class RoutingConfig(BaseModel):
    """Write/read routing configuration."""

    confidence_threshold: float = Field(default=0.7)
    use_heuristics: bool = Field(default=True)
    llm_fallback: bool = Field(default=True)
    openai_api_url: str | None = Field(
        default=None,
        description=(
            "The routing LLM's own OpenAI-compatible endpoint, used by "
            'add_memory auto-classification and read routing. None or blank '
            'INHERITS llm.providers.openai.api_url, resolved at use by '
            'routing/openai_client.py::LazyOpenAIClient. Restart-only: each '
            'owner caches its client.'
        ),
    )
    openai_api_key: str | None = Field(
        default=None,
        description=(
            "The routing LLM's own API key. None or blank INHERITS "
            'llm.providers.openai.api_key. Restart-only, like openai_api_url.'
        ),
    )
    model: str | None = Field(
        default=None,
        description=(
            "The routing LLM's own model. None or blank INHERITS llm.model. A set "
            'model is a pin that never inherits an endpoint: it requires both '
            'openai_api_url and openai_api_key, else routing degrades to its '
            'non-LLM path (routing/openai_client.py::routing_endpoint). '
            'Restart-only, like openai_api_url.'
        ),
    )
    reasoning_effort: Literal['low', 'medium', 'high'] | None = Field(
        default=None,
        description=(
            'The reasoning effort the routing call sends to the pinned '
            'routing.model, which it requires: an effort on the inherited '
            'llm.model is refused at load. None KEEPS the non-reasoning '
            'request: temperature 0.0 and max_tokens. Set, it is sent with '
            'max_completion_tokens and no temperature '
            '(routing/openai_client.py::routing_chat_params). Restart-only, '
            'like openai_api_url.'
        ),
    )

    @field_validator('openai_api_url', 'openai_api_key', 'model')
    @classmethod
    def _blank_leaf_inherits(cls, value: str | None) -> str | None:
        return blank_means_inherit(value)

    @model_validator(mode='after')
    def _effort_needs_a_pinned_model(self) -> 'RoutingConfig':
        """The API refuses reasoning_effort for a non-reasoning model, and the routing layer degrades
        every such call to its non-LLM path, so an effort on the inherited llm.model fails at load."""
        if self.reasoning_effort is not None and self.model is None:
            raise ValueError(
                f'routing.reasoning_effort {self.reasoning_effort!r} requires routing.model; '
                'an effort is never sent to the inherited llm.model',
            )
        return self


# --- Plan route ---

class PlanRouteConfig(BaseModel):
    """The ChatGPT-plan proxy that every plan-routed call goes through (task 9944)."""

    proxy_url: str | None = Field(
        default=None,
        description='Base URL of the plan proxy; a call whose base_url equals it is gated on the cap.',
    )
    probe_interval_seconds: float = Field(
        default=900.0,
        gt=0,
        description='Longest wait between probes of a capped plan, however far off its reset is.',
    )

    @field_validator('proxy_url')
    @classmethod
    def _blank_proxy_url_is_unset(cls, value: str | None) -> str | None:
        return blank_means_inherit(value)


# --- Queue ---

class QueueConfig(BaseModel):
    """Durable write queue configuration."""

    semaphore_limit: int = Field(default=3)
    workers_per_group: int = Field(default=1)
    graphiti_max_coroutines: int = Field(default=5)
    max_attempts: int = Field(default=5)
    retry_base_seconds: float = Field(default=5.0)
    retry_max_delay_seconds: float = Field(default=300.0)
    # Error-aware retry budget (task 1936): known-transient errors (e.g. a
    # connection reset or backend timeout) get this longer attempts ceiling
    # instead of max_attempts. Keep this default list in sync with
    # durable_queue.DEFAULT_TRANSIENT_ERROR_NAMES — drift is caught by
    # test_config_schema.py::
    # TestQueueConfigTransientErrorFields::test_transient_error_names_matches_durable_queue_default.
    #
    # Task 3585 removed the not-found family (NodeNotFoundError,
    # EdgeNotFoundError, EdgesNotFoundError) from this default. The evidence
    # and the reinstatement condition live in exactly one place — beside
    # DEFAULT_TRANSIENT_ERROR_NAMES in durable_queue.py — so the two copies of
    # the LIST never grow two divergent copies of the ARGUMENT.
    transient_max_attempts: int = Field(default=12)
    transient_error_names: list[str] = Field(default_factory=lambda: [
        'TimeoutError',
        'ConnectionError',
        'ConnectionResetError',
        'ServerDisconnectedError',
        'OperationalError',
        'APITimeoutError',
    ])
    write_timeout_seconds: float = Field(default=120.0)
    backend_read_timeout_seconds: float = Field(default=30.0)
    backend_write_timeout_seconds: float = Field(default=120.0)
    search_timeout_seconds: float = Field(default=15.0)
    # A relative value is anchored at the checkout root at load
    # (config/checkout_anchor.py::anchor_at_checkout), never the process CWD (task 10210).
    data_dir: str = Field(default='./data/queue', validate_default=True)

    @field_validator('data_dir')
    @classmethod
    def _anchor_data_dir(cls, value: str) -> str:
        return anchor_at_checkout(value)

    @model_validator(mode='after')
    def _validate_transient_max_attempts(self) -> 'QueueConfig':
        """A known-transient error must never get a shorter retry budget than
        an ordinary error — the inverse of this feature's intent (task 1936).

        The ``DurableWriteQueue`` constructor only falls back to
        ``max(max_attempts, 12)`` when ``transient_max_attempts`` is omitted
        entirely; an explicit-but-too-low override would otherwise pass
        through uncaught. Enforce the invariant here, at config-load time.
        """
        if self.transient_max_attempts < self.max_attempts:
            raise ValueError(
                f'transient_max_attempts ({self.transient_max_attempts}) must be >= '
                f'max_attempts ({self.max_attempts}): a known-transient error must not '
                'receive a shorter retry budget than an ordinary error.'
            )
        return self


# --- Write journal ---

class WriteJournalConfig(BaseModel):
    """Retention horizons and prune budgets for the write journal's tables.

    RESTART-ONLY BY CONSTRUCTION. Every table with a horizon is pruned once at
    startup (``services/journal_retention.py``) and ``write_ops`` again every
    ``prune_interval_seconds`` (``services/write_ops_retention.py``); both
    capture this section once at startup, so nothing re-reads it afterwards.
    ``config/reload.py::RELOADABLE_FIELDS`` is an opt-in allowlist and this
    section is deliberately absent from it, which makes a changed leaf report
    ``restart_required`` — honest, rather than a leaf advertised hot-reloadable
    while silently ignoring reloads.

    The three write_ops horizons (read/search/write) are not interchangeable,
    and the asymmetry is the whole point: see
    ``services/write_journal.py::prune_write_ops`` for the measured row-mix
    that set them.
    """

    #: Non-search reads (``get_task``/``get_tasks``/``get_statuses``/
    #: ``get_external_statuses``) — 97.9% of the table with no downstream
    #: consumer, so this is incident-forensics headroom and nothing more.
    #: Since task 5405 this governs less than it did: see the ``write_journal``
    #: block of ``fused-memory/config/config.yaml``.
    read_retention_days: float = Field(default=30.0, gt=0)
    #: ``search`` reads — 1.36% of the table and the SOLE data source for leaf
    #: eta's write-after-miss metric (task 3213) and leaf theta's retro corpus
    #: (task 3214), both of which evaluate over trailing baseline windows.
    search_retention_days: float = Field(default=365.0, gt=0)
    #: Writes — the durable audit trail joined by ``causation_id``; 0.73% of
    #: volume, so a long horizon costs essentially nothing. Also governs
    #: ``backend_ops``, the Layer-2 half of each write.
    write_retention_days: float = Field(default=730.0, gt=0)
    #: Rows deleted per transaction. Each batch commits separately so the
    #: write lock is released between batches, which makes one batch the
    #: longest a journalled tool call waits behind a periodic pass; sized for
    #: that in the ``write_journal`` block of ``fused-memory/config/config.yaml``.
    prune_batch_size: int = Field(default=500, gt=0)
    #: Ceiling on one sweep. A backlog drains over successive passes and each
    #: partial run says so at WARNING. The startup sweep shares it across
    #: ``write_ops`` and ``backend_ops``.
    prune_max_rows_per_run: int = Field(default=500_000, gt=0)
    #: Wall-clock ceiling on one sweep, checked between batches. This is the
    #: bound that actually matters: the watchdog's startup grace is a TIME
    #: budget, and rows-per-second is not knowable in advance. The startup
    #: sweep shares it across ``write_ops`` and ``backend_ops``.
    prune_max_seconds: float = Field(default=30.0, gt=0)
    #: Seconds between background prune passes, each bounded by the same
    #: ``prune_max_seconds`` / ``prune_max_rows_per_run``. The sizing basis is
    #: in the ``write_journal`` block of ``fused-memory/config/config.yaml``.
    prune_interval_seconds: float = Field(default=1800.0, gt=0)
    #: ``referent_findings``, a diagnosis log whose reader (the phase-5 replay
    #: pass) re-verifies every row against the live graph, so a long horizon
    #: loses nothing.
    referent_findings_retention_days: float = Field(default=365.0, gt=0)
    #: Terminal ``mem0_intents`` (which statuses count:
    #: ``services/write_journal.py::WriteJournal.prune_mem0_intents``).
    mem0_intents_retention_days: float = Field(default=30.0, gt=0)
    #: ``idempotent_ops`` client keys, which only need to outlive the retry
    #: window they guard (``services/write_journal.py::WriteJournal.prune_idempotent_ops``).
    idempotent_ops_retention_days: float = Field(default=7.0, gt=0)

    @model_validator(mode='after')
    def _validate_search_outlives_reads(self) -> 'WriteJournalConfig':
        """Search rows must never be aged out sooner than task-read rows.

        An inversion is silently destructive rather than loudly broken: it
        would starve the only consumer these rows have while the 97.9% of the
        table that has no consumer lived longer. Rejected at load time, in the
        same posture as ``QueueConfig._validate_transient_max_attempts``.
        """
        if self.search_retention_days < self.read_retention_days:
            raise ValueError(
                f'search_retention_days ({self.search_retention_days}) must be >= '
                f'read_retention_days ({self.read_retention_days}): search rows are '
                'the only journalled reads with a downstream consumer (leaf eta), '
                'so they must not be aged out sooner than consumer-less task reads.'
            )
        return self


class WriteJournalGrowthAlarmConfig(BaseModel):
    """Ceilings for ``services/journal_growth_alarm.py``.

    Restart-only, in the same posture as ``WriteJournalConfig``: absent from
    ``config/reload.py::RELOADABLE_FIELDS``. The measured basis of both ceilings
    lives in the ``write_journal_growth_alarm`` block of
    ``fused-memory/config/config.yaml``, re-anchored on the post-task-5405
    volume.
    """

    #: On-disk bytes of ``write_journal.db`` plus its ``-wal`` / ``-shm`` sidecars.
    max_file_bytes: int = Field(default=6_442_450_944, gt=0)
    #: ``write_ops`` rows inserted in the trailing 24 h.
    max_rows_inserted_per_day: int = Field(default=75_000, gt=0)
    #: Minimum seconds between two checks. Checks ride the checkpoint loop's tick
    #: (``server/background_loops.py::CHECKPOINT_INTERVAL``), so the effective interval is
    #: this value rounded UP to a whole number of ticks: below one tick, every tick.
    check_interval_seconds: float = Field(default=3600.0, gt=0)


# --- Taskmaster ---

_RETIRED_TASKMASTER_KEYS: frozenset[str] = frozenset({
    'transport', 'command', 'args', 'cwd', 'http_url', 'tool_mode',
})


class TaskmasterConfig(BaseModel):
    """The server's primary project root, this section's only field.

    ``fused_memory/models/scope.py::configured_primary_root`` normalises it. The
    class and ``taskmaster:`` section names predate the SQLite cutover. Keys
    retired with the Taskmaster subprocess are dropped at load with a warning.
    """

    project_root: str = Field(default='.')

    @model_validator(mode='before')
    @classmethod
    def _drop_retired_keys(cls, data: object) -> object:
        return drop_retired_keys(data, section='taskmaster', retired=_RETIRED_TASKMASTER_KEYS)


# --- Task metadata write-boundary validation (task 2162, W3-β) ---

class TaskMetadataConfig(BaseModel):
    """Governs ``SqliteTaskBackend``'s write-boundary validation of ``metadata``.

    Backed by ``shared.task_metadata.parse_metadata`` (the single cross-process
    TaskMetadata schema/parser). This is a top-level config section — NOT
    nested under ``taskmaster`` — because it governs a schema shared with the
    orchestrator, not only the SQLite task store.
    """

    enforce: bool = Field(
        default=False,
        description=(
            'RED-TIER / restart-only: warn-mode when False (default) — '
            'validation violations emit a task_metadata.schema_warning log '
            'line and the write proceeds; True rejects the write with '
            'ValidationError. Not hot-reloadable.'
        ),
    )


class FollowupHoldConfig(BaseModel):
    """The follow-up hold (plans/follow-up-filing-shape-prd.md §3 decision 12)."""

    backfill_enabled: bool = Field(
        default=True,
        description=(
            'RESTART-ONLY: when True, each fused-memory start holds every pending '
            'follow-up the hold rule matches behind its project\'s holder, once per '
            'known project, before the server serves (server/background_loops.py::'
            'backfill_followup_holds_at_startup). A second start adds nothing.'
        ),
    )
    repromote_enabled: bool = Field(
        default=True,
        description=(
            'RESTART-ONLY: when True, fused-memory re-drives, in every known project, each '
            'follow-up promotion whose trigger\'s write landed without it, at startup and then '
            'every repromote_interval_seconds '
            '(server/background_loops.py::start_followup_repromote_sweep).'
        ),
    )
    repromote_interval_seconds: float = Field(
        default=900.0,
        gt=0,
        description='RESTART-ONLY: seconds between two passes of the follow-up repromote sweep.',
    )


# --- Mem0 metadata write-boundary validation (task 3195, leaf β) ---

_RETIRED_MEMORY_METADATA_KEYS: frozenset[str] = frozenset({'enforce_kind_registry'})


class MemoryMetadataConfig(BaseModel):
    """Governs ``MemoryService``'s write-boundary validation of Mem0 ``metadata``.

    Backed by ``fused_memory.memory_metadata`` (the single normative home for
    the Mem0 metadata vocabulary — PRD ``docs/prds/memory-metadata-vocabulary.md``
    V1 / INV-5). This is a top-level config section — NOT nested under
    ``reconciliation`` or ``taskmaster`` — because it governs a vocabulary
    shared beyond any one backend or caller, mirroring ``TaskMetadataConfig``
    directly above. PRD D3 names that section as its precedent for
    "census first, tiers later", so this follows it rather than inventing a
    second shape.

    ``extra='forbid'`` so a mistyped leaf fails loud at config load/reload
    rather than silently doing nothing: under ``extra='ignore'`` an operator
    who typed ``enfroce`` would get a silently-dropped key and believe
    enforcement was on.

    ``enforce_kind_registry`` was retired by task 5266 (PRD §10 OQ1 option
    (b): ``kind`` membership never rejects); a config still carrying it loads with a
    ``retired key(s)`` WARNING.

    Reload tier: ``reload.py``'s ``RELOADABLE_FIELDS`` is an opt-IN allowlist,
    so every leaf here is restart-required by default and none is listed. That
    is correct for the ``enforce`` flag and the storm-tuning leaves alike —
    the storm-tuning leaves are read once when ``MemoryService.__init__`` constructs the
    ``UnknownKeyStormDetector``, so they are captured by value and a hot
    reload genuinely would not take effect. Allowlisting them would advertise
    a reload that silently does nothing.
    """

    model_config = ConfigDict(extra='forbid')

    enforce: bool = Field(
        default=False,
        description=(
            'RED-TIER / restart-only: warn-mode when False (default) — '
            'validation violations emit a memory_metadata.schema_warning log '
            'line and the write proceeds; True rejects the write with '
            'MemoryMetadataValidationError. Not hot-reloadable.'
        ),
    )
    unknown_key_storm_threshold: int = Field(
        default=50,
        ge=1,
        description=(
            'Unknown-key census warnings from ONE (project_id, agent_id) '
            'within the window before an escalation is filed. Per-writer, not '
            'global: a storm is a DRIFTING WRITER, and a global counter would '
            'fire on healthy fleet traffic given the 1,627-key baseline while '
            'never identifying the culprit. Calibrated from leaf α\'s census '
            '(plans/memory-metadata-census-report.json, grand_total.keys.'
            'entries, excluding the mem0-managed / server-stamped / reserved '
            '/ blessed layers and x_ keys): the unknown tail is 1,604 '
            'distinct keys totalling 17,261 occurrences across the whole '
            'corpus lifetime, and its BUSIEST single key totals 545. Since '
            'this threshold is keyed per-writer-per-window, 50 from one '
            'writer in 5 minutes is far above any legitimate rate. '
            'Restart-only: read once when MemoryService builds the detector.'
        ),
    )
    unknown_key_storm_window_seconds: int = Field(
        default=300,
        ge=1,
        description=(
            'Rolling window for unknown_key_storm_threshold. Warns older than '
            'this are dropped, so a slow trickle never accumulates into a '
            'false storm. Restart-only: read once when MemoryService builds '
            'the detector.'
        ),
    )

    @model_validator(mode='before')
    @classmethod
    def _drop_retired_keys(cls, data: object) -> object:
        return drop_retired_keys(data, section='memory_metadata', retired=_RETIRED_MEMORY_METADATA_KEYS)


# --- Task status transition authority (task 2175, rho1b) ---

class TaskStatusConfig(BaseModel):
    """Governs the ``TaskInterceptor`` transition-legality gate (Table A).

    Backed by ``shared.task_transitions.is_legal_transition`` (the shared
    (from, to, actor) legality table). This is a top-level config section —
    NOT nested under ``taskmaster`` — because it governs a schema shared with
    the orchestrator, mirroring ``TaskMetadataConfig``.
    """

    enforce_transitions: bool = Field(
        default=False,
        description=(
            "RED-TIER/restart-only log-mode gate: False (default) => an "
            "illegal (from,to,actor) transition emits an 'illegal_transition "
            "would-reject' WARNING at the interceptor and the write "
            "proceeds; True => a typed illegal_transition rejection. "
            "Flipped only after the Gamma soak; not hot-reloadable."
        ),
    )


# --- Reconciliation ---

class ProceduralTopicCluster(BaseModel):
    """One known-contradictory topic for the write-time topic guard.

    A cluster is matched deterministically: an incoming add_memory write whose
    explicit ``category`` is in ``_TOPIC_GUARD_GATED_CATEGORIES``
    (``server/tools.py::create_mcp_server``) is soft-blocked when its (lowercased)
    content contains EITHER at least ``min_phrase_hits`` DISTINCT ``phrases``,
    OR any single phrase listed in ``sufficient_phrases``. The cosine
    near-duplicate guard that this topic guard complements (see
    ``procedural_knowledge_near_dup_guard_enabled`` on ``ReconciliationConfig``)
    remains ``procedural_knowledge``-only. A blocked write routes the writer
    to consolidate/update the existing entries or add context to the human gate
    task named in ``hint`` -- instead of accumulating another paraphrased,
    below-cosine-threshold restatement the semantic near-dup guard cannot catch
    (task 2845). ``extra='forbid'`` so a mistyped cluster key fails loud at config
    load/reload, never silently matches nothing.

    The ``sufficient_phrases`` arm (task 3054) exists because hits do NOT
    aggregate across clusters: a write touching one distinctive phrase in each
    of several clusters reached no cluster's ``min_phrase_hits`` and was blocked
    by none, even though each phrase unambiguously identified its own topic.
    Declaring a phrase sufficient is reserved for identifier-shaped names that
    cannot appear incidentally -- a generic token promoted this way would turn
    every passing mention into a false block. It is validated as a
    case-insensitive SUBSET of ``phrases`` and fails loud at config load for the
    same reason ``extra='forbid'`` does: the matcher only tests ``phrases``, so
    a stray entry could never fire.

    ``topic_id`` shares ONE namespace with the ``metadata.topic`` memory
    vocabulary key (PRD ``docs/prds/memory-metadata-vocabulary.md`` D4):
    both are validated by the single rule in
    :mod:`fused_memory.topic_slug`. That is what makes 3135's auto-seed
    invariant -- ``cluster.topic_id == canonical.metadata.topic`` --
    expressible at all. A snake_case ``topic_id`` could never equal a
    validated ``metadata.topic``, so the guard would load cleanly and then
    match nothing forever; the validator below turns that silent no-op
    into a config-load failure.
    """

    model_config = ConfigDict(extra='forbid')

    topic_id: str = Field(
        description=(
            'Stable identifier for this topic cluster. Shares ONE namespace with the '
            'metadata.topic memory key (PRD D4) and is validated by the same rule '
            f'({TOPIC_SLUG_RE.pattern}, max {TOPIC_SLUG_MAX_LEN} chars) from '
            'fused_memory.topic_slug, so a cluster id can equal a canonical '
            "memory's metadata.topic."
        ),
    )
    phrases: list[str] = Field(
        description=(
            'Identifying substring phrases, matched case-insensitively. A write '
            'containing >= min_phrase_hits DISTINCT phrases matches this cluster.'
        ),
    )
    min_phrase_hits: int = Field(
        default=2,
        ge=1,
        description=(
            'Number of DISTINCT phrases that must appear before a write is blocked. '
            'Default 2 so a single incidental keyword never triggers a false block.'
        ),
    )
    sufficient_phrases: list[str] = Field(
        default_factory=list,
        description=(
            'Opt-in subset of phrases that qualify this cluster ALONE, bypassing '
            'min_phrase_hits (task 3054). Reserved for phrases so distinctive they '
            'cannot appear incidentally -- identifier-shaped names like a tool or '
            'handler name -- NEVER generic tokens or common commands, which would '
            'turn every incidental mention into a false block. Every entry must '
            'also appear in phrases (compared case-insensitively); a stray entry '
            'is rejected at config load rather than silently matching nothing.'
        ),
    )
    hint: str = Field(
        default='',
        description=(
            'Optional remediation hint (e.g. the human gate task to route to). '
            'When empty, the guard substitutes a module-default hint.'
        ),
    )

    @model_validator(mode='after')
    def _validate_sufficient_phrases_subset(self) -> 'ProceduralTopicCluster':
        """Reject a ``sufficient_phrases`` entry that is not also in ``phrases``.

        Fails fast at config load/reload for the same reason
        ``extra='forbid'`` and :meth:`_validate_topic_id_slug` do: the
        matcher only ever tests ``phrases``, so a sufficient phrase absent
        from that list can never fire. The cluster would load cleanly and
        the operator's intent would be silently discarded -- a silent no-op
        is strictly worse than a loud rejection an operator can fix. This
        matters most because the cluster list is an operator-overridable,
        green-tier hot-reloadable config leaf, so a typo there would quietly
        disarm the sufficiency the operator just asked for.

        Compared case-INsensitively because phrase matching itself is
        (see :func:`~fused_memory.server.near_duplicate_guard.find_matching_topic_cluster`),
        so a mere case mismatch is not a real error and must not be a
        spurious config-load failure.

        The message quotes the offending phrase, the owning ``topic_id``,
        and the known phrase list, so an operator who trips this at load can
        fix it without reading the source.
        """
        known = {phrase.lower() for phrase in self.phrases}
        for phrase in self.sufficient_phrases:
            if phrase.lower() not in known:
                raise ValueError(
                    f'sufficient_phrases entry {phrase!r} on topic cluster '
                    f'{self.topic_id!r} is not present in that cluster\'s phrases '
                    f'({self.phrases!r}). A sufficient phrase must also be a '
                    f'matchable phrase, or it can never fire -- the matcher only '
                    f'tests phrases. Comparison is case-insensitive.'
                )
        return self

    @field_validator('topic_id')
    @classmethod
    def _validate_topic_id_slug(cls, v: str) -> str:
        """Reject a ``topic_id`` that is not a well-formed topic slug (PRD D4).

        Fails fast at config load/reload for the same reason
        ``extra='forbid'`` is on this model: the alternative is a cluster
        that loads cleanly and then matches nothing, because a snake_case
        id can never equal a validated ``metadata.topic``. A silent no-op
        guard is strictly worse than a loud rejection an operator can fix.

        ``is_valid_topic_slug`` is THE shared predicate -- deliberately
        called rather than re-expressing the regex or the cap inline, so
        the memory side and the config side cannot drift to two different
        answers (INV-5; ``tests/test_topic_slug_namespace.py`` asserts the
        identity by ``is``).

        The message quotes the offending value, the rule, and the module
        that owns it, so an operator who trips this at load can find the
        rule without reading the source.
        """
        if not is_valid_topic_slug(v):
            raise ValueError(
                f'topic_id {v!r} is not a valid topic slug: it must match '
                f'{TOPIC_SLUG_RE.pattern} and be at most {TOPIC_SLUG_MAX_LEN} '
                f'characters. topic_id shares one namespace with the '
                f'metadata.topic memory key (PRD D4); the rule lives in '
                f'fused_memory.topic_slug.'
            )
        return v


def _default_topic_guard_clusters() -> list[ProceduralTopicCluster]:
    """Seed the known-contradictory/recurring procedural_knowledge topic clusters.

    These are recurring procedural_knowledge topics that grew several
    contradictory or paraphrased entries each because every restatement
    scored BELOW the cosine near-dup threshold. The pytest-xdist cluster
    closes task 2974 -- it is the topic that originally motivated the guard
    (9 duplicates consolidated into canonical memory 8bb3eb15) but was never
    itself seeded. Two clusters (task 3013) seed architect-related families:
    report_task_already_done / main-reachable-commit, registered
    prospectively ahead of still-open gate 3011; and plan-revalidation after
    requeue/lock, gated to already-adjudicated task 2973 (canonical Mem0
    entries 6a96a020 / 974b0adb). The fourth (task 3435) seeds the
    "``ruff format`` is not an enforced gate; only ``ruff check`` / pyright
    gate commits" family, registered prospectively ahead of still-blocked
    gate 3342 -- the first cluster whose corpus spans BOTH
    ``procedural_knowledge`` and ``preferences_and_norms`` (11 + 3 of its 14
    entries), which is how it grew uncaught. The fifth (task 3862) seeds
    the "``npx pyright`` aborts with npm EACCES on /home/leo/.npm/_cacache"
    family, registered prospectively ahead of still-blocked gate 3417 -- the
    first cluster whose 21 members CONTRADICT EACH OTHER on causation rather
    than merely paraphrasing one another, which is why its phrases are keyed
    on the invariant symptom instead of the adjudicated correct diagnosis.

    RETIRED -- the two eval-worktree clusters that this seed originally
    opened with (``eval-worktree-plan-tools-missing``, gate task 2841, and
    ``eval-worktree-venv-shadowing``, gate task 2844) are BOTH deleted. Do
    not reinstate either without re-deciding the two points below; the
    absence of both ids is pinned by
    ``TestProceduralTopicGuardClustersDefault``.

    1. BOTH GATES ARE CLOSED. Each cluster's hint routed a blocked writer to
       a human gate task, and tasks 2841 and 2844 are both ``done``. A
       cluster exists to stop accretion on a topic pending an OPEN human
       review; once that review closes it is pure cost -- it soft-blocks
       writes and then hands the writer a remediation instruction pointing
       at a finished adjudication.
    2. BOTH DOUBLE-COUNTED A SPELLING VARIANT. Each carried the concept
       "the eval worktree" as TWO phrase strings (``eval-worktree`` and
       ``eval worktree``) at ``min_phrase_hits=2``, so a note that merely
       named the eval worktree in both spellings scored 2 and was blocked
       with no plan-tools / venv / shadowing content in it at all. This is
       the same defect class the one-occurrence invariant test guards
       (``test_no_two_seeded_phrases_can_share_one_occurrence``)
       but it slips past that test, because the two spellings are siblings
       that no single occurrence holds together. The matcher-level fix --
       counting spelling variants of one concept once -- is task 4179 and
       is deliberately NOT part of this seed.

    The plan-tools cluster was retired first, on measured harm: over the
    archived dispatched-agent corpus it fired 14 of the 30 topic-cluster
    soft-blocks and 13 of those 14 were OFF-TOPIC false positives (its
    phrase list was the ordinary vocabulary of the plan subsystem, with no
    eval-worktree anchor required). The venv-shadowing sibling fired 0 times
    over the same 24-day corpus, so its removal is cruft removal rather than
    incident response -- but it carries both defects above, so it goes too.

    Task 3054 then made per-phrase distinctiveness expressible: the
    report_task_already_done cluster declares its two identifier-shaped
    phrases ``sufficient_phrases``, so either qualifies that cluster ALONE.
    Before that, a write naming one distinctive phrase from each of three
    clusters reached no cluster's ``min_phrase_hits`` and was blocked by none.
    The same task extended the plan-revalidation cluster with the warm-lane
    reseed sub-case's vocabulary, which is caught at the ordinary 2-hit bar.

    Operator-overridable / tunable via config (green-tier hot-reloadable).
    """
    return [
        ProceduralTopicCluster(
            topic_id='pytest-xdist-serial-override',
            # This is the topic that ORIGINALLY MOTIVATED this guard (task 2845):
            # 9 paraphrased entries consolidated into canonical memory 8bb3eb15,
            # yet the cluster itself was never seeded. Phrases are literal
            # substrings drawn from 8bb3eb15's actual wording (addopts hardcodes
            # `-n auto --dist loadgroup --max-worker-restart=0`; `-n0` is the one
            # reliable serial-override workaround; `-p no:xdist` fails with
            # "unrecognized arguments").
            phrases=[
                'pytest-xdist',
                # Reviewer (robustness): bare '-n0' is a short 3-char substring
                # that could incidentally match an unrelated '-n0.5' / '-n01'
                # token. Verified against canonical memory 8bb3eb15's actual
                # text: neither 'pytest -n0' nor 'run -n0' occurs literally
                # there (only bare '-n0', twice) -- so anchoring would violate
                # this module's literal-substring-from-canonical-text
                # convention AND wouldn't even close the gap, since a prefix
                # anchor like 'pytest -n0' is still a substring of a
                # hypothetical 'pytest -n0.5'. Left bare; min_phrase_hits=2
                # already requires a second, unrelated phrase to co-occur
                # before a write is blocked, which covers the residual risk.
                '-n0',
                '--dist loadgroup',
                'max-worker-restart',
                '-p no:xdist',
            ],
            min_phrase_hits=2,
            # The previous hint's sole instruction -- amend the canonical
            # memory in place -- is authz-refused for every orchestrator-
            # dispatched agent: update_memory's content-amend arm is gated to
            # recon-stage- / curator- agent_id prefixes
            # (Mem0UpdateConfig.content_amend_allowed_agent_prefixes), and no
            # dispatched task/merge agent carries either. That made the block
            # a dead end for its actual audience. Replaced with the
            # three-outcome shape ratified 2026-08-25 (task 4738, fix A):
            # override / skip / escalate, naming only tools this audience
            # actually holds (search, escalate_*) and never suggesting the
            # self-rename into curator- that skills/curate-fused-memories
            # forbids. The structural fix -- stopping a per-cluster hint from
            # shadowing the guard's escape hatches at all -- is the sibling
            # fix-B task, deliberately not done here.
            #
            # Amendment (reviewer, task 4738): the first cut told the reader
            # to SEARCH the bare uuid, but `search` is semantic/vector, not
            # an id lookup -- a bare-uuid query returns noise, not that
            # record. Reworded to a topic-phrase query with the uuid kept as
            # a verification target, and escalate named as the fallback when
            # it still can't be confirmed that way. Outcome (3) now names
            # escalate_blocker/escalate_info explicitly (previously only the
            # bare word "escalate"), matching how outcomes (1)/(2) already
            # name an exact literal to act on.
            hint=(
                'Known-recurring topic (pytest-xdist -n0 serial-override workaround '
                'for the hardcoded -n auto addopts in orchestrator/fused-memory '
                'pyproject.toml). The canonical entry is memory '
                '8bb3eb15-1133-4e7b-ac1f-5bac10329b51. To check it, run '
                "search(query='pytest-xdist -n0 serial-override workaround', "
                'project_id=...) and look for the result whose id matches that '
                'uuid -- a bare-uuid query will not find it, since search is '
                'semantic, not an id lookup. If you cannot confirm it that way, '
                'treat that as case (3) below and escalate rather than guessing. '
                'Do not try to amend it either way: content amends are '
                'authz-gated to recon-stage- / curator- agent_ids, so that '
                'call will refuse you. '
                '(1) Your content is genuinely DISTINCT from that entry -- '
                're-send this write with metadata='
                "{'allow_near_duplicate': True}, which is open to every agent "
                'and bypasses this block. '
                '(2) Your content is a DUPLICATE -- SKIP the write. Skipping '
                'is a sanctioned outcome here, not a failure: consolidating '
                'this cluster belongs to an interactive curation sitting '
                'running skills/curate-fused-memories, not to you, and '
                'renaming yourself into that role to get past this block is '
                'forbidden by that skill. '
                '(3) You are unsure, your content CONTRADICTS the canonical '
                'entry, or you could not confirm it above -- escalate with '
                'escalate_blocker (or escalate_info if you are merely '
                'unsure). Do not retry the refused call.'
            ),
        ),
        ProceduralTopicCluster(
            topic_id='architect-report-task-already-done-main-reachability',
            # Reviewer (robustness, task 3013): all four phrases are distinctive
            # literal identifiers/commands -- the report_task_already_done tool
            # name, the _handle_already_done_report handler name, the literal
            # git subcommand 'merge-base --is-ancestor', and the hyphenated
            # 'main-reachable' -- none of which is a short generic token that
            # could substring-match unrelated text, so no further narrowing
            # (unlike the now-retired venv-shadowing cluster, whose short
            # generic tokens had to be narrowed twice before it was deleted
            # outright -- see the module docstring) is needed. Registered
            # prospectively:
            # gate task 3011's 12-entry cluster is still open awaiting a
            # consolidation ruling, but this guard is forward-looking (it only
            # blocks NEW near-dup writes), so seeding it now stops that cluster
            # from growing further while 3011 is parked.
            #
            # SUFFICIENCY (task 3054): the comment above argues all four
            # phrases are distinctive literal identifiers -- yet under
            # count-only matching none of them could block a write ALONE, so
            # a note naming report_task_already_done while ALSO touching the
            # plan-tools and plan-revalidation vocabularies scored exactly 1
            # hit in each of three clusters and was blocked by none (hits do
            # not aggregate across clusters). The two identifier-shaped
            # phrases -- a public tool name and a PRIVATE handler name --
            # cannot plausibly appear in off-topic text, so they are declared
            # sufficient and now qualify this cluster on their own.
            #
            # The other two are deliberately NOT sufficient. 'merge-base
            # --is-ancestor' is a generic git command: a plain git-ancestry
            # note must stay unblocked (test_does_not_match_unrelated_merge_
            # base_note exists precisely to pin that), and promoting it would
            # mis-route genuine git notes to gate 3011. 'main-reachable' is
            # likewise too generic standalone. Each still counts normally
            # toward min_phrase_hits.
            phrases=[
                'report_task_already_done',
                'main-reachable',
                'merge-base --is-ancestor',
                '_handle_already_done_report',
            ],
            sufficient_phrases=[
                'report_task_already_done',
                '_handle_already_done_report',
            ],
            min_phrase_hits=2,
            hint=(
                'Known-contradictory topic (architect report_task_already_done '
                'requires a main-reachable commit) gated to human task 3011. Do '
                'NOT add another entry -- update/consolidate the existing entries, '
                'or add context to gate task 3011.'
            ),
        ),
        ProceduralTopicCluster(
            topic_id='architect-plan-revalidation-requeue-lock',
            # Reviewer (robustness, task 3013): phrases are distinctive
            # multi-word/literal substrings drawn verbatim from canonical Mem0
            # entries 6a96a020 (subcase plan_json_gitignore_wipe) and 974b0adb
            # (subcase lost_plan_reconstruction). Standalone generic tokens
            # ('lock', 'requeue', 'plan', 'commit', 'main', 'revalidate') are
            # deliberately excluded -- each could substring-match unrelated
            # notes on its own (the venv-shadowing over-match lesson -- see
            # the retirement notes in this module's seed docstring).
            # Bare 'create_plan'/'plan.json' are also excluded even though
            # they'd be on-topic. They originally anchored the
            # eval-worktree-plan-tools-missing cluster and were kept out to
            # avoid blurring the two; that cluster is now RETIRED, but the
            # exclusion stands on its own second reason -- bare 'plan.json'
            # NESTS inside '.task/plan.json' below, so seeding it would let
            # one occurrence score two hits (see NESTING EXCLUSION), and
            # bare 'create_plan' is plan-subsystem vocabulary that says
            # nothing about revalidation.
            #
            # THIRD SUB-CASE (task 3054): warm-lane RESEED. A task dispatched
            # into a recycled lane can find .task/plan.json a DANGLING symlink
            # whose worktrees/.task-meta/<lane>/plan.json target was never
            # written or was scrubbed -- the same architect-facing failure as
            # the two canonical sub-cases, a different cause. 'lane reseed' is
            # its distinctive vocabulary and is added as an ORDINARY phrase
            # (not sufficient): paired with the plan-facing '.task/plan.json'
            # above it reaches the existing min_phrase_hits=2, so a reseed
            # note that never names an architect tool is catchable on its own.
            #
            # WHY THE BARE LANE PATH IS NOT A PHRASE (reviewer, robustness):
            # 'worktrees/.task-meta' was first seeded alongside 'lane reseed'
            # and then removed. It is lane-LIFECYCLE vocabulary, not
            # architect-facing vocabulary -- the standard lane metadata path
            # shared by the warm-lane, session-resume and transcript-archival
            # subsystems -- so an ordinary note about lane recycling ('after a
            # lane reseed, worktrees/.task-meta/<lane>/ is rewritten by ...')
            # reached min_phrase_hits on those two phrases ALONE, with no plan
            # involved at all. That write would have been soft-blocked and
            # routed to gate 2973, whose hint tells the writer to consolidate
            # into canonical entries describing the OTHER two sub-cases -- a
            # remediation instruction that is simply wrong for the note that
            # tripped it. Unlike every other seeded phrase this one was also
            # not drawn verbatim from a cited canonical entry (this sub-case
            # has none). Anchoring on '.task/plan.json' instead keeps the
            # sub-case blockable while requiring the note to actually be about
            # a plan, which is the failure the gate adjudicates.
            #
            # NESTING EXCLUSION (the invariant asserted over every seeded
            # cluster): 'warm-lane reseed' is omitted because 'lane reseed'
            # NESTS inside it, so seeding both would let ONE occurrence score
            # two distinct hits and satisfy min_phrase_hits alone -- silently
            # granting sufficiency without declaring it. Nothing is lost:
            # 'lane reseed' already substring-matches the 'warm-lane reseed'
            # spelling. Bare 'plan.json' is excluded for the same reason (it
            # nests inside '.task/plan.json' above), and bare 'dangling' as a
            # generic token that fires on unrelated symlink notes.
            phrases=[
                '.task/plan.json',
                'plan-revalidation',
                'requeue rebase',
                'lost-plan reconstruction',
                'committed TDD steps',
                'lane reseed',
            ],
            min_phrase_hits=2,
            hint=(
                'Known-recurring topic (architect plan-revalidation after a '
                'requeue rebase, a lock loss, or a warm-lane reseed that left '
                '.task/plan.json a dangling symlink) gated to human task 2973 '
                '-- see canonical memory 6a96a020-6193-4a7e-82a6-4f27bcf5378e '
                '(plan.json gitignore wipe) and 974b0adb-ed54-44bd-aa12-'
                'aeaeae8b3ea6 (lost-plan reconstruction). The reseed sub-case '
                'has no canonical entry yet, so if that is what you are writing '
                'up, add it as context on gate task 2973 rather than merging it '
                'into either entry above. Do NOT add another entry -- '
                'update/consolidate the existing entries, or add context to '
                'gate task 2973.'
            ),
        ),
        ProceduralTopicCluster(
            topic_id='ruff-format-not-an-enforced-gate',
            # Reviewer (robustness, task 3435): phrases are literal substrings
            # drawn VERBATIM from gate task 3342's
            # metadata.mem0_entries_to_adjudicate corpus, and all 14 entries
            # were verified to reach >= 2 distinct hits against this list
            # (min observed 2, max 4). The two newest preferences_and_norms
            # entries -- e8c5eb3f (orchestrator/merge_types.py hand-aligned
            # comments) and c565afd0 (general dark-factory claim) -- sit
            # exactly AT the threshold on the 'ruff format' + 'ruff check'
            # anchor pair and nothing else, which is why 'ruff check' cannot
            # be dropped despite being the most generic of the five.
            #
            # NESTING EXCLUSION: 'ruff format --check' / '--diff' / '--write'
            # are deliberately omitted because each NESTS inside bare
            # 'ruff format'. The matcher counts DISTINCT phrases present as
            # plain substrings, so seeding both would let ONE occurrence of
            # the flag-suffixed form score 2 hits by itself and satisfy
            # min_phrase_hits alone -- defeating that field's stated purpose
            # ("Default 2 so a single incidental keyword never triggers a
            # false block"). Omitting them costs zero coverage: every corpus
            # entry containing a flag-suffixed form also contains bare
            # 'ruff format'. The rule is wider than nesting: no two phrases
            # may share one occurrence, which also covers one phrase's end
            # overlapping another's start on a whole word: bare 'format-clean'
            # beside 'ruff format' would let 'ruff format-clean' score 2 hits.
            # The hazard is generic to the matcher rather than special to
            # this seed, so test_no_two_seeded_phrases_can_share_one_occurrence
            # asserts it over ALL seeded clusters, not just this one.
            #
            # GENERIC-TOKEN EXCLUSIONS (the venv-shadowing over-match lesson
            # -- see this module's seed docstring): 'lint_command',
            # 'pre-existing' and 'quality gate' are
            # too short/generic and would substring-match unrelated config or
            # formatting notes. 'not a quality gate' is excluded for a
            # different, structural reason even though it is a verbatim
            # literal from c565afd0: it contains no ruff-format-specific
            # token, so it could pair with 'ruff check' to reach threshold on
            # a note about a DIFFERENT tool ("mypy is not a quality gate
            # here; we use ruff check"). Every phrase kept is either
            # ruff-specific or gate-specific-and-rare.
            #
            # ACCEPTED RESIDUAL (mirroring the bare '-n0' note above): a
            # routine note naming both tools ("I ran ruff check and ruff
            # format before committing") reaches 2 hits. Accepted, because
            # the block is SOFT and merely routes the writer to gate 3342,
            # and because raising min_phrase_hits to 3 is not available -- no
            # third phrase co-occurs across the corpus, so a 3-hit cluster
            # would MISS most of the 14 real entries and become exactly the
            # silent no-op guard this module treats as strictly worse than a
            # loud one. That residual is PINNED by a positive test
            # (test_known_residual_generic_two_tool_note_matches), so a future
            # tuner can tell it apart from a regression and cannot narrow it
            # away silently.
            #
            # Registered prospectively while gate 3342 is still blocked,
            # following the task-3013 precedent: the guard is forward-looking
            # (it only blocks NEW near-dup writes), so seeding now stops the
            # cluster growing further while the consolidation ruling is
            # parked. 11 of the 14 entries are procedural_knowledge -- the
            # category the guard covers today -- so the seed bites
            # immediately; the preferences_and_norms half activates when
            # companion task 3430's category generalization lands.
            phrases=[
                'ruff format',
                'ruff check',
                'enforced gate',
                'enforced lint gate',
                'not format-clean',
            ],
            min_phrase_hits=2,
            hint=(
                'Known-recurring topic (`ruff format` is not an enforced gate; '
                'only `ruff check` / pyright gate commits) gated to human task '
                '3342, whose ~14-entry cluster spans BOTH procedural_knowledge '
                'and preferences_and_norms and is still awaiting a consolidation '
                'ruling. Do NOT add another entry -- update/consolidate the '
                'existing entries, or add context to gate task 3342.'
            ),
        ),
        ProceduralTopicCluster(
            topic_id='npx-pyright-eacces-agent-sandbox',
            # Reviewer (robustness, task 3862): phrases are literal substrings
            # drawn VERBATIM from gate task 3417's corpus, RE-SCOPED from a
            # fresh search rather than from any fixed count in 3417's
            # description (3417's own standing instruction -- the cluster was
            # still growing, adding 8+ entries in the week to 2026-08-07).
            # Measured over all 21 members: every one reaches >= 2 distinct
            # hits, min 2, max 7, 14 distinct hit-profiles. Per-phrase
            # coverage: 'npx pyright' 21/21, '/home/leo/.npm' 17/21, 'EACCES'
            # 16/21, '_cacache' / '.venv/bin/pyright' / 'npm_config_cache'
            # 11/21 each, 'sudo chown -R 1000:1000' 9/21. 'npx pyright' and
            # 'npm_config_cache' are JOINTLY LOAD-BEARING for the two
            # at-threshold members (dfdad23e, a883f914, both exactly 2 hits):
            # dropping either sinks them, and dropping any of the other five
            # sinks nobody.
            #
            # RE-MEASURED 2026-08-15 (amendment pass), because the corpus was
            # expected to keep growing and a stale coverage claim is worse than
            # none. A fresh top-25 search on the same query returns 25 distinct
            # members -- overlapping but NOT identical to the 21 above, since
            # the search is semantic and limit-bounded: 9 members are new to
            # the ranking (c368d0f5, 70c6f185, 4ec6d976, 4a4daa2d, 0298502f,
            # 323055ca, fb415f6b, 33635a94, 6fba3176), 4 of them written that
            # same day, and 5 of the original 21 fell below the cut. Result on
            # the enlarged set: min 2 distinct hits, max 7, 16 profiles, and
            # ZERO members below threshold -- so the seven phrases still cover
            # the cluster unchanged and no phrase needed adding. 'npx pyright'
            # is now 25/25, 'EACCES' 19/25, '/home/leo/.npm' 17/25,
            # '.venv/bin/pyright' 13/25, '_cacache' and 'npm_config_cache'
            # 12/25, 'sudo chown -R 1000:1000' 9/25. That four of the nine new
            # members were written on a single day is also the live evidence
            # for the prospective-registration argument at the end of this
            # comment.
            #
            # SYMPTOM-KEYED RATIONALE -- the reason this seed does not look
            # like the six above. This cluster's members CONTRADICT EACH OTHER
            # on causation rather than merely paraphrasing: a0c39676, 92ff6daa
            # and 03b783d5 assert root-owned npm-cache files and prescribe a
            # `sudo chown` that is a MEASURED no-op, while 6a02360d, f9c9ea2a,
            # ae11c43e and 43ac56de carry the corrected agent-sandbox
            # diagnosis. A guard keyed on the correct diagnosis (sandbox /
            # landlock / compute_write_set) would therefore block only the
            # already-right entries and let the harmful chown restatements
            # keep landing -- inverting the guard's purpose. So the anchors are
            # the INVARIANT SYMPTOM ('npx pyright', 'EACCES', '_cacache',
            # '/home/leo/.npm'), which catches both readings with one list.
            # 'sudo chown -R 1000:1000' is the single wrong-diagnosis phrase
            # kept: it is the exact npm advice literal including the uid:gid.
            # Note the MECHANISM, because it constrains what may be dropped
            # later: min_phrase_hits is 2 and this phrase is NOT declared
            # sufficient, so a write hooked on the remedy ALONE scores 1 and is
            # NOT blocked (measured). It reaches 2 only because npm's advice
            # literal is `sudo chown -R 1000:1000 /home/leo/.npm`, i.e. it
            # carries the path phrase with it -- measured: the bare remedy
            # sentence scores 1, the full npm literal scores 2. So chown-only
            # catchability is a PAIRING with '/home/leo/.npm', not a property
            # of this phrase; dropping the path phrase would silently take it
            # away too.
            #
            # GENERIC-TOKEN EXCLUSIONS (the venv-shadowing over-match lesson
            # above): bare 'root-owned' and the verbatim npm string 'cache
            # folder contains root-owned files' are omitted although both are
            # among the most literally common strings in the corpus. Measured,
            # not assumed -- with either seeded, an OFF-HOST generic docker/CI
            # note ("mounted cache folder contains root-owned files ... EACCES
            # ... chown the mount") reaches 2 hits and would be soft-blocked
            # and mis-routed here. That off-host shape, and only that shape, is
            # what dropping them buys.
            #
            # SCOPE CORRECTION (reviewer, task 3862): an earlier revision of
            # this paragraph also claimed these exclusions were what protected
            # the pump-web-ui / know-live "architect-level toolchain-cache
            # redirect" entries that memory f9c9ea2a rules a DIFFERENT failure
            # class. That was WRONG and is retracted. Those entries run on THIS
            # host, so they name /home/leo/.npm and _cacache themselves and are
            # captured by the anchors that were KEPT, not by the ones dropped.
            # The exposure is real and now recorded honestly as residual (3)
            # below. Coverage loses nothing: all members still
            # clear the 2-hit bar without them. 'type_check_command' is
            # omitted as a config-key name that appears in any module-config
            # discussion and was measured to cost ZERO coverage when dropped.
            #
            # NESTING EXCLUSION: '/home/leo/.npm/_cacache' is omitted because
            # it NESTS inside both '/home/leo/.npm' and '_cacache', so a
            # single occurrence would score three distinct hits and satisfy
            # min_phrase_hits alone. Same hazard as 'ruff format --check'
            # above; asserted over ALL clusters by
            # test_no_two_seeded_phrases_can_share_one_occurrence.
            #
            # THREE ACCEPTED RESIDUALS, all PINNED by positive tests so a
            # future tuner can tell them from a regression:
            # (1) entry 37743789, which gate 3417 EXPLICITLY EXCLUDES as a
            #     distinct root cause (a sandboxed network-fetch hang, fixed
            #     with `npx --offline`), scores 4 hits and WILL match. This is
            #     unavoidable: its FIRST symptom is literally the same EACCES
            #     symptom and the matcher has no negative-phrase arm. No
            #     phrase separates them either -- the discriminating
            #     vocabulary lives only in the excluded entry. Accepted
            #     because the block is SOFT and routes to 3417, whose
            #     description documents this very exclusion, so the writer
            #     lands on the right reading.
            #     (test_known_residual_excluded_offline_hang_entry_matches)
            # (2) a pyright version-pin note ('.venv/bin/pyright is 1.1.408
            #     while npx pyright resolves 1.1.411') scores 2. Judged
            #     ON-TOPIC rather than a false positive: 3417's steward
            #     addendum wants exactly that version-inequivalence detail
            #     folded into the canonical entry, since it CORRECTS member
            #     1db61279's "(same version)" claim.
            #     (test_known_residual_pyright_version_pin_note_matches)
            # (3) CROSS-PROJECT over-match, the widest residual of the three
            #     and the one to read before re-tuning anything. This guard
            #     runs in add_memory BEFORE the cosine guard and, unlike it, is
            #     NOT project-scoped: find_matching_topic_cluster() takes only
            #     (content, clusters), while the cosine path below it passes
            #     project_id. So the seed fires for EVERY project this server
            #     serves, and '/home/leo/.npm', '_cacache' and 'EACCES' are
            #     HOST-wide npm vocabulary -- every sandbox-enabled project on
            #     this host shares /home/leo. Measured against the live seed: a
            #     pump-web-ui `npm ci` note (3 hits), a know-live toolchain
            #     note (3 hits) and an autopilot-video `npx tsc` note (2 hits,
            #     no pyright at all) are all BLOCKED and routed to dark-factory
            #     gate 3417, whose "consolidate into the pyright entries"
            #     instruction is wrong for that writer. Per task 3162's
            #     2026-08-10 audit these are precisely the gap projects
            #     (know-live, autopilot-video, pump-web-ui,
            #     solar-challenge-platform).
            #     ACCEPTED because no narrowing expressible here fixes it, all
            #     four candidates measured over the corpus and over the hazard
            #     notes:
            #       - min_phrase_hits=3: sinks 4 members AND still blocks the
            #         pump-web-ui and know-live notes. Strictly worse.
            #       - drop 'EACCES' + '_cacache' (the reviewer's first
            #         suggestion): sinks member 3df6017f and STILL blocks the
            #         know-live note.
            #       - drop '_cacache' alone: free on today's corpus but closes
            #         only the `npx tsc` shape; pump-web-ui and know-live still
            #         block. Buys nothing for the class it targets.
            #       - drop 'EACCES' + '/home/leo/.npm': closes all three
            #         measured notes at zero cost ON TODAY'S CORPUS, and is the
            #         tempting one -- but it guts the guard's PURPOSE. Existing
            #         members survive only because they happen to spell literal
            #         paths and commands; three plausible future PARAPHRASES
            #         ("`npx pyright` aborts with npm EACCES on /home/leo/.npm;
            #         the cause is the agent sandbox write set") drop from 3
            #         hits to 1 and would be missed. Paraphrases are exactly
            #         what this guard exists to catch, so that trade is a loss.
            #         It also does not close the class: harder cross-project
            #         shapes still reach 2 via '_cacache' + 'npm_config_cache'.
            #     The real fix is structural and lives OUTSIDE this file --
            #     either project-scoping the topic guard (pass project_id, as
            #     the cosine path does) or giving ProceduralTopicCluster a
            #     required-anchor arm so 'npx pyright' must be present for the
            #     host-wide npm phrases to count. Until one of those lands the
            #     block is SOFT, and the hint below now tells a non-dark-factory
            #     writer explicitly that this is a known false positive and how
            #     to proceed.
            #     (test_known_residual_cross_project_npm_eacces_note_matches)
            #
            # Registered PROSPECTIVELY while gate 3417 is still blocked behind
            # 3524, following the task-3013 and task-3435 precedents: the
            # guard is forward-looking (it only blocks NEW writes, never
            # existing entries), so seeding now stops the cluster growing
            # while the consolidation ruling is parked. Consolidating or
            # editing the 21 members is deliberately NOT done here -- that is
            # 3417's content-shaping judgment call.
            phrases=[
                'npx pyright',
                'EACCES',
                '_cacache',
                '/home/leo/.npm',
                '.venv/bin/pyright',
                'npm_config_cache',
                'sudo chown -R 1000:1000',
            ],
            min_phrase_hits=2,
            hint=(
                'Known-contradictory topic (`npx pyright` aborting with npm '
                'EACCES on /home/leo/.npm/_cacache) gated to human task 3417, '
                'whose still-growing cluster is awaiting a consolidation '
                'ruling. The cluster DISAGREES WITH ITSELF, so read this before '
                'writing: the `sudo chown -R 1000:1000 /home/leo/.npm` remedy '
                'several existing entries prescribe is a CONFIRMED NO-OP -- the '
                'tree is already drwxrwxr-x leo:leo and every agent role runs as '
                'uid 1000, and npm emits that text for any EACCES it cannot '
                'explain. The verified cause is the landlock write set: '
                "compute_write_set()'s ALLOW-LIST has no ~/.npm row "
                '(orchestrator/src/orchestrator/agents/write_set.py), so '
                'npm cannot write _cacache/_logs and aborts before exec\'ing '
                'pyright. Task 3162 owns the fix. Do NOT add another entry -- '
                'update/consolidate the existing entries, or add context to gate '
                'task 3417. '
                'CROSS-PROJECT WRITERS: if your note is NOT about dark-factory '
                "`npx pyright` -- e.g. it is npm EACCES in pump-web-ui, "
                'know-live, autopilot-video or solar-challenge-platform -- then '
                'this is a KNOWN FALSE POSITIVE, not a duplicate. This guard is '
                'not yet project-scoped and /home/leo/.npm, _cacache and EACCES '
                'are host-wide npm vocabulary shared by every project on this '
                'host. Do NOT consolidate into gate 3417 and do NOT drop your '
                "write: re-submit it unchanged with metadata={'allow_near_"
                "duplicate': True}. Those per-project toolchain-cache-redirect "
                'gaps are a DIFFERENT failure class (see memory f9c9ea2a) and '
                'belong to task 3162, not 3417.'
            ),
        ),
    ]


class ReconciliationConfig(BaseModel):
    """Sleep mode reconciliation settings."""

    @model_validator(mode='before')
    @classmethod
    def _reject_legacy_bulk_reset_threshold(cls, data: object) -> object:
        """Detect the legacy ``bulk_reset_guard_threshold`` key and raise.

        In task 1016 the single shared threshold was split into two independent
        per-kind fields.  The old key name is unknown to pydantic and would be
        silently dropped by ``extra='ignore'``, leaving the done→pending data-
        loss guard at the default of 10 regardless of any operator tuning.
        Because this is a security-relevant guard, silent default-fallback is
        the worst failure mode — raise instead so the operator knows to update
        their config to ``bulk_reset_guard_done_to_pending_threshold``.
        """
        if isinstance(data, dict) and 'bulk_reset_guard_threshold' in data:
            raise ValueError(
                "ReconciliationConfig: 'bulk_reset_guard_threshold' is no longer "
                "a valid field (renamed in task 1016). Use "
                "'bulk_reset_guard_done_to_pending_threshold' for the done→pending "
                "threshold (default 10) and/or "
                "'bulk_reset_guard_in_progress_to_pending_threshold' for the "
                "in-progress→pending threshold (default 100). The old key would "
                "be silently dropped, leaving the data-loss guard at its default "
                "threshold regardless of your configured value."
            )
        return data

    enabled: bool = Field(default=True)
    # A relative value is anchored at the checkout root at load
    # (config/checkout_anchor.py::anchor_at_checkout), never the process CWD (task 5462).
    data_dir: str = Field(default='./data/reconciliation', validate_default=True)

    @field_validator('data_dir')
    @classmethod
    def _anchor_data_dir(cls, value: str) -> str:
        return anchor_at_checkout(value)

    # Buffer triggers
    buffer_size_threshold: int = Field(default=10)
    max_staleness_seconds: int = Field(default=1800)
    # Task 4278 (recon lever 3): fold repeat task events per task at push time.
    # Restart-only: EventBuffer captures it at construction.
    coalesce_task_events: bool = Field(default=True)

    # WP-B: fire-and-forget in-memory event queue sits in front of the
    # SQLite event buffer on the MCP write path. Capacity bounds how many
    # events can sit in memory waiting for the drainer to catch up; overflow
    # is dead-lettered to ``data/reconciliation/event_dead_letter.jsonl``.
    event_queue_capacity: int = Field(default=10_000)
    event_queue_retry_initial_seconds: float = Field(default=0.1)
    event_queue_retry_max_seconds: float = Field(default=30.0)
    event_queue_shutdown_flush_seconds: float = Field(default=10.0)
    # Dead-letter JSONL rotation: rotate when the file reaches max_bytes,
    # keeping at most keep_rotations archived copies (oldest is dropped).
    # Default: 10 MB cap, keep 3 rotations (~40 MB max retention).
    event_dead_letter_max_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    event_dead_letter_keep_rotations: int = Field(default=3, ge=0)

    # WP-C: SQLite drainer watchdog. Logs ERROR with structured diagnostics
    # when the drainer hasn't committed in `stall_threshold` and the queue
    # is non-empty. Re-arms after `rearm_after` so a persistent wedge logs
    # at most once per window.
    event_queue_watchdog_enabled: bool = Field(default=True)
    event_queue_watchdog_check_interval_seconds: float = Field(default=30.0)
    event_queue_watchdog_stall_threshold_seconds: float = Field(default=120.0)
    event_queue_watchdog_rearm_after_seconds: float = Field(default=600.0)

    # WP-D: bounded-backlog escalation / rejection policy. Mutating MCP tools
    # return a structured ReconciliationBacklogExceeded error once the per-
    # project buffered count + queue depth exceeds the hard limit; when an
    # orchestrator is live for the project, an L1 escalation JSON is written
    # instead. Rate-limited per project to avoid spam.
    backlog_hard_limit: int = Field(default=500)
    # Per-project override map keyed by project_id. Empty map = flat
    # backlog_hard_limit for all projects (default behaviour unchanged).
    # Example: {reify: 1500} raises reify's bound while leaving all others at 500.
    backlog_hard_limit_overrides: dict[str, int] = Field(default_factory=dict)

    @field_validator('backlog_hard_limit_overrides')
    @classmethod
    def _validate_overrides_positive(cls, v: dict[str, int]) -> dict[str, int]:
        """Reject non-positive override values.

        A zero or negative override makes every backlog check exceed the limit,
        producing constant escalations or rejections — the opposite of the
        feature's intent. Fail fast at config load rather than silently spamming
        escalations. Per-project overrides are hand-edited and therefore more
        error-prone than the single global default.
        """
        bad = {k: val for k, val in v.items() if val < 1}
        if bad:
            raise ValueError(
                f'backlog_hard_limit_overrides: all values must be >= 1 (positive); '
                f'got non-positive entries: {bad!r}'
            )
        return v

    backlog_escalation_rate_limit_seconds: float = Field(default=900.0)

    # Defence-in-depth bulk-reset circuit-breaker (task 918, refined task 1016).
    # Two autopilot_video incidents (2026-04-21, 2026-04-22) pushed large
    # batches of tasks from done/in-progress back to pending despite the
    # orchestrator's _safe_stash_pop_with_recovery fix being deployed.  This
    # guard limits blast radius when the primary prevention fails.
    #
    # The guard tracks two reversal kinds with independent counters and
    # thresholds sharing a single sliding window and rate limit:
    #   done→pending        (bulk_reset_guard_done_to_pending_threshold, default 10)
    #     — catches the March-2026 advance_main data-loss pattern (task 918).
    #   in-progress→pending (bulk_reset_guard_in_progress_to_pending_threshold, default 100)
    #     — catches pathological runaways while allowing the 27-task startup
    #       stranded-task reconcile seen in the 2026-04-24 reify incident
    #       (esc-bulk-reset-reify-2026-04-24T070944_6456580000).
    #
    # The shared per-project escalation rate limit (bulk_reset_guard_escalation_
    # rate_limit_seconds) prevents the escalations directory from filling up
    # when both kinds trip in quick succession; the escalation filename and JSON
    # body include a kind slug so operators can distinguish at a glance.
    bulk_reset_guard_enabled: bool = Field(default=True)
    bulk_reset_guard_done_to_pending_threshold: int = Field(default=10, ge=1)
    bulk_reset_guard_in_progress_to_pending_threshold: int = Field(default=100, ge=1)
    bulk_reset_guard_window_seconds: float = Field(default=60.0, gt=0)
    bulk_reset_guard_escalation_rate_limit_seconds: float = Field(default=900.0, ge=0)
    bulk_reset_guard_write_failure_backoff_seconds: float = Field(
        default=60.0,
        ge=0,
        description=(
            'Minimum seconds between escalation-write retries after an OSError '
            'from mkdir/write_text. Primarily for operators on flaky mounts. '
            'Zero disables the backoff (retry every trip). Per task 979.'
        ),
    )

    # Feature flag gating construction of ReconLedgerStore (task 2219, PRD
    # plans/recon-reliability-prd.md §8.1) — the SQLite control-plane ledger
    # for recon markers/suppressions/cycle-summaries. Mirrors the
    # bulk_reset_guard_enabled / event_queue_watchdog_enabled convention:
    # defaults on, and only gates whether server/main.py constructs the
    # store inside the reconciliation-enabled branch.
    recon_ledger_enabled: bool = Field(default=True)

    # Agent settings
    agent_llm_provider: str = Field(default='claude_cli')
    agent_llm_model: str = Field(default='sonnet')
    agent_max_tokens: int = Field(default=8192)
    agent_max_steps: int = Field(
        default=50,
        description=(
            'Outer tool-dispatch steps for the in-process agent providers '
            '(anthropic/openai). The claude_cli provider runs its loop inside one '
            'CLI invocation capped by agent_loop.py::_AGENT_CLI_MAX_TURNS instead.'
        ),
    )

    # Judge settings
    judge_enabled: bool = Field(default=True)
    judge_llm_provider: str = Field(default='claude_cli')
    judge_llm_model: str = Field(default='sonnet')

    # Explore agent
    explore_codebase_root: str = Field(default='.')

    # Defense-in-depth Landlock confinement of recon stage/remediation agents
    # (task 1935).  When enabled, every agent spawned through run_stage_via_cli
    # (Stage 1/2/3 + remediation passes) is confined by a kernel Landlock
    # ruleset (falling back to bwrap) that makes `/` read-only and DENIES writes
    # to every tracked source file in the repository.  The only writable paths
    # are the built-in agent scratch (/tmp, ~/.claude, /dev) plus the gitignored
    # root .task/ directory, preserving the agent's legitimate side-effects
    # (sysprompt/mcp temp files, OAuth state) while blocking hand-patching of
    # production code.
    #
    # sandbox_recon_agents: True  (default-on = safety posture; host kernel ≥5.13
    #   supports Landlock).  Set False only on a sandbox-less host where Landlock
    #   and bwrap are both unavailable — running unconfined is then an explicit
    #   operator opt-out.  Fail-CLOSED when True but no backend is available
    #   (run_stage_via_cli returns an error StageResult rather than running an
    #   unconfined agent).
    #
    #   VENV REQUIREMENT: confinement relies on `orchestrator` being importable at
    #   runtime via the shared uv-workspace venv (both fused-memory and orchestrator
    #   installed in the same venv).  If fused-memory runs in a venv that does NOT
    #   include orchestrator, the ImportError-to-RemediationSandboxUnavailable guard
    #   causes EVERY reconciliation stage to fail (fail-closed).  Operators on
    #   standalone deployments must install orchestrator or set this to False.
    #
    # sandbox_recon_writable_extras: additional paths to add to the writable set
    #   (e.g. a uvx/pip cache dir used by a stdio MCP server).  Empty by default;
    #   use only when an MCP server genuinely needs to write outside /tmp.
    #
    #   Entries MUST be ABSOLUTE paths.  A relative entry is DROPPED rather than
    #   honoured — from the containment verdict AND from the --writable grant
    #   alike, with a logger.warning naming it — by
    #   reconciliation/sandbox_guard.py::_absolute_writable_extras, because the
    #   parent verifies it in its own cwd while landlock-exec / bwrap resolve the
    #   granted token in the child's.  See that function, and
    #   reconciliation/cli_stage_runner.py::recon_config_base_dir for the
    #   parent/child cwd divergence it comes from (task 4592).
    #
    #   Do NOT add the recon CLAUDE_CONFIG_DIR here.  The PER-RUN dir is granted
    #   AUTOMATICALLY per invocation by cli_stage_runner.run_stage_via_cli, which
    #   appends `config_dir.path` to whatever is configured here (append, never
    #   replace) and has resolve_recon_sandbox_wrap verify the containment.
    #
    #   In particular, NEVER add the config-dir BASE — `recon_config_base_dir(
    #   data_dir)`, i.e. `<data_dir>/recon-config`.  That is the root under which
    #   EVERY run's `claude-config-<run_id>/.credentials.json` lives, so granting
    #   it would give every reconciliation stage write access to every other run's
    #   OAuth credentials — a capability that does not exist today.  If a stage is
    #   failing with a "CLAUDE_CONFIG_DIR is OUTSIDE the sandbox writable set"
    #   error, the computed per-run grant has been lost; restore it rather than
    #   widening this list (task 4003).
    sandbox_recon_agents: bool = Field(default=True)
    sandbox_recon_writable_extras: list[str] = Field(default_factory=list)

    transcript_archive_enabled: bool = Field(
        default=True,
        description=(
            'Archive each recon stage CLI transcript before its per-run config '
            'dir is destroyed (task 3972). The operator kill switch, and the '
            'only remedy if the archive root breaks: fused-memory installs no '
            'archival-failure storm consumer. Green-tier for that reason; both '
            'archive leaves are read live per stage and per GC through '
            'reconciliation/cli_stage_runner.py::recon_archive_root. It also '
            "governs TaskCurator's per-process config-dir archival (task 6008): "
            'off, the dead-PID sweep removes curator config dirs unarchived.'
        ),
    )
    transcript_archive_root: str = Field(
        default='data/orchestrator/agent-transcripts',
        description=(
            'Archive root, resolved against explore_codebase_root (NOT data_dir). '
            "The default deliberately equals the orchestrator's archive root, "
            "which docs/legibility/legibility.yaml's agent_transcript_roots "
            'already mines. TaskCurator archives its config-dir transcripts '
            'here too, keyed fm-curator-<pid> (task 6008).'
        ),
    )

    # Quiescence / burst detection
    conditional_trigger_ratio: float = Field(default=0.33)
    burst_window_seconds: float = Field(default=30.0)
    burst_cooldown_seconds: float = Field(default=150.0)
    stale_lock_seconds: float = Field(default=7200.0)

    # Timeouts
    tool_timeout_seconds: float = Field(default=120.0, gt=0)
    stage_timeout_seconds: int = Field(default=3600, gt=0)
    cycle_timeout_seconds: int = Field(default=21600, gt=0)
    backlog_iteration_budget_seconds: int = Field(
        default=1800,
        gt=0,
        description=(
            'Cumulative per-invocation wall-clock budget (s) for '
            'BacklogIterator.run(). Checked between chunks (after at least one '
            'chunk has completed, so a single invocation always makes forward '
            'progress): once elapsed time since the invocation started reaches '
            'this budget, the iterator stops launching new chunks, skips the '
            'final consolidation pass, and leaves the remaining backlog '
            'buffered (not restored) so the next cycle — or an operator '
            'trigger_reconciliation — continues draining it. Must be '
            '<= cycle_timeout_seconds. Default 1800s mirrors '
            'stale_run_recovery_seconds. Task 2040 (bounds the previously '
            'unbounded BacklogIterator chunk loop).'
        ),
    )
    stale_run_recovery_seconds: int = Field(
        default=1800,
        gt=0,
        description=(
            'Age cutoff (s) for journal rows in status="running" before the '
            'reaper considers them orphaned.  The primary protection against '
            'reaping a live cycle is the lock-holder identity check in '
            'ReconciliationHarness._recover_stale_runs; this value is the '
            'palliative outer bound for when that primary guard cannot apply '
            '(brand-new cycle that has not acquired its lock yet, or a future '
            'regression on the primary guard).  Bumped 600 -> 1800 on '
            '2026-05-28 after observing real-world cycle envelopes: a full '
            'cycle measured at 29:58 (run 97b49a64), plus parent + remediation '
            'comfortably exceeding 30 minutes when actionable findings exist. '
            '1800 s gives clean separation from typical cycle length while '
            'still bounding orphan-detection latency well below the lock-'
            'staleness TTL of 7200 s.  See plans/recon-stale-recovery-rca.md. '
            'Green-tier hot-reloadable via the reload_config MCP tool: the '
            'reaper reads this live from the shared config object, so a reload '
            'is observed on the next reaper pass with no restart (task 2718).'
        ),
    )
    # Per-CLI-invocation wall-clock budgets — semantically distinct from
    # stage_timeout_seconds (the outer stage-level guard).  Task 881 accidentally
    # widened these to 3600s by delegating to stage_timeout_seconds; these fields
    # restore the pre-881 per-call ceilings independently.
    agent_cli_timeout_seconds: int = Field(
        default=180,
        gt=0,
        description=(
            'Wall-clock budget for a single agent_loop._call_claude_cli invocation, '
            'which carries the whole verification (task 4344). '
            'Distinct from stage_timeout_seconds (outer stage guard). '
            'Restores the pre-881 hard-coded 180s ceiling.'
        ),
    )
    judge_cli_timeout_seconds: int = Field(
        default=600,
        gt=0,
        description=(
            'Wall-clock budget for a single judge._call_judge_cli invocation. '
            'Distinct from stage_timeout_seconds (outer stage guard). '
            'Restores the pre-881 hard-coded 600s ceiling.'
        ),
    )
    stage_startup_grace_secs: float = Field(
        default=450.0,
        gt=0,
        description=(
            'How long (s) a recon stage CLI agent may run before its first '
            'assistant turn; past it, shared\'s startup-wedge watchdog kills it. '
            'Distinct from stage_timeout_seconds (the whole-stage bound). '
            'Basis: plans/recon-stage-startup-wedge-rca-2026-09-27.md.'
        ),
    )
    cycle_progress_stall_threshold_seconds: float = Field(
        default=3000.0,
        gt=0,
        description=(
            'How long (s) an in-flight full cycle may go without PROGRESS (a '
            'stage transition, or a write to the executing stage CLI\'s '
            'transcript) before the cycle-progress alarm files one '
            'recon_cycle_stalled escalation. Not total elapsed time. Must '
            'exceed stage_startup_grace_secs plus the 1800s stage cap-wait '
            'bound plus the 600s stage pre-spawn allowance; that floor is enforced by '
            'reconciliation/cycle_progress_alarm.py::minimum_stall_threshold_seconds. '
            'Restart-required.'
        ),
    )
    @model_validator(mode='after')
    def _validate_cli_timeouts_within_stage(self) -> 'ReconciliationConfig':
        """Enforce timeout hierarchy: per-CLI budgets and the stage startup grace
        ≤ stage guard ≤ cycle guard;
        backlog_iteration_budget_seconds ≤ cycle guard."""
        if self.agent_cli_timeout_seconds > self.stage_timeout_seconds:
            raise ValueError(
                f'agent_cli_timeout_seconds ({self.agent_cli_timeout_seconds}) must be '
                f'<= stage_timeout_seconds ({self.stage_timeout_seconds}): '
                'the per-call budget cannot exceed the outer stage guard.'
            )
        if self.judge_cli_timeout_seconds > self.stage_timeout_seconds:
            raise ValueError(
                f'judge_cli_timeout_seconds ({self.judge_cli_timeout_seconds}) must be '
                f'<= stage_timeout_seconds ({self.stage_timeout_seconds}): '
                'the per-call budget cannot exceed the outer stage guard.'
            )
        if self.stage_startup_grace_secs > self.stage_timeout_seconds:
            raise ValueError(
                f'stage_startup_grace_secs ({self.stage_startup_grace_secs}) must be '
                f'<= stage_timeout_seconds ({self.stage_timeout_seconds}): '
                'a startup bound past the stage guard can never fire.'
            )
        if self.stage_timeout_seconds > self.cycle_timeout_seconds:
            raise ValueError(
                f'stage_timeout_seconds ({self.stage_timeout_seconds}) must be '
                f'<= cycle_timeout_seconds ({self.cycle_timeout_seconds}): '
                'a stage that outlives its enclosing cycle is nonsensical.'
            )
        if self.backlog_iteration_budget_seconds > self.cycle_timeout_seconds:
            raise ValueError(
                f'backlog_iteration_budget_seconds ({self.backlog_iteration_budget_seconds}) '
                f'must be <= cycle_timeout_seconds ({self.cycle_timeout_seconds}): '
                'the backlog-iteration budget cannot exceed the outer cycle guard.'
            )
        return self

    # Safety
    halt_on_judge_serious: bool = Field(default=True)

    # Done-provenance gate — when True, set_task_status(done) rejects calls
    # lacking done_provenance={commit?, note?}. Default False during phased
    # rollout: warn-only so existing callers (orchestrator, steward, interactive
    # sessions) can be updated to pass provenance before enforcement flips on.
    require_done_provenance: bool = Field(default=False)

    # Reopen-freshness gate (task 2674, PRD task alpha) — governs whether a
    # done-write citing commit-bearing done_provenance (kind in {"merged",
    # "found_on_main"}) on a task whose metadata.reopen_at is set gets
    # rejected when the evidence commit's committer date predates reopen_at
    # (i.e. the cited evidence is stale — from before the reopen). 'enforce'
    # (default, task 2680 / PRD task gamma) returns a typed
    # done_evidence_stale rejection; 'warn' is the explicit opt-out — it
    # logs a 'task_status.done_evidence_stale_warn' census WARNING and lets
    # the write proceed instead. Task alpha shipped 'warn'; task gamma flips
    # the shipped default to 'enforce' now that task beta (the orchestrator
    # consumer — ProvenanceConflictSink + StaleEvidenceRejection) has
    # landed. Mirrors the require_done_provenance / enforce_transitions
    # warn->enforce phased-rollout precedent above.
    reject_stale_done_evidence: Literal['warn', 'enforce'] = Field(
        default='enforce',
        description=(
            "Reopen-freshness gate mode. 'enforce' (default, task gamma): "
            "a stale-evidence done-write on a reopened task is rejected "
            "with a typed done_evidence_stale error. 'warn': the explicit "
            "opt-out — the write instead logs a "
            "'task_status.done_evidence_stale_warn' WARNING and proceeds. "
            "Task alpha shipped warn; task gamma flipped the shipped "
            "default to enforce after task beta (the orchestrator "
            "consumer) landed. NOTE: a present-but-invalid "
            "stale_evidence_override (malformed shape, or supplied by a "
            "recon-stage caller) always rejects with "
            "done_evidence_stale_override_invalid regardless of this "
            'setting — that one rejection is not gated by warn/enforce.'
        ),
    )

    file_host_half_successors: bool = Field(
        default=True,
        description=(
            "A found_on_main close of a non-deterministic task whose "
            "metadata.files names host-install artifacts files a "
            "deterministic pure-gate successor carrying that host half, "
            "unless a deterministic task already depends on the closed task "
            "or names it in spawned_from (task 4615). False disables the "
            "filing. Rule home: shared/src/shared/host_half.py."
        ),
    )

    # Judge-halt trend detector. A halt fires when the most recent
    # `halt_trend_consecutive_required` verdicts are all non-ok AND at least
    # `halt_trend_moderate_count` non-ok verdicts sit within the last
    # `halt_trend_window_hours`. Consecutive-most-recent is what prevents a
    # single scattered history of old moderates from keeping a project halted
    # forever; the time window bounds blast radius to the recent past.
    halt_trend_window_hours: float = Field(default=6.0)
    halt_trend_moderate_count: int = Field(default=5)
    halt_trend_consecutive_required: int = Field(default=3)
    # Post-unhalt grace: the first N cycles after an unhalt skip the trend
    # detector, so a manual unhalt has a chance to accumulate fresh verdicts
    # instead of re-halting on the next tick from stale history.
    halt_grace_cycles: int = Field(default=3)
    # Cooldown after a halt fires: even if the trend condition is still true,
    # do not re-halt within this window. Belt-and-braces on top of grace_cycles
    # in case the operator intervenes mid-cycle.
    halt_cooldown_seconds: float = Field(default=1800.0)
    # Auto-resume-after-cooldown (task 2920 deliverable c). When True, a project
    # the judge has halted is automatically unhalted once its `cooldown_until`
    # has passed (seeding the normal post-unhalt grace) and reconciliation
    # resumes; the judge re-halts immediately on the next serious verdict or
    # infra-failure threshold if the project is still sick, so a genuinely-broken
    # pipeline re-latches (and re-fires a distinct, now-loud halt escalation)
    # rather than resuming silently. False (default) keeps the legacy semantics:
    # a halt persists until an operator calls unhalt_reconciliation. Motivated by
    # the 2026-07-20 incident where a judge halt of dark_factory sat unhalted for
    # 2 days because cooldown_until expired and nothing acted on the expiry.
    # Restart-tier: read from config each cycle; deliberately NOT in
    # RELOADABLE_FIELDS.
    auto_unhalt_after_cooldown: bool = Field(default=False)
    # Judge no-verdict tolerance (task 2947 ask a; task 5370). Bounds the
    # number of CONSECUTIVE no-verdict failures on a loaded run — judge CLI
    # transport/infra failures (api_error, timeout, cap-wait exhaustion, etc. —
    # NOT genuinely-malformed reachable content) and review errors — a project
    # may accumulate before review_run applies a truthful halt (judge-unreachable
    # or judge-review-error, after the last failure) and routes an infra_issue
    # escalation. Below this threshold each failure is bounded backoff: no
    # verdict is stamped and no halt fires (the transient outage is given room
    # to recover). A completed review resets the per-project counter.
    # Gated on halt_on_judge_serious, same master switch as the serious-verdict
    # halt. ge=1 → a value of 1 halts on the first no-verdict failure.
    judge_infra_max_consecutive_failures: int = Field(default=3, ge=1)

    # Escalation
    escalation_port: int = Field(default=8103)
    escalation_host: str = Field(default='127.0.0.1')
    escalation_queue_dir: str = Field(default='./data/reconciliation/escalations')

    # Aggregate storm alarm for dead_owner_shielded suppression bursts (task 1755 / PRD β).
    # When >=threshold suppressions occur within a rolling window_seconds, a single loud
    # 'recon_watchdog_kill_storm' escalation fires — the per-event suppression (task 1731)
    # is preserved. Default threshold=6 per 3600s (~= 24× the ~6/day benign-restart
    # baseline) ensures a single benign restart (count=1) never trips the storm.
    dead_owner_suppression_storm_threshold: int = Field(
        default=6,
        ge=1,
        description=(
            'Number of dead_owner_shielded recon_stale_run suppressions within '
            'dead_owner_suppression_storm_window_seconds that triggers a single '
            'loud recon_watchdog_kill_storm escalation. Default 6 per 3600s is '
            '~24× the ~6/day benign-restart baseline. Task 1755 / PRD β.'
        ),
    )
    dead_owner_suppression_storm_window_seconds: float = Field(
        default=3600.0,
        gt=0,
        description=(
            'Rolling time window (seconds) for counting dead_owner_shielded '
            'suppressions. A single storm alarm is emitted per window when the '
            'count crosses dead_owner_suppression_storm_threshold. Also doubles '
            'as the per-window rate limit: the alarm cannot re-fire within this '
            'window. Task 1755 / PRD β.'
        ),
    )

    # Tiered models
    sonnet_model: str = Field(default='sonnet')
    opus_model: str = Field(default='opus')
    opus_threshold_ratio: float = Field(default=1.5)
    max_backlog_remediation_deferrals: int = Field(
        default=MAX_BACKLOG_REMEDIATION_DEFERRALS_CEILING,
        ge=0, le=MAX_BACKLOG_REMEDIATION_DEFERRALS_CEILING,
        description=(
            'Task 3049. Number of CONSECUTIVE full cycles for which the inline '
            'remediation pass may be deferred while the project is in backlog '
            'mode (buffer size > buffer_size_threshold * opus_threshold_ratio). '
            'Remediation is an unconditional inline tail of every completed '
            'run_full_cycle and BacklogIterator runs each chunk as its own full '
            'cycle, so every chunk otherwise drags in a zero-event remediation '
            'pass — measured at ~44% of backlog-mode drain wall-clock. Deferring '
            'is lossless: Stage-3 findings are already persisted in '
            'stage_reports.integrity_check.items_flagged before this point and '
            'forward-fed into the next cycle. The cap bounds the debt — after '
            'this many consecutive deferrals the pass runs anyway, so a '
            'persistently-deep backlog cannot starve remediation. 0 disables '
            'deferral entirely, restoring pre-task-3049 behaviour. Bounded '
            'above by MAX_BACKLOG_REMEDIATION_DEFERRALS_CEILING so the streak '
            'cannot outlast the integrity-finding recurrence threshold.'
        ),
    )
    sonnet_episode_limit: int = Field(default=125)
    sonnet_memory_limit: int = Field(default=250)
    opus_episode_limit: int = Field(default=500)
    opus_memory_limit: int = Field(default=1000)

    # Token-budget context assembly
    token_budget: int = Field(
        default=130_000,
        description=(
            'Bound on the estimated tokens (len // 4) of one backlog chunk\'s '
            'Stage-1 payload: its events plus their deduplicated context. '
            'Consumed only by the opus-tier BacklogIterator, via '
            'ContextAssembler, and sized together with context_assembler\'s '
            'per-item caps (plans/recon-evidence-caps-measurement-2026-10.md).'
        ),
    )
    context_search_limit: int = Field(default=5)
    context_fetch_batch_size: int = Field(default=10)

    # Usage cap detection and multi-account failover
    usage_cap: UsageCapConfig = Field(default_factory=UsageCapConfig)

    # Recon-report in-process state TTL
    recon_report_state_ttl_seconds: int = Field(
        default=300,
        gt=0,
        description='TTL after complete() before reaper sweeps the entry (PRD §9.4)',
    )

    # Recon-report SQLite write-through persistence (task 2716)
    recon_report_persist_enabled: bool = Field(
        default=True,
        description=(
            'When True (and reconciliation.enabled), back ReconReportState with '
            "a durable SQLite store (recon_report_state.db) so a mid-stage server "
            'restart does not lose previously-filed findings. Fresh in-process '
            'runs are byte-identical either way; this only controls whether '
            'writes are also shadowed to disk.'
        ),
    )

    # Write-time near-duplicate guard for procedural_knowledge add_memory writes (task 2467).
    # Moves dedup from reactive Stage-1 consolidation to write time: a high-similarity match
    # against an existing procedural_knowledge Mem0 entry soft-blocks the write instead of
    # letting the duplicate land and consuming another cleanup cycle.
    #
    # Ownership note: the guard itself is enforced in the server layer (see
    # server/near_duplicate_guard.py and the add_memory tool in server/tools.py), not in the
    # reconciliation subsystem -- these two knobs live on ReconciliationConfig anyway because
    # the guard is the write-time counterpart to Stage-1's reactive procedural_knowledge
    # consolidation (same recurring-duplicate problem, same operator-tunable bounded-threshold
    # shape as this model's sibling `*_threshold` fields), not because the write path executes
    # inside reconciliation. Resolved via `memory_service.config.reconciliation.*` by
    # `resolve_near_dup_threshold` / `resolve_near_dup_guard_enabled` in
    # server/near_duplicate_guard.py -- if this guard ever grows independent of reconciliation,
    # move these two fields to a dedicated server-owned config section instead of assuming
    # colocation implies subsystem ownership.
    procedural_knowledge_near_dup_guard_enabled: bool = Field(
        default=True,
        description=(
            'Enable the add_memory write-time near-duplicate guard for '
            'category=procedural_knowledge. Green-tier hot-reloadable via the '
            'reload_config MCP tool (read live per add_memory by '
            'resolve_near_dup_guard_enabled; backed by task 2718).'
        ),
    )
    procedural_knowledge_near_dup_threshold: float = Field(
        default=0.92,
        ge=0.0,
        le=1.0,
        description=(
            'Minimum relevance_score (cosine similarity) against an existing '
            'procedural_knowledge Mem0 entry that soft-blocks an add_memory write. '
            'Default 0.92 mirrors Mem0\'s own cited ~0.92 cosine dedup threshold. '
            'Green-tier hot-reloadable via the reload_config MCP tool (read live '
            'per add_memory by resolve_near_dup_threshold; task 2718).'
        ),
    )

    # Write-time TOPIC-keyed cluster guard for add_memory writes (task 2845), gated
    # since task 3430 on category in _TOPIC_GUARD_GATED_CATEGORIES
    # (server/tools.py::create_mcp_server) rather than procedural_knowledge alone.
    # Complements the cosine near-dup guard above, which remains
    # procedural_knowledge-only: paraphrased same-topic
    # entries score BELOW any cosine threshold that is also safe for unrelated writes,
    # so a recurring known-contradictory topic (e.g. "pytest-xdist -n0 serial override")
    # kept accumulating contradictory entries the cosine guard
    # never fired on. This deterministic substring matcher targets exactly those known
    # clusters. Same ownership note as the near-dup fields above: enforced in the
    # server layer (server/near_duplicate_guard.py::find_matching_topic_cluster /
    # resolve_topic_guard_clusters + the add_memory tool), colocated on
    # ReconciliationConfig because it is the write-time counterpart to Stage-1's
    # reactive procedural_knowledge consolidation, not because the write path runs
    # inside reconciliation. Read live per add_memory write off the shared config
    # object, so it satisfies the reload.py live-read reload-safety rule.
    # Machine-derived clusters from server/topic_cluster_store.py merge AFTER this
    # list at read time and, unlike it, ARE project-scoped
    # (server/near_duplicate_guard.py::resolve_topic_guard_clusters).
    # NOTE: the field keeps its historical `procedural_knowledge_` prefix although the
    # gate covers more categories. Do not rename it: ReconciliationConfig leaves
    # pydantic's extra='ignore' in force, so a rename would silently drop any operator
    # override still written under the old key unless a rejecting validator like
    # _reject_legacy_bulk_reset_threshold were added. Keep the ProceduralTopicCluster
    # class name and the ProceduralKnowledgeKnownTopicClusterWriteRejected error_type
    # too; writers and skills match on that error_type string.
    procedural_knowledge_topic_guard_clusters: list[ProceduralTopicCluster] = Field(
        default_factory=_default_topic_guard_clusters,
        description=(
            'Known-contradictory topic clusters for the write-time topic guard. An '
            'add_memory write whose explicit category is gated (procedural_knowledge or '
            'preferences_and_norms; source of truth: _TOPIC_GUARD_GATED_CATEGORIES in '
            "server/tools.py) and whose content contains >= a cluster's min_phrase_hits "
            "distinct phrases -- OR any single one of that cluster's sufficient_phrases, "
            'for phrases distinctive enough to qualify alone -- is soft-blocked '
            '(error_type=ProceduralKnowledgeKnownTopicClusterWriteRejected) BEFORE '
            'the cosine near-dup search. The cosine near-dup guard remains '
            'procedural_knowledge-only. Seeded with five clusters (pytest-xdist, '
            'the two architect families, ruff-format, and npx-pyright-EACCES); '
            'the two eval-worktree '
            'clusters that were seeded originally are RETIRED -- both their human '
            'gates (2841/2844) are done -- and must not be reinstated without '
            'reading the retirement notes on _default_topic_guard_clusters. An '
            'empty list disables the topic guard. '
            'The procedural_knowledge_ name prefix is historical: the guard covers '
            'more than procedural_knowledge. '
            'A sufficient_phrases entry absent from that cluster\'s phrases is '
            'rejected at load/reload rather than silently matching nothing. Green-tier '
            'hot-reloadable via the reload_config MCP tool (read live per add_memory '
            'by resolve_topic_guard_clusters in server/near_duplicate_guard.py). '
            'Shares the procedural_knowledge_near_dup_guard_enabled kill-switch and '
            'the allow_near_duplicate exemption with the cosine guard.'
        ),
    )

    # Kill switch for MACHINE-DERIVED topic clusters (task 3135, PRD
    # memory-write-path-convergence §9 leaf ζ). Read live, off the shared config
    # object, by server/near_duplicate_guard.py::resolve_topic_cluster_autoseed_enabled
    # at BOTH consumers -- the consolidate_memories seed and the add_memory merge --
    # and never at store construction, so both directions of a flip take effect
    # without a restart. Derived clusters are PROJECT-SCOPED at the read, unlike the
    # config list above, whose cross-project over-match is a measured residual no
    # narrowing of ProceduralTopicCluster can express.
    procedural_knowledge_topic_cluster_autoseed_enabled: bool = Field(
        default=True,
        description=(
            'Governs MACHINE-DERIVED topic clusters (server/topic_cluster_store.py). '
            'True: consolidate_memories derives and persists one cluster per '
            'consolidated topic, and the add_memory topic check merges the writing '
            "project's derived clusters after the config seeds above (config wins a "
            'topic_id collision). False: nothing is seeded and stored rows are ignored '
            'at read time without being deleted -- the kill switch when a derived '
            'cluster misfires. procedural_knowledge_near_dup_guard_enabled remains the '
            'broader kill switch for the whole guard. Green-tier hot-reloadable via the '
            'reload_config MCP tool (read live by resolve_topic_cluster_autoseed_enabled '
            'in server/near_duplicate_guard.py).'
        ),
    )

    # The PER-TOPIC kill switch beside the global one above: a misfiring derived
    # cluster is retired with a config edit, the way a config cluster is, instead of
    # switching every derived cluster off. Read live at both consumers by
    # server/near_duplicate_guard.py::resolve_retired_derived_topic_ids.
    procedural_knowledge_topic_cluster_autoseed_retired: dict[str, list[str]] = Field(
        default_factory=dict,
        description=(
            'MACHINE-DERIVED topic clusters an operator has retired, as '
            '{project_id: [topic_id, ...]}. A retired topic is neither seeded by '
            'consolidate_memories (its topic_cluster_seed reports disabled) nor read by '
            "the add_memory topic check for that project. Its stored row is kept, so "
            'deleting the entry restores it. Config clusters are unaffected: retire one '
            'by editing procedural_knowledge_topic_guard_clusters. Each topic_id must be '
            'a topic slug (fused_memory.topic_slug), as every derived topic_id is. '
            'Green-tier hot-reloadable via the reload_config MCP tool (read live by '
            'resolve_retired_derived_topic_ids in server/near_duplicate_guard.py).'
        ),
    )

    @field_validator('procedural_knowledge_topic_cluster_autoseed_retired')
    @classmethod
    def _validate_retired_topic_ids_are_slugs(
        cls, v: dict[str, list[str]]
    ) -> dict[str, list[str]]:
        """Reject a retired ``topic_id`` that is not a topic slug, since it could never match.

        A derived ``topic_id`` is the consolidated ``metadata.topic`` verbatim,
        so it is always a slug. An entry that is not one would load cleanly and
        retire nothing: the operator believes a misfiring cluster is off while
        it keeps blocking writes.
        """
        offenders = {
            project_id: [topic_id for topic_id in topic_ids if not is_valid_topic_slug(topic_id)]
            for project_id, topic_ids in v.items()
        }
        offenders = {project_id: bad for project_id, bad in offenders.items() if bad}
        if offenders:
            raise ValueError(
                f'procedural_knowledge_topic_cluster_autoseed_retired: {offenders!r} '
                f'are not topic slugs, so they could never match a derived cluster. '
                f'A topic_id must match {TOPIC_SLUG_RE.pattern} and be at most '
                f'{TOPIC_SLUG_MAX_LEN} characters (fused_memory.topic_slug).'
            )
        return v

    # Topic-anchored canonical recall (task 3111): the READ-side counterpart to the
    # write-side duplicate guards above. Consolidating a near-duplicate cluster into
    # one canonical makes that canonical the LEAST retrievable member of its own
    # cluster -- it is long and general, each surviving sibling is a tighter cosine
    # match -- so at limit=5 the window fills with siblings and the record that
    # answers the question never appears. Same ownership note as the near-dup fields
    # above: enforced in the SERVICE read path (services/topic_anchor.py::
    # resolve_topic_anchor_enabled + the anchoring block in MemoryService.search),
    # colocated on ReconciliationConfig because it is the retrieval-side counterpart
    # to the same duplicate-accretion problem Stage-1 consolidation creates, NOT
    # because the reconciliation subsystem executes it. Read live per
    # MemoryService.search off the shared config object, so it satisfies the
    # reload.py live-read reload-safety rule.
    topic_anchored_recall_enabled: bool = Field(
        default=True,
        description=(
            'Enable the topic-anchored canonical pin in MemoryService.search. When '
            "True, a search whose Mem0 results carry a metadata.topic looks up that "
            "topic's canonical:true record and PROMOTES it to index 0 of the returned "
            'window, flagged topic_anchored=True. Green-tier hot-reloadable via the '
            'reload_config MCP tool (read live per MemoryService.search by '
            'resolve_topic_anchor_enabled in services/topic_anchor.py, off the shared '
            'config object and never captured at construction, so a reload takes '
            'effect on the next search with no restart). The promoting pin is the arm '
            "SELECTED BY MEASUREMENT in task 4004 (plans/read-transform-selection-"
            'report.md, recommendation.arm = promoting_pin): claim recall 1.00 at '
            '1070.27 tokens/query against a 1181.29 baseline, dropping no ranked '
            'records. False disables the transform entirely, so every search skips '
            'the extra backend round-trip.'
        ),
    )

    live_workflow_max_worktree_age_hours: Annotated[float, Field(gt=0)] | None = Field(
        default=DEFAULT_MAX_WORKTREE_AGE_HOURS,
        description=(
            'Age (hours) past which a registered worktree whose branch has no recent '
            'own commit counts as stale, for the live_workflow_detector worktree_stale '
            'signal and its is_live downgrade gate (task 3947). Read live, per call, '
            'by the Stage 1/2 Live-Workflow Signals renderer, recon_write_policy '
            'Gate 2 and the harness integrity-escalation gate. null disables the '
            'gate; a non-positive value is rejected. Green-tier hot-reloadable via '
            'the reload_config MCP tool.'
        ),
    )

    # Caller bar for `deterministic-*` done provenance (PRD C5, task 5237).
    # Lives here rather than on ConsolidationAutoConfig because the bar governs
    # every deterministic provenance kind, not only auto-consolidation's.
    deterministic_provenance_allowed_agent_prefixes: list[str] = Field(
        default_factory=lambda: ['orchestrator'],
        description=(
            'Resolved-caller prefixes permitted to record a `deterministic-*` '
            'done provenance (PRD C5). orchestrator/src/orchestrator/scheduler.py'
            '::Scheduler.set_task_status sends agent_id='
            "'orchestrator' explicitly "
            '(orchestrator/src/orchestrator/mcp_lifecycle.py::ORCHESTRATOR_MCP_IDENTITY), '
            'because fused-memory serves stateless HTTP, where a tools/call '
            'session never receives an InitializeRequest and '
            'fused-memory/src/fused_memory/server/tools.py::_resolve_identity '
            'has no clientInfo to fall '
            "back to — which is why 'orchestrator' is the "
            'sole default. DENY-ON-MISSING is the consumer contract: a caller '
            'matching no prefix is refused, and an EMPTY list denies every '
            'caller (the live kill switch for the provenance kind). '
            'NOTE: the identity this bar '
            'reads is SELF-REPORTED, so it deters a cooperating caller rather '
            'than enforcing a boundary. Green-tier hot-reloadable via '
            'reload_config.'
        ),
    )

class DedupOutageDetectorConfig(BaseModel):
    """Detects a window in which at least ``min_samples`` curated tickets resolved and at least
    ``min_fail_open_share`` of them were created with no curator verdict behind them
    (``tickets.fail_open_mode``).

    The back-test behind these defaults is §10 of ``plans/curator-dedup-outage-2026-08-15-rca.md``.
    """

    enabled: bool = Field(default=True)
    window_seconds: float = Field(default=21600.0, gt=0)
    min_samples: int = Field(default=10, ge=1)
    min_fail_open_share: float = Field(default=0.5, gt=0, le=1)


class TicketJanitorConfig(BaseModel):
    """Background sweep that surfaces failed tickets to the orchestrator.

    Replaces the per-call ``resolve_ticket`` wait the steward / deep_reviewer
    used to chain after every ``submit_task`` (drop plan). On a fixed
    interval the janitor terminalises expired pending tickets, batches
    failed rows by ``(project_id, task_id, escalation_id)``, and submits one
    info-severity ``ticket_failure`` escalation per batch.

    It is also the only retrier of tickets parked ``awaiting_curation``, so
    ``enabled=False`` strands them: they are never retried, as a dead
    worker's pending rows are never reaped.
    """

    enabled: bool = Field(default=True)
    interval_seconds: float = Field(default=60.0)
    cooldown_seconds: float = Field(default=3600.0)
    batch_limit: int = Field(default=100)
    dedup_outage: DedupOutageDetectorConfig = Field(default_factory=DedupOutageDetectorConfig)
    curation_backlog_escalation_min_attempts: int = Field(default=2, ge=1)


class SummaryRebuildConfig(BaseModel):
    """Scheduled staleness backstop for entity summaries (fix (b), task 1958).

    Follow-up to task 1949's fix (a) — a best-effort post-ingestion refresh
    of the edge endpoints returned by a single write. That leaves residual
    drift for entities graphiti_core resolves against but that are not in
    the returned edge list. Only a periodic sweep of
    ``memory_service.rebuild_entity_summaries`` bounds that drift regardless
    of cause. Disabled by default (``enabled=False``, ``projects=[]``) so
    the sweep costs nothing until an operator opts in.
    """

    enabled: bool = Field(default=False)
    interval_seconds: float = Field(
        default=3600.0,
        gt=0,
        description='Seconds between sweeps of the configured projects.',
    )
    projects: list[str] = Field(
        default_factory=list,
        description='project_ids to sweep; empty = no-op regardless of enabled.',
    )
    force: bool = Field(default=False)


PackSweepMode = Literal['off', 'observe', 'enforce']

_PACK_SWEEP_PRD = 'plans/followup-packing-sweep-prd.md §4.3'


class PackSweepConfig(BaseModel):
    """The held-follow-up packing sweep (middleware/pack_sweep.py), read fresh at every tick.

    Not frozen: a config reload mutates the live object in place, and the sweep holds that object.
    """

    mode: PackSweepMode = Field(
        default='off',
        description=(
            f"'off' writes nothing, 'observe' judges and records proposals, 'enforce' also applies "
            f'them; read per tick, so off is a hot kill switch. {_PACK_SWEEP_PRD}.'
        ),
    )
    interval_seconds: float = Field(
        default=86400.0,
        gt=0,
        description=f'Seconds between sweeps; read before every sleep. {_PACK_SWEEP_PRD}.',
    )
    max_pack_items: int = Field(
        default=PACK_MAX_ITEMS,
        ge=1,
        le=PACK_MAX_ITEMS,
        description=f'Most follow-up items in one pack; may tighten the generator bound, never loosen it. {_PACK_SWEEP_PRD}.',
    )
    max_union_keys: int = Field(
        default=PACK_MAX_UNION_KEYS,
        ge=1,
        le=PACK_MAX_UNION_KEYS,
        description=f'Most lock keys one pack may union; may tighten the generator bound, never loosen it. {_PACK_SWEEP_PRD}.',
    )
    max_packs_per_run: int = Field(
        default=10,
        ge=0,
        description=f'Enforce: proposals applied per project per tick; read per tick. {_PACK_SWEEP_PRD}.',
    )
    max_judge_calls_per_run: int = Field(
        default=25,
        ge=0,
        description=f'Judge calls per project per tick; read per tick. {_PACK_SWEEP_PRD}.',
    )
    write_failure_streak: int = Field(
        default=3,
        ge=1,
        description=(
            f'Enforce: consecutive partial applies that stop a tick and escalate; read per tick. '
            f'{_PACK_SWEEP_PRD}.'
        ),
    )


class CuratorConfig(BaseModel):
    """Task curator gate — LLM-judged drop/combine/create decision on task creation.

    Replaces the title-only threshold dedup with a richer corpus + LLM call so
    reviewer-spawned tasks can be combined into existing pending work instead of
    fragmenting the backlog. See docs/reify-task-fragmentation-report-2026-04-11.txt
    for the motivating analysis.
    """

    enabled: bool = Field(default=True)
    model: str = Field(default='sonnet')
    # 180s bounds a silent Anthropic-API hang for the curator's best-effort
    # contract while still giving ~20% headroom over the slowest legitimate
    # single-item decision observed in production (~150s); see esc-task-curator-20.
    # Time to the FIRST assistant record alone has a long tail (p99 117.3s, max
    # 203.3s over 5,484 curator transcripts, task 3995), so a gated curator sets
    # startup_grace_secs equal to this timeout rather than the 120s default.
    timeout_seconds: float = Field(default=180.0)
    # Durable flat $2.00 per-call ceiling (task 1980 / esc-task-curator-194).
    # A prior scale-by-batch-size attempt (reify task 2254) was cancelled and
    # the cap recurred as pools/batches grew; a flat, size-independent ceiling
    # does not recur. Raising this base ALONE is not sufficient — see the
    # single-call comment block below on why single_call_budget_cap_usd must
    # move together with this value.
    max_budget_usd: float = Field(default=2.00)
    # Per-call turn cap. Must be ≥ 3, the established --json-schema floor: a
    # cap of 1 leaves no room for the prose turn the model emits before calling
    # ``StructuredOutput`` (see
    # fused-memory/src/fused_memory/reconciliation/agent_loop.py::_AGENT_CLI_MAX_TURNS).
    # 8 leaves headroom for harder combine-vs-create decisions.
    max_turns: int = Field(default=8, ge=3)

    # Corpus caps — see design notes in shared/docs (the pool streams).
    #
    # Re-tuned by task 5397 against the ``pool_truncated`` census
    # (``curator_types.py::PoolWithheld``) and the decisions the curator took
    # on it. Measured 2026-10-28 from archived curator transcripts
    # (data/orchestrator/agent-transcripts/fm-curator-*, 2026-10-26..28): 435
    # distinct candidates, 86 drop/combine decisions, at caps 15/10/3/30.
    #
    #   stream      capped on  withheld when capped   drop/combine targets
    #   module      64.4%      p50 91, p90 575        31, spread over ranks 1-14
    #   embedding   100%       17-20 (window floor)   42: 31 at rank 1, 40 in 1-3
    #   dependency  10.1%      p50 2, max 7           0
    #   total_cap   0%         unreachable: 1+15+10+3 = 29 <= 30
    #
    # The embedding stream is ordered by similarity and its tail is nearly
    # dead: one target past rank 5, at rank 10. The module stream is ordered
    # by status/priority/id, so its targets run flat to the cap (6 in ranks
    # 11-15); in 165 of the 280 capped pools the cut fell among pending,
    # combine-eligible tasks. The embedding count is no signal on its own: the
    # qdrant window filled on every candidate, so it is always a floor.
    #
    # The re-tune moves slots instead of adding them: pool_module_cap 15 -> 20,
    # and pool_total_cap 30 -> 29, the old reachable maximum, so ``_trim_pool``
    # is the live control. With the module stream full, the trim takes
    # dependency entries first, then the embedding tail, leaving
    # 29 - 1 - 20 = 8 embedding entries. The floor is 5: ranks 1-5 held 41 of
    # the embedding stream's 42 targets, so a module cap leaving fewer than 5
    # would cut measured targets. A sibling-free pool whose module stream fits
    # the old cap of 15 keeps every stream at its cap.
    #
    # The trade: the worst-case pool is unchanged, so cost and batch fan-in at
    # the maximum are unchanged too. Input is ~4.7K + ~930 tokens per entry; a
    # 28+-entry pool cost p50 $0.18 (max $0.36) against the flat $2.00
    # single_call_budget_cap_usd. All 74 observed multi-candidate batches still
    # fit batch_token_threshold; 25/10/3/35 would have split 62 of them. The
    # mean pool grows 23.6 -> 24.9 entries.
    #
    # Limits: a larger module cap is not that stream's fix — at 20 it is still
    # capped on 57% of candidates; its defect is the ordering. Embedding 10 and
    # dependency 3 stay: neither tail showed targets worth more slots, and the
    # trim already gives their slots to the module stream when it needs them.
    # The sample is two days and 86 decisions, hence a token-neutral step. The
    # module figures predate task 6708's active-only module stream.
    #
    # The sample also predates task 6227's sibling stream (pool_sibling_cap
    # below). The trim cuts siblings only after the module stream, so with the
    # module stream full each sibling costs one embedding entry: s siblings
    # leave 8 - s. The floor of 5 therefore holds up to 3 siblings, the
    # per-parent p90 measured for that cap, and not at its p99 of 4.
    #
    # ``test_config_schema.py::TestCuratorPoolCaps`` pins these relationships.
    pool_module_cap: int = Field(default=20, ge=0)
    pool_embedding_cap: int = Field(default=10, ge=0)
    pool_dependency_cap: int = Field(default=3, ge=0)
    pool_total_cap: int = Field(default=29, ge=1)
    # Caps the sibling stream (task 6227): an agent-followup candidate's
    # non-cancelled tasks that share its metadata.spawned_from. 10 comes from
    # the live store, measured 2026-10-30: 1,406 agent_followup parents, 2,140
    # follow-ups, 484 parents with more than one; non-cancelled per parent p90
    # 3, p99 4, max 11; one parent exceeds 10. Siblings count toward
    # pool_total_cap but are trimmed after every stream except the anchor, so
    # none is ever cut while 1 + pool_sibling_cap <= pool_total_cap
    # (``test_config_schema.py::TestCuratorSiblingCap``). 0 disables the stream.
    pool_sibling_cap: int = Field(default=10, ge=0)

    # COARSE FALLBACK ONLY — this is not the depth the curator normally uses.
    # Module-pool keys must match the *scheduler's* lock_depth to be
    # scheduler-consistent, and that depth is per-project (measured 2026-08-07
    # across the fleet this one server serves: 3, 4, 4, 4, 4, 10, 12). The
    # curator resolves it per call from <project_root>'s scheduler_state.json
    # snapshot via ``effective_lock_depth``; this scalar is used only when no
    # snapshot exists (a freshly onboarded project whose orchestrator has never
    # run) or it is unreadable. Deliberately COARSE rather than a guess at the
    # fleet's usual value: a too-fine key under-matches, missing the
    # overlapping task every time, and costs a DUPLICATE TASK. A too-coarse
    # key over-matches, which is usually just one LLM look at an irrelevant
    # pool entry — but not always free: the module stream is ordered by status
    # and priority, NOT by relevance, then truncated at pool_module_cap, so a
    # very coarse key against a deep project can push the genuinely
    # overlapping task past the cap and produce the same duplicate. Coarse
    # degrades only past the cap where fine fails always, hence the direction;
    # the fallback is still a fallback, not a good operating point.
    lock_depth: int = Field(default=2)

    # Idempotency cache: skip re-invoking the LLM for the same candidate payload
    # if a decision was already rendered within this window.
    idempotency_ttl_seconds: float = Field(default=600.0)

    # Entry payload limits, applied per pool entry AND to the candidate block
    # (both sides route through ``curator_types.py::clip_for_prompt``, which
    # marks what it elided).
    #
    # Derived from the live task corpus, measured 2026-09-18 (n=5574 rows;
    # 1015 pending == the combine-eligible pool side):
    #   description  mean 2076  p50 1813  p75 2788  p90 3906  p95 4939
    #   details      mean  950  p50    0  p75  732  p90 2827
    # At the previous caps (description 500, details 1500) the two were
    # INVERTED relative to that data: 87.6% of all tasks and 96.1% of pending
    # ones exceeded the description cap, with a mean 1827-char elision among
    # those clipped, while only 18.6% exceeded the details cap. For 96% of
    # combine-eligible pool entries the curator saw roughly the first quarter
    # of the description — and, before clip_for_prompt, could not tell.
    #
    # 2000 is the smallest round cap above p50, so the median task now renders
    # in full; measured clipping rate 87.6% -> 44.7% (pending 96.1% -> 69.5%).
    # 1500 was considered and rejected: it still clips the median (58.5% all /
    # 77.3% pending). description keeps the LARGER cap because it is the
    # near-always-populated and roughly twice-longer field — parity would
    # merely soften the inversion rather than end it.
    #
    # Cost is computed, not assumed: per-entry rendered worst case 2320 ->
    # 3820 chars (~580 -> ~955 tok), a full 29-entry pool ~16.8K -> ~27.7K
    # prompt tokens. Against the measured $0.30574 for a full pool
    # (esc-task-curator-191) that scales to ~$0.50 under the flat $2.00
    # single_call_budget_cap_usd — 4x headroom. batch_token_threshold stays at
    # 50K deliberately: it is what holds a multi-candidate batch under that
    # same flat per-call ceiling, so easing batch fan-in is the soft threshold
    # working as designed, not a regression to patch. Easier fan-in once
    # carried one real cost — a batch that landed at size 1 used to DISCARD
    # the already-built corpus and reassemble it (get_tasks over the whole
    # tree + an embedder call + a qdrant query). The prepared bundle now flows
    # through ``task_curator.py::TaskCurator.curate_prepared`` at every batch
    # size, so a smaller batch costs no rebuild.
    entry_description_chars: int = Field(default=2000, ge=1)
    entry_details_chars: int = Field(default=1500, ge=1)

    # Batch-curator knobs — the worker drains up to batch_max tickets per
    # round-trip; timeout, turns, and budget scale linearly with N and are
    # clamped at the caps so no single batch blocks resolve_ticket callers
    # indefinitely.
    # Formula: timeout = min(timeout_seconds + per_item_slack_seconds * (N-1),
    #                        batch_timeout_cap_seconds)
    #          max_turns = min(max_turns + per_item_turns * (N - 1),
    #                          batch_turns_cap)
    #          budget    = min(max_budget_usd + per_item_budget_usd * (N-1),
    #                          batch_budget_cap_usd)
    # NOTE: max_budget_usd and batch_budget_cap_usd are both $2.00 (task 1980
    # / esc-task-curator-194), so the budget formula's additive term
    # (per_item_budget_usd) is currently inert — every N clamps to the same
    # flat $2.00. timeout and max_turns above are unaffected by that raise
    # and still scale normally. per_item_budget_usd is retained (not
    # removed) in case the flat ceiling is ever re-tuned; TestScaleBudget in
    # test_task_curator.py pins the underlying min(base + per_entry*size,
    # cap) arithmetic independent of these currently-equal defaults.
    batch_max: int = Field(default=5)
    per_item_slack_seconds: float = Field(default=30.0)
    per_item_turns: int = Field(default=1)
    per_item_budget_usd: float = Field(default=0.30)
    batch_timeout_cap_seconds: float = Field(default=360.0)
    batch_turns_cap: int = Field(default=10)
    batch_budget_cap_usd: float = Field(default=2.00)
    # Soft cap on batched user-prompt tokens: the worker stops adding tickets
    # to a batch when the next ticket's prepared section would push the
    # estimate over this threshold. A single oversized ticket still fires as
    # a size-1 batch (first ticket is always included). ~50K tokens ≈ 200KB
    # of prompt — aggressive enough to keep batch fan-in high; the scaled
    # budget (per_item_budget_usd) and the bisecting fallback are the safety
    # net for occasional stalls. Tunable.
    batch_token_threshold: int = Field(default=50_000)

    # Single-call budget scaling — mirrors the batch formula but scales by
    # pool size (the prompt-token cost driver for single-candidate calls):
    #   budget = min(max_budget_usd + per_pool_entry_budget_usd * len(pool),
    #                single_call_budget_cap_usd)
    # Durable flat $2.00 ceiling (task 1980 / esc-task-curator-194): a full
    # 30-entry pool, measured when pool_total_cap was 30, cost ~$0.30574
    # (esc-task-curator-191) — comfortably under $2.00 with no per-size tuning
    # required. The prior scaled cap (0.75, derived from 0.30 + 0.0125*30 =
    # $0.675) was raised
    # alongside max_budget_usd to the SAME $2.00 value: single_call_budget_cap_usd
    # must be >= max_budget_usd or it silently clamps the raised base back
    # down, defeating the durable raise (see TestCuratorConfigBudgetRaise in
    # test_config_schema.py). With base == cap == $2.00, this formula now
    # clamps to a flat $2.00 for every pool size, including pathologically
    # large ones — the scaling knob below is retained but inert (its
    # min(base + per_entry*size, cap) arithmetic is pinned independent of
    # these defaults by TestScaleBudget in test_task_curator.py).
    per_pool_entry_budget_usd: float = Field(default=0.0125)
    single_call_budget_cap_usd: float = Field(default=2.00)

    # Background janitor that surfaces failed tickets to the orchestrator.
    janitor: TicketJanitorConfig = Field(default_factory=TicketJanitorConfig)

    # Periodic sweep packing coherent held follow-ups into one survivor.
    pack_sweep: PackSweepConfig = Field(default_factory=PackSweepConfig)

    # Zero-output-timeout (ZOT) circuit-breaker watchdog.
    # ZOTs are an accepted, recurring transient pre-turn hang on the curator's
    # sonnet+json-schema call shape (ACCEPT-AND-RETUNE ruling on
    # esc-task-curator-17); for a gated curator the classification is
    # transcript-authoritative (0 assistant turns). Each hang burns the full
    # timeout_seconds (180s); the breaker stops every call burning that cost
    # during a sustained outage while preserving the best-effort
    # degrade-to-create contract.
    # Open after this many CONSECUTIVE ZOT curator LLM failures (reset on
    # any successful LLM call; a non-ZOT failure neither increments nor
    # resets it — see middleware/zero_output_breaker.py::ZeroOutputBreaker).
    zero_output_breaker_threshold: int = Field(default=2, ge=1)
    # How long the breaker stays open / short-circuits to action='create'
    # before allowing a half-open probe; a successful LLM call (including a
    # concurrent batch round-trip) closes the breaker early rather than
    # waiting out the cooldown — see
    # middleware/zero_output_breaker.py::ZeroOutputBreaker.close and
    # TestZeroOutputBreakerBatchReset.test_successful_batch_closes_already_open_breaker.
    zero_output_breaker_cooldown_seconds: float = Field(default=600.0, gt=0)
    # Post-ZOT duplicate sweep (fused_memory/middleware/curator_zot_duplicate_sweep.py).
    # The threshold is the sweep's own cosine flagging cutoff, not a curator
    # combine threshold: combine-vs-create is an LLM judgement with no numeric cutoff.
    zot_duplicate_sweep_enabled: bool = Field(default=True)
    zot_duplicate_score_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    zot_duplicate_search_limit: int = Field(default=5, ge=1)

    # Degraded-streak alarm (task 4448): escalate once when one project's run
    # of CONSECUTIVE degraded curations, of any cause, reaches this length.
    # Counted per project_id, so another project's healthy curations neither
    # reset nor mask it. Distinct from zero_output_breaker_threshold above,
    # which counts only hung calls and short-circuits them; this only reports.
    degraded_streak_threshold: int = Field(default=5, ge=1)

    # A submission the curator could not judge (for a reason in
    # fused-memory/src/fused_memory/middleware/curation_deferral.py::DeferReason)
    # parks awaiting_curation and is retried on this backoff until an attempt
    # yields a verdict; the max is the retry-interval cap, not a bound on how
    # long a ticket stays parked.
    deferral_backoff_base_seconds: float = Field(default=60.0, gt=0)
    deferral_backoff_max_seconds: float = Field(default=1800.0, gt=0)

    # Cancelled-premise blocklist: path (absolute, or relative to the
    # TaskCurator's cwd, which the server sets to taskmaster.project_root; the
    # process cwd only when a curator is built without one) of a YAML file
    # listing premises proven wrong by revert. Matching candidates are dropped
    # before any LLM call. None disables the guard.
    # See fused-memory/config/cancelled_premise_blocklist.yaml for the schema.
    cancelled_premise_blocklist_path: str | None = Field(
        default=None,
        description=(
            "Path (absolute, or relative to the TaskCurator's cwd, which the server "
            "sets to taskmaster.project_root; the process cwd only when a curator "
            "is built without one) of a YAML file listing "
            "premises proven wrong by revert; matching candidates are dropped "
            "before any LLM call. None disables the guard."
        ),
    )

    # Recon code-fix premise-verification registry: path (absolute, or relative
    # to the TaskCurator's cwd, which the server sets to taskmaster.project_root;
    # the process cwd only when a curator is built without one) of a YAML
    # registry of self-referential recon code-fix premises. Matching candidates
    # are dropped BEFORE any LLM call ONLY WHILE the live source/tests still
    # refute the premise (self-correcting — unlike
    # cancelled_premise_blocklist_path's unconditional forever-drop). None
    # disables the guard. See
    # fused-memory/config/recon_code_fix_premise_registry.yaml for the schema.
    recon_code_fix_premise_registry_path: str | None = Field(
        default=None,
        description=(
            "Path (absolute, or relative to the TaskCurator's cwd, which the server "
            "sets to taskmaster.project_root; the process cwd only when a curator "
            "is built without one) of a YAML registry of "
            "self-referential recon code-fix premises; matching candidates are "
            "dropped BEFORE any LLM call only while the live source/tests still "
            "refute the premise. None disables the guard."
        ),
    )

    # Recon claim-verification backstop (task 2438): when True, specific
    # code-level tokens a Stage 2 candidate attributes to a completed
    # task/commit/ACTION (a metadata key, a stamp like foo=true, a named
    # identifier) are verified against the live source tree + git history
    # before the candidate is filed. Unlike recon_code_fix_premise_registry_path
    # above, an unverified token is never dropped — it is only logged as an
    # advisory recon_claim_verification.unverified WARNING for human review.
    # False (default) disables the guard, keeping every existing caller
    # byte-identical.
    recon_claim_verification_enabled: bool = Field(
        default=False,
        description=(
            "When True, the recon claim-verification backstop runs on filed "
            "candidates: code-level tokens attributed to a completed "
            "task/commit/ACTION are verified against the live tree + git "
            "history, and unverified tokens are logged as "
            "recon_claim_verification.unverified WARNINGs for human review. "
            "False disables the guard."
        ),
    )

    # Operational-ask registry: path (absolute, or relative to the TaskCurator's
    # cwd, which the server sets to taskmaster.project_root; the process cwd
    # only when a curator is built without one) of a YAML registry of recurring
    # operational live-data/live-mutation asks —
    # deliverables that are already-built+unit-tested scripts whose remaining
    # work is dry-run -> human-review -> apply against live external stores,
    # modifying ZERO repo files. The TDD architect cannot author a RED->GREEN
    # plan for that shape of work, so matching candidates are routed BEFORE any
    # LLM call to a deterministic PURE-GATE instead of reaching the architect.
    # None disables the gate. See
    # fused-memory/config/operational_ask_registry.yaml for the schema.
    operational_ask_registry_path: str | None = Field(
        default=None,
        description=(
            "Path (absolute, or relative to the TaskCurator's cwd, which the server "
            "sets to taskmaster.project_root; the process cwd only when a curator "
            "is built without one) of a YAML registry of "
            "recurring operational live-data/live-mutation asks; matching "
            "candidates are routed BEFORE any LLM call to a deterministic "
            "PURE-GATE instead of the TDD architect. None disables the gate."
        ),
    )
    registry_load_retry_seconds: float = Field(
        default=300.0,
        ge=0,
        description=(
            "A guard registry (blocklist, recon-premise, operational-ask) that "
            "failed to load is retried on the first curation at least this "
            "many seconds later; 0 retries on every curation. A registry that "
            "loaded is never reloaded."
        ),
    )

    @model_validator(mode='after')
    def _validate_deferral_backoff_bounds(self) -> 'CuratorConfig':
        if self.deferral_backoff_max_seconds < self.deferral_backoff_base_seconds:
            raise ValueError(
                f'deferral_backoff_max_seconds ({self.deferral_backoff_max_seconds}) must be '
                f'>= deferral_backoff_base_seconds ({self.deferral_backoff_base_seconds})'
            )
        return self


class PathScopeAdjudicatorConfig(BaseModel):
    """LLM adjudicator config for Stage-2 path-scope guard filtering.

    Fires only on a Stage-1 heuristic HIT (rare).

    Cost is dominated by FIXED overhead — Sonnet + 3-turn json-schema flow +
    CLI base-context cache-creation (~13k tokens) + the filing project's
    CLAUDE.md/memory auto-loaded from cwd — NOT by the prompt size
    (title + description + matched prefixes).  Measured true cost is ~0.105 USD
    regardless of task size.  max_budget_usd must comfortably exceed that floor
    or every call returns error_max_budget_usd before any verdict (silent no-op).

    Fail-safe asymmetry: only a clean LLM success with verdict=='allow'
    downgrades the heuristic hit; every other outcome preserves the guard.
    """

    enabled: bool = Field(default=True)
    model: str = Field(default='sonnet')
    # 60s bounds a silent Anthropic-API hang; independent of prompt/cost size.
    timeout_seconds: float = Field(default=60.0)
    # True cost floor was measured at ~0.105 USD against Sonnet 4.6 on
    # 2026-06-19 (task 1849); the 0.30 default sized against that floor has
    # since eroded as stack-wide cost-per-call rose (~2-2.5x token-volume
    # growth from filing-project CLAUDE.md bloat + opus/sonnet alias-roll
    # tokenizer inflation) — the sibling CuratorConfig already tripped this
    # same failure mode (task 1980 / esc-task-curator-194). Re-baselined to a
    # flat $2.00 (task 1983) to match CuratorConfig's durable ceiling. Do NOT
    # lower below 0.25 — the adjudicator becomes a silent no-op.
    max_budget_usd: float = Field(default=2.00)
    # Per-call turn cap. Must be ≥ 3: the --json-schema turn floor explained at
    # CuratorConfig.max_turns.
    max_turns: int = Field(default=3, ge=3)
    # Zero-output-timeout circuit-breaker knobs (mirrors CuratorConfig).
    zero_output_breaker_threshold: int = Field(default=2, ge=1)
    zero_output_breaker_cooldown_seconds: float = Field(default=600.0, gt=0)


# --- Top-level ---


def _default_curator_usage_cap() -> UsageCapConfig:
    """Construct the curator's default :class:`UsageCapConfig`.

    Reads ``USAGE_ACCOUNTS_FILE`` if set (aligns with the orchestrator / eval
    runner), otherwise falls back to the canonical shared accounts file. The
    fused-memory server inherits the unset shell env, so it gets the shared
    G→F→E→C→D pool used by the orchestrator — see memory note
    ``project_eval_account_isolation.md``.
    """
    return UsageCapConfig(
        accounts_file=os.environ.get(
            'USAGE_ACCOUNTS_FILE',
            '/home/leo/src/dark-factory/config/usage-accounts.yaml',
        ),
    )


#: The reasoning efforts a caller may send on the OpenAI Responses API.
#: The single home of that vocabulary: the write-triage judge's resolver reads
#: it with ``typing.get_args`` rather than restating the words.
ReasoningEffort = Literal['none', 'low', 'medium', 'high']
#: The write-triage judge's name for :data:`ReasoningEffort`.
JudgeReasoningEffort = ReasoningEffort


def _require_cutoffs_in_unit_range(
    value: dict[str, float], *, field_path: str,
) -> dict[str, float]:
    """Every per-category cutoff must lie in the cosine unit range, or none load.

    Bounded at load rather than at the consumer because the failure would
    otherwise be invisible until it changed what got DELETED: a cutoff of
    42.0 matches nothing and a negative one matches everything, and either
    surfaces as (un)deleted memories rather than as a config error.
    Rejecting the whole map on one bad entry keeps a half-valid set of
    cutoffs from gating a sweep.
    """
    out_of_range = {
        category: cutoff for category, cutoff in value.items()
        if not 0.0 <= cutoff <= 1.0
    }
    if out_of_range:
        raise ValueError(
            f'{field_path} cutoffs must lie in the cosine '
            f'unit range [0.0, 1.0]; got {out_of_range!r}. This map is an '
            'output of scripts/calibrate_write_triage.py — re-run it rather '
            'than hand-editing.',
        )
    return value


class WriteTriageConfig(BaseModel):
    """Server-owned band thresholds for add_memory write triage (task 3130).

    This is the dedicated server-owned section that ReconciliationConfig's
    near-dup ownership note anticipated ("if this guard ever grows independent
    of reconciliation, move these two fields to a dedicated server-owned config
    section instead of assuming colocation implies subsystem ownership") —
    write triage IS that growth, so the bands land here rather than accreting
    onto the reconciliation submodel. PRD leaf beta added that staged-rollout
    flag to this same section, spelled `enabled` (dotted path
    `write_triage.enabled`, matching the `mem0_update.enabled` sibling in
    config/reload.py) — the PRD calls it `write_triage_enabled`, which is the
    same knob under its cross-reference name.

    Declared on FusedMemoryConfig as a BARE (non-Optional) submodel so
    config/reload.py's `_iter_leaves` descends into per-leaf paths. An
    `X | None` submodel is compared whole and lands as a single
    restart_required entry (esc-2718-1), which would force a server restart
    for every calibration run.

    Every CALIBRATED BAND field (t_high, t_low, calibration_report_path,
    t_high_by_category) defaults to None, and that is load-bearing: None means
    UNCALIBRATED, which the triage router must read as fail-open to `stored`.
    The OPERATOR KNOBS below (`enabled`, `candidate_k`, and the attach-guard
    pair `min_parent_cosine` / `hoist_max_cosine_gap`) deliberately do NOT
    follow that rule — they are hand-set and ship with real defaults, because
    there is no such thing as an uncalibrated kill switch, and a retrieval
    width of None would have no fail-open reading at all. On the guard pair
    None means the rule is OFF, not uncalibrated.
    """

    enabled: bool = Field(
        default=False,
        description=(
            'Staged-rollout flag for add_memory write triage — the PRD\'s '
            '`write_triage_enabled` (D10). While False the two reject guards in '
            'server/tools.py::add_memory run exactly as they do today and no '
            'triage code executes. While True those guards RETIRE for the write '
            'and it is routed redirect-not-reject: a restatement becomes a '
            'sighting child of its canonical instead of a rejection. Ships FALSE '
            'and stays False until the flip gate (task 3169) — the judge (leaf '
            'gamma) has to land first, and until it does the middle band is '
            'answered by a deliberate stub. This is also the one lever that '
            'stops an in-flight triage incident, which is why it is green-tier '
            'hot-reloadable rather than restart-only: read live off '
            'memory_service.config.write_triage on every write, never captured '
            'at construction.'
        ),
    )
    candidate_k: int = Field(
        default=20,
        ge=1,
        description=(
            'How many candidates the triage retrieval asks for. This is a WIDTH, '
            'NOT a threshold: it is the rank property that caps what any band '
            'can achieve, because a candidate that never enters the result set '
            'cannot be scored by t_high or t_low at all. The 20 default is the '
            'measured 69.4% same-category recall point on the live corpus (26.1% '
            '@5, 43.9% @10, 69.4% @20, 88.5% @50) — deliberately NOT the retired '
            "near-dup guard's hardcoded limit=5, at which three quarters of the "
            'duplicates triage exists to catch are invisible to it. Note the '
            'count is a TOTAL across the three Mem0-primary categories, so '
            'effective per-category depth is lower than k. If calibration (task '
            '3199 / leaf gamma) shows recall rather than the thresholds is the '
            'binding constraint, 20-50 is where the remaining recall lives. '
            'Bounded ge=1 so a 0 cannot silently disable retrieval — that would '
            'read as "no comparable candidate" on every write and route '
            'everything to `stored` with nothing logged. Green-tier '
            'hot-reloadable, read live per write.'
        ),
    )
    min_parent_cosine: float | None = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description=(
            'Attach-guard FLOOR (task 7158): never attach a write, in any band '
            'and under any attach outcome, to a target whose cosine to the write '
            'is below this; the write is stored standalone instead. The target '
            'is the record the write would be filed under, i.e. the parent after '
            'a child hoist. None switches the rule off. Chosen in-sample on the '
            '2026-10-11..19 soak, in the text-embedding-3-small cosine scale, so '
            'it must be re-derived at the embedder cutover (task 6807) alongside '
            't_high/t_low. Green-tier hot-reloadable, read live per write.'
        ),
    )
    hoist_max_cosine_gap: float | None = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description=(
            'Attach-guard HOIST GAP (task 7158): on judged writes only, refuse '
            'to hoist a write from the matched child to its parent when the '
            "parent's cosine to the write is more than this below the child's; "
            'the write is stored standalone instead, never filed under the '
            'child. None switches the rule off. Chosen in-sample on the '
            '2026-10-11..19 soak, in the text-embedding-3-small cosine scale, so '
            'it must be re-derived at the embedder cutover (task 6807) alongside '
            't_high/t_low. Green-tier hot-reloadable, read live per write.'
        ),
    )

    # --- judge knobs (leaf gamma, task 3128) -------------------------------
    #
    # OPERATOR KNOBS like `enabled`/`candidate_k` above, NOT calibrated bands:
    # they ship with real defaults, and None on the inheriting leaves means
    # "follow llm.*", never "uncalibrated". Every judge_* leaf is green-tier
    # hot-reloadable and read LIVE per judged write by
    # server/write_triage_judge.py's resolvers — nothing is captured at import
    # or construction, which is what makes the registration in
    # config/reload.py real rather than restart-only in disguise.

    judge_enabled: bool = Field(
        default=True,
        description=(
            "Kill switch for write triage's LLM judge arm, which judges every "
            'write from t_low up except a near-verbatim restatement (task 7155). '
            'While False those writes answer `stored` without an LLM call, '
            'exactly as leaf beta\'s deliberate stub did, so the high band no '
            'longer files `restated` without the judge; the near-verbatim '
            '`restated` path and the below-t_low `stored` band keep running. '
            'Defaults TRUE, unlike '
            'the `enabled` sibling above, and the asymmetry is deliberate: the '
            'judge is structurally INERT while write_triage.enabled is false '
            '(no triage code executes at all), so it costs nothing on the '
            'shipped config. Default-False would be an operator footgun — at '
            'the task-3169 flip the operator would turn `enabled` on, silently '
            'get stub behaviour, and read the resulting all-`stored` ack stream '
            'as evidence that the corpus is novel. Its real purpose is stopping '
            'an in-flight JUDGE incident (spend, latency, a bad model) while '
            'leaving the deterministic paths running, which is a strictly finer '
            'lever than `enabled` and green-tier for the same reason.'
        ),
    )
    judge_provider: Literal['openai', 'anthropic'] | None = Field(
        default=None,
        description=(
            'Which SDK arm the judge calls. None INHERITS llm.provider, so the '
            'judge follows whatever model the deployment already trusts for '
            "add_memory auto-classification rather than needing a second knob "
            'kept in sync. Pin it only to run the judge on a different provider '
            'from the rest of the server. An unrecognised value falls back '
            'rather than raising — this is read on the write path, where '
            'contract C1 forbids raising.'
        ),
    )
    judge_model: str | None = Field(
        default=None,
        description=(
            'The model the judge calls. None INHERITS llm.model. The PRD\'s '
            '"haiku-class" is a cost/size class, not a vendor pin: this is a '
            'single-turn classification with a four-word closed '
            'output, so the smallest capable model is the right one. Whatever '
            'is resolved here is stamped into the accuracy report\'s provenance '
            'block by scripts/eval_write_triage_judge.py, so the operator at '
            'the 3169 flip gate can tell which model produced the numbers.'
        ),
    )
    judge_api_url: str | None = Field(
        default=None,
        description=(
            "The judge's OWN endpoint. None INHERITS "
            'llm.providers.<resolved judge provider>.api_url. When set it is '
            "the judge's SDK base_url for whichever provider arm the judge "
            'resolves, and nothing else reads it: the main LLM arm keeps '
            'llm.providers.*.api_url, and add_memory auto-classification uses '
            'routing.openai_api_url, which inherits it. Its key is '
            "judge_api_key's, which inherits on its own. Blank means "
            'inherit. Green-tier hot-reloadable, read live per judge call. See '
            "plans/write-triage-flip-readiness-prd.md C1' (task σ)."
        ),
    )
    judge_api_key: str | None = Field(
        default=None,
        description=(
            "The judge's OWN API key. None or blank INHERITS "
            'llm.providers.<resolved judge provider>.api_key, and through it '
            "the SDK's environment fallback. When set it is the judge's SDK "
            'client api_key and nothing else reads it: the main LLM arm and '
            'routing keep their own keys. Green-tier hot-reloadable, read live '
            'per judge call.'
        ),
    )
    judge_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        description=(
            'Per-call wall-clock budget for the judge, enforced with '
            'asyncio.wait_for. NOT optional and not a tuning nicety: no LLM '
            'call anywhere in fused-memory sets a timeout today and the openai '
            'SDK default is 600 SECONDS, which on the synchronous add_memory '
            'write path is a wedge rather than a degradation — the caller waits '
            'ten minutes for a write contract C1 promises never to block. A '
            'TimeoutError propagates into triage_write\'s fail-open arm, which '
            'is exactly C1\'s "judge error/timeout => stored + storm counter" '
            '(INV-4). Bounded gt=0 because a zero budget would fail every call '
            'and read as a total judge outage caused by nothing. 15 s rather '
            'than 10 s because the frontier judge arms measured p95 4.6-6.4 s '
            '(plans/write-triage-flip-readiness-prd.md §11.2 D15). This budget '
            'is the judge call\'s overall bound, and nothing retries inside it: '
            'every judge arm builds its SDK client with max_retries=0 '
            '(server/write_triage_judge.py::_JUDGE_SDK_MAX_RETRIES), so a '
            'provider 5xx, 429 or connection error is raised on its first '
            'occurrence and the fail-open record names it, instead of being '
            'retried with backoff inside this budget and logged as a bare '
            'TimeoutError. The SDK\'s own per-attempt timeouts still apply '
            'within the budget: the openai and anthropic connect timeout '
            'defaults to 5 s, so a DNS or connect stall fails open at about 5 s '
            'as APITimeoutError, and a budget below 5 s expires first. The '
            'accepted cost: a transient error a retry would have rescued is a '
            'counted fail-open, and the write is still stored (contract C1). '
            'Task 8521.'
        ),
    )
    judge_reasoning_effort: JudgeReasoningEffort | None = Field(
        default=None,
        description=(
            'Reasoning effort the judge requests. None OMITS the reasoning '
            'parameter and sends temperature=0.0 instead, which is what a '
            'non-reasoning model such as gpt-4o-mini needs; a reasoning model '
            'rejects a temperature, so it needs a value here. A value is sent '
            'as reasoning={"effort": value} on the '
            'Responses API, and only an endpoint that serves that API '
            "(llm.client_class 'openai') can honour it; a set value on any other "
            'arm is refused per call and counted as a fail-open rather than '
            'silently dropped. Set together with judge_model from the judge-arm '
            "selection at the task-3169 flip. PRD: "
            "plans/write-triage-flip-readiness-prd.md §11.3 C1''."
        ),
    )
    judge_candidate_count: int = Field(
        default=5,
        ge=1,
        description=(
            "How many retrieved candidates reach the judge's prompt — PRD C1's "
            '"top 3-5". Distinct from candidate_k above, which is the '
            'RETRIEVAL width: triage retrieves k, then the judge is shown the '
            'best few of them, because prompt tokens are the expensive resource '
            'and a candidate ranked 15th is not going to be the one the entry '
            'restates. The band\'s own winner is always included regardless of '
            'this cap. Bounded ge=1 so a 0 cannot silently empty the slate — '
            'that would answer `stored` on every middle-band write, reducing '
            'triage to its below-t_low behaviour with nothing logged.'
        ),
    )
    judge_field_chars: int = Field(
        default=4000,
        ge=1,
        description=(
            'Per-field character cap applied to the new entry and to every '
            'candidate before the judge sees them; a cut field is marked with '
            'how many characters were elided (utils/clip_disclosure.py::elide_text), '
            'so the model knows it is reading a truncation and how much is '
            'missing. Why '
            '4000 replaced 1,200 — the measured recall loss at the old cap and '
            'the call cost at the new one — is the decision record '
            'calibration/write_triage_judge_field_chars_report.md. Bounded ge=1 '
            'because a zero cap would elide every field to nothing and show the '
            'model empty records. Green-tier hot-reloadable, read live per '
            'middle-band write. The same cap bounds every amendment\'s text '
            'in grouped search and get_memory_by_id reads '
            '(server/grouped_read.py::amendment_text).'
        ),
    )
    judge_accuracy_report_path: str | None = Field(
        default=None,
        description=(
            "Path to the JSON accuracy report measuring the judge against leaf "
            "alpha's curator-labelled calibration fixture — the traceability "
            'link from the judge shipped here back to the run that measured it, '
            'exactly as calibration_report_path points at the run that produced '
            't_high/t_low. Written by scripts/eval_write_triage_judge.py. This '
            'is what the task-3169 flip gate reads: it is an OPERATOR input, '
            'not a threshold, and deliberately no accuracy floor is asserted '
            'anywhere in code or tests (PRD D10 makes the report the arbiter '
            'and the human the gate). Package-relative, never absolute — an '
            'absolute per-task-worktree path dangles the moment the branch '
            'merges. Green-tier hot-reloadable via reload_config.'
        ),
    )

    t_high: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            'Similarity at or above which a write is deterministically treated as a '
            'restatement of an existing memory, with no judge call. None means '
            'UNCALIBRATED and triage must fail open to `stored`. This value is an '
            'OUTPUT of scripts/calibrate_write_triage.py — the smallest measured '
            'duplicate score that strictly exceeds every measured negative — and '
            'must never be hand-set to a guessed number. The sibling '
            'reconciliation.procedural_knowledge_near_dup_threshold shows why: its '
            '0.92 was inherited from Mem0\'s cited figure and sits above a genuine '
            'rediscovery pair measured at 0.824, so it could not fire on the case it '
            'exists to catch. Green-tier hot-reloadable via reload_config.'
        ),
    )
    t_low: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            'Similarity below which a write is stored as new without a judge call. '
            'Between t_low and t_high the write is routed to the judge. None means '
            'UNCALIBRATED (fail open to `stored`). Also an OUTPUT of '
            'scripts/calibrate_write_triage.py — the measured lower tail (p05) of the '
            'curator-confirmed duplicate distribution — never hand-set. Green-tier '
            'hot-reloadable via reload_config.'
        ),
    )
    calibration_report_path: str | None = Field(
        default=None,
        description=(
            'Path to the JSON calibration report that produced t_high/t_low — the '
            'traceability link from the thresholds in this config back to the run '
            'and the measured distributions that justify them, including the '
            'deterministic band\'s measured false-positive count. Written by '
            'scripts/calibrate_write_triage.py --write-config. Green-tier '
            'hot-reloadable via reload_config.'
        ),
    )
    t_high_by_category: dict[str, float] | None = Field(
        default=None,
        description=(
            'Per-Mem0-category deterministic cutoffs, each derived from that '
            "category's OWN measured pairs. Like the pooled t_high above, this is "
            'an OUTPUT of scripts/calibrate_write_triage.py and must never be '
            'hand-set. A category ABSENT from this map is UNCALIBRATED FOR THAT '
            'CATEGORY — absence is the ONLY spelling of that, so a category is '
            'never present with a null. None (and the empty map) mean no category '
            'is calibrated. Read by '
            'scripts/audit_duplicate_memories.py resolve_ann_threshold, which '
            'resolves per category and discloses every fallback to the pooled '
            'cutoff. Green-tier hot-reloadable via reload_config, as ONE atomic '
            'leaf.'
        ),
    )

    @field_validator('judge_api_url', 'judge_api_key')
    @classmethod
    def _blank_judge_endpoint_leaf_inherits(cls, value: str | None) -> str | None:
        """A blank endpoint leaf is stored as None, its one spelling of inherit.

        The judge's resolver applies the same rule at use; normalising here
        too means a reload of a blank value reports null rather than an
        applied '' that the judge then silently ignores.
        """
        return blank_means_inherit(value)

    @field_validator('t_high_by_category')
    @classmethod
    def _bound_per_category_cutoffs(
        cls, value: dict[str, float] | None,
    ) -> dict[str, float] | None:
        if value is None:
            return None
        return _require_cutoffs_in_unit_range(
            value, field_path='write_triage.t_high_by_category',
        )


class WriteTriageProjectCalibration(BaseModel):
    """Per-PROJECT ANN cutoffs, measured on that project's own curator-labelled fixture.

    One entry of `write_triage_project_calibrations`, keyed by project_id.
    Written by scripts/calibrate_write_triage.py --write-project-config and read
    only by scripts/audit_duplicate_memories.py for a run whose --project-id is
    the key. The write path never reads it, and it is never pooled with
    write_triage's reify-derived bands. The corpus each entry describes is
    documented in fused-memory/tests/fixtures/README.md.
    """

    model_config = ConfigDict(frozen=True, extra='forbid')

    calibration_report_path: str = Field(
        description=(
            'Package-relative path to the calibration report that derived these '
            'cutoffs; its provenance.project_id is this entry\'s key.'
        ),
    )
    t_high_by_category: dict[str, float] = Field(
        description=(
            'Per-Mem0-category deterministic cutoffs derived from this project\'s '
            'own measured pairs. A category absent here falls back to '
            'write_triage.t_high_by_category.'
        ),
    )

    @field_validator('t_high_by_category')
    @classmethod
    def _bound_per_category_cutoffs(cls, value: dict[str, float]) -> dict[str, float]:
        return _require_cutoffs_in_unit_range(value, field_path='t_high_by_category')


class Mem0UpdateConfig(BaseModel):
    """Authorization + storm knobs for the in-place update_memory tool (task 3088).

    Decided by ``plans/mem0-in-place-update-decision.md`` §4. In-place content
    amendment is a silent-rewrite primitive, so the tool ships behind a narrow
    self-reported-agent allowlist and a kill switch.

    Deliberately a TOP-LEVEL section rather than nested under
    ReconciliationConfig: this is exactly the growth ReconciliationConfig's
    near-dup ownership note anticipated ("if this guard ever grows independent of
    reconciliation, move these two fields to a dedicated server-owned config
    section instead of assuming colocation implies subsystem ownership") — recon
    Stage 1 is this gate's first sanctioned CALLER, not its owner. Starting here
    avoids a later migration.

    Declared on FusedMemoryConfig as a BARE (non-Optional) submodel so
    config/reload.py's `_iter_leaves` descends into per-leaf paths. An
    `X | None` submodel is compared whole and lands as a single
    restart_required entry (esc-2718-1), which would cost every leaf here its
    green-tier hot-reload.

    TWO CORRECTIONS to the decision doc a reader should not be misled by:

    1. §4 cites CuratorConfig / TicketJanitorConfig / SummaryRebuildConfig as
       three top-level precedents, but TicketJanitorConfig is actually NESTED
       under CuratorConfig as `janitor`. The genuine top-level precedents are
       `write_triage`, `curator` and `summary_rebuild` — still three, but a
       different three; WriteTriageConfig is the freshest shape template.

    2. The storm knobs live HERE in config rather than as module constants,
       diverging from server/markup_tripwire.py's local choice. markup argues a
       config field "would add hot-reload tier surface and a schema migration for
       no operator gain"; that reasoning does not transfer. This model must exist
       regardless to carry the authz knobs, so two more fields buy no new schema
       surface; §4 explicitly ratifies both as green-tier hot-reloadable; and
       ReconciliationConfig already carries storm knobs in config. Unlike
       markup's alarm this one has a real operator-tuning story — see
       `metadata_patch_allowed_agent_prefixes`.
    """

    enabled: bool = Field(
        default=True,
        description=(
            'Kill switch for the in-place update_memory tool. When false EVERY '
            'caller is denied regardless of agent_id, with error_type '
            'Mem0UpdateToolDisabled — the single knob an operator flips to stop an '
            'in-flight rewrite incident without a restart. Green-tier '
            'hot-reloadable via reload_config.'
        ),
    )
    content_amend_allowed_agent_prefixes: list[str] = Field(
        default_factory=lambda: ['recon-stage-', 'curator-'],
        description=(
            'agent_id prefixes authorized to AMEND CONTENT in place. Narrow by '
            'design, because a content amend is a silent history-rewrite '
            'primitive. recon-stage- (the same literal prefix add_system_record '
            'gates on) admits every reconciliation stage agent; curator- is the '
            'dedicated prefix an interactive memory-consolidation sitting opts '
            'into while executing skills/curate-fused-memories (esc-3524-1 '
            'ruling (b), 2026-08-11; made an all-deployments schema default '
            'rather than a per-machine config.yaml override by ruling '
            '2026-08-12 — the skill does not work without it). Deliberately NOT '
            'the everyday claude-interactive, which would grant silent '
            'history-rewrite authority to every interactive session. NOTE: '
            'agent_id is SELF-REPORTED, so this is a misuse deterrent for '
            'cooperating callers, not cryptographic authorization. Deliberately '
            'a separate list from metadata_patch_allowed_agent_prefixes so the '
            'two bars move independently. Green-tier hot-reloadable via '
            'reload_config.'
        ),
    )
    metadata_patch_allowed_agent_prefixes: list[str] = Field(
        default_factory=lambda: ['recon-stage-', 'curator-', 'link-heal-'],
        description=(
            'agent_id prefixes authorized to PATCH METADATA in place. Ships as '
            'the content-amend list plus link-heal-, and is independently '
            'configurable, and that is the point: widening THIS list alone '
            'remains the supported way to admit a new interactive tagging flow '
            'without granting content-amend authority. A mistagged patch is '
            'cheap to notice and cheap to correct; a runaway silent content '
            'rewrite is not. curator- deliberately holds BOTH arms, not only '
            'this one: gate 3200 ratified retain-and-tag, whose folded entries '
            'are retained as topic-stamped peers via a metadata-only patch — '
            'content_amend alone would be the destructive half without the '
            'preserving half. link-heal- admits the link-heal executor\'s '
            'metadata-only heals (fused-memory/scripts/link_heal.py, agent_id '
            'link-heal-<run8>; plans/write-triage-link-healing-prd.md H1, task '
            '6181) and the window backfill of the triage-contest marker '
            '(fused-memory/scripts/mark_window_triage_contests.py, task 6840, '
            'same agent_id shape); task 6431 made it a schema default on this arm only, '
            'mirroring curator-\'s 2026-08-12 ruling, so no config.yaml '
            'override is needed on any deployment. Green-tier hot-reloadable '
            'via reload_config.'
        ),
    )
    agent_prefix_sanctioned_use: dict[str, str] = Field(
        default_factory=lambda: {
            'recon-stage-': (
                'the reconciliation stage agents, which run automatically as '
                'agent_id recon-stage-<stage>; no interactive or task-dispatched '
                'session holds this role'
            ),
            'curator-': (
                'an interactive memory-consolidation curation sitting executing '
                'the procedure in skills/curate-fused-memories/SKILL.md, adopted '
                'as curator-<sitting-slug>; read that procedure before any write '
                'under this prefix'
            ),
            'link-heal-': (
                'the link-heal executor (fused-memory/scripts/link_heal.py), which '
                'writes metadata-only heals as agent_id link-heal-<run>, and the '
                'window backfill of the triage-contest marker '
                '(fused-memory/scripts/mark_window_triage_contests.py), which writes '
                'that marker under the same agent_id shape; no session adopts it '
                'by hand'
            ),
        },
        description=(
            'Maps each agent_id prefix to the role that prefix DECLARES. The '
            'Mem0UpdateNotAuthorized refusal renders it per prefix for the '
            'refusing arm\'s allowlist only; an allowlisted prefix with no entry '
            'renders as undocumented, telling the caller not to adopt it. '
            'Documenting a prefix here is part of the same act as widening '
            'either allowlist. An entry for an ungranted prefix is inert. A YAML '
            'value REPLACES this map wholesale, so restate every entry. agent_id '
            'is self-reported: this text makes the norm legible, not the gate '
            'enforceable. Green-tier hot-reloadable via reload_config as one '
            'atomic leaf.'
        ),
    )
    storm_threshold: int = Field(
        default=20,
        gt=0,
        description=(
            'CONTENT-AMEND calls from one agent_id within storm_window_seconds '
            'before an mem0_in_place_update_storm escalation fires (INV-4). '
            'Metadata-only calls do not count. This is an ALARM, not a rate '
            'limiter: crossing the threshold never rejects the write, since a '
            'hard block would risk a legitimate large consolidation cycle failing '
            'mid-run over its own success count. Green-tier hot-reloadable — read '
            'live on every call and passed into StormCounter.record(), which is '
            'what makes the leaf genuinely reloadable rather than restart-only in '
            'disguise (see shared/src/shared/storm_counter.py).'
        ),
    )
    storm_window_seconds: float = Field(
        default=3600.0,
        gt=0,
        description=(
            'Rolling window for storm_threshold. Half-open: an amend aged exactly '
            'this long is already out. Green-tier hot-reloadable on the same '
            'read-live-per-record() basis as storm_threshold.'
        ),
    )

    @field_validator('agent_prefix_sanctioned_use')
    @classmethod
    def _require_non_blank_sanctioned_uses(
        cls, value: dict[str, str],
    ) -> dict[str, str]:
        for prefix, use in value.items():
            if not prefix.strip():
                raise ValueError(
                    'mem0_update.agent_prefix_sanctioned_use has a blank prefix '
                    f'key {prefix!r}; every key must name an agent_id prefix'
                )
            if not use.strip():
                raise ValueError(
                    f'mem0_update.agent_prefix_sanctioned_use[{prefix!r}] is '
                    'blank; state the role the prefix declares, or remove the entry'
                )
        return value


class EntityMintConfig(BaseModel):
    """Authorization + storm knobs for the ensure_entity_node MCP tool (task 4932).

    Minting a Graphiti Entity node from MCP is a write-time-IDENTITY primitive:
    a mint that lands under a non-canonical name splits a referent instead of
    resolving it, and nothing sweeps orphan minted nodes. So the tool ships
    behind a narrow self-reported-agent allowlist and a kill switch, exactly as
    ``Mem0UpdateConfig`` gates the in-place update_memory tool.

    Deliberately a TOP-LEVEL section rather than nested under
    ReconciliationConfig or Mem0UpdateConfig. Recon Stage 1 and the curator are
    this gate's first sanctioned CALLERS, not its owners, and the subject matter
    is the graph's identity surface rather than mem0 in-place updates — nesting
    it under either would assume colocation implies subsystem ownership, the
    precise mistake ReconciliationConfig's own ownership note warns against.

    Declared on FusedMemoryConfig as a BARE (non-Optional) submodel so
    config/reload.py's `_iter_leaves` descends into per-leaf paths. An
    `X | None` submodel is compared whole and lands as a single
    restart_required entry (esc-2718-1), which would cost every leaf here its
    green-tier hot-reload — including the kill switch, and a restart-only kill
    switch is no kill switch.
    """

    enabled: bool = Field(
        default=True,
        description=(
            'Kill switch for the ensure_entity_node MCP tool. When false EVERY '
            'caller is denied regardless of agent_id, with error_type '
            'EntityMintToolDisabled — the single knob an operator flips to stop '
            'a runaway minter without a restart. Defaults ON, mirroring '
            'Mem0UpdateConfig.enabled: the narrow prefix allowlist below is the '
            'real bar, and this tool is strictly MORE careful than '
            'merge_entities, delete_entity(force=True), rename_entity, '
            'set_entity_summary and reassign_edge — all already on the MCP '
            'surface with no allowlist at all. Green-tier '
            'hot-reloadable via reload_config: it is read live on every tool '
            'call by server/entity_mint_authz.py::resolve_entity_mint_enabled, '
            'so flipping it denies the very NEXT call with no restart.'
        ),
    )
    allowed_agent_prefixes: list[str] = Field(
        default_factory=lambda: ['recon-stage-', 'curator-'],
        description=(
            'agent_id prefixes authorized to MINT an Entity node. Narrow by '
            'design: an unbounded minter turns the identity graph into a junk '
            'store, and nothing sweeps orphan minted nodes. recon-stage- (the '
            'same literal prefix add_system_record and the mem0_update bars gate '
            'on) admits every reconciliation stage agent; curator- admits the '
            'interactive memory-consolidation sitting, which is the flow that '
            'discovers a dangling referent and needs the node it points at. '
            'Deliberately NOT the everyday claude-interactive. NOTE: agent_id is '
            'SELF-REPORTED, so this is a misuse deterrent for cooperating '
            'callers, NOT a security boundary — a caller that wants to bypass it '
            'need only claim a different agent_id. Green-tier hot-reloadable via '
            'reload_config; read live per call by '
            'server/entity_mint_authz.py::resolve_entity_mint_allowed_prefixes.'
        ),
    )
    storm_threshold: int = Field(
        default=10,
        gt=0,
        description=(
            'MINT calls from one agent_id within storm_window_seconds before an '
            'entity_mint_storm escalation fires (INV-4). Resolves (the '
            'idempotent re-call this primitive is designed to make cheap) and '
            'refusals do NOT count, or a runaway minter would drown in ordinary '
            'traffic. This is an ALARM, not a rate limiter: crossing the '
            'threshold never rejects the mint — the node it is complaining about '
            'has already landed. Green-tier hot-reloadable — read live on every '
            'call and passed into StormCounter.record(), which is what makes the '
            'leaf genuinely reloadable rather than restart-only in disguise (see '
            'shared/src/shared/storm_counter.py).'
        ),
    )
    storm_window_seconds: float = Field(
        default=3600.0,
        gt=0,
        description=(
            'Rolling window for storm_threshold. Half-open: a mint aged exactly '
            'this long is already out. Green-tier hot-reloadable on the same '
            'read-live-per-record() basis as storm_threshold.'
        ),
    )


class IdentityLockConfig(BaseModel):
    """The bound on waits for GraphitiBackend.identity_lock (task 9194).

    Declared on FusedMemoryConfig as a BARE submodel so config/reload.py's
    ``_iter_leaves`` reaches the leaf and it stays green tier (esc-2718-1).
    """

    acquire_timeout_seconds: float = Field(
        default=5.0,
        gt=0,
        description=(
            'Bound on every MCP and reconciliation identity mutator\'s wait for '
            'backends/graphiti_client.py::GraphitiBackend.identity_lock: '
            'merge_entities, rename_entity, delete_entity, reassign_edge, '
            'ensure_entity_node and the maintenance/cross_graph_move.py moves. '
            'The durable-queue worker is the one unbounded holder, across a full '
            'LLM extraction, so an unbounded wait here could block an MCP request '
            'for tens of seconds. On expiry the call refuses with IdentityLockBusy '
            'naming the group and touches nothing. Green-tier hot-reloadable: '
            'read live per call and passed as identity_lock\'s timeout argument.'
        ),
    )


def _default_consolidation_category_weights() -> dict[str, float]:
    """Ranking weights for the three Mem0-primary categories (PRD §12 Q1).

    ``models/enums.py::MEM0_PRIMARY`` is exactly these three, and the ranking
    only ever scores Mem0 rows, so the Graphiti-primary categories carry no
    weight here rather than a zero — an absent key means "not a candidate",
    which is a different fact from "a candidate worth nothing".
    """
    return {
        'procedural_knowledge': 1.0,
        'preferences_and_norms': 1.0,
        'observations_and_summaries': 0.7,
    }


class ConsolidationAutoConfig(BaseModel):
    """Deterministic auto-consolidation of Mem0 near-duplicate clusters (task 5237).

    Decided by ``plans/memory-auto-consolidation-prd.md`` §7. Auto-consolidation
    writes to the corpus with no human in the loop, so it ships OFF behind a
    kill switch and a per-project staging list rather than open.

    Deliberately a TOP-LEVEL section rather than nested under
    ReconciliationConfig, for the reason that model's own ownership note gives:
    recon Stage 1 is this machinery's first sanctioned CALLER, not its owner.
    The proposal tool, the executor and the provenance bar all live on the
    server side, so nesting here would assume colocation implies subsystem
    ownership. Same call the ``Mem0UpdateConfig`` and ``EntityMintConfig``
    sections above made.

    Declared on FusedMemoryConfig as a BARE (non-Optional) submodel so
    config/reload.py's ``_iter_leaves`` descends into per-leaf paths. An
    ``X | None`` submodel is compared whole and lands as a single
    restart_required entry (esc-2718-1), which would cost EVERY leaf here its
    green tier — including ``enabled``, and a restart-only kill switch is no
    kill switch.

    PRD D5: there is deliberately no ``canonical_max_chars`` leaf. The one
    canonical shape this machinery writes comes from
    ``reconciliation/consolidation_auto.py::build_auto_canonical``, whose
    maximum is 464 characters with every input at its own cap (claim 200, slug
    100, N 20, a 36-char uuid run id) — a runtime cap would be unreachable dead
    code, and dead code that looks like a safety bound is worse than none. The
    bound is a unit-test assertion in tests/test_consolidation_auto.py instead.
    """

    enabled: bool = Field(
        default=False,
        description=(
            'Kill switch for deterministic auto-consolidation. When false NO '
            'cluster is auto-executed regardless of enabled_projects — the '
            'single knob an operator flips to stop a mis-consolidating cycle '
            'without a restart. Ships OFF, unlike the mem0_update and '
            'entity_mint kill switches which ship ON: those two gate a TOOL '
            'behind a narrow self-reported-agent allowlist that is the real '
            'bar, whereas this machinery writes on its own initiative with no '
            'caller-side bar at all, so the switch IS the bar until PRD §11 '
            "supervised dry-run cycle has been read by a human. Green-tier "
            'hot-reloadable via reload_config.'
        ),
    )
    enabled_projects: list[str] = Field(
        default_factory=list,
        description=(
            'project_ids auto-consolidation may execute in. Empty means none, '
            'so an operator stages one project at a time rather than flipping '
            'the whole fleet (PRD D13; precedent summary_rebuild.projects and '
            'reconciliation.backlog_hard_limit_overrides). Read together with '
            'enabled: BOTH must admit the project. Reloads ATOMICALLY — the '
            'list is replaced wholesale, never merged. Green-tier '
            'hot-reloadable via reload_config.'
        ),
    )
    predicate_version: str = Field(
        default='1',
        description=(
            'Stamped onto every AutoVerdict and onto the provenance of every '
            'auto-executed consolidation, so a corpus audit can tell which '
            'rule set admitted a cluster. Bump it whenever the predicate rungs '
            'in reconciliation/consolidation_auto.py change meaning; a verdict '
            'tagged with the OLD version is then visibly not a claim about the '
            'current rules. A string rather than an int because it is an '
            'opaque label, never arithmetic. Green-tier hot-reloadable, and '
            'read live per verdict so a reload retags subsequent verdicts.'
        ),
    )
    member_min: int = Field(
        default=2,
        ge=1,
        description=(
            'Fewest members a proposal may name. Below two there is no '
            'duplication to consolidate, so a one-member proposal is a '
            'mis-clustered singleton rather than a cheap win. Enforced at the '
            'emit boundary by server/consolidation.py::validate_consolidate_args '
            'proposal arm, which is where the LLM can still fix its own shape '
            'in-turn. Green-tier hot-reloadable.'
        ),
    )
    member_max: int = Field(
        default=20,
        ge=1,
        description=(
            'Most members a proposal may name. A cluster this large is more '
            'likely a topic drifting than a duplicate set, and it is the point '
            'where a human sitting reads better than an automatic write. Must '
            'be >= member_min (enforced below). Green-tier hot-reloadable.'
        ),
    )
    claim_max_chars: int = Field(
        default=200,
        gt=0,
        description=(
            'Cap on the LLM-supplied claim, which becomes the FIRST PARAGRAPH '
            'of the canonical verbatim. A claim is one assertion, not a '
            'summary: PRD §2 measured that a template canonical whose claim '
            'leads the body retrieves within 0.015 cosine of a hand-written '
            'one, and that property rests on the claim being short and '
            'leading. The bound is INCLUSIVE — a claim of exactly this length '
            'is accepted. Green-tier hot-reloadable.'
        ),
    )
    max_auto_per_cycle: int = Field(
        default=3,
        ge=0,
        description=(
            'Most clusters auto-executed in one reconciliation cycle. Bounds '
            'the blast radius of a mis-calibrated predicate to three records '
            'per cycle rather than a corpus-wide sweep. 0 is a LEGAL value and '
            'the narrow off switch: it stops execution while leaving the rest '
            'of the pipeline proposing and observing, which is exactly PRD §11 '
            "supervised dry-run posture. Green-tier hot-reloadable."
        ),
    )
    backlog_multiplier: int = Field(
        default=5,
        ge=1,
        description=(
            'Proposals above max_adjudications_per_cycle x this trip the '
            'backlog regime: the cycle adjudicates and executes nothing and '
            'emits ONE aggregate escalation, so a flooding proposer costs one '
            'human-visible record per cycle rather than one per cluster. '
            'Applied by '
            'reconciliation/consolidation_flood_control.py::rank_and_cap. '
            'Green-tier hot-reloadable.'
        ),
    )
    canonical_absent_bonus: float = Field(
        default=2.0,
        ge=1.0,
        description=(
            'Ranking multiplier applied by '
            'reconciliation/consolidation_flood_control.py::rank_and_cap to a '
            'cluster whose topic has no canonical yet, so an unconsolidated '
            'cluster outranks a regrowth of one already consolidated. Ordering '
            'only: it can never raise how much a cycle executes, the per-cycle '
            'caps do that. At least 1.0, because a value below 1 would penalise '
            'exactly the clusters it exists to favour. Green-tier '
            'hot-reloadable.'
        ),
    )
    refusal_streak_threshold: int = Field(
        default=5,
        ge=1,
        description=(
            'Consecutive refusals of the SAME topic before the machinery stops '
            're-proposing it and hands it to a human. A predicate that refuses '
            'a cluster for a reason no LLM re-emission can fix will otherwise '
            'refuse it every cycle forever, which is cost with no information. '
            'Green-tier hot-reloadable.'
        ),
    )
    slug_collision_jaccard: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description=(
            'Token-Jaccard at or above which a proposed topic slug is treated '
            'as colliding with an EXISTING canonical slug, refusing the '
            'proposal rather than minting a near-twin topic that splits one '
            'referent across two canonicals. Compared with >= (the fail-closed '
            'reading of "above a threshold"), over hyphen-split slug tokens. A '
            'slug EQUAL to the proposal topic is skipped rather than scored — '
            'the topic already owns a canonical on every re-emission and self-'
            'Jaccard is 1.0. Shipped at 0.6 as a starting point to be '
            'calibrated during the supervised cycle (PRD §12 Q2), which is why '
            'it must be read live rather than captured. Green-tier '
            'hot-reloadable.'
        ),
    )
    proposal_ttl_hours: int = Field(
        default=168,
        gt=0,
        description=(
            'How long a ledger proposal stays executable before it must be '
            're-derived. The corpus moves under an aged proposal — members get '
            'corrected, a canonical appears — so executing a week-old row on '
            'its original facts would write against a world that no longer '
            'exists. One week by default: long enough to survive a quiet '
            'weekend, short enough that a stale row is re-checked. Green-tier '
            'hot-reloadable.'
        ),
    )
    category_weights: dict[str, float] = Field(
        default_factory=_default_consolidation_category_weights,
        description=(
            'Per-category ranking weights over the three Mem0-primary '
            'categories (PRD §12 Q1). observations_and_summaries is '
            'down-weighted to 0.7 because that corpus is session-recap noise '
            'far more often than it is a reusable norm, so a duplicate cluster '
            'there is worth less to consolidate than one in '
            'procedural_knowledge. An absent category is not a candidate — '
            'which is a different fact from a zero weight, and why the '
            'Graphiti-primary categories are absent rather than zeroed. '
            'Reloads ATOMICALLY — the map is replaced wholesale, never merged, '
            'so a half-applied ranking map can never gate a cycle. Green-tier '
            'hot-reloadable.'
        ),
    )
    max_adjudications_per_cycle: int = Field(
        default=6,
        ge=0,
        description=(
            'The ranked slice and the cap on adjudicator calls per cycle, read '
            "by task γ's executor. 0 makes no call. Green-tier hot-reloadable. "
            'plans/consolidation-adjudicator-prd.md K4, K7.'
        ),
    )
    adjudicator_model: str = Field(
        default='gpt-6.1-sol',
        min_length=1,
        description=(
            'OpenAI model the consolidation adjudicator calls; part of its '
            'identity, so a change recalibrates. Read by '
            'reconciliation/consolidation_adjudicator.py. Green-tier '
            'hot-reloadable. plans/consolidation-adjudicator-prd.md K3, K7.'
        ),
    )
    adjudicator_reasoning_effort: ReasoningEffort | None = Field(
        default='low',
        description=(
            "The adjudicator model's reasoning effort, or null for a "
            'non-reasoning model; part of its identity. Read by '
            'reconciliation/consolidation_adjudicator.py. Green-tier '
            'hot-reloadable. plans/consolidation-adjudicator-prd.md K3, K7.'
        ),
    )
    adjudicator_timeout_seconds: float = Field(
        default=60,
        gt=0,
        description=(
            'Per-call timeout of the adjudicator; deliberately outside its '
            'identity. Read by reconciliation/consolidation_adjudicator.py. '
            'Green-tier hot-reloadable. plans/consolidation-adjudicator-prd.md '
            'K3, K7, §12 Q3.'
        ),
    )
    adjudicator_field_chars: int = Field(
        default=4000,
        gt=0,
        description=(
            "Characters of each member's text the adjudicator is shown; part "
            'of its identity. Read by reconciliation/consolidation_adjudicator.py. '
            'Green-tier hot-reloadable. plans/consolidation-adjudicator-prd.md K3, K7.'
        ),
    )
    adjudicator_member_max: int = Field(
        default=8,
        ge=1,
        description=(
            'Most members a proposal may carry to the adjudicator, the largest '
            'cluster the eval set measures; at least member_min (enforced '
            'below) and part of the identity. Read by the adjudicator, '
            'reconciliation/consolidation_adjudicator_calibration.py and task '
            "γ's executor. Green-tier hot-reloadable. "
            'plans/consolidation-adjudicator-prd.md K1, K7.'
        ),
    )
    outcome_retention_days: int = Field(
        default=90,
        gt=0,
        description=(
            "Days a non-executed proposal outcome is kept, read by task γ's "
            'executor. Green-tier hot-reloadable. '
            'plans/consolidation-adjudicator-prd.md K6, K7.'
        ),
    )
    memo_days: int = Field(
        default=30,
        gt=0,
        description=(
            'Days an original decision is reused for the same members, read by '
            "task γ's executor. Green-tier hot-reloadable. "
            'plans/consolidation-adjudicator-prd.md K4, K7.'
        ),
    )

    @model_validator(mode='after')
    def _adjudicator_member_max_admits_member_min(self):
        """Reject an adjudicator size bound no proposal could ever satisfy."""
        if self.member_min > self.adjudicator_member_max:
            raise ValueError(
                f'consolidation_auto.member_min ({self.member_min}) must be <= '
                f'adjudicator_member_max ({self.adjudicator_member_max}); an '
                'inverted range refuses every proposal before the adjudicator.',
            )
        return self

    @model_validator(mode='after')
    def _member_range_is_coherent(self):
        """Reject a member range no proposal could ever satisfy.

        With ``member_min > member_max`` every proposal refuses on member
        count, and no LLM re-emission can fix it — the machinery would look
        like a systematically-refusing predicate rather than a config typo.
        Loud at load/reload rather than silently inert (no-silent-fail-soft).
        """
        if self.member_min > self.member_max:
            raise ValueError(
                f'consolidation_auto.member_min ({self.member_min}) must be <= '
                f'member_max ({self.member_max}); an inverted range refuses '
                'every proposal on member count with no value that could satisfy it.',
            )
        return self


class LinkHealConfig(BaseModel):
    """Caps, storm escapes, adjudicator knobs and the scheduled sweep for link
    healing (tasks 6181, 6184, 7159, 6188).

    Contract: ``plans/write-triage-link-healing-prd.md`` H1, "Caps and storm
    escapes", and H2, the link adjudicator. The consumers are
    ``fused-memory/scripts/link_heal.py`` and
    ``fused-memory/scripts/eval_link_adjudicator.py``, both of which load config
    afresh at each run start; the server holds no copy, so every leaf is
    green-tier.
    """

    max_actions_per_run: int = Field(
        default=25,
        ge=0,
        description=(
            'Most write attempts one unattended run may make, oldest-planned '
            'first; the rest stay pending as skipped_cap. 0 applies nothing '
            'unattended. PRD H1.'
        ),
    )
    backlog_multiplier: int = Field(
        default=5,
        ge=1,
        description=(
            'An unattended writing run escalates once under link-heal-backlog '
            'when pending actions exceed max_actions_per_run times this. PRD H1.'
        ),
    )
    write_failure_streak: int = Field(
        default=3,
        ge=1,
        description=(
            'Consecutive failed actions that stop a run with a non-zero exit '
            'and escalate under link-heal-write-failure. PRD H1.'
        ),
    )
    adjudicator_model: str = Field(
        default='opus',
        min_length=1,
        description=(
            'Claude CLI model alias for the link adjudicator; the δm/Γ_A '
            'selection re-bases it. PRD H2.'
        ),
    )
    shard_size: int = Field(
        default=40,
        ge=1,
        description='Pairs per adjudicator CLI call. PRD H2.',
    )
    field_chars: int = Field(
        default=4000,
        ge=1,
        description=(
            "Cap per text, with the rater brief's truncation marker; the cap "
            'the 359 hand-link ratings used. PRD H2.'
        ),
    )
    misfile_share_ceiling: float = Field(
        default=0.25,
        ge=0,
        le=1,
        description=(
            'A run whose adjudicated misfile share exceeds this writes nothing '
            'and escalates under link-heal-misfile-share. PRD H2.'
        ),
    )
    corrects_share_ceiling: float = Field(
        default=0.60,
        ge=0,
        le=1,
        description=(
            'A run whose adjudicated CORRECTS share exceeds this writes nothing '
            'and escalates under link-heal-corrects-share. PRD H2.'
        ),
    )
    shard_failure_streak: int = Field(
        default=3,
        ge=1,
        description=(
            'Consecutive failed adjudicator shards that stop adjudicating. A plan run '
            'records the storm as would_escape under link-heal-adjudicator and files '
            'nothing; a writing run that adjudicates files it. PRD H1, H2.'
        ),
    )
    projects: list[str] = Field(
        default_factory=list,
        description=(
            'The projects one scheduled sweep covers, in one run, so a parent in '
            'another listed project is told apart from a deleted one. Read by '
            'maintenance/link_heal_sweep.py at each run start. Task 7159.'
        ),
    )
    writes: bool = Field(
        default=False,
        description=(
            'Whether a scheduled sweep may apply its heals. A writing sweep also '
            'needs a passing calibration for the exact adjudicator model and '
            'prompt; false records and reports only. Read by '
            'maintenance/link_heal_sweep.py at each run start. Task 7159.'
        ),
    )
    sweep_actions: list[str] = Field(
        default_factory=lambda: ['detach', 'relabel'],
        description=(
            'The heal actions a scheduled sweep may stage; every other heal is '
            'recorded as not_enabled. Strings, parsed as heal actions by '
            'maintenance/link_heal_sweep.py at each run start. Task 7159.'
        ),
    )
    sweep_window_hours: int = Field(
        default=24,
        ge=1,
        description=(
            'How far back the first scheduled sweep looks for newly created '
            'children; later sweeps start where the last complete one ended. '
            'Read by maintenance/link_heal_sweep.py at each run start. Task 7159.'
        ),
    )
    max_adjudications_per_run: int = Field(
        default=200,
        ge=1,
        description=(
            'The most pairs one scheduled sweep run asks the link adjudicator '
            'about. Verdicts already ledgered at the current texts are reused '
            'and do not count. The rest are recorded unexamined, the run is '
            'partial and holds the sweep window, so a later sweep asks them. '
            'Read by maintenance/link_heal_sweep.py at each run start. PRD ε, '
            'task 6188.'
        ),
    )
    calibration_kappa_margin: float = Field(
        default=0.10,
        ge=0,
        le=1,
        description=(
            "How far below the raters' own kappa the adjudicator's kappa may fall, "
            'per binary, pooled and per gated project, and still pass. Read by '
            'maintenance/link_heal_calibration.py at each run start. Task 7159.'
        ),
    )
    calibration_min_project_items: int = Field(
        default=60,
        ge=1,
        description=(
            'Rated pairs a project needs before calibration gates on its own '
            'kappa; smaller projects are reported, not gated. Read by '
            'maintenance/link_heal_calibration.py at each run start. Task 7159.'
        ),
    )


class OverreachGuardConfig(BaseModel):
    """The ruling-overreach guard's Stage S shadow (design.md §6.1, task 6137)."""

    shadow_enabled: bool = Field(
        default=True,
        description=(
            'Kill switch for the record-only overreach shadow judge. Read live per '
            'job by services/overreach_shadow.py, so a hot reload takes effect on '
            'the next decisions_and_rationale write.'
        ),
    )
    judge_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        description=(
            'Bound on one shadow judge call; a slower call is recorded as failed. '
            'Read live per job by services/overreach_shadow.py.'
        ),
    )


class FusedMemoryConfig(BaseSettings):
    """Fused Memory configuration with YAML and environment support."""

    server: ServerConfig = Field(default_factory=ServerConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    graphiti: GraphitiBackendConfig = Field(default_factory=GraphitiBackendConfig)
    mem0: Mem0BackendConfig = Field(default_factory=Mem0BackendConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    plan_route: PlanRouteConfig = Field(default_factory=PlanRouteConfig)
    queue: QueueConfig = Field(default_factory=QueueConfig)
    # Bare submodel for the same per-leaf-reload reason as write_triage below —
    # here it buys the INVERSE disposition: reload.py descends into it and
    # reports every leaf restart_required, which is the honest answer for a
    # startup-only prune. Nullability would bucket the whole section as one
    # atomic leaf instead.
    write_journal: WriteJournalConfig = Field(default_factory=WriteJournalConfig)
    write_journal_growth_alarm: WriteJournalGrowthAlarmConfig = Field(
        default_factory=WriteJournalGrowthAlarmConfig
    )
    taskmaster: TaskmasterConfig | None = Field(default=None)
    task_metadata: TaskMetadataConfig = Field(default_factory=TaskMetadataConfig)
    followup_hold: FollowupHoldConfig = Field(default_factory=FollowupHoldConfig)
    memory_metadata: MemoryMetadataConfig = Field(default_factory=MemoryMetadataConfig)
    task_status: TaskStatusConfig = Field(default_factory=TaskStatusConfig)
    reconciliation: ReconciliationConfig = Field(default_factory=ReconciliationConfig)
    # Bare (non-Optional) submodel on purpose — see WriteTriageConfig's docstring:
    # reload.py descends only into required submodels, so nullability here would
    # cost the section its per-leaf hot-reload.
    write_triage: WriteTriageConfig = Field(default_factory=WriteTriageConfig)
    # Top-level, NOT inside write_triage: calibrate_write_triage.py's pooled
    # writer owns that block's span, so a nested key would be re-emitted among
    # the hand-set knobs or dropped by a reify --write-config.
    write_triage_project_calibrations: dict[str, WriteTriageProjectCalibration] = Field(
        default_factory=dict,
        description=(
            'Per-project ANN cutoffs keyed by project_id. Written by '
            'scripts/calibrate_write_triage.py --write-project-config. A project '
            'ABSENT from this map has no project calibration; absence is the only '
            'spelling of that. Read by scripts/audit_duplicate_memories.py '
            'resolve_ann_threshold for the run\'s --project-id, ahead of '
            'write_triage.t_high_by_category. Green-tier hot-reloadable as ONE '
            'atomic leaf.'
        ),
    )
    # Bare submodel for the same per-leaf-reload reason as write_triage above.
    mem0_update: Mem0UpdateConfig = Field(default_factory=Mem0UpdateConfig)
    # Bare submodel for the same per-leaf-reload reason as write_triage above;
    # shadow_enabled is a kill switch, and a restart-only kill switch is none.
    overreach_guard: OverreachGuardConfig = Field(default_factory=OverreachGuardConfig)
    # Bare submodel for the same per-leaf-reload reason as write_triage above.
    # Here nullability would additionally cost the KILL SWITCH its green tier,
    # and a restart-only kill switch is no kill switch.
    entity_mint: EntityMintConfig = Field(default_factory=EntityMintConfig)
    # Bare submodel for the same per-leaf-reload reason as write_triage above.
    identity_lock: IdentityLockConfig = Field(default_factory=IdentityLockConfig)
    # Bare submodel for the same per-leaf-reload reason as write_triage above,
    # and for the same kill-switch reason as entity_mint: `enabled` and
    # `enabled_projects` are the PRD §11 rollout levers, so both must stay
    # green-tier.
    consolidation_auto: ConsolidationAutoConfig = Field(
        default_factory=ConsolidationAutoConfig,
    )
    # Bare submodel for the same per-leaf-reload reason as write_triage above.
    link_heal: LinkHealConfig = Field(default_factory=LinkHealConfig)
    curator: CuratorConfig = Field(default_factory=CuratorConfig)
    summary_rebuild: SummaryRebuildConfig = Field(default_factory=SummaryRebuildConfig)
    path_scope_adjudicator: PathScopeAdjudicatorConfig = Field(
        default_factory=PathScopeAdjudicatorConfig,
    )
    # Curator's usage-gate pool; independent from ``reconciliation.usage_cap``
    # because each UsageGate instance tracks cap state per-process / per-loop.
    usage_cap: UsageCapConfig | None = Field(default_factory=_default_curator_usage_cap)
    config_overlay: ConfigOverlayProvenance | None = Field(
        default=None,
        description=(
            'Provenance of the config overlay merged over the base file, or None '
            'when no overlay is active. Set by the loader only: a config file or '
            'environment variable setting it is refused. See fused_memory/config/overlay.py.'
        ),
    )

    @model_validator(mode='after')
    def _validate_socket_timeout_outlasts_backend_budgets(self) -> 'FusedMemoryConfig':
        socket_timeout = self.graphiti.falkordb.socket_timeout_seconds
        widest_budget = max(
            self.queue.backend_read_timeout_seconds,
            self.queue.backend_write_timeout_seconds,
        )
        if socket_timeout <= widest_budget:
            raise ValueError(
                f'graphiti.falkordb.socket_timeout_seconds ({socket_timeout}) must exceed '
                f'queue.backend_read_timeout_seconds '
                f'({self.queue.backend_read_timeout_seconds}) and '
                f'queue.backend_write_timeout_seconds '
                f'({self.queue.backend_write_timeout_seconds}): otherwise a slow Cypher '
                'call fails on a socket error instead of its named budget.'
            )
        return self

    @model_validator(mode='after')
    def _validate_embedder_attempts_fit_write_budget(self) -> 'FusedMemoryConfig':
        self.embedder.request_attempts.check_fits_within(
            self.queue.backend_write_timeout_seconds,
            owner='embedder.request_attempts',
            budget_name='queue.backend_write_timeout_seconds',
        )
        return self

    model_config = SettingsConfigDict(
        env_prefix='',
        env_nested_delimiter='__',
        case_sensitive=False,
        extra='ignore',
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        config_path = Path(os.environ.get('CONFIG_PATH', DEFAULT_CONFIG_PATH))
        yaml_settings = YamlSettingsSource(settings_cls, config_path)
        return (
            init_settings,
            _ProvenanceRefusingSource(
                env_settings, f'the environment ({PROVENANCE_FIELD.upper()}*)',
            ),
            yaml_settings,
            _ProvenanceRefusingSource(dotenv_settings, 'the dotenv file'),
        )
