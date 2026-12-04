"""Versioned cross-process TaskMetadata schema — the single parser for task metadata.

``shared.task_metadata`` is the one schema shared by the fused-memory backend
(writer/validator) and the orchestrator (reader/writer) for the ``metadata``
JSON blob carried on every task.  It replaces eight independent ad-hoc parsers
that had drifted out of lockstep (see ``plans/task-metadata-schema-prd.md``).

Only the model classes and :func:`parse_metadata` below are public; the
module is accessed as a submodule (``shared.task_metadata.X``) and is
deliberately **not** re-exported from ``shared/__init__.py`` (see the PRD's
resolved design decisions — this keeps ``shared/tests/test_public_api.py``'s
strict ``__all__`` union assertion untouched).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import Any, ClassVar, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from shared.cancel_dispositions import CancelDispositionEntry
from shared.declared_scope import DECLARED_SCOPE_METADATA_KEY, DeclaredScope
from shared.early_start_mark import EARLY_START_METADATA_KEY, EarlyStartMark
from shared.filing_origin import FILED_FROM_PROJECT_KEY
from shared.followup_hold_records import (
    FINDING_SET_HOLD_METADATA_KEY,
    FOLLOWUP_HOLD_METADATA_KEY,
    FOLLOWUP_HOLDER_METADATA_KEY,
    FindingSetHold,
    FollowupHold,
    FollowupHolder,
)
from shared.pure_gate_provenance import PURE_GATE_FROM_KEY
from shared.strand_conversion import STRAND_CONVERTED_METADATA_KEY, StrandConverted
from shared.task_deferral import DeferralRecord

__all__ = [
    'GATE_EPISODE_STAMP_KEYS',
    'GATE_ESCALATED_AT_KEY',
    'GATE_ESCALATED_PRECONDITIONS_KEY',
    'HUMAN_CURATOR_ADJUDICATED_AT_KEY',
    'HUMAN_CURATOR_GATE_KEY',
    'KNOWN_ROLE_NAMES',
    'RECHECK_SECS_MIN',
    'TASK_METADATA_CAPABILITIES',
    'TRIGGER_CHAIN_KEY',
    'BeforeDone',
    'DoneProvenance',
    'ExternalDep',
    'MemoryHints',
    'MergeRetryPending',
    'Milestone',
    'Recurrence',
    'RetryLedger',
    'RoutingDecisionMirror',
    'RoutingState',
    'SchemaWarning',
    'SubmodelCardinality',
    'TaskMetadata',
    'TriggerChain',
    'TriggerChainRole',
    'TriggerChainSkill',
    'apply_migrations',
    'is_known_metadata_key',
    'parse_metadata',
    'recheck_secs_milestone_conflict',
    'register_metadata_submodel',
    'registered_metadata_submodel',
    'script_root_kind_conflict',
    'validate_model_overrides',
]


# The shared mirror of the orchestrator's dispatchable role names (PRD
# adaptive-model-routing task ζ, decision 9). fused-memory cannot import
# orchestrator (layering: shared is the base package both depend on), but
# the fused-memory submit_task/update_task guard must still shape-validate
# metadata.model_overrides role-name keys — so this frozenset is the single
# hand-maintained authority both sides read. It is a superset of
# orchestrator.agents.roles.ROLES (full dispatch role_name keys, e.g.
# 'reviewer_comprehensive'), of the dispatch identities outside ROLES (today
# orchestrator/src/orchestrator/agents/resettled_adjudicator.py::RESETTLED_ADJUDICATOR)
# and of config.ModelsConfig's collapsed keys (e.g. 'reviewer'), so every
# actually-dispatchable role is always pinnable.
# orchestrator/tests carries a drift-guard test asserting
# set(ROLES) <= KNOWN_ROLE_NAMES (and set(ModelsConfig.model_fields) <=
# KNOWN_ROLE_NAMES) so this mirror can't silently diverge from either real
# authority.
#
# CAVEAT -- collapsed ModelsConfig-only keys are accepted-but-INERT as a
# model_overrides key: resolve_route's layer-1 metadata_override reader
# keys strictly on `inputs.role_name`, which is always the full dispatch
# identity from ROLES (e.g. 'reviewer_comprehensive'), never the collapsed
# config key ('reviewer', 'triage', 'module_tagger' — present here only
# because they are ModelsConfig fields). An override authored under one of
# those three collapsed keys passes this shape guard but will silently
# never match at resolve time. Authors pinning a model override MUST use
# the full role_name (see orchestrator.agents.roles.ROLES), not the
# collapsed config key.
KNOWN_ROLE_NAMES: frozenset[str] = frozenset(
    {
        'architect',
        'implementer',
        'debugger',
        'reviewer',
        'reviewer_comprehensive',
        'merger',
        'steward',
        'triage',
        'module_tagger',
        'deep_reviewer',
        'judge',
        'simple_task',
        'resettled_adjudicator',
    }
)


# The human-curator-gate marker (task 3341), read by
# TaskMetadata._deterministic_invariants below and blessed in
# _BLESSED_METADATA_KEYS. It is an ``extra='allow'`` metadata key, NOT a typed
# TaskMetadata field, and is deliberately kept that way (task 3369): a typed
# ``bool`` would COERCE the fail-closed string 'true' to True in pydantic's
# non-strict mode -- silently rewriting an author's value in the one direction
# that makes it look intentional, breaking I1 -- and a concrete default would
# add ``human_curator_gate: false`` noise to every task's model_dump(), the
# same objection already documented for merge_retry_pending.
#
# This is the key's SINGLE definition codebase-wide (exported via __all__):
# orchestrator.deterministic_runner — the only other module that acts on the
# key — imports it from here rather than restating the literal, so the write
# boundary's rejection and the runner's dispatch-time guard cannot drift apart.
HUMAN_CURATOR_GATE_KEY: str = 'human_curator_gate'

# The human-curator-gate contract's STAMP half (task 3341): the ISO-8601 stamp
# that proves a human actually performed the per-entry content review the
# marker above demands. Blessed in _BLESSED_METADATA_KEYS alongside the
# marker. No validator here reads it today (3369 only reads the marker), but
# it is still declared here as this key's SINGLE definition codebase-wide
# (task 3420) — orchestrator.deterministic_runner imports it rather than
# restating the literal, for the same drift reason as the marker above.
#
# A fork of either key is caught BEHAVIOURALLY, by tests that stamp/pass the
# BARE WIRE SPELLING and then drive real code: this package's parse_metadata
# blessed-key tests, and TestHumanCuratorGateAdjudicationGuard in
# orchestrator/tests/test_deterministic_runner.py.  Those bare literals are
# load-bearing, not sloppiness — do not "clean them up" into imports of these
# constants, which would rename the test in lockstep with a forked constant and
# delete the only detector.  An in-process `is`/`id()` check cannot substitute:
# CPython interns identifier-shaped literals, so it passes either way.
HUMAN_CURATOR_ADJUDICATED_AT_KEY: str = 'human_curator_adjudicated_at'

# The stamps of a deterministic task's OPEN gate episode
# (orchestrator/src/orchestrator/deterministic_runner.py). A pure gate, an
# act-then-ask deploy and a predicate all stamp gate_escalated_at when they
# file; a pure gate writes gate_escalated_preconditions in the same write
# (orchestrator/src/orchestrator/gate_preconditions.py). fused-memory removes
# both from any row on a terminal status crossing
# (fused-memory/src/fused_memory/middleware/gate_stamp_lifecycle.py, task 3638).
GATE_ESCALATED_AT_KEY: str = 'gate_escalated_at'
GATE_ESCALATED_PRECONDITIONS_KEY: str = 'gate_escalated_preconditions'
GATE_EPISODE_STAMP_KEYS: frozenset[str] = frozenset(
    {GATE_ESCALATED_AT_KEY, GATE_ESCALATED_PRECONDITIONS_KEY},
)


def validate_model_overrides(value: object) -> None:
    """Shape-validate a ``metadata.model_overrides`` value (PRD decision 9).

    SHAPE only: ``value`` must be a ``dict`` whose keys are all members of
    :data:`KNOWN_ROLE_NAMES` and whose values are all non-empty ``str``.
    Raises ``ValueError`` (never returns a falsy sentinel) describing the
    offending role/value on the first violation found.

    Deliberately does **not** validate model strings against any allowlist
    — that is the orchestrator resolver's fail-safe job at resolve time
    (an override naming a model outside ``routing.allowed_models`` is
    skipped and recorded in ``RoutingDecision.rejected``, never raised
    here). fused-memory, the sole caller of this shape check at the
    submit/update boundary, does not know the orchestrator's allowlist.
    """
    if not isinstance(value, dict):
        raise ValueError(
            f'model_overrides must be an object mapping role name to model, '
            f'got {type(value).__name__}'
        )
    for role, model in value.items():
        if role not in KNOWN_ROLE_NAMES:
            raise ValueError(
                f'model_overrides: unknown role {role!r}; valid roles are '
                f'{sorted(KNOWN_ROLE_NAMES)}'
            )
        if not isinstance(model, str) or not model:
            raise ValueError(
                f'model_overrides: value for role {role!r} must be a non-empty '
                f'string, got {model!r}'
            )


# The shortest re-arm interval a predicate may declare: a "not yet" verdict
# re-dispatches the gate no sooner than this (plans/completion-driven-triggers-prd.md C1).
RECHECK_SECS_MIN: int = 300


class BeforeDone(BaseModel):
    """``metadata.before_done`` — the deterministic-task pre-done action descriptor.

    Mirrors the structural checks in
    ``deterministic_task_guard._validate_before_done`` (fused-memory); the
    filesystem-level checks (path containment, executable bit) stay at the
    ``submit_task`` guard — this model enforces only the type/shape layer.
    With ``script_root='factory'`` the script resolves against
    ``shared.repo_paths.resolve_dark_factory_root()`` while cwd stays
    project_root. ``shared.before_done_paths`` resolves that path for both the
    submit guard and the orchestrator's deterministic runner; only the guard
    (``fused-memory/src/fused_memory/middleware/deterministic_task_guard.py::_validate_before_done``)
    checks the resolved file on disk — the runner joins the path and runs it.

    ``recheck_secs`` declares that the predicate may answer "not yet" (exit 75),
    and how far the runner then advances the dated ``milestone.at``. Its shape
    and its predicate-only rule live here; its dated-milestone rule is
    :func:`recheck_secs_milestone_conflict`, which :class:`TaskMetadata` applies.
    """

    model_config = ConfigDict(extra='allow')

    script: str = Field(min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    timeout_secs: int = Field(gt=0)
    target_unit: str | None = None
    kind: Literal['deploy', 'predicate'] = 'deploy'
    script_root: Literal['project', 'factory'] = 'project'
    # strict for the reason Recurrence.interval_secs gives: lax coercion would
    # read True as a one-second interval.
    recheck_secs: int | None = Field(default=None, ge=RECHECK_SECS_MIN, strict=True)

    @model_validator(mode='after')
    def _factory_script_root_requires_predicate(self) -> BeforeDone:
        conflict = script_root_kind_conflict(self.script_root, self.kind)
        if conflict is not None:
            raise ValueError(f'BeforeDone: {conflict}')
        return self

    @model_validator(mode='after')
    def _recheck_secs_requires_predicate(self) -> BeforeDone:
        if self.recheck_secs is not None and self.kind != 'predicate':
            raise ValueError(
                f"BeforeDone: recheck_secs requires kind='predicate' (got kind={self.kind!r}); "
                'only a predicate returns the exit-75 "not yet" verdict it re-arms on.'
            )
        return self


def script_root_kind_conflict(script_root: str, kind: str) -> str | None:
    """Why ``before_done`` may not pair *script_root* with *kind*; ``None`` when it may.

    The single statement of the predicate-only rule for factory-rooted scripts,
    called by ``BeforeDone`` and ``shared.before_done_paths.resolve_before_done_paths``
    (which the fused-memory submit guard and the runner both call).
    """
    if script_root == 'factory' and kind != 'predicate':
        return (
            f"script_root='factory' requires kind='predicate' (got kind={kind!r}); "
            'a deploy runs a script from its own project.'
        )
    return None


def recheck_secs_milestone_conflict(milestone: object) -> str | None:
    """Why *milestone* cannot carry a ``before_done.recheck_secs`` re-arm; ``None`` when it can.

    The single statement of the dated-milestone rule for re-arming predicates,
    called by :class:`TaskMetadata`, the fused-memory submit guard and
    ``orchestrator.predicate_recheck``. *milestone* is the stored value as
    found: a :class:`Milestone`, a raw mapping, ``None`` when absent, or junk.
    """
    found = _non_dated_milestone_finding(milestone)
    if found is None:
        return None
    return (
        f"before_done.recheck_secs requires a milestone with mode='dated' ({found}); "
        'a not-yet verdict re-arms the gate by advancing milestone.at, and a delayed '
        "milestone must not carry 'at' (its anchor is frozen once)."
    )


def _non_dated_milestone_finding(milestone: object) -> str | None:
    """What a stored milestone is when it is not dated; ``None`` when it is."""
    if milestone is None:
        return 'milestone is absent'
    if isinstance(milestone, Milestone):
        mode: object = milestone.mode
    elif isinstance(milestone, Mapping):
        mode = milestone.get('mode')
    else:
        return f'milestone is a {type(milestone).__name__}, not an object'
    return None if mode == 'dated' else f'got mode={mode!r}'


@dataclass(frozen=True)
class _KindRules:
    """What one ``done_provenance.kind`` demands and records.

    ``required`` and ``write_required`` pair a field with the remedy text a
    caller sees when it is missing; ``evidence`` names the kind-specific
    fields a done write records beyond ``kind``, ``commit`` and ``note``.
    ``exempt_from_declared_files_check`` marks a kind whose close vouches for
    something other than landed files, so a done write of it skips the
    declared ``metadata.files`` check with no commit (see
    :meth:`DoneProvenance.vouches_for_declared_files`).
    """

    required: tuple[tuple[str, str], ...] = ()
    write_required: tuple[tuple[str, str], ...] = ()
    evidence: tuple[str, ...] = ()
    exempt_from_declared_files_check: bool = False


_DONE_PROVENANCE_RULES: Mapping[str, _KindRules] = MappingProxyType(
    {
        'merged': _KindRules(
            required=(
                (
                    'commit',
                    '<sha-or-ref>, the merge commit on main; use kind="found_on_main" '
                    '(commit + note) when this branch did not supply the merge but the '
                    'work is already on main under a different commit',
                ),
            ),
        ),
        'found_on_main': _KindRules(
            required=(
                (
                    'commit',
                    '<sha-or-ref>, the impl-providing commit on main (ancestor-checked); '
                    'note alone is not accepted; use kind="merged" when this branch '
                    'supplied the merge',
                ),
                ('note', '<text> citing the impl-providing task or commit'),
            ),
        ),
        'operational-verified': _KindRules(
            required=(
                ('escalation_id', '<resolving escalation id>, recorded verbatim'),
                ('note', '<text> describing the operational action taken'),
            ),
            evidence=('escalation_id',),
        ),
        'deterministic-gate': _KindRules(
            write_required=(
                (
                    'escalation_id',
                    '<resolving gate escalation id>, recorded verbatim; '
                    'DeterministicRunner supplies it from the milestone_gate record, and '
                    'a hand-built blob must at minimum name the record it closes against',
                ),
            ),
            evidence=('escalation_id',),
            exempt_from_declared_files_check=True,
        ),
        'deterministic-deploy': _KindRules(evidence=('unit', 'pid', 'active_enter_timestamp')),
        'deterministic-deploy-scheduled': _KindRules(
            evidence=('unit', 'transient_unit', 'fire_delay_secs'),
        ),
        'deterministic-deploy-unverified': _KindRules(),
        'deterministic-milestone': _KindRules(),
    }
)

_WRITE_CHOKEPOINT = 'shared.task_metadata.DoneProvenance.write_chokepoint'


class DoneProvenance(BaseModel):
    """``metadata.done_provenance`` — the done-evidence contract, per kind.

    ``kind`` is the valid-kinds vocabulary (I2). ``_DONE_PROVENANCE_RULES`` is
    the single home of what each kind requires and which evidence fields a
    done write records for it; an import-time check keeps its keys equal to
    the ``kind`` Literal.

    A rule's ``write_required`` fields are enforced only by
    :meth:`parse_for_write`, the write chokepoint's entry point, so blobs that
    predate a tightening keep validating at read time: deterministic-gate
    blobs written before task 5241 carry no ``escalation_id``.

    A blank or whitespace-only string field reads as absent, so "commit is
    required" means the same thing at read time and at the write chokepoint.

    ``COMMIT_REQUIRED_KINDS`` also stands for "the ancestor-checked commit is
    the evidence that this task's work landed on main": the phantom-done skip
    in ``fused-memory/src/fused_memory/middleware/task_interceptor.py::TaskInterceptor._apply_status_transition``
    and ``fused-memory/src/fused_memory/middleware/task_interceptor.py::_check_reopen_freshness``
    read it that way. A kind that requires a commit meaning anything else must
    split that set first. :meth:`vouches_for_declared_files` is the whole
    phantom-done skip rule.

    ``stamped_at`` (task 3576) is the dedicated stamp-*write* timestamp
    (ISO-8601 UTC) for ``kind='found_on_main'``. It is written SERVER-SIDE
    by fused-memory's ``_validate_done_provenance`` chokepoint and is never
    supplied by a caller — a caller-supplied value is discarded with a
    warning. It exists because ``updatedAt`` is bumped by *any* later write
    to the task (a re-tag, an audit annotation, a dependency edit), so it
    cannot answer "when was this attribution asserted?"; the found_on_main
    soak-gate predicate needs that question answered to distinguish a
    genuinely new spurious stamp from legacy backlog.

    It is deliberately OPTIONAL rather than required for ``found_on_main``
    for two reasons: ~193 historical stamps predate the field and must keep
    validating at read time, and — more importantly — its ABSENCE is itself
    load-bearing signal. Because every write after task 3576 lands populates
    it at the chokepoint, a blob lacking it provably predates that landing,
    which is exactly how
    ``fused-memory/scripts/check_found_on_main_spurious_rate.py`` separates
    legacy backlog from new stamps.
    """

    model_config = ConfigDict(extra='allow')

    COMMIT_REQUIRED_KINDS: ClassVar[frozenset[str]] = frozenset(
        kind
        for kind, rules in _DONE_PROVENANCE_RULES.items()
        if any(name == 'commit' for name, _ in rules.required)
    )

    kind: Literal[
        'merged',
        'found_on_main',
        'deterministic-deploy',
        'deterministic-deploy-scheduled',
        'deterministic-deploy-unverified',
        'deterministic-gate',
        'deterministic-milestone',
        'operational-verified',
    ]
    commit: str | None = None
    note: str | None = None
    pid: int | None = None
    unit: str | None = None
    active_enter_timestamp: str | None = None
    transient_unit: str | None = None
    fire_delay_secs: int | None = None
    escalation_id: str | None = None
    # Server-written; see the class docstring. Optional by design — absence
    # means "predates task 3576", which the soak-gate predicate relies on.
    stamped_at: str | None = None

    @classmethod
    def parse_for_write(cls, raw: object) -> DoneProvenance:
        """Validate ``raw`` as a done write, enforcing every rule's ``write_required``."""
        return cls.model_validate(raw, context={_WRITE_CHOKEPOINT: True})

    @classmethod
    def vouches_for_declared_files(cls, resolved: object) -> bool:
        """Whether a resolved done provenance stands in for the declared ``metadata.files`` check.

        A kind in ``COMMIT_REQUIRED_KINDS`` vouches through its ancestor-checked
        commit; a kind marked ``exempt_from_declared_files_check`` vouches
        through what it cites, a resolved gate escalation for
        ``deterministic-gate``.
        """
        if not isinstance(resolved, Mapping):
            return False
        kind = resolved.get('kind')
        rules = _DONE_PROVENANCE_RULES.get(kind) if isinstance(kind, str) else None
        if rules is None:
            return False
        if rules.exempt_from_declared_files_check:
            return True
        return kind in cls.COMMIT_REQUIRED_KINDS and resolved.get('commit') is not None

    def recorded_evidence(self) -> dict[str, Any]:
        """The fields a done write records for this kind, absent ones omitted."""
        names = ('commit', 'note', *_DONE_PROVENANCE_RULES[self.kind].evidence)
        evidence: dict[str, Any] = {'kind': self.kind}
        for name in names:
            value = getattr(self, name)
            if value is not None:
                evidence[name] = value
        return evidence

    @field_validator(
        'kind',
        'commit',
        'note',
        'escalation_id',
        'unit',
        'active_enter_timestamp',
        'transient_unit',
        mode='before',
    )
    @classmethod
    def _blank_is_absent(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip() or None
        return value

    @model_validator(mode='after')
    def _check_conditional_requirements(self, info: ValidationInfo) -> DoneProvenance:
        rules = _DONE_PROVENANCE_RULES[self.kind]
        checked = rules.required
        if info.context and info.context.get(_WRITE_CHOKEPOINT):
            checked = checked + rules.write_required
        for name, remedy in checked:
            if getattr(self, name) is None:
                raise PydanticCustomError(
                    'done_provenance_field_required',
                    'done_provenance with kind="{kind}" requires {field}={remedy}.',
                    {'kind': self.kind, 'field': name, 'remedy': remedy},
                )
        return self


def _check_rules_cover_declared_kinds() -> None:
    declared = set(get_args(DoneProvenance.model_fields['kind'].annotation))
    kinds_without_rules = declared - set(_DONE_PROVENANCE_RULES)
    rules_for_undeclared_kinds = set(_DONE_PROVENANCE_RULES) - declared
    if kinds_without_rules or rules_for_undeclared_kinds:
        raise RuntimeError(
            '_DONE_PROVENANCE_RULES must have exactly one entry per DoneProvenance.kind: '
            f'kinds without rules {sorted(kinds_without_rules)}, '
            f'rules for undeclared kinds {sorted(rules_for_undeclared_kinds)}'
        )


_check_rules_cover_declared_kinds()


class MemoryHints(BaseModel):
    """``metadata.memory_hints`` — canonical ``{entities, queries}`` shape.

    Legacy ``[{entity, query}, ...]`` blobs are upgraded to this shape by the
    registered v0->v1 migration (see :func:`apply_migrations`) before
    validation.
    """

    entities: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)


class ExternalDep(BaseModel):
    """A single ``metadata.external_deps`` entry — ``"project_id:task_id"``.

    Validate/normalise-only (PRD Open Q #4): ``task_id`` stays ``str`` and
    neither field is case- or dash-normalised, so ``parse(s).render() == s``
    always holds. The stricter numeric/positive/dotted-id/lower-and-dash
    normalisation rules stay at the fused-memory backend's
    ``add_dependency`` (``_parse_qualified_dep``); this model only mirrors
    the structural "exactly two non-empty stripped parts" check.
    """

    project_id: str
    task_id: str

    @classmethod
    def parse(cls, wire: str) -> ExternalDep:
        malformed = (
            f'ExternalDep.parse: malformed dependency {wire!r}; expected "project_id:task_id"'
        )
        parts = wire.strip().split(':')
        if len(parts) != 2:
            raise ValueError(malformed)
        project_id, task_id = parts[0].strip(), parts[1].strip()
        if not project_id or not task_id:
            raise ValueError(malformed)
        return cls(project_id=project_id, task_id=task_id)

    def render(self) -> str:
        return f'{self.project_id}:{self.task_id}'


# Regexes used by RetryLedger.normalize_cause_hint — compiled once at module
# level. Order of application: ANSI first (so coloured file:line refs are
# cleaned before the file:line pattern matches them), then file:line, then
# whitespace. Ported verbatim from the orchestrator (formerly
# orchestrator.workflow._ANSI_ESCAPE_RE et al.) so this model is the single
# signature-keying authority (PRD §5 / task 2172).
_ANSI_ESCAPE_RE = re.compile(r'\x1b\[[0-9;]*m')
_FILE_LINE_RE = re.compile(
    r'\b[\w./\\-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|cpp|c|h|sh|md|yaml|yml|json|toml)'
    r':\d+(:\d+)?\b'
)
_WHITESPACE_RE = re.compile(r'\s+')

# The kebab-case shape of a recurrence chain key (task 4676, PRD
# docs/prds/recurring-deterministic-tasks.md R-D4). Kept as a pattern STRING
# because it is handed to pydantic's Field(pattern=...) rather than used via
# re.match. Deliberately MIRRORS fused_memory.topic_slug::TOPIC_SLUG_RE
# instead of importing it: `shared` is the base package fused-memory depends
# on, so the reverse import would be a layering violation.
#
# The one intentional difference from that mirror is the END anchor's CASE:
# TOPIC_SLUG_RE is a compiled *Python* regex and spells it `\Z`, whereas
# pydantic v2 compiles Field(pattern=...) with the Rust regex crate, which
# rejects `\Z` outright ("unrecognized escape sequence") and spells the same
# end-of-haystack anchor `\z`. Both reject a trailing newline, which is the
# property TOPIC_SLUG_RE's own comment says the anchor exists for — `$` would
# NOT, under a Python-engine fallback.
_RECURRENCE_KEY_RE_STR = r'^[a-z0-9]+(?:-[a-z0-9]+)*\z'

# The length cap that COMPLETES the topic-slug mirror above. The regex
# alone accepts an arbitrarily long key; every real consumer of
# TOPIC_SLUG_RE pairs it with TOPIC_SLUG_MAX_LEN instead
# (fused_memory.topic_slug::is_valid_topic_slug, memory_metadata's `topic`
# check, config.schema::ProceduralTopicCluster), so mirroring the pattern
# without the cap would leave `key` a weaker shape than the one its
# comment — and docs/task-authoring.md §6.1 — advertise it as.
#
# Copied as a literal for the same layering reason as the pattern:
# `shared` is the base package fused-memory depends on. Kept numerically
# EQUAL to TOPIC_SLUG_MAX_LEN so "safe as a slug" stays true of a chain
# key, which doubles as a grep anchor and (R-D5) a gauge group key.
_RECURRENCE_KEY_MAX_LEN = 100


class RetryLedger(BaseModel):
    """``metadata.retry_ledger`` — anti-thrash counters (PRD §5).

    ``extra='allow'`` so a future 9th counter survives round-trip without a
    schema bump.
    """

    model_config = ConfigDict(extra='allow')

    consecutive_no_plan_failures: int = 0
    total_no_plan_failures: int = 0
    last_no_plan_main_sha: str | None = None
    consecutive_infra_resume_failures: int = 0
    last_infra_resume_iteration_count: int = 0
    consecutive_merge_thrash: int = 0
    last_merge_outcome_signature: str | None = None
    merge_first_enqueued_at: str | None = None

    @staticmethod
    def normalize_cause_hint(hint: str | None) -> str:
        """Normalise a VerifyResult cause_hint for equality comparison.

        Strips ANSI colour escape sequences, removes file:line (and
        file:line:col) numeric tails, collapses contiguous whitespace to a
        single space, lowercases, and strips leading/trailing whitespace.

        Returns an empty string for empty or None input — never raises.

        Used by the verify-loop and merge-outcome anti-thrash guards to
        detect consecutive identical failures even when line numbers shift
        between retries. This is the single signature-keying authority;
        ``orchestrator.workflow._normalize_cause_hint`` is a thin delegator
        kept for backward-compatible imports.
        """
        if not hint:
            return ''
        # 1. Strip ANSI colour codes (e.g. \x1b[31m...\x1b[0m) first so that
        #    coloured file:line references like \x1b[31mfoo.py:42\x1b[0m
        #    become plain foo.py:42 before the file:line pattern runs.
        result = _ANSI_ESCAPE_RE.sub('', hint)
        # 2. Strip file:line and file:line:col numeric tails
        #    (e.g. "tests/test_x.py:42" or "foo.py:42:7").
        result = _FILE_LINE_RE.sub('', result)
        # 3. Collapse contiguous whitespace (spaces, tabs, newlines) to one space.
        result = _WHITESPACE_RE.sub(' ', result)
        # 4. Lowercase and strip.
        return result.lower().strip()

    @staticmethod
    def compute_merge_outcome_signature(
        category: str | None,
        cause_hint: str | None,
        fallback_reason: str = '',
    ) -> str:
        """Compute a 16-hex-char sha-independent outcome signature from explicit fields.

        Keys on (category, normalised cause_hint) when either field is set;
        falls back to sha256(normalised_reason) when both are empty — same
        logic as ``TaskWorkflow._merge_outcome_signature()``, which delegates
        here (via ``orchestrator.workflow._compute_merge_outcome_signature``)
        so the hash algorithm stays in one place.
        """
        cat = category or ''
        hint = cause_hint or ''
        if cat or hint:
            basis = (cat + '\x1f' + RetryLedger.normalize_cause_hint(hint)).encode('utf-8')
        else:
            basis = RetryLedger.normalize_cause_hint(fallback_reason or '').encode('utf-8')
        return hashlib.sha256(basis).hexdigest()[:16]


class Milestone(BaseModel):
    """``metadata.milestone`` — a dated or delayed milestone spec (PRD §6.1).

    ``mode`` discriminates between the two mutually exclusive shapes: a
    ``'dated'`` milestone fires at an explicit ISO-8601 timestamp (``at``);
    a ``'delayed'`` milestone fires ``after_secs`` seconds after some
    reference point. The two field sets are an *iff* — a ``'dated'``
    milestone must not also carry ``after_secs``, and a ``'delayed'``
    milestone must not also carry ``at``.
    """

    model_config = ConfigDict(extra='allow')

    mode: Literal['dated', 'delayed']
    at: str | None = None
    after_secs: int | None = None

    @model_validator(mode='after')
    def _check_mode_fields(self) -> Milestone:
        if self.mode == 'dated':
            if self.at is None:
                raise ValueError("Milestone: at is required when mode='dated'.")
            try:
                datetime.fromisoformat(self.at)
            except ValueError as exc:
                raise ValueError(
                    f'Milestone: at={self.at!r} is not a valid ISO-8601 datetime: {exc}'
                ) from exc
            if self.after_secs is not None:
                raise ValueError("Milestone: after_secs must not be set when mode='dated'.")
        else:
            if self.after_secs is None or self.after_secs <= 0:
                raise ValueError(
                    "Milestone: after_secs is required and must be > 0 when mode='delayed'."
                )
            if self.at is not None:
                raise ValueError("Milestone: at must not be set when mode='delayed'.")
        return self

    def fired(self, anchor: object, now: datetime) -> bool:
        """Return whether this milestone has fired at *now* (tz-aware).

        This is the home of milestone semantics. A ``'dated'`` milestone fires
        once ``now >= at``; *anchor* is ignored. A ``'delayed'`` milestone
        fires once ``now >= anchor + after_secs``, where *anchor* is the raw
        ``metadata.milestone_deps_satisfied_at`` value; ``None`` or ``''``
        means not due yet, so never fires. A tz-naive ``at`` or anchor is read
        as UTC.

        A malformed spec cannot be a ``Milestone``, so "never fires" for
        malformed metadata belongs to the caller. For a ``'delayed'``
        milestone, an *anchor* that is not a string, is unparseable, or cannot
        be combined with ``after_secs`` into a representable datetime raises
        ``ValueError``, the only exception malformed input raises here.
        """
        if self.mode == 'dated':
            assert self.at is not None
            return now >= _as_utc(datetime.fromisoformat(self.at))
        if anchor is not None and not isinstance(anchor, str):
            raise ValueError(f'Milestone: anchor={anchor!r} is not an ISO-8601 string.')
        if not anchor:
            return False
        assert self.after_secs is not None
        try:
            deadline = _as_utc(datetime.fromisoformat(anchor)) + timedelta(
                seconds=self.after_secs
            )
        except OverflowError as exc:
            raise ValueError(
                f'Milestone: anchor={anchor!r} + after_secs={self.after_secs} is not a '
                f'representable datetime: {exc}'
            ) from exc
        return deadline <= now


def _as_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


class Recurrence(BaseModel):
    """``metadata.recurrence`` — one link of a recurring deterministic chain.

    Task 4676 / PRD ``docs/prds/recurring-deterministic-tasks.md`` decision
    R-D4. A recurring job is modelled as a CHAIN of ``task_kind='deterministic'``
    predicate tasks rather than as a single self-rescheduling task, so every
    run, failure and overdue-ness is visible in the task tree.

    ``key`` is the stable chain id shared by every link of one chain —
    kebab-case so it is safe as a slug and as a grep anchor. The pattern AND
    the length cap deliberately MIRROR ``fused_memory.topic_slug``'s
    ``TOPIC_SLUG_RE``/``TOPIC_SLUG_MAX_LEN`` pair rather than importing them,
    because ``shared`` is the base package fused-memory depends on and the
    reverse import would be a layering violation. Both halves are copied
    because that module's own consumers always apply both — the regex alone
    would accept an unbounded key.

    ``interval_secs`` (> 0) is the cadence, measured from the predecessor's
    TERMINAL time — never from a missed slot, so a late or long-running link
    shifts the chain forward instead of accruing catch-up runs (contract
    C-6).

    ``minted_from`` is the predecessor's task id: an author omits it on the
    seed link, and r2's mint stamps it on every successor. It is typed
    ``str`` because task ids are ``str`` codebase-wide (the SQLite task
    backend's signatures, ``ExternalDep.task_id``).

    The seed-vs-successor DISCRIMINATOR is the VALUE — ``minted_from is
    None`` — never key presence. The field is declared with a ``None``
    default, so any round-trip through ``parse_metadata`` + ``model_dump``
    materialises an explicit ``'minted_from': None`` on a seed link an author
    wrote without one. A consumer that tests ``'minted_from' in rec`` would
    therefore classify every round-tripped seed as a minted successor;
    ``rec.get('minted_from') is None`` is the check that holds on both the
    as-authored and the round-tripped form.

    ``extra='allow'`` matches the Milestone/routing/merge_retry_pending
    precedent, so a later writer's field survives round-trip untouched (I1).
    """

    model_config = ConfigDict(extra='allow')

    key: str = Field(
        min_length=1, max_length=_RECURRENCE_KEY_MAX_LEN, pattern=_RECURRENCE_KEY_RE_STR
    )
    # strict=True, not merely gt=0: pydantic's LAX int coercion accepts
    # `True` (-> 1), `'86400'` and `86400.0`, so a stray boolean would mint a
    # chain with a ONE-SECOND cadence against a contract scoped to
    # hours-to-days. That is the same silent-wrong-value class the sibling
    # guard already defends against with its `always_escalates is True`
    # identity check. A cadence arrives from JSON, where an int is an int, so
    # nothing legitimate needs the coercion.
    interval_secs: int = Field(gt=0, strict=True)
    minted_from: str | None = None


TRIGGER_CHAIN_KEY: str = 'trigger_chain'

TriggerChainRole = Literal['completion_gate', 'human_gate']

TriggerChainSkill = Literal['review', 'hotspot-survey', 'review-all']


class TriggerChain(BaseModel):
    """``metadata.trigger_chain`` — a task's place in an attended run's trigger chain.

    A chain is the completion gate and human gate a run files so the next run
    of the same skill is scheduled by completion (plans/completion-driven-triggers-prd.md
    C2). This model owns the shape; the carrier rules live in the fused-memory
    submit guard.
    """

    model_config = ConfigDict(extra='allow')

    role: TriggerChainRole
    skill: TriggerChainSkill
    run_id: str
    superseded_by: str | None = None

    @field_validator('skill', mode='before')
    @classmethod
    def _skill_is_bare(cls, value: object) -> object:
        if isinstance(value, str) and value.startswith('/'):
            raise ValueError(
                f'trigger_chain.skill={value!r} must be the bare skill name '
                f'{value.lstrip("/")!r} (no leading slash)'
            )
        return value

    @model_validator(mode='after')
    def _run_ids_name_the_skill(self) -> TriggerChain:
        _require_run_of(self.skill, 'run_id', self.run_id)
        if self.superseded_by is not None:
            _require_run_of(self.skill, 'superseded_by', self.superseded_by)
        return self


def _require_run_of(skill: str, field: str, run_id: str) -> None:
    """Refuse a *run_id* that is not a run of *skill* (``<skill>-…``).

    A run of a longer skill that *skill* prefixes (``review-all-…`` against
    ``review``) is refused too: its ``review-`` prefix is not a ``review`` run.
    """
    prefix = f'{skill}-'
    if not run_id.startswith(prefix):
        raise ValueError(
            f'trigger_chain.{field}={run_id!r} must start with {prefix!r}, '
            f'the skill it was run by'
        )
    for longer in get_args(TriggerChainSkill):
        if longer.startswith(prefix) and run_id.startswith(f'{longer}-'):
            raise ValueError(
                f'trigger_chain.{field}={run_id!r} is a run of {longer!r}, not of {skill!r}'
            )


class RoutingDecisionMirror(BaseModel):
    """One resolved routing decision for a single LLM invocation (PRD γ).

    Mirrors the fields of ``orchestrator.routing.RoutingDecision`` (task ε)
    so that dataclass can be swapped in as this model's source with no
    schema change (PRD invariant 7). ``extra='allow'`` so any of ε's
    additional fields survive round-trip before this model is updated to
    know about them by name. ``plan_steps``/``plan_modules`` are the plan
    shape the resolver saw, null before a plan exists.
    """

    model_config = ConfigDict(extra='allow')

    role: str
    model: str
    effort: str
    budget_usd: float
    max_turns: int
    source_layer: str
    rule_id: str | None = None
    rejected: list[str] = Field(default_factory=list)
    routing_tier: int = 0
    decided_at: str | None = None
    plan_steps: int | None = None
    plan_modules: int | None = None


# Bounded history length for RoutingState.with_decision (PRD Open-Q 3).
_ROUTING_HISTORY_MAX = 5


class RoutingState(BaseModel):
    """``metadata.routing`` — the LATEST routing decision + bounded history (PRD γ).

    ``latest`` mirrors the most recent per-invocation routing resolution;
    ``history`` retains up to :data:`_ROUTING_HISTORY_MAX` of the most
    recent decisions (oldest dropped first — see :meth:`with_decision`).
    ``routing_tier``/``simple_saturated`` are counter/flag storage stamped
    by later tasks (μ/ν) — this task only provides the typed slice, so
    their defaults (0 / False) are inert until then.
    """

    model_config = ConfigDict(extra='allow')

    latest: RoutingDecisionMirror | None = None
    history: list[RoutingDecisionMirror] = Field(default_factory=list)
    routing_tier: int = 0
    simple_saturated: bool = False

    def with_decision(
        self,
        decision: RoutingDecisionMirror,
        *,
        history_max: int = _ROUTING_HISTORY_MAX,
    ) -> RoutingState:
        """Return a new RoutingState with ``decision`` as latest, appended to history.

        Bounds ``history`` to the newest ``history_max`` entries (oldest
        dropped first, order preserved). ``routing_tier``, ``simple_saturated``,
        and any ``extra`` fields are preserved unchanged (``model_copy`` update
        semantics) — this is a pure, unit-testable transform with no implicit
        trimming of unrelated state.
        """
        return self.model_copy(
            update={
                'latest': decision,
                'history': [*self.history, decision][-history_max:],
            }
        )

    @classmethod
    def from_metadata(cls, metadata: dict | None) -> RoutingState:
        """Safely reconstruct a :class:`RoutingState` from ``metadata['routing']``.

        Mirrors ``orchestrator.workflow._build_retry_ledger``'s tolerance: a
        missing/None ``metadata``, a missing/non-dict ``routing`` key, or a
        dict that fails validation all degrade to a fresh default
        ``RoutingState()`` rather than raising — routing telemetry must
        never block or crash a caller.
        """
        if not isinstance(metadata, dict):
            return cls()
        raw = metadata.get('routing')
        if not isinstance(raw, dict):
            return cls()
        try:
            return cls(**raw)
        except (ValidationError, TypeError):
            return cls()


class MergeRetryPending(BaseModel):
    """``metadata.merge_retry_pending`` — a durable merge-phase resume obligation (task 2795).

    Stamped by the orchestrator when a merge-phase escalation is resolved via
    ``resume``: the in-place merge retry that ``_requeue`` performs is
    otherwise IN-RAM ONLY (the task stays ``in-progress`` and its merge-queue
    entry was already finalised), so a restart mid-retry silently loses the
    "this task owes a merge resubmission" obligation (Reify 5166). Persisting
    ``{branch_head, base_sha, resolved_at}`` lets the resume guard in
    ``_drive`` reconstruct that obligation on re-dispatch and jump straight
    back to the merge phase when the post-rebase worktree HEAD still equals
    ``branch_head``.

    ``extra='allow'`` matches the milestone/routing precedent so a newer
    writer's field survives round-trip untouched (I1).
    """

    model_config = ConfigDict(extra='allow')

    branch_head: str
    base_sha: str
    resolved_at: str


class TaskMetadata(BaseModel):
    """The versioned ``metadata`` JSON blob carried on every task (PRD §5).

    ``extra='allow'`` is load-bearing for I1 (round-trip preservation): any
    key this schema does not yet know about — a newer writer's field, a
    caller-private ``x_``-namespaced value — survives untouched through
    :func:`parse_metadata` rather than being silently dropped.

    :meth:`_deterministic_invariants`' curator-gate clause is the *write-time*
    counterpart to ``DeterministicRunner``'s dispatch WARNING (task 3341):
    that WARNING fires when a record carrying both markers has already reached
    the runner, whereas this rejects the record at the ``submit_task`` /
    ``update_task`` boundary so it never lands (task 3369). The runner's
    WARNING is deliberately retained as a defence-in-depth backstop for
    records that did not pass through that boundary.
    """

    model_config = ConfigDict(extra='allow')

    schema_version: int = 2
    task_kind: Literal['normal', 'deterministic'] = 'normal'
    always_escalates: bool = False
    # Orthogonal discriminator, NOT an enum split of execution_class (PRD
    # operational-ask-routing decision 1); meaningful only when
    # execution_class='operational' (consumed by task β), recorded-but-inert
    # otherwise. Mirrors execution_class's INTENT but, unlike execution_class
    # (validated only by a fused-memory guard conditional on recon-stage
    # caller identity — logic a pydantic field validator cannot express),
    # operational_mode's {gate,llm}-or-absent rule is caller-independent and
    # fully expressible as a plain typed Literal field here. The concrete
    # 'gate' default implements absent≡gate while avoiding the None-valued
    # model_dump noise a `| None = None` field would add to every task.
    operational_mode: Literal['gate', 'llm'] = 'gate'
    before_done: BeforeDone | None = None
    done_provenance: DoneProvenance | None = None
    memory_hints: MemoryHints | None = None
    retry_ledger: RetryLedger | None = None
    # Canonical "project_id:task_id" wire strings — NOT list[ExternalDep].
    # Keeping this a list[str] defers typed-vs-string consumption to the
    # scheduler (PRD Open Q #4); ExternalDep is a parse/render convenience.
    external_deps: list[str] = Field(default_factory=list)
    files: list[str] = Field(default_factory=list)
    # role_name -> model string (PRD adaptive-model-routing task ζ). A plain
    # typed field mirroring external_deps: list[str] -- role-name/value
    # shape validation is NOT duplicated here as a model_validator; it
    # stays single-sourced in validate_model_overrides / the fused-memory
    # submit_task/update_task guard that delegates to it (decision 9).
    model_overrides: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def _deterministic_invariants(self) -> TaskMetadata:
        if (
            self.task_kind == 'deterministic'
            and self.before_done is None
            and not self.always_escalates
        ):
            raise ValueError('deterministic task requires before_done or always_escalates')
        if self.before_done is not None and self.task_kind != 'deterministic':
            raise ValueError('before_done is only valid on deterministic tasks')
        # Read the marker from model_extra, NOT getattr: it is an extra='allow'
        # key (see HUMAN_CURATOR_GATE_KEY), and pydantic v2 populates
        # __pydantic_extra__ before mode='after' validators run. `or {}` keeps
        # the clause total if model_extra is ever None.
        #
        # LAST clause deliberately: pydantic stops at the first raise, so a
        # blob that is also malformed more fundamentally (e.g. task_kind
        # 'normal' with a before_done) still reports that error instead of
        # this narrower one.
        #
        # Plain TRUTHINESS, not `is True` — same fail-CLOSED posture as
        # orchestrator.deterministic_runner._is_human_curator_gate, and for the
        # same reason: this is a SAFETY marker whose false NEGATIVE is the
        # expensive direction. A truthy-but-not-True value (the string 'true'
        # from a hand edit or a JSON round-trip) must still be rejected here,
        # because the runner's own guard structurally cannot catch it on the
        # act-then-ask path.
        # Pinned by test_truthy_but_not_true_curator_marker_still_rejected.
        if self.before_done is not None and (self.model_extra or {}).get(HUMAN_CURATOR_GATE_KEY):
            raise ValueError(
                'human_curator_gate is only valid on a pure gate: a curator gate '
                'declares that only a human content judgement closes this task, '
                'while before_done is a machine step that closes it. Drop '
                'before_done to make this a real curator gate, or drop the marker '
                'if the machine step is what closes the task.'
            )
        return self

    @model_validator(mode='after')
    def _recheck_secs_requires_dated_milestone(self) -> TaskMetadata:
        # A registered submodel, so 'milestone' sits in model_extra: a
        # Milestone after parse_metadata, a raw dict on direct construction.
        if self.before_done is None or self.before_done.recheck_secs is None:
            return self
        conflict = recheck_secs_milestone_conflict((self.model_extra or {}).get('milestone'))
        if conflict is not None:
            raise ValueError(conflict)
        return self


# W10 extension point: lets a later task register its own typed metadata
# sub-model (e.g. a future "deploy_state" slice) without this module having
# to know about it in advance. Keyed by the top-level metadata field name.
_SUBMODEL_REGISTRY: dict[str, type[BaseModel]] = {}

# The declared SHAPE of a registered slice's value: a single mapping
# (``'dict'``) or a list of mappings (``'list'``).
SubmodelCardinality = Literal['dict', 'list']

# Cardinality lives in a PARALLEL dict rather than widening
# _SUBMODEL_REGISTRY's value to a (model, cardinality) pair: six assertions
# across four packages do `_SUBMODEL_REGISTRY[key] is SomeModel` identity
# checks, and widening the value type would break all of them for zero
# functional gain. The two dicts have exactly ONE writer
# (register_metadata_submodel) so they cannot drift in normal use, and they
# degrade in the SAFE direction if they ever do — see the read note in
# register_metadata_submodel's docstring.
_SUBMODEL_CARDINALITY: dict[str, SubmodelCardinality] = {}


def register_metadata_submodel(
    key: str,
    model: type[BaseModel],
    *,
    cardinality: SubmodelCardinality = 'dict',
) -> None:
    """Register ``model`` as the typed shape for ``metadata[key]``.

    ``cardinality`` declares the shape of the slice's VALUE: ``'dict'`` means
    it must be a single mapping, ``'list'`` a list of mappings. It is enforced
    by :func:`parse_metadata`, which emits a ``wrong_cardinality``
    :class:`SchemaWarning` (fatal under ``write``+``enforce``) for a value of
    the other shape.

    ``'dict'`` is the DEFAULT because it is fail-closed: it restores the
    behavior that held before parse_metadata grew its list branch, so an
    existing or future dict-shaped registrant needs no change and only a
    genuinely list-valued slice (currently just ``delivered_checks``) opts in.
    An undeclared key therefore gets the STRICT shape, whose failure mode is a
    spurious warning on a genuinely list-valued slice — loud and immediately
    fixed — rather than a silently-accepted malformed one (task 4142).

    A key present in ``_SUBMODEL_REGISTRY`` but missing from
    ``_SUBMODEL_CARDINALITY`` reads as ``'dict'``: the two dicts have one
    writer, so they only desync if something reaches past this function, and
    that desync degrades safely (parse_metadata iterates the registry, so a
    stale cardinality entry for an absent key is never read).

    Idempotent when re-registering under the same key, provided the repeat
    agrees on BOTH the model object and the cardinality (e.g. a module
    reloaded/imported twice). Raises ``ValueError`` when a *different* model,
    or a different cardinality, is registered for a key that already has one
    — a loud, fail-fast conflict intended to surface at import time. Both
    checks run BEFORE either dict is written, so a rejected call leaves the
    registry and the cardinality map untouched (a partial write is the one
    way the parallel-dict design could genuinely desync). Cardinality is
    immutable for the same reason the model is: registration is a per-process,
    import-order-driven side effect, so a silent last-writer-wins would make
    the enforced shape depend on which module imported first.

    Registry keys are OWNED by the module that registers them. Tests must
    register test-only keys (``<name>_stub``) — never a key a production
    module registers — or a cross-package pytest co-run pre-registers the real
    model and the conflict raise below fires spuriously (task 3352).
    ``shared/tests/test_task_metadata.py`` enforces that convention in its
    autouse fixture's teardown, which asserts every key a test added ends in
    ``_stub``.
    """

    # Read both dicts and run every check before either assignment: a raise
    # partway through would leave the registry and the cardinality map
    # desynced, which is precisely the failure the parallel-dict design has
    # to avoid.
    existing = _SUBMODEL_REGISTRY.get(key)
    # Same fail-closed default the READ path uses (parse_metadata's
    # `.get(key, 'dict')`), so this check agrees with the docstring's
    # "missing from _SUBMODEL_CARDINALITY reads as 'dict'" invariant: were the
    # two dicts ever to desync, a re-registration that AGREES with the
    # documented default stays idempotent instead of raising over a `None`.
    existing_cardinality = _SUBMODEL_CARDINALITY.get(key, 'dict')
    if existing is not None and existing is not model:
        raise ValueError(f'metadata sub-model already registered for {key!r}')
    if existing is not None and existing_cardinality != cardinality:
        raise ValueError(
            f'metadata sub-model for {key!r} is already registered with '
            f'cardinality {existing_cardinality!r}; cannot re-register it as '
            f'{cardinality!r} (a key\'s declared shape is immutable — '
            'registration is import-order-driven, so a silent overwrite would '
            'make the enforced shape depend on which module imported first)'
        )
    _SUBMODEL_REGISTRY[key] = model
    _SUBMODEL_CARDINALITY[key] = cardinality


def registered_metadata_submodel(key: str) -> type[BaseModel] | None:
    """The model :func:`register_metadata_submodel` registered for ``metadata[key]``, if any."""
    return _SUBMODEL_REGISTRY.get(key)


# Milestone is the first real W10 registrant: registering at module-import
# time (rather than lazily) guarantees the 'milestone' slice is validated
# and typed before any of parse_metadata's many callers across packages run.
#
# cardinality='dict' is stated explicitly on every registration below
# even though it is the default: these are the load-bearing declarations the
# task-4142 shape gate exists to make legible, and an explicit call site is
# immune to a future flip of the default.
register_metadata_submodel('milestone', Milestone, cardinality='dict')

# routing (PRD γ, task 2533): registered the same way so 'routing' lands in
# known_fields (no unknown_key census warning) and every parse_metadata
# caller gets a validated, typed RoutingState slice.
register_metadata_submodel('routing', RoutingState, cardinality='dict')

# merge_retry_pending (task 2795): registered like milestone/routing so the
# orchestrator's durable merge-phase-resume stamp lands in known_fields (no
# unknown_key census warning) and is typed/validated at the fused-memory
# write boundary — while, as a registered sub-model rather than an optional
# `| None = None` field, staying absent from model_dump() when unset (no
# None-noise on every task).
register_metadata_submodel('merge_retry_pending', MergeRetryPending, cardinality='dict')

# recurrence (PRD docs/prds/recurring-deterministic-tasks.md R-D4, task
# 4676): registered at import time like milestone/routing/merge_retry_pending
# so the slice is typed and validated before any of parse_metadata's
# cross-package callers run, lands in known_fields (no unknown_key census
# noise), stays absent from model_dump() when unset, and picks up the
# task-4142 cardinality gate — so a list-shaped value is REJECTED under
# write+enforce instead of silently validating element-wise.
register_metadata_submodel('recurrence', Recurrence, cardinality='dict')

# deferral: plans/deferral-flip-condition-prd.md §5.1.
register_metadata_submodel('deferral', DeferralRecord, cardinality='dict')

# cancel_dispositions: plans/cancel-with-children-prd.md §4.8.
register_metadata_submodel('cancel_dispositions', CancelDispositionEntry, cardinality='list')

# strand_converted: shared/src/shared/strand_conversion.py.
register_metadata_submodel(STRAND_CONVERTED_METADATA_KEY, StrandConverted, cardinality='dict')

# declared_scope: plans/follow-up-filing-shape-prd.md §4.2.
register_metadata_submodel(DECLARED_SCOPE_METADATA_KEY, DeclaredScope, cardinality='dict')

# followup_holder, followup_hold, finding_set_hold: plans/follow-up-filing-shape-prd.md §4.3.
register_metadata_submodel(FOLLOWUP_HOLDER_METADATA_KEY, FollowupHolder, cardinality='dict')
register_metadata_submodel(FOLLOWUP_HOLD_METADATA_KEY, FollowupHold, cardinality='dict')
register_metadata_submodel(FINDING_SET_HOLD_METADATA_KEY, FindingSetHold, cardinality='dict')

# trigger_chain: plans/completion-driven-triggers-prd.md C2.
register_metadata_submodel(TRIGGER_CHAIN_KEY, TriggerChain, cardinality='dict')

# early_start: plans/early-start-on-predecessor-branch-prd.md §5.3.
register_metadata_submodel(EARLY_START_METADATA_KEY, EarlyStartMark, cardinality='dict')

# The metadata capabilities this schema's submit guard enforces; the running
# fused-memory reports it through get_status (PRD C2 "Capability report").
TASK_METADATA_CAPABILITIES: frozenset[str] = frozenset(
    {'before_done.recheck_secs', 'before_done.script_root', TRIGGER_CHAIN_KEY}
)


def _normalize_legacy_memory_hints(value: object) -> object:
    """Coerce a legacy list-of-dicts ``memory_hints`` value to canonical dict shape.

    Ported verbatim from fused-memory's ``_normalize_legacy_memory_hints_value``
    (``sqlite_task_backend.py:1320``) so ~2100 historical tasks upgrade
    identically: ``entities``/``queries`` are deduped *independently*
    (first-seen order, not per-pair), non-dict items and entries with
    missing/empty/non-string ``entity``/``query`` are skipped, and any
    non-list input (already-canonical dict, scalar, None) passes through
    unchanged.
    """
    if not isinstance(value, list):
        return value
    entities: list[str] = []
    queries: list[str] = []
    seen_entities: set[str] = set()
    seen_queries: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            continue
        entity = item.get('entity')
        if isinstance(entity, str) and entity and entity not in seen_entities:
            entities.append(entity)
            seen_entities.add(entity)
        query = item.get('query')
        if isinstance(query, str) and query and query not in seen_queries:
            queries.append(query)
            seen_queries.add(query)
    return {'entities': entities, 'queries': queries}


def _migrate_v0_to_v1(blob: dict) -> dict:
    """v0->v1: normalize a legacy list-shaped ``memory_hints`` and stamp ``schema_version=1``."""
    upgraded = dict(blob)
    if 'memory_hints' in upgraded:
        upgraded['memory_hints'] = _normalize_legacy_memory_hints(upgraded['memory_hints'])
    upgraded['schema_version'] = 1
    return upgraded


def _migrate_v1_to_v2(blob: dict) -> dict:
    """v1->v2: stamp ``schema_version=2``.

    The retry-ledger counter lift this step once carried was retired by task
    7135 after the stored blobs were migrated.
    """
    upgraded = dict(blob)
    upgraded['schema_version'] = 2
    return upgraded


# Versioned migration registry, keyed by SOURCE schema_version. apply_migrations
# chains through this until the blob's schema_version has no registered migration
# (i.e. it is current).
_MIGRATIONS: dict[int, Callable[[dict], dict]] = {
    0: _migrate_v0_to_v1,
    1: _migrate_v1_to_v2,
}


def apply_migrations(blob: dict) -> dict:
    """Upgrade *blob* through the registered migration chain to the current schema version.

    Non-mutating: the caller's ``blob`` is never modified in place — each
    step operates on (and returns) its own shallow copy.
    """
    upgraded = dict(blob)
    current = upgraded.get('schema_version', 0)
    while current in _MIGRATIONS:
        upgraded = _MIGRATIONS[current](upgraded)
        new_version = upgraded.get('schema_version', current)
        if new_version == current:
            # Safety net: a misconfigured migration that forgets to bump
            # schema_version would otherwise loop forever.
            break
        current = new_version
    return upgraded


class SchemaWarning(BaseModel):
    """A single non-fatal :func:`parse_metadata` finding.

    ``parse_metadata`` does not know which task a blob belongs to — the
    fused-memory backend attaches ``task_id`` when it emits the
    ``task_metadata.schema_warning`` census line (PRD §1/§5).
    """

    field: str
    code: str
    message: str


# Sentinel `field` for a SchemaWarning that cannot be pinned to one top-level
# key: a whole-blob JSON parse failure, or a whole-model cross-field
# invariant violation (PRD §5 `_deterministic_invariants`, `loc == ()`).
_WHOLE_METADATA_FIELD = '<metadata>'


# Tier-A: the load-bearing conventional metadata keys that real writers
# (orchestrator, curator, DeterministicRunner, escalation flows) already
# depend on but that are not (yet) typed TaskMetadata fields. Skipped in
# parse_metadata's unknown-key scan below so a deliberate, documented
# convention doesn't manufacture unknown_key census noise — extra='allow'
# still preserves each value byte-for-value (I1). Blessed keys are NORMALLY
# disjoint from TaskMetadata.model_fields and _SUBMODEL_REGISTRY — a typed
# field or a registered submodel already suppresses unknown_key via
# known_fields, so blessing it too would be redundant. 'recurrence',
# 'cancel_dispositions' and 'trigger_chain' are the three deliberate overlaps:
# task 4676 / PRD docs/prds/recurring-deterministic-tasks.md R-D4,
# plans/cancel-with-children-prd.md §4.8 and
# plans/completion-driven-triggers-prd.md C2 each specify both, so the key
# stays suppressed if its registration is ever moved or made lazy, and so
# migrate_task_metadata_to_x_namespace.py refuses to x_-namespace it, which
# for a submodel-backed key with live readers is the correct refusal.
#
# gate_escalated_at / gate_escalated_preconditions / before_done_ran_at /
# before_done_verified_at / before_done_verified_pid are the
# DeterministicRunner's own stamps (CLAUDE.md "Deterministic task kind").
#
# Tier-B alias-drift keys (prd/prd_ref/prd_leaf, inv, and the three
# `related_tasks` aliases — `related_task`, `related_df_tasks`,
# `related_task_examples`) and Tier-C ad-hoc/timestamped one-off keys are
# deliberately NOT included here — they keep emitting unknown_key as a
# greppable drift signal; see docs/task-authoring.md §8 "Task metadata
# vocabulary & census" for the documented consolidation convention. (That
# section moved out of CLAUDE.md, which now only points at it; the newer
# entries below already cite the new home.)
#
# That alias list is spelled key-exact rather than globbed. It carried a
# `related_task*` wildcard until task 4303, which went false the moment
# `related_tasks` was blessed below and was independently hazardous: the
# glob also sweeps in `related_task_ids`, a DIFFERENT key with a live
# reader in `fused-memory/scripts/audit_duplicate_memories.py::
# liveness_snapshot_subject_task_ids`, and one that is MEMORY metadata
# rather than task metadata.
_BLESSED_METADATA_KEYS: frozenset[str] = frozenset(
    {
        'source',
        # retired 2026-08; stays blessed for historical carriers (docs/task-authoring.md §8).
        'modules',
        'spawn_context',
        'complexity',
        'force_full_path',
        'branch_base_sha',
        '_causation_id',
        'dry_run_proposals',
        'reblock_guard',
        'agent_id',
        'escalation_id',
        'suggestion_hash',
        'prd_path',
        'prd_task_label',
        'user_observable_signal',
        'consumer_ref',
        'substrate_confirmed',
        'human_decomposed',
        'grammar_confirmed',
        'invariants',
        'optimistic_path',
        'capability_manifest',
        # AUTOMATED task-curator combine flow (fused_memory.task_interceptor).
        # Distinct from the HUMAN content curator of the `human_curator_*` keys
        # below — two unrelated actors, deliberately not sharing a prefix.
        'curator_action',
        'curator_justification',
        'combined_at',
        # stamped by the task curator on every create its dedupe pass did not judge; the re-dedupe sweep key
        'dedupe_skipped',
        GATE_ESCALATED_AT_KEY,
        GATE_ESCALATED_PRECONDITIONS_KEY,
        'before_done_ran_at',
        'before_done_verified_at',
        'before_done_verified_pid',
        'files_tagged_at',
        # The module tagger's affirmative "no local file predicted" verdict,
        # written unconditionally as a bool in the SAME payload and by the
        # same line of code as the files_tagged_at sentinel above (task 3122).
        # Tier-A rather than parked in the x_ forward-compat namespace for
        # the same reason as that sibling: it is machine-written by an
        # orchestrator stage, not an ad-hoc one-off.
        #
        # THE WRITE PATH IS INERT ON ARRIVAL. `_MODULE_TAGGER_ENABLED` is
        # False (task 4523, commit bdcd9f5eff), guarding every production
        # call site of `Harness._tag_task_modules`, so nothing writes this
        # key: a fleet-wide census on 2026-08-28 found 0 records carrying it
        # in any of the 9 project stores, against 325 dark_factory / 269
        # reify carrying `files_tagged_at`. It is blessed, and lands, because
        # plans/module-tagger-retirement-prd.md decision 4 (Leo, 2026-08-20)
        # ratified this ordering -- 3122 lands the persistence, then task
        # 4523 (pending, blocked on 3122) deletes the write path along with
        # the tagger and re-annotates this entry historical beside
        # `files_tagged_at` (PRD decision 5). Blessing it here leaves 4523's
        # deletion diff unchanged and keeps the key from warning as
        # `unknown_key` on any record written should the constant be flipped
        # back before 4523 lands.
        #
        # There is no code READER either, and task 3121 is not one: it landed
        # with deliberately no leg for the soft-signal marker -- see
        # `orchestrator/src/orchestrator/cross_repo_gate.py::
        # classify_cross_repo`.
        'files_tagged_empty',
        # Finding-provenance family (esc-3796-1, 2026-08-17). `source_finding_id`
        # is the CANONICAL key naming the finding a task was spawned from;
        # `stage1_finding_id` is a distinct canonical key naming a Stage-1
        # finding specifically (NOT an alias of it); `origin_finding_id` is the
        # RETIRED alias, kept in the set deliberately.
        #
        # Unusually for a Tier-A entry, this family has NO code reader and NO
        # code writer — it is a pure LLM prose convention, blessed on
        # corpus-dominance grounds (source=120 tasks, stage1=33, origin=30,
        # source-x-origin overlap 0; 46 vs 2 writes since 2026-08-01). A future
        # reader who greps for a writer, finds none, and concludes these
        # entries are dead would be wrong: the corpus IS the usage. That also
        # means `origin_finding_id` never met the "already relied on by real
        # writers" criterion it was originally blessed under.
        #
        # Those figures are a point-in-time census (2026-08-17), not an
        # invariant, so this comment is deliberately their SINGLE in-repo copy:
        # docs/task-authoring.md §8 and the dedicated test's docstring cite
        # esc-3796-1 instead of restating them. A re-census updates here and
        # the ruling — nowhere else.
        #
        # The retired alias STAYS because 30 landed tasks carry it, most
        # terminal and mechanically un-rewritable (task 3796 rejected data
        # migration). Removing it would manufacture exactly the unknown_key
        # census noise this change exists to eliminate. Blessing remains
        # reversible if a later ruling consolidates the family (precedent:
        # commit 84e3b4cd75).
        'source_finding_id',
        'stage1_finding_id',
        'origin_finding_id',
        # `related_memory_ids` is the memory-ids half of the SAME family
        # (esc-3796-1, task 4373): where the id-trio above names WHICH finding
        # a task came from, this names the memory ids that finding cites. Two
        # facts carry the ruling. It already exists and co-occurs 100% with
        # `source_finding_id` — task 3796 itself carries exactly that shape —
        # so it is not a new invention; and the corpus had already forked into
        # 10 plural memory-id spellings, so the remedy is to canonicalize the
        # strongest EXISTING one rather than mint an 11th. `origin_memory_ids`
        # was considered and rejected (one task, 3107, cancelled).
        #
        # Like the trio, it has NO code reader and NO code writer. After task
        # 4373 the recon Stage 1/2 PROMPT is its writer — a future reader who
        # greps for a code writer, finds none, and prunes the entry as dead
        # would be wrong in the same way.
        'related_memory_ids',
        # `related_tasks` is the canonical Tier-B cross-reference spelling
        # (task 4303). docs/task-authoring.md §8's Tier-B table already
        # designates it the key authors migrate TOWARD, with `related_task`,
        # `related_df_tasks` and `related_task_examples` as the warning
        # aliases — but the canonical itself was unblessed, so an author who
        # followed the documentation exactly still minted a `code=unknown_key`
        # census line, and the drift signal could not discriminate "used an
        # alias" from "used the canonical spelling". It was the SOLE violation
        # of that invariant: prd_path, prd_task_label, invariants and
        # source_finding_id — every other key in the table's Canonical column
        # — were already blessed. The invariant is now machine-pinned by
        # tests/scripts/test_task_authoring_tier_b_canonical_keys.py.
        #
        # THE READER VERDICT IS NEGATIVE, AND THE ENTRY IS BLESSED ANYWAY.
        # There is no code reader, no code writer, and `git log -S` over every
        # source tree shows the key has never existed in code in this repo's
        # history. Unlike `related_memory_ids` above — whose writer is the
        # recon Stage 1/2 PROMPT after task 4373 — no live prompt instructs it
        # either. The empirical writer is an LLM prose convention; the corpus
        # `source` values are review-suggestion-backfill 144,
        # prd-decomposition 17, escalation-info 15, agent-followup 9,
        # unblock-triage 8, escalation-watcher 7, reconciliation-stage2 6, with
        # 162 carrying no `source` at all. As with the finding-provenance
        # family above, a future reader who greps for a reader or a writer,
        # finds none, and prunes this entry as dead would be WRONG: the corpus
        # IS the usage. It is blessed on the esc-3796-1 corpus-dominance
        # precedent, under which `source_finding_id` was blessed at 120 tasks.
        #
        # Census (2026-08-31, measured with the submodel registrations
        # imported): 469 of 4748 dict-metadata tasks carry it — rank #1 among
        # unknown_key spellings, against 209 for the next contributor
        # (`merge_first_enqueued_at`). 326 of those carriers (69.5%) also carry
        # `done_provenance`. Value shapes: 432 list, 37 bare str. Status split:
        # done 328, cancelled 22, pending 94, deferred 15, in-progress 10.
        # These are a point-in-time snapshot of a GROWING corpus, not an
        # invariant — the count moved 437 (2026-08-16) -> 445 -> 469 across
        # three measurements, and carriers were still being written on the day
        # of the last one. As with the entries above, this comment is
        # deliberately their SINGLE in-repo copy: the dedicated test's
        # docstring and docs/task-authoring.md §8 cite it rather than restate
        # the figures, because a measurement kept in three places ages into two
        # stale copies.
        #
        # BLESSED RATHER THAN RETIRED, so the fork is not re-litigated. Two
        # measured reasons beyond the precedent. (1) docs §8 designates this
        # the canonical spelling authors migrate toward, so retiring it inverts
        # live authoring guidance for four spellings at once and leaves the
        # three aliases with nowhere to migrate. (2) Retirement is structurally
        # impossible today: ~70% of carriers hold `done_provenance` and are
        # unwritable under the presence-only write-authority floor until task
        # 3777 lands, and sweeping only the writable remainder is exactly the
        # vocabulary fork docs §8 already rules out for task 4302 as "a fifth
        # of the benefit".
        #
        # BLESSED RATHER THAN PROMOTED TO A TYPED FIELD, which is the
        # non-obvious half and the same argument that decided `execution_class`
        # below. The corpus values are heterogeneous — 432 list against 37
        # bare str — so a typed `list[str]` would raise on every metadata
        # write to those 37 under direction='write', enforce=True, permanently,
        # because most are terminal and unrepairable under the same
        # `done_provenance` floor that blocks the retirement sweep.
        #
        # INTENDED CONSEQUENCE: `validate_migration_keys` in
        # fused-memory/scripts/migrate_task_metadata_to_x_namespace.py refuses
        # Tier-A blessed keys, so that script will now refuse to x_-namespace
        # this key (--force overrides). Correct under this ruling — it closes
        # the retirement path in code, not merely in prose.
        'related_tasks',
        'spawned_from',
        'program',
        'program_stream',
        'stream',
        # Cross-repo deliverable marker (task 3004): set by the fused-memory submit
        # path when a task's metadata.files are ALL owned by one other registered
        # project, read by the orchestrator pre-merge narrowing gate (routes to
        # OutcomeKind.plan_files_cross_repo instead of flagging 'files not touched').
        'cross_repo',
        'cross_repo_project',
        # Human-curator gate contract (task 3341): `human_curator_gate` marks a
        # pure deterministic gate whose resolution requires human CONTENT
        # adjudication, not merely a closed escalation record;
        # `human_curator_adjudicated_at` is the ISO-8601 stamp that proves the
        # per-entry review happened. Both are read by DeterministicRunner's
        # pure-gate resume guard, which refuses to drive such a task to done
        # when the marker is set and the stamp is absent or not a non-empty
        # string (task 3181 is the incident: an auto-resolved gate escalation
        # was treated as proof the curator work had been done).  The stamp
        # carries the `human_curator_` prefix rather than the bare `curator_`
        # one above precisely so the human content curator is not conflated
        # with the automated task curator.
        HUMAN_CURATOR_GATE_KEY,
        HUMAN_CURATOR_ADJUDICATED_AT_KEY,
        # Orchestrator block-stamp (task 3697): written by workflow.py
        # `_mark_blocked` on every block, read by agents/briefing.py for the
        # stale-briefing check; 78 tasks carry it (census 2026-08-06). The
        # writer symbol is named because that is what a future reader greps
        # for when deciding whether the key is still machine-written.
        # Promoted rather than x_-renamed because it is machine-written
        # against a live reader — renaming it on one task would fork the
        # vocabulary and be re-added on the next block.
        'last_blocked_at',
        # Merge-lane machine stamps (task 5281). This is the SINGLE in-repo
        # copy of their census, a point-in-time snapshot of a growing corpus.
        # `merge_phase_liveness` (task 2991): written by
        # orchestrator/src/orchestrator/workflow.py::TaskWorkflow::_stamp_merge_phase_entered
        # at merge entry and on every retry attempt, cleared by
        # ::_clear_merge_phase_entered. No in-tree reader since task 3002
        # (c8d53ef10f) retired harness._has_fresh_merge_phase; task 9614
        # retires the writer, after which it stays blessed for historical
        # carriers. Not x_-renamed: the live writer re-adds the bare key on the
        # next merge entry.
        # `merge_first_enqueued_at`: no writer since task 2172 (54944f69ff,
        # 2026-07-07) moved the stamp to RetryLedger.merge_first_enqueued_at.
        # Its reader is the legacy fast path in
        # workflow.py::TaskWorkflow::_stamp_first_merge_enqueue, which adopts
        # a numeric top-level value. Blessed for historical carriers on the
        # 'modules' precedent: an x_ rename would blind that reader and mean
        # surgery on 209 done records.
        # Census 2026-11-15 (dark_factory tasks.db, submodel registrations
        # imported): merge_first_enqueued_at 209 carriers, all done, all float,
        # 207 with done_provenance, 0 also carrying the retry_ledger value
        # (also 209 on 2026-08-31, so frozen); merge_phase_liveness 107
        # carriers (done 101, pending 4, in-progress 1, cancelled 1), all
        # {entered_at: str}. Together: 316 unknown_key lines.
        'merge_first_enqueued_at',
        'merge_phase_liveness',
        # recurrence (task 4676, PRD docs/prds/recurring-deterministic-tasks.md
        # R-D4), trigger_chain (below) and cancel_dispositions (below) are the
        # blessed keys that are also registered submodels — see the header note
        # above on why the overlap is deliberate.
        'recurrence',
        # plans/completion-driven-triggers-prd.md C2: the chain record, and the
        # runner stamps of C1 written by
        # orchestrator/src/orchestrator/predicate_recheck.py::PREDICATE_RECHECK_KEY
        # and ::PREDICATE_VERDICT_KEY.
        TRIGGER_CHAIN_KEY,
        'predicate_recheck',
        'predicate_verdict',
        # Recon-stage execution-class discriminator (task 3780): machine-read
        # by live guards at the fused-memory submit boundary, with real
        # dispatch consequences rather than decorative ones. Readers, named
        # because that is what a future reader greps when deciding whether the
        # key is still load-bearing (all re-verified 2026-08-18):
        # `execution_class_guard.execution_class_error` (the recon-stage submit
        # gate), `operational_routing_guard` (coerces 'operational'/'decision'
        # to task_kind='deterministic' + always_escalates),
        # `routing_intent_guard` / `operational_suggestion_guard`
        # (`_EXEMPT_EXECUTION_CLASSES`), `operational_ask_registry`
        # (`_BOUNDARY_OWNED_EXECUTION_CLASSES`), `task_interceptor`
        # (`_GATE_MARKER_KEYS`, consumed by `_is_gate_metadata` /
        # `_candidate_from_kwargs`) and `task_curator` (decision-cache key).
        #
        # Census (2026-08-18): 336 of 4204 dict-metadata tasks carry it —
        # code_tdd 196, operational 126, decision 12, implementation 2. As with
        # the finding-provenance entries above, this comment is deliberately
        # the SINGLE in-repo copy of those figures: the dedicated test's
        # docstring and docs/task-authoring.md §8 cite the reasoning and point
        # here instead, so a re-census updates one place.
        #
        # BLESSED rather than promoted to a typed field, even though
        # recon_self_model.EXECUTION_CLASSES looks like a closed vocabulary.
        # Two reasons, and the next reader will re-litigate this without them.
        # (1) The note on `operational_mode` above already records that
        # execution_class is validated only by a guard conditional on
        # recon-stage caller identity — logic a pydantic field validator cannot
        # express — and contrasts operational_mode as the caller-INDEPENDENT
        # rule a Literal can carry. (2) The vocabulary is not actually closed in
        # the data: tasks 3623 and 3624 carry 'implementation', and both are
        # `done` carrying done_provenance, so a Literal would raise on every
        # metadata write to them (direction='write', enforce=True) and they are
        # unrepairable until task 3777 lifts the presence-only write-authority
        # floor.
        'execution_class',
        # Written by shared/src/shared/pure_gate_provenance.py::pure_gate_stamped when a
        # conversion rewrites a submission's routing; values:
        # shared/src/shared/pure_gate_provenance.py::PureGateTrigger.
        PURE_GATE_FROM_KEY,
        # Merge-queue priority-lane selector (task 4888). The sole input to
        # lane selection anywhere in the system, and the only way a task can
        # ask to be merged ahead of the normal queue. Writers and reader are
        # named because that is what a future reader greps when deciding
        # whether the key is still load-bearing (all re-verified 2026-09-17):
        # writers `orchestrator/src/orchestrator/merge_lane/worker.py::
        # SpeculativeMergeWorker::_spawn_main_health_fix_task` (auto-heal
        # main-health fix task, 'high'), `orchestrator/src/orchestrator/
        # offline_lane_filing.py::build_lane_fix_task_arguments` and
        # `::build_lane_command_task_arguments` (offline-lane fix tasks,
        # 'normal') and `orchestrator/src/orchestrator/workflow.py::
        # TaskWorkflow::_spawn_main_health_fix_task` (fix-main brief, 'high'),
        # plus the operator tool `escalation/src/escalation/server.py::
        # merge_relane` (task 5246, either value, on every task it re-lanes);
        # reader `orchestrator/src/orchestrator/merge_lane/worker.py::
        # lane_for_task_metadata` ->
        # `orchestrator/src/orchestrator/merge_lane/intake.py::normalize_lane`,
        # consumed at
        # `orchestrator/src/orchestrator/workflow.py::TaskWorkflow::
        # _submit_to_merge_queue` to set `MergeRequest.lane` and -- as of this
        # task -- by `escalation/src/escalation/merge_lane_resolution.py::
        # resolve_merge_lane` on the MCP submit path.
        #
        # THE BLESSING GROUND IS NOT CORPUS VOLUME, unlike the
        # finding-provenance and `related_tasks` entries above. Census
        # (2026-08-20): FOUR carriers -- tasks 3875, 4221, 4289, 4471, values
        # {normal: 3, high: 1} -- which on volume alone would decide nothing.
        # It rests on the other two criteria in docs/task-authoring.md
        # "Promoting a convention": LOAD-BEARING (above) and STABLE (a closed
        # two-value vocabulary, `MERGE_LANES = ('high', 'normal')`). As with
        # the entries above, this comment is deliberately the SINGLE in-repo
        # copy of those figures -- the doc cites this entry rather than
        # restating them, so a re-census updates one place.
        #
        # BLESSED RATHER THAN PROMOTED TO A TYPED `Literal['normal', 'high']`,
        # which is tempting here precisely because the vocabulary IS closed.
        # Declined on the `execution_class` precedent below: a Literal raises
        # on every metadata write to an out-of-vocabulary carrier under
        # direction='write', enforce=True, permanently, because terminal tasks
        # are unrepairable under the `done_provenance` write-authority floor --
        # and task 4888 deliberately GROWS this population via the new
        # `merge_request(lane=...)` parameter. The typo the stronger form would
        # catch is caller intent, and that path is now guarded where it
        # actually lives: `merge_request` rejects an unknown CALLER-supplied
        # lane loudly with `code='invalid_lane'`, while an inherited metadata
        # value still normalises silently.  Why those two differ is stated
        # once, in `escalation/src/escalation/merge_lane_resolution.py`, on
        # the same one-place rule as the census figures above.
        'merge_lane',
        # The scheduler's durable pending-wait anchor (task 3816, PRD
        # plans/scheduler-dispatch-scoring-and-lock-layer-prd.md §C1).
        #
        # `pending_since` is an ISO-8601 UTC wall-clock stamp in the same
        # format `updated_at` uses, written by the fused-memory status
        # chokepoint on every `* -> pending` landing -- writer
        # `fused-memory/src/fused_memory/backends/sqlite_task_backend.py::
        # stamp_pending_since`, the one shared implementation called from
        # `add_task`, `set_task_status` and `set_status_and_stamp_audit`. It
        # is READ back by the orchestrator scheduler's age term (task beta)
        # and the watchdog idle clock (task delta), so it is load-bearing on
        # both sides -- the same machine-written-stamp profile as
        # `last_blocked_at` and `files_tagged_at` above, and blessed on the
        # same "Promoting a convention" grounds.
        #
        # `pending_since_backfilled` is the marker written ONLY by the
        # one-shot v4 -> v5 migration, which anchors the legacy pending
        # population from `updated_at`. That deliberately UNDER-ages those
        # rows (PRD design decision 4: never over-ages, so it cannot
        # manufacture a queue jump); the marker exists so the distortion
        # stays countable instead of invisible.
        'pending_since',
        'pending_since_backfilled',
        # Ledger entry for a terminal write that honoured an explicit
        # claimant (task 4866). Writer `fused-memory/src/fused_memory/
        # middleware/task_interceptor.py::_claimant_exception_entry` via
        # `_apply_status_transition`; consumer the detection gauge's ledger
        # classification (docs/prds/claimant-invariant-detection.md D-5, E-2).
        # A permanent machine stamp: unblessed, every carrier would emit
        # unknown_key census noise.
        'claimant_exception',
        # The harness's audit-trail rotation rollup (task 5771, docs/task-authoring.md
        # §10): written and read back only by
        # `fused-memory/src/fused_memory/reconciliation/audit_trail_rotation.py`.
        'audit_trail_rotation',
        # Plan task-text provenance mirror (task 4031): written by orchestrator
        # TaskWorkflow._mirror_plan_text_fp at plan authoring; read by
        # fused-memory's amendment advisory (task 4034).
        'plan_text_fp',
        'plan_authored_at',
        # The sha-independent main-break signature a fix-main task owns (task 5471):
        # written by orchestrator/src/orchestrator/main_health_fix_owner.py, which
        # also reads it back through find_tasks_by_metadata as its dedupe key.
        'main_health_signature',
        # The PTODO findings a healing task carries (task 5796): written by
        # orchestrator/src/orchestrator/ptodo_liveness_sweep.py, which also reads it
        # back through find_tasks_by_metadata as its dedupe key.
        'ptodo_fingerprints',
        # The cancelled parent's superseders (plans/cancel-with-children-prd.md
        # §4.8). Writer: the cancel gate, task β; validated there by
        # shared/src/shared/cancel_dispositions.py::parse_superseded_by. Readers:
        # the residue backstop, get_cancel_children and /review phase 3.
        'superseded_by',
        # Each child's per-parent disposition record; also a registered list
        # submodel (one of the three deliberate overlaps, header note above). Writer:
        # the cancel gate, task β. Readers: the residue backstop,
        # get_cancel_children (existing_disposition) and /review phase 3.
        'cancel_dispositions',
        # shared/src/shared/filing_origin.py: the follow-up parent edge reads it.
        FILED_FROM_PROJECT_KEY,
        # TaskWorkflow._note_unfiled_suggestions writes it additively (task 8031); shape: orchestrator/src/orchestrator/review_suggestions/not_filed.py::UnfiledSuggestion.
        'review_suggestions_not_filed',
    }
)


def is_known_metadata_key(key: str) -> bool:
    """A typed field, a registered submodel slice or a Tier-A blessed key; never ``x_``."""
    return key in TaskMetadata.model_fields or key in _SUBMODEL_REGISTRY or key in _BLESSED_METADATA_KEYS


def _cardinality_mismatch_message(
    key: str, cardinality: SubmodelCardinality, raw: object
) -> str:
    """Describe a registered slice whose value is the wrong SHAPE (task 4142).

    Built once and used for both the ``TypeError`` raised under
    ``write``+``enforce`` and the ``wrong_cardinality`` :class:`SchemaWarning`
    otherwise, so the two can never drift.
    """
    expected = 'a single JSON object' if cardinality == 'dict' else 'a list of JSON objects'
    return (
        f'metadata.{key} is registered with cardinality {cardinality!r}, so its '
        f'value must be {expected}; got {type(raw).__name__}'
    )


def parse_metadata(
    blob: object,
    *,
    direction: Literal['read', 'write'],
    enforce: bool = False,
) -> tuple[TaskMetadata, list[SchemaWarning]]:
    """Parse a task's ``metadata`` JSON blob into a validated :class:`TaskMetadata`.

    The single parser for the ``metadata`` column (PRD §5), replacing eight
    ad-hoc parsers. ``direction``/``enforce`` govern the failure policy for
    malformed input — unparseable JSON, invalid typed sub-models, unknown
    top-level keys — which is layered on top of this happy-path core:

    * ``blob is None`` -> an empty, all-defaults ``TaskMetadata`` (benign-absent).
    * ``blob`` is a JSON string -> ``json.loads`` then handled as a dict.
    * ``blob`` is a dict -> migrated (:func:`apply_migrations`), any
      registered sub-model slice (:data:`_SUBMODEL_REGISTRY`) present in it
      is validated and swapped in as a typed instance, then the whole thing
      is validated as :class:`TaskMetadata`. A slice's value must match the
      shape its registration declared (``cardinality``, see
      :func:`register_metadata_submodel`): a list for a ``'dict'`` slice, or
      a non-list for a ``'list'`` slice, is a ``wrong_cardinality`` finding
      rather than a validated value — reported under the same failure policy
      as any other malformed slice, and distinct from ``invalid_submodel``
      (which means the shape was right but an element/field failed).
    * any other value, including a JSON string that decodes to a non-object,
      is a ``not_an_object`` finding under the failure policy below.

    Failure policy (never the old silent-``{}`` discard — I4): ``write`` with
    ``enforce=True`` raises (``ValueError``/``ValidationError``) on malformed
    input; every other case (``read``, or ``write`` with ``enforce=False``)
    emits a :class:`SchemaWarning` and returns a best-effort model that
    retains the raw offending value so round-trip preservation (I1) holds.
    Unknown top-level keys are never rejected — only warned (``x_``-prefixed
    keys are the silent forward-compat namespace).
    """
    if blob is None:
        return TaskMetadata(), []

    warnings: list[SchemaWarning] = []

    decoded: object
    if isinstance(blob, str):
        try:
            decoded = json.loads(blob)
        except ValueError as exc:
            if direction == 'write' and enforce:
                raise
            warnings.append(
                SchemaWarning(
                    field=_WHOLE_METADATA_FIELD,
                    code='unparseable_json',
                    message=f'metadata is not valid JSON: {exc}',
                )
            )
            return TaskMetadata(), warnings
    else:
        decoded = blob

    if not isinstance(decoded, dict):
        if direction == 'write' and enforce:
            raise TypeError(f'metadata must be a JSON object, got {type(decoded).__name__}')
        warnings.append(
            SchemaWarning(
                field=_WHOLE_METADATA_FIELD,
                code='not_an_object',
                message=f'metadata is not a JSON object: got {type(decoded).__name__}',
            )
        )
        return TaskMetadata(), warnings

    parsed: dict = apply_migrations(decoded)

    for key, submodel in _SUBMODEL_REGISTRY.items():
        if key not in parsed:
            continue
        raw = parsed[key]
        # The slice's DECLARED shape, fail-closed for a key that never
        # declared one (register_metadata_submodel's 'dict' default).
        cardinality = _SUBMODEL_CARDINALITY.get(key, 'dict')
        if isinstance(raw, list) != (cardinality == 'list'):
            # Task 4142: the slice's value is the wrong SHAPE for what its
            # registration declared. Deliberately SYMMETRIC — both directions
            # are the same silent-acceptance defect:
            #
            #  * a LIST for a 'dict' slice: the list arm below used to run for
            #    EVERY registered key, so it validated element-wise into a
            #    typed list and emitted NO warning — invisible to both the
            #    `task_metadata.schema_warning` census and the enforce=True
            #    write gate. The resulting non-dict metadata.milestone then
            #    made scheduler._milestone_time_gated fail-safe-withhold the
            #    task from dispatch indefinitely, with no escalation path.
            #  * a NON-LIST for a 'list' slice: it validated quietly into a
            #    SINGLE model instance, and delivered_checks' consumer
            #    (verify_delivered_checks_on_main) ITERATES the value — so an
            #    accepted dict iterates its string KEYS and yields garbage
            #    checks against a mark-done gate.
            #
            # A shape violation is not an element failure, so it gets its own
            # code rather than 'invalid_submodel'.
            if direction == 'write' and enforce:
                raise TypeError(_cardinality_mismatch_message(key, cardinality, raw))
            warnings.append(
                SchemaWarning(
                    field=key,
                    code='wrong_cardinality',
                    message=_cardinality_mismatch_message(key, cardinality, raw),
                )
            )
            # No reassignment of `parsed`: the raw value survives into
            # model_extra so model_dump() re-emits it verbatim (I1) — the
            # same retain-on-warn shape the invalid_submodel arm uses.
            continue
        try:
            if isinstance(raw, list):
                # A slice declared cardinality='list' (currently only
                # capability_manifest's delivered_checks) is a list of
                # mappings rather than a single mapping — validate each
                # element independently and swap in the typed list. The
                # comprehension raises on the first bad element (TypeError
                # for a non-mapping item, ValidationError for a mapping that
                # fails the model), which aborts before `parsed` is
                # reassigned below, so a malformed list is retained
                # wholesale — same as the dict path.
                parsed = {**parsed, key: [submodel(**item) for item in raw]}
            else:
                # `submodel(**raw)` raises TypeError (not ValidationError)
                # when the slice's value isn't a mapping at all (e.g. a
                # str) — caught alongside ValidationError so a non-mapping
                # slice is absorbed by the same warn-or-raise policy as any
                # other malformed sub-model, never escaping uncaught in
                # read or write+enforce=False.
                parsed = {**parsed, key: submodel(**raw)}
        # ValueError covers ValidationError (its subclass) and the bare
        # ValueError a RootModel submodel (DeferralRecord, CancelDispositionEntry)
        # raises when the stored mapping carries a `root` key beside others.
        except (TypeError, ValueError) as exc:
            if direction == 'write' and enforce:
                raise
            warnings.append(SchemaWarning(field=key, code='invalid_submodel', message=str(exc)))

    try:
        model = TaskMetadata(**parsed)
    except ValidationError as exc:
        if direction == 'write' and enforce:
            raise
        # loc[0] is only ever a top-level dict key (hence `str`) for a
        # per-field error on this model; a whole-model error (e.g. the
        # deterministic invariant) has an empty loc, filtered out below.
        # Grouping messages by field also scopes each field's warning to
        # only its own errors, rather than the full multi-error exception
        # dump (which would otherwise repeat every offending field's text
        # in every one of that blob's warnings).
        errors_by_field: dict[str, list[str]] = {}
        for err in exc.errors():
            loc = err['loc']
            if loc and isinstance(loc[0], str):
                errors_by_field.setdefault(loc[0], []).append(str(err['msg']))
        offending = set(errors_by_field)
        if offending:
            remainder = {k: v for k, v in parsed.items() if k not in offending}
            try:
                model = TaskMetadata(**remainder)
            except ValidationError:
                # Popping the offending keys wasn't sufficient (e.g. a second,
                # independent invariant still trips) — fall back to a fully
                # raw, unvalidated model rather than raising.
                model = TaskMetadata.model_construct(**parsed)
            else:
                # Reattach the raw values via model_extra so model_dump
                # re-emits them verbatim (I1), rather than losing them to
                # the popped-and-revalidated remainder.
                extra = model.__pydantic_extra__
                if extra is not None:
                    for key in offending:
                        extra[key] = parsed[key]
            for key in offending:
                warnings.append(
                    SchemaWarning(
                        field=key,
                        code='invalid_field',
                        message='; '.join(errors_by_field[key]),
                    )
                )
        else:
            # A whole-model error (e.g. the deterministic cross-field
            # invariant) has no single offending key to pop; skip validation
            # entirely but keep every given value.
            model = TaskMetadata.model_construct(**parsed)
            warnings.append(
                SchemaWarning(
                    field=_WHOLE_METADATA_FIELD, code='invalid_metadata', message=str(exc)
                )
            )

    for key in parsed:
        if is_known_metadata_key(key) or key.startswith('x_'):
            continue
        warnings.append(
            SchemaWarning(
                field=key, code='unknown_key', message=f'unrecognised metadata key {key!r}'
            )
        )

    return model, warnings
