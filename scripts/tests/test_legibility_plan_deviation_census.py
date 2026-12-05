"""Tests for scripts/legibility/plan_deviation_census.py — the nightly
plan-deviation census (plans/plan-deviation-recording-prd.md D8-D11).

Imports use the package form, `from legibility import plan_deviation_census
as mod` (scripts/tests/conftest.py puts scripts/ on sys.path), so every class
this file builds is the very class the module uses.

Every MCP side effect (`call_tool`) is ALWAYS a recording fake in this file:
no test reaches a real escalation server. State files land under the per-test
legibility state root conftest.py's autouse fixture installs.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

import pytest
import yaml
from escalation.disposition import ObservationConsumed
from escalation.models import NOTE_TO_FILE_CLASS, Escalation
from fastmcp import Client
from legibility import alarm, nightly, state_docs, trickle_state
from legibility import config as config_mod
from legibility import plan_deviation_census as mod
from orchestrator.artifacts import TaskArtifacts
from orchestrator.mcp import plan_tools
from shared.plan_deviation import DEVIATION_KINDS, DeviationRecord
from shared.testing_mcp_stub import StubMcpServer
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

_LOGGER = 'legibility.plan_deviation_census'

NOW = datetime(2026, 10, 25, 12, 0, tzinfo=UTC)
HORIZON = NOW - timedelta(days=28)

SHIPPED_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / 'docs' / 'legibility' / 'legibility.yaml'
)


def _write_config(tmp_path: Path, *, block: object = None) -> Path:
    doc: dict[str, object] = {
        'project_id': 'testproj',
        'project_root': str(tmp_path),
        'escalation_port': 8199,
        'cwd_prefixes': [str(tmp_path / 'work')],
    }
    if block is not None:
        doc['plan_deviation_census'] = block
    path = tmp_path / 'legibility.yaml'
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding='utf-8')
    return path


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record for record in caplog.records
        if record.name == _LOGGER and record.levelno == logging.WARNING
    ]


# ---------------------------------------------------------------------------
# settings validation — settings_from_mapping never raises and falls back
# per field, reporting every rejection in one WARNING
# ---------------------------------------------------------------------------

def test_settings_none_returns_defaults_silently(caplog):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)

    settings = mod.settings_from_mapping(None)

    assert settings == config_mod.PlanDeviationCensus()
    assert settings.enabled is True
    assert settings.rate_rise_factor == 2.0
    assert settings.min_records == 10
    assert settings.pattern_share == 0.5
    assert settings.prose_only_min == 3
    assert settings.cooldown_days == 7
    assert settings.horizon_days == 28
    assert settings.meta_roots == ('.worktrees/.task-meta',)
    assert _warnings(caplog) == []


def test_settings_valid_overrides_apply_verbatim(caplog):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)

    settings = mod.settings_from_mapping({
        'enabled': False,
        'rate_rise_factor': 3,
        'min_records': 5,
        'pattern_share': 0.6,
        'prose_only_min': 2,
        'cooldown_days': 3,
        'horizon_days': 35,
        'meta_roots': ['a', '/abs/b'],
    })

    assert isinstance(settings, config_mod.PlanDeviationCensus)
    assert settings.enabled is False
    assert settings.rate_rise_factor == 3
    assert settings.min_records == 5
    assert settings.pattern_share == 0.6
    assert settings.prose_only_min == 2
    assert settings.cooldown_days == 3
    assert settings.horizon_days == 35
    assert settings.meta_roots == ('a', '/abs/b')
    assert _warnings(caplog) == []


def test_settings_bad_fields_fall_back_per_field_in_one_warning(caplog):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)
    defaults = config_mod.PlanDeviationCensus()

    settings = mod.settings_from_mapping({
        'rate_rise_factor': '2.0',
        'min_records': True,
        'pattern_share': 1.5,
        'prose_only_min': -1,
        'horizon_days': 7,
        'meta_roots': 'x',
        'enabled': 'yes',
        'rate_rise_factr': 4.0,
        'cooldown_days': 4,
    })

    assert settings.rate_rise_factor == defaults.rate_rise_factor
    assert settings.min_records == defaults.min_records
    assert settings.pattern_share == defaults.pattern_share
    assert settings.prose_only_min == defaults.prose_only_min
    assert settings.horizon_days == defaults.horizon_days
    assert settings.meta_roots == defaults.meta_roots
    assert settings.enabled == defaults.enabled
    assert settings.cooldown_days == 4
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    for key in (
        'rate_rise_factor', 'min_records', 'pattern_share', 'prose_only_min',
        'horizon_days', 'meta_roots', 'enabled', 'rate_rise_factr',
    ):
        assert key in message
    assert 'cooldown_days' not in message


def test_settings_zero_cooldown_is_rejected(caplog):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)

    settings = mod.settings_from_mapping({'cooldown_days': 0})

    assert settings.cooldown_days == config_mod.PlanDeviationCensus().cooldown_days
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert 'cooldown_days' in warnings[0].getMessage()


def test_settings_non_mapping_block_returns_defaults_with_one_warning(caplog):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)

    settings = mod.settings_from_mapping(['enabled', False])

    assert settings == config_mod.PlanDeviationCensus()
    assert len(_warnings(caplog)) == 1


def test_garbage_block_never_fails_config_load(tmp_path):
    block = {
        'enabled': 'sometimes',
        'rate_rise_factor': None,
        'min_records': [1, 2],
        'meta_roots': {'not': 'a list'},
    }

    cfg = config_mod.load_config(_write_config(tmp_path, block=block))

    assert cfg.plan_deviation_census == block


def test_shipped_config_block_is_accepted_without_warning(caplog):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)
    cfg = config_mod.load_config(SHIPPED_CONFIG_PATH)

    assert isinstance(cfg.plan_deviation_census, dict)
    settings = mod.settings_from_mapping(cfg.plan_deviation_census)

    assert settings == config_mod.PlanDeviationCensus()
    assert _warnings(caplog) == []


# ---------------------------------------------------------------------------
# readers — plan.json step deviations (stat before read) and archived
# plan-deviation notes in the escalation queue
# ---------------------------------------------------------------------------

def _deviation(
    *, recorded_at: datetime, kind: str = 'wrong_inference', prose_only: bool = False,
) -> dict:
    return DeviationRecord(
        kind=kind,
        observed='observed',
        expected='expected',
        action_taken='action',
        prose_only=prose_only,
        note='note',
        recorded_at=recorded_at.isoformat(),
        recorded_by=None,
    ).to_dict()


def _set_mtime(path: Path, mtime: datetime) -> None:
    os.utime(path, (mtime.timestamp(), mtime.timestamp()))


_DOC_TASK_ID = object()


def _write_plan(
    root: Path,
    lane: str,
    *,
    steps: Sequence[Sequence[object]] = (),
    prerequisites: Sequence[Sequence[object]] = (),
    mtime: datetime = NOW,
    task_id: object = _DOC_TASK_ID,
    finalized_at: datetime | None = None,
) -> Path:
    """A plan.json under ``<root>/<lane>/`` whose items each carry one
    ``deviations`` list. Its ``task_id`` defaults to ``doc-<lane>``, which
    deliberately differs from *lane*; any other value is written verbatim,
    and ``None`` omits the key."""
    path = root / lane / 'plan.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    doc: dict[str, object] = {
        'prerequisites': [
            {'id': f'pre-{n}', 'deviations': list(entries)}
            for n, entries in enumerate(prerequisites, start=1)
        ],
        'steps': [
            {'id': f'step-{n}', 'deviations': list(entries)}
            for n, entries in enumerate(steps, start=1)
        ],
    }
    if task_id is _DOC_TASK_ID:
        doc['task_id'] = f'doc-{lane}'
    elif task_id is not None:
        doc['task_id'] = task_id
    if finalized_at is not None:
        doc['_finalized_at'] = finalized_at.isoformat()
    path.write_text(json.dumps(doc), encoding='utf-8')
    _set_mtime(path, mtime)
    return path


def _write_raw_plan(root: Path, lane: str, data: bytes, *, mtime: datetime) -> Path:
    path = root / lane / 'plan.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    _set_mtime(path, mtime)
    return path


def _sorted(records: Sequence[mod.CensusRecord]) -> list[mod.CensusRecord]:
    return sorted(records, key=lambda r: (r.task_id, r.recorded_at))


def test_plan_reader_reads_step_and_prerequisite_deviations_across_roots(tmp_path):
    root_a = tmp_path / '.worktrees' / '.task-meta'
    root_b = tmp_path / 'other-meta'
    step_at = NOW - timedelta(days=1)
    pre_at = NOW - timedelta(days=2)
    other_at = NOW - timedelta(days=3)
    _write_plan(
        root_a, '101',
        steps=[[_deviation(recorded_at=step_at, kind='wrong_inference')], []],
        prerequisites=[[_deviation(recorded_at=pre_at, kind='other', prose_only=True)]],
    )
    _write_plan(root_b, '102', steps=[[_deviation(recorded_at=other_at, kind='never_checked_fact')]])
    _write_plan(root_b, '103')

    corpus = mod.read_plan_deviations([root_a, root_b], horizon=HORIZON)

    assert _sorted(corpus.records) == [
        mod.CensusRecord(
            task_id='doc-101', recorded_at=pre_at, kind='other', prose_only=True,
            source=mod.RecordSource.PLAN_STEP,
        ),
        mod.CensusRecord(
            task_id='doc-101', recorded_at=step_at, kind='wrong_inference', prose_only=False,
            source=mod.RecordSource.PLAN_STEP,
        ),
        mod.CensusRecord(
            task_id='doc-102', recorded_at=other_at, kind='never_checked_fact', prose_only=False,
            source=mod.RecordSource.PLAN_STEP,
        ),
    ]
    for record in corpus.records:
        assert record.recorded_at.utcoffset() == timedelta(0)
    assert corpus.opened == 3
    assert corpus.skipped == 0


def test_plan_reader_skips_files_older_than_the_horizon_without_opening_them(tmp_path):
    root = tmp_path / '.worktrees' / '.task-meta'
    stale = HORIZON - timedelta(days=1)
    _write_plan(
        root, '201',
        steps=[[_deviation(recorded_at=NOW - timedelta(days=1))]],
        mtime=stale,
    )
    _write_raw_plan(root, '202', b'\xff not json at all {', mtime=stale)
    _write_plan(root, '203', steps=[[_deviation(recorded_at=NOW - timedelta(days=1))]])

    corpus = mod.read_plan_deviations([root], horizon=HORIZON)

    assert [record.task_id for record in corpus.records] == ['doc-203']
    assert corpus.opened == 1
    assert corpus.skipped == 0


def test_plan_reader_counts_bad_files_and_bad_entries_without_aborting(tmp_path):
    root = tmp_path / '.worktrees' / '.task-meta'
    kept_at = NOW - timedelta(days=1)
    _write_raw_plan(root, '301', b'{"steps": [', mtime=NOW)
    _write_raw_plan(root, '302', b'\xff\xfe\x00garbage', mtime=NOW)
    _write_plan(
        root, '303',
        steps=[[
            'not a dict',
            {**_deviation(recorded_at=kept_at), 'recorded_at': 'not-a-date'},
            {**_deviation(recorded_at=kept_at), 'kind': 'bogus_kind'},
            {**_deviation(recorded_at=kept_at), 'prose_only': 'yes'},
            _deviation(recorded_at=kept_at, kind='prediction_falsified'),
        ]],
    )

    corpus = mod.read_plan_deviations([root], horizon=HORIZON)

    assert corpus.records == (
        mod.CensusRecord(
            task_id='doc-303', recorded_at=kept_at, kind='prediction_falsified',
            prose_only=False, source=mod.RecordSource.PLAN_STEP,
        ),
    )
    assert corpus.opened == 1
    assert corpus.skipped == 6


def test_plan_reader_absent_root_is_an_empty_corpus(tmp_path):
    corpus = mod.read_plan_deviations([tmp_path / 'no-such-root'], horizon=HORIZON)

    assert corpus == mod.CorpusRead(records=(), opened=0, skipped=0)


def test_plan_reader_keys_a_reused_lane_by_its_plan_documents_task(tmp_path):
    root = _meta_root(tmp_path)
    a_at = NOW - timedelta(days=2)
    b_at = NOW - timedelta(days=1)
    _write_plan(root, 'task-A', task_id='A', steps=[[_deviation(recorded_at=a_at)]])
    _write_plan(
        root, '_lane-3', task_id='B',
        steps=[[_deviation(recorded_at=b_at, kind='other')]],
    )

    corpus = mod.read_plan_deviations([root], horizon=HORIZON)

    assert _sorted(corpus.records) == [
        mod.CensusRecord(
            task_id='A', recorded_at=a_at, kind='wrong_inference', prose_only=False,
            source=mod.RecordSource.PLAN_STEP,
        ),
        mod.CensusRecord(
            task_id='B', recorded_at=b_at, kind='other', prose_only=False,
            source=mod.RecordSource.PLAN_STEP,
        ),
    ]


def test_plan_reader_counts_one_plan_under_two_directory_names_once(tmp_path):
    root = _meta_root(tmp_path)
    finalized_at = NOW - timedelta(days=3)
    entries = [
        _deviation(recorded_at=NOW - timedelta(days=2)),
        _deviation(recorded_at=NOW - timedelta(days=1), kind='other', prose_only=True),
    ]
    for lane in ('77', 'task-77'):
        _write_plan(root, lane, task_id='77', steps=[entries], finalized_at=finalized_at)

    corpus = mod.read_plan_deviations([root], horizon=HORIZON)

    assert len(corpus.records) == 2
    assert {record.task_id for record in corpus.records} == {'77'}
    assert corpus.plans == (mod.FinalizedPlan(task_id='77', finalized_at=finalized_at),)
    assert corpus.opened == 2
    assert corpus.skipped == 0


def test_plan_reader_keeps_the_later_finalization_of_one_task(tmp_path):
    root = _meta_root(tmp_path)
    earlier, later = NOW - timedelta(days=5), NOW - timedelta(days=2)
    _write_plan(root, 'task-77', task_id='77', finalized_at=later)
    _write_plan(root, '77', task_id=77, finalized_at=earlier)

    corpus = mod.read_plan_deviations([root], horizon=HORIZON)

    assert corpus.plans == (mod.FinalizedPlan(task_id='77', finalized_at=later),)


@pytest.mark.parametrize('task_id', [None, '', '   ', True, 3.5, ['77'], {'id': '77'}])
def test_plan_reader_skips_a_plan_without_a_usable_task_id(tmp_path, task_id):
    root = _meta_root(tmp_path)
    _write_plan(
        root, '401', task_id=task_id, finalized_at=NOW - timedelta(days=1),
        steps=[[_deviation(recorded_at=NOW - timedelta(days=1))]],
    )

    corpus = mod.read_plan_deviations([root], horizon=HORIZON)

    assert corpus == mod.CorpusRead(records=(), opened=1, skipped=1)


def test_plan_reader_reads_an_integer_task_id_and_strips_a_string_one(tmp_path):
    root = _meta_root(tmp_path)
    at = NOW - timedelta(days=1)
    _write_plan(root, '_lane-1', task_id=411, steps=[[_deviation(recorded_at=at)]])
    _write_plan(root, '_lane-2', task_id=' 412 ', steps=[[_deviation(recorded_at=at)]])

    corpus = mod.read_plan_deviations([root], horizon=HORIZON)

    assert sorted(record.task_id for record in corpus.records) == ['411', '412']


def test_plan_reader_returns_one_utc_finalized_plan_per_finalized_document(tmp_path):
    root = _meta_root(tmp_path)
    offset = timezone(timedelta(hours=-5))
    finalized_at = datetime(2026, 10, 20, 9, 30, tzinfo=offset)
    at = NOW - timedelta(days=1)
    _write_plan(root, '421', task_id='421', finalized_at=finalized_at)
    _write_plan(root, '422', task_id='422', steps=[[_deviation(recorded_at=at)]])
    unparseable = _write_plan(root, '423', task_id='423', steps=[[_deviation(recorded_at=at)]])
    doc = json.loads(unparseable.read_text(encoding='utf-8'))
    unparseable.write_text(json.dumps({**doc, '_finalized_at': 'not-a-date'}), encoding='utf-8')
    _set_mtime(unparseable, NOW)

    corpus = mod.read_plan_deviations([root], horizon=HORIZON)

    (plan,) = corpus.plans
    assert plan == mod.FinalizedPlan(task_id='421', finalized_at=finalized_at)
    assert plan.finalized_at.utcoffset() == timedelta(0)
    assert sorted(record.task_id for record in corpus.records) == ['422', '423']
    assert corpus.skipped == 0


async def _plan_and_deviate(worktree: Path, task_id: str, kind: str) -> None:
    artifacts = TaskArtifacts.for_task(worktree, task_id)
    artifacts.init(task_id, f'title {task_id}', 'description')
    async with Client(plan_tools.create_server(artifacts)) as client:
        for tool, arguments in (
            ('create_plan', {
                'task_id': task_id, 'title': f'title {task_id}', 'analysis': 'analysis',
                'files': ['scripts/x.py'],
            }),
            ('add_plan_step', {'step_id': 'step-1', 'step_type': 'test', 'description': 'd'}),
            ('confirm_plan', {}),
            ('record_step_deviation', {
                'step_id': 'step-1', 'kind': kind, 'observed': 'o', 'expected': 'e',
                'action_taken': 'a',
            }),
        ):
            result = await client.call_tool(tool, arguments)
            assert result.data['status'] == 'ok', (tool, result.data)


def test_plan_reader_reads_what_plan_tools_writes_for_two_tasks_on_one_lane(tmp_path):
    """The real producer: two tasks planned and deviated in turn on ONE lane
    worktree each keep their own deviation and finalized plan."""
    worktree = tmp_path / '.worktrees' / '_lane-3'
    worktree.mkdir(parents=True)
    asyncio.run(_plan_and_deviate(worktree, 'A', 'wrong_inference'))
    asyncio.run(_plan_and_deviate(worktree, 'B', 'never_checked_fact'))
    now = datetime.now(UTC)

    corpus = mod.read_plan_deviations([_meta_root(tmp_path)], horizon=now - timedelta(days=28))

    assert sorted((record.task_id, record.kind) for record in corpus.records) == [
        ('A', 'wrong_inference'), ('B', 'never_checked_fact'),
    ]
    assert sorted(plan.task_id for plan in corpus.plans) == ['A', 'B']
    for plan in corpus.plans:
        assert now - timedelta(minutes=5) < plan.finalized_at <= now


def _escalation(
    esc_id: str,
    *,
    task_id: str,
    agent_role: str = 'implementer',
    severity: str = 'info',
    category: str = 'design_concern',
    resolution_class: str | None = None,
    status: str = 'pending',
    timestamp: datetime,
) -> Escalation:
    return Escalation(
        id=esc_id,
        task_id=task_id,
        agent_role=agent_role,
        severity=severity,
        category=category,
        summary=f'summary of {esc_id}',
        timestamp=timestamp.isoformat(),
        status=status,
        resolution_class=resolution_class,
        note_to_file=resolution_class == NOTE_TO_FILE_CLASS,
    )


def _write_escalation(directory: Path, esc: Escalation, *, mtime: datetime | None = None) -> Path:
    """*esc* as ``<directory>/<id>.json``, last modified at *mtime* -- by
    default its filing timestamp."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{esc.id}.json'
    path.write_text(esc.to_json(), encoding='utf-8')
    _set_mtime(path, datetime.fromisoformat(esc.timestamp) if mtime is None else mtime)
    return path


def test_note_reader_counts_noted_classes_and_the_implementer_fallback(tmp_path):
    queue_dir = tmp_path / 'data' / 'escalations'
    archive = queue_dir / 'archive'
    stamps = {name: NOW - timedelta(days=n) for n, name in enumerate(
        ['n2f', 'obs', 'impl-pending', 'impl-resolved', 'blk', 'arch', 'infra', 'own'], start=1,
    )}
    counted = [
        (archive / '2026-10-20', _escalation(
            'esc-401-1', task_id='401', agent_role='reviewer',
            resolution_class=NOTE_TO_FILE_CLASS, status='resolved', timestamp=stamps['n2f'],
        )),
        (archive / '2026-10-20', _escalation(
            'esc-402-1', task_id='402', agent_role='architect',
            resolution_class=ObservationConsumed.resolution_class, status='resolved',
            timestamp=stamps['obs'],
        )),
        (queue_dir, _escalation('esc-403-1', task_id='403', timestamp=stamps['impl-pending'])),
        (archive / '2026-10-21', _escalation(
            'esc-404-1', task_id='404', status='resolved', timestamp=stamps['impl-resolved'],
        )),
    ]
    not_counted = [
        (queue_dir, _escalation(
            'esc-405-1', task_id='405', severity='blocking', timestamp=stamps['blk'],
        )),
        (archive / '2026-10-21', _escalation(
            'esc-406-1', task_id='406', agent_role='architect', status='resolved',
            timestamp=stamps['arch'],
        )),
        (queue_dir, _escalation(
            'esc-407-1', task_id='407', category='infra_issue', timestamp=stamps['infra'],
        )),
        (archive / '2026-10-17', _escalation(
            f'esc-{mod.synthetic_task_id("proj")}-1', task_id=mod.synthetic_task_id('proj'),
            agent_role=mod.AGENT_ROLE, severity='blocking',
            resolution_class=ObservationConsumed.resolution_class, status='resolved',
            timestamp=stamps['own'],
        )),
    ]
    for directory, esc in [*counted, *not_counted]:
        _write_escalation(directory, esc)

    corpus = mod.read_archived_notes(queue_dir, horizon=HORIZON)

    assert _sorted(corpus.records) == [
        mod.CensusRecord(
            task_id=esc.task_id, recorded_at=datetime.fromisoformat(esc.timestamp),
            kind=None, prose_only=False, source=mod.RecordSource.ESCALATION,
        )
        for _, esc in counted
    ]
    assert corpus.opened == 8
    assert corpus.skipped == 0


def test_note_reader_skips_files_older_than_the_horizon_without_opening_them(tmp_path):
    queue_dir = tmp_path / 'data' / 'escalations'
    stale = HORIZON - timedelta(days=1)
    _write_escalation(queue_dir / 'archive' / '2026-09-01', _escalation(
        'esc-451-1', task_id='451', resolution_class=NOTE_TO_FILE_CLASS, status='resolved',
        timestamp=stale,
    ))
    garbage = queue_dir / 'esc-452-1.json'
    garbage.write_text('{"id": ', encoding='utf-8')
    _set_mtime(garbage, stale)
    _write_escalation(queue_dir, _escalation(
        'esc-453-1', task_id='453', timestamp=NOW - timedelta(days=1),
    ))

    corpus = mod.read_archived_notes(queue_dir, horizon=HORIZON)

    assert [record.task_id for record in corpus.records] == ['453']
    assert corpus.opened == 1
    assert corpus.skipped == 0


def test_note_reader_counts_an_unparsable_record_as_skipped(tmp_path):
    queue_dir = tmp_path / 'data' / 'escalations'
    queue_dir.mkdir(parents=True)
    garbage = queue_dir / 'esc-501-1.json'
    garbage.write_text('{"id": ', encoding='utf-8')
    _set_mtime(garbage, NOW)
    _write_escalation(queue_dir, _escalation(
        'esc-502-1', task_id='502', timestamp=NOW - timedelta(days=1),
    ))

    corpus = mod.read_archived_notes(queue_dir, horizon=HORIZON)

    assert [record.task_id for record in corpus.records] == ['502']
    assert corpus.skipped == 1


def test_note_reader_counts_a_note_with_an_unparseable_timestamp_as_skipped(tmp_path):
    queue_dir = tmp_path / 'data' / 'escalations'
    undated = replace(
        _escalation('esc-511-1', task_id='511', timestamp=NOW), timestamp='not-a-date',
    )
    _write_escalation(queue_dir, undated, mtime=NOW)

    corpus = mod.read_archived_notes(queue_dir, horizon=HORIZON)

    assert corpus == mod.CorpusRead(records=(), opened=1, skipped=1)


def test_note_reader_absent_queue_dir_is_an_empty_corpus(tmp_path):
    corpus = mod.read_archived_notes(tmp_path / 'data' / 'escalations', horizon=HORIZON)

    assert corpus == mod.CorpusRead(records=(), opened=0, skipped=0)


# ---------------------------------------------------------------------------
# evaluate — pure; per-source rate arms per finalized plan, a prose-only arm
# and a kind pattern, over windows measured from now
# ---------------------------------------------------------------------------

_KINDS = sorted(DEVIATION_KINDS)
_RATE_PLAN_STEP = 'rate-rise[plan_step]'
_RATE_ESCALATION = 'rate-rise[escalation]'
_KIND_PATTERN = 'kind-pattern'
_PROSE_ONLY = 'prose-only'


def _daily(
    per_day: int,
    days: Iterable[int],
    *,
    kind: str | None = None,
    kindless: bool = False,
    prose_only: bool = False,
    task_id: str = 'task-a',
) -> list[mod.CensusRecord]:
    """*per_day* records on each day *d* in *days*, at ``now - d days - (1+k) h``.
    Kinds run round-robin over the vocabulary unless *kind* or *kindless* is
    given; a kindless record comes from the escalation source."""
    return [
        mod.CensusRecord(
            task_id=task_id,
            recorded_at=NOW - timedelta(days=d, hours=1 + k),
            kind=None if kindless else (kind or _KINDS[k % len(_KINDS)]),
            prose_only=prose_only,
            source=mod.RecordSource.ESCALATION if kindless else mod.RecordSource.PLAN_STEP,
        )
        for d in days
        for k in range(per_day)
    ]


def _plans(per_day: int, days: Iterable[int]) -> list[mod.FinalizedPlan]:
    """*per_day* finalized plans on each day *d* in *days*, at
    ``now - d days - 1 h - k min``, one task each."""
    return [
        mod.FinalizedPlan(
            task_id=f'plan-{d}-{k}', finalized_at=NOW - timedelta(days=d, hours=1, minutes=k),
        )
        for d in days
        for k in range(per_day)
    ]


ALL_DAYS = range(0, 28)
BASELINE_DAYS = range(7, 28)
RECENT_DAYS = range(0, 7)
STEADY_PLANS = _plans(3, ALL_DAYS)


def _at(stamp: datetime, *, task_id: str = 'task-a') -> mod.CensusRecord:
    return mod.CensusRecord(
        task_id=task_id, recorded_at=stamp, kind='other', prose_only=False,
        source=mod.RecordSource.PLAN_STEP,
    )


def _evaluate(
    records: Sequence[mod.CensusRecord],
    *,
    plans: Sequence[mod.FinalizedPlan] = STEADY_PLANS,
    now: datetime = NOW,
    config: config_mod.PlanDeviationCensus | None = None,
) -> mod.Verdict:
    return mod.evaluate(
        records, plans=plans, now=now,
        config=config_mod.PlanDeviationCensus() if config is None else config,
    )


def _evidence(verdict: mod.Verdict, ref: str) -> dict:
    (entry,) = [entry for entry in verdict.evidence if entry['ref'] == ref]
    return entry


def _reason(verdict: mod.Verdict, label: str) -> str:
    (reason,) = [reason for reason in verdict.reasons if reason.startswith(f'{label}: ')]
    return reason


def _fired(verdict: mod.Verdict) -> list[str]:
    return [
        reason.split(': ', 1)[0] for reason in verdict.reasons if reason.endswith(' -> FIRE')
    ]


def test_evaluate_positive_control_fires_on_a_per_plan_rate_rise():
    verdict = _evaluate(_daily(3, BASELINE_DAYS) + _daily(9, RECENT_DAYS))

    assert verdict.fire is True
    assert _fired(verdict) == [_RATE_PLAN_STEP]
    window = _evidence(verdict, 'window')
    assert window['recent_count'] == 63
    assert window['baseline_count'] == 63
    assert window['recent_plans'] == 21
    assert window['baseline_plans'] == 63
    assert window['recent_per_plan'] == 3.0
    assert window['baseline_per_plan'] == 1.0
    assert window['recent_mean'] == 9.0
    assert window['baseline_mean'] == 3.0
    for entry in verdict.evidence:
        assert {'observation', 'measured_at', 'ref'} <= entry.keys()
        assert entry['measured_at'] == NOW.isoformat()


def test_evaluate_negative_control_flat_rate_does_not_fire():
    verdict = _evaluate(_daily(3, ALL_DAYS) + _daily(1, ALL_DAYS, kindless=True))

    assert verdict.fire is False
    assert _fired(verdict) == []
    for label in (_RATE_PLAN_STEP, _RATE_ESCALATION, _KIND_PATTERN, _PROSE_ONLY):
        assert _reason(verdict, label)


def test_evaluate_rate_rise_below_min_records_does_not_fire():
    verdict = _evaluate([_at(NOW - timedelta(days=27))] + _daily(1, range(0, 5)))

    assert verdict.fire is False
    assert _evidence(verdict, 'window')['recent_count'] == 5
    assert 'min 10' in _reason(verdict, _RATE_PLAN_STEP)


def test_evaluate_more_planning_at_a_constant_per_plan_rate_does_not_fire():
    plans = _plans(3, BASELINE_DAYS) + _plans(7, RECENT_DAYS)
    records = (
        _daily(3, BASELINE_DAYS) + _daily(7, RECENT_DAYS) + _daily(1, ALL_DAYS, kindless=True)
    )

    verdict = _evaluate(records, plans=plans)

    assert verdict.fire is False
    window = _evidence(verdict, 'window')
    assert window['recent_plans'] == 49
    assert window['baseline_plans'] == 63
    assert window['recent_per_plan'] == pytest.approx(56 / 49)
    assert window['baseline_per_plan'] == pytest.approx(84 / 63)
    plan_step = _evidence(verdict, 'sources')[mod.RecordSource.PLAN_STEP.value]
    assert plan_step['recent_per_plan'] == 1.0
    assert plan_step['baseline_per_plan'] == 1.0


def test_evaluate_a_newly_opened_source_is_warming_up_and_cannot_fire():
    verdict = _evaluate(_daily(8, RECENT_DAYS) + _daily(1, ALL_DAYS, kindless=True))

    assert verdict.fire is False
    reason = _reason(verdict, _RATE_PLAN_STEP)
    assert 'warming up' in reason
    sources = _evidence(verdict, 'sources')
    assert sources['warming_up'] == [mod.RecordSource.PLAN_STEP.value]
    plan_step = sources[mod.RecordSource.PLAN_STEP.value]
    assert plan_step['warming_up'] is True
    assert 0 < plan_step['history_days'] < 21
    assert plan_step['recent_count'] == 56
    assert sources[mod.RecordSource.ESCALATION.value]['warming_up'] is False
    assert 'plan_step' in sources['observation']


_SPARSE_ESCALATION = _daily(1, range(0, 28, 2), kindless=True)


def test_evaluate_a_channel_opening_beside_a_sparse_old_source_does_not_fire():
    verdict = _evaluate(_daily(5, range(0, 10)) + _SPARSE_ESCALATION)

    assert verdict.fire is False
    assert _evidence(verdict, 'sources')['warming_up'] == [mod.RecordSource.PLAN_STEP.value]


def test_evaluate_a_mature_source_tripling_per_plan_fires_its_own_arm_only():
    verdict = _evaluate(_daily(1, BASELINE_DAYS) + _daily(3, RECENT_DAYS) + _SPARSE_ESCALATION)

    assert _fired(verdict) == [_RATE_PLAN_STEP]
    assert _evidence(verdict, 'sources')['warming_up'] == []


@pytest.mark.parametrize(('after_threshold', 'fires'), [
    (timedelta(0), True),
    (timedelta(hours=3), False),
])
def test_evaluate_history_shorter_than_the_baseline_window_is_warming_up(after_threshold, fires):
    first_seen = NOW - timedelta(days=21) + after_threshold

    verdict = _evaluate([_at(first_seen)] + _daily(3, range(0, 4)))

    assert (_fired(verdict) == [_RATE_PLAN_STEP]) is fires
    assert ('warming up' in _reason(verdict, _RATE_PLAN_STEP)) is not fires


def test_evaluate_a_steady_prose_only_share_of_heavy_planning_does_not_fire():
    verdict = _evaluate(_daily(6, ALL_DAYS, prose_only=True), plans=_plans(65, ALL_DAYS))

    assert verdict.fire is False
    prose = _evidence(verdict, 'prose_only')
    assert prose['prose_only_count'] == 42
    assert prose['baseline_prose_only_count'] == 126
    assert prose['recent_per_plan'] == pytest.approx(42 / 455)
    assert prose['baseline_per_plan'] == pytest.approx(126 / 1365)


def _prose_rise(*, mature: bool) -> list[mod.CensusRecord]:
    """A 3x per-plan prose-only rise, 3 recent records; *mature* adds one
    early plan-step record so the source is past its warm-up."""
    anchor = [_at(NOW - timedelta(days=27))] if mature else []
    baseline_days = [9, 15, 21] if mature else [8, 10, 12]
    return anchor + _daily(1, [*baseline_days, 0, 1, 2], kind='wrong_inference', prose_only=True)


def test_evaluate_a_per_plan_prose_only_rise_fires_the_prose_only_arm():
    verdict = _evaluate(_prose_rise(mature=True))

    assert _fired(verdict) == [_PROSE_ONLY]
    prose = _evidence(verdict, 'prose_only')
    assert prose['prose_only_count'] == 3
    assert prose['recent_per_plan'] == pytest.approx(3 / 21)
    assert prose['baseline_per_plan'] == pytest.approx(3 / 63)


def test_evaluate_a_prose_only_rise_below_prose_only_min_does_not_fire():
    config = config_mod.PlanDeviationCensus(prose_only_min=4)

    verdict = _evaluate(_prose_rise(mature=True), config=config)

    assert verdict.fire is False
    assert 'min 4' in _reason(verdict, _PROSE_ONLY)


def test_evaluate_a_prose_only_rise_while_plan_step_warms_up_does_not_fire():
    verdict = _evaluate(_prose_rise(mature=False))

    assert verdict.fire is False
    assert 'warming up' in _reason(verdict, _PROSE_ONLY)


@pytest.mark.parametrize(('plans', 'empty_window'), [
    (_plans(3, BASELINE_DAYS), 'recent'),
    (_plans(3, RECENT_DAYS), 'baseline'),
    ([], 'recent'),
])
def test_evaluate_a_window_without_finalized_plans_fires_no_rate_arm(plans, empty_window):
    records = (
        _daily(3, BASELINE_DAYS) + _daily(9, RECENT_DAYS)
        + _daily(1, BASELINE_DAYS, prose_only=True) + _daily(3, RECENT_DAYS, prose_only=True)
        + _daily(1, ALL_DAYS, kindless=True)
    )

    verdict = _evaluate(records, plans=plans)

    assert verdict.fire is False
    for label in (_RATE_PLAN_STEP, _RATE_ESCALATION, _PROSE_ONLY):
        assert f'no finalized plan in the {empty_window} window' in _reason(verdict, label)


def test_evaluate_kindless_records_do_not_dilute_a_dominant_kind():
    recent = _daily(1, RECENT_DAYS, kind='wrong_inference') + _daily(
        1, range(0, 3), kind='wrong_inference',
    ) + _daily(1, range(3, 5), kind='other')
    escalation = _daily(2, ALL_DAYS, kindless=True)
    assert len(recent) == 12

    verdict = _evaluate(_daily(1, BASELINE_DAYS) + recent + escalation)

    assert _fired(verdict) == [_KIND_PATTERN]
    kinds = _evidence(verdict, 'kinds')
    assert kinds['kinded_count'] == 12
    assert kinds['unkinded'] == 14
    assert kinds['kind_counts']['wrong_inference'] == 10
    assert '10/12' in _reason(verdict, _KIND_PATTERN)


def test_evaluate_one_dominant_kind_fires_the_pattern_trigger():
    baseline = _daily(1, BASELINE_DAYS)
    recent = (
        _daily(1, range(0, 7), kind='wrong_inference')
        + _daily(1, range(0, 3), kind='wrong_inference')
        + _daily(1, range(3, 5), kind='other')
    )
    assert len(recent) == 12

    verdict = _evaluate(baseline + recent)

    assert verdict.fire is True
    kinds = _evidence(verdict, 'kinds')
    assert set(kinds['kind_counts']) == DEVIATION_KINDS
    assert kinds['kind_counts']['wrong_inference'] == 10
    assert kinds['kind_counts']['never_checked_fact'] == 0
    assert _fired(verdict) == [_KIND_PATTERN]


def test_evaluate_dominant_kind_below_min_records_does_not_fire():
    verdict = _evaluate(_daily(1, BASELINE_DAYS) + _daily(1, range(0, 6), kind='other'))

    assert verdict.fire is False


def test_evaluate_kindless_records_never_form_a_pattern():
    verdict = _evaluate(_daily(3, ALL_DAYS, kindless=True))

    assert verdict.fire is False
    assert _evidence(verdict, 'kinds')['unkinded'] == 21
    assert _evidence(verdict, 'kinds')['kinded_count'] == 0


def test_evaluate_windows_are_measured_from_now_not_a_day_boundary():
    second = timedelta(seconds=1)
    stamps = [
        NOW + second,
        NOW - timedelta(days=28) - second,
        NOW - timedelta(days=7) + second,
        NOW - timedelta(days=7) - second,
    ]
    plans = [mod.FinalizedPlan(task_id=f'p{n}', finalized_at=at) for n, at in enumerate(stamps)]

    window = _evidence(_evaluate([_at(at) for at in stamps], plans=plans), 'window')

    assert window['recent_count'] == 1
    assert window['baseline_count'] == 1
    assert window['recent_plans'] == 1
    assert window['baseline_plans'] == 1


def test_evaluate_naive_now_is_read_as_utc():
    records = _daily(3, BASELINE_DAYS) + _daily(9, RECENT_DAYS)

    assert _evaluate(records, now=NOW.replace(tzinfo=None)) == _evaluate(records, now=NOW)


def test_evaluate_top_task_ids_are_the_five_busiest_recent_tasks():
    counts = {'t1': 1, 't2': 5, 't3': 3, 't4': 3, 't5': 7, 't6': 2, 't7': 4}
    records = [
        _at(NOW - timedelta(hours=1 + n), task_id=task_id)
        for task_id, count in counts.items()
        for n in range(count)
    ]

    top = _evidence(_evaluate(records), 'top_task_ids')['top_task_ids']

    assert top == [
        {'task_id': 't5', 'count': 7},
        {'task_id': 't2', 'count': 5},
        {'task_id': 't7', 'count': 4},
        {'task_id': 't3', 'count': 3},
        {'task_id': 't4', 'count': 3},
    ]


# ---------------------------------------------------------------------------
# run — readers -> evaluate -> cooldown -> pending check -> filing -> state,
# one journal line, never raises
# ---------------------------------------------------------------------------

PROJECT_ID = 'testproj'
SYNTHETIC_TASK_ID = f'plan-deviation-census-{PROJECT_ID}'
MINTED_ID = f'esc-{SYNTHETIC_TASK_ID}-1'
_FIRE_PREFIX = 'plan-deviation census: FIRE -- '
_NO_FIRE_PREFIX = 'plan-deviation census: NO-FIRE -- '


class _FakeCallTool:
    """Records every MCP call; answers each tool from a canned response, or
    raises it when the canned response is an exception."""

    def __init__(self, **responses: object) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.responses: dict[str, object] = {
            'get_pending_escalations': {'result': []},
            'escalate_info': {'id': MINTED_ID, 'status': 'queued', 'level': 0},
            **responses,
        }

    def __call__(self, tool_name: str, arguments: dict) -> object:
        self.calls.append((tool_name, arguments))
        response = self.responses[tool_name]
        if isinstance(response, BaseException):
            raise response
        return response

    @property
    def tool_names(self) -> list[str]:
        return [name for name, _ in self.calls]


def _load_cfg(tmp_path: Path, *, block: object = None) -> config_mod.LegibilityConfig:
    return config_mod.load_config(_write_config(tmp_path, block=block))


def _meta_root(tmp_path: Path) -> Path:
    return tmp_path / '.worktrees' / '.task-meta'


def _write_daily_plans(
    tmp_path: Path, *, baseline_per_plan: int, recent_per_plan: int, plans_per_day: int = 3,
) -> None:
    """*plans_per_day* plans on each of the 28 days, one plan.json each,
    finalized that day and carrying the given number of step deviations;
    kinds run round-robin."""
    for d in range(28):
        per_plan = recent_per_plan if d < 7 else baseline_per_plan
        for k in range(plans_per_day):
            finalized_at = NOW - timedelta(days=d, hours=1, minutes=k)
            entries = [
                _deviation(
                    recorded_at=finalized_at + timedelta(seconds=j),
                    kind=_KINDS[(k * per_plan + j) % len(_KINDS)],
                )
                for j in range(per_plan)
            ]
            _write_plan(
                _meta_root(tmp_path), str(6000 + 10 * d + k),
                steps=[entries], finalized_at=finalized_at,
            )


def _write_positive_control(tmp_path: Path) -> None:
    _write_daily_plans(tmp_path, baseline_per_plan=1, recent_per_plan=3)


def _census_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record for record in caplog.records
        if record.name == _LOGGER and record.getMessage().startswith('plan-deviation census: ')
    ]


def _run(
    tmp_path: Path,
    call_tool: _FakeCallTool,
    *,
    block: object = None,
    state_path: Path | None = None,
) -> str:
    return mod.run(
        _load_cfg(tmp_path, block=block), now=NOW, call_tool=call_tool, state_path=state_path,
    )


def _seed_state(path: Path, *, last_filed_at: datetime, escalation_id: str = 'esc-old-1') -> None:
    state_docs.write_state(
        path, mod.CensusState(last_filed_at=last_filed_at, escalation_id=escalation_id),
    )


def test_run_positive_control_files_one_blocking_escalation(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)
    _write_positive_control(tmp_path)
    fake = _FakeCallTool()

    line = _run(tmp_path, fake)

    assert fake.tool_names == ['get_pending_escalations', 'escalate_info']
    pending_args = fake.calls[0][1]
    assert pending_args['task_id'] == SYNTHETIC_TASK_ID
    filed = fake.calls[1][1]
    json.dumps(filed)
    assert filed['task_id'] == SYNTHETIC_TASK_ID
    assert filed['agent_role'] == 'plan-deviation-census'
    assert filed['category'] == 'design_concern'
    assert filed['severity'] == 'blocking'
    assert isinstance(filed['evidence'], list)
    (window,) = [entry for entry in filed['evidence'] if entry['ref'] == 'window']
    assert window['recent_per_plan'] == 3.0
    assert window['baseline_per_plan'] == 1.0
    assert window['recent_mean'] == 9.0
    assert window['baseline_mean'] == 3.0
    assert line.startswith(_FIRE_PREFIX)
    assert MINTED_ID in line

    state_path = mod.default_state_path(PROJECT_ID)
    assert state_path.parent == trickle_state.project_state_dir(PROJECT_ID)
    state = json.loads(state_path.read_text(encoding='utf-8'))
    assert datetime.fromisoformat(state['last_filed_at']) == NOW
    assert state['escalation_id'] == MINTED_ID

    records = _census_records(caplog)
    assert [record.getMessage() for record in records] == [line]
    assert records[0].levelno == logging.INFO


def test_run_files_through_the_escalation_server_on_the_configured_port(tmp_path):
    """No call_tool injected: the default one reaches the escalation server
    named by cfg.escalation_port and files exactly one escalate_info."""
    _write_positive_control(tmp_path)
    answers = {
        'get_pending_escalations': {'result': []},
        'escalate_info': {'id': MINTED_ID, 'status': 'queued', 'level': 0},
    }

    with StubMcpServer(stateful=True, tools=lambda name, arguments: answers[name]) as server:
        port = int(server.url.rsplit(':', 1)[1])
        cfg = _load_cfg(tmp_path).model_copy(update={'escalation_port': port})
        with alarm.own_endpoint():
            line = mod.run(cfg, now=NOW)

    calls = [
        (request.body['params']['name'], request.body['params']['arguments'])
        for request in server.requests
        if request.http_method == 'POST' and request.body.get('method') == 'tools/call'
    ]
    assert [name for name, _ in calls] == ['get_pending_escalations', 'escalate_info']
    assert calls[1][1]['task_id'] == SYNTHETIC_TASK_ID
    assert line.startswith(_FIRE_PREFIX)
    assert MINTED_ID in line


def test_run_under_pytest_reaches_no_escalation_server_it_did_not_declare_its_own(tmp_path):
    """No call_tool injected and no own_endpoint() declared: the default
    call_tool refuses inside pytest, so a FIRE files nothing anywhere."""
    _write_positive_control(tmp_path)

    with StubMcpServer(stateful=True) as server:
        port = int(server.url.rsplit(':', 1)[1])
        cfg = _load_cfg(tmp_path).model_copy(update={'escalation_port': port})
        line = mod.run(cfg, now=NOW)
        requests = server.requests

    assert requests == ()
    assert line.startswith(_FIRE_PREFIX)
    assert 'RealPostRefusedUnderTest' in line
    assert 'not filed' in line
    assert not mod.default_state_path(PROJECT_ID).exists()


def test_run_negative_control_files_nothing(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)
    _write_daily_plans(tmp_path, baseline_per_plan=1, recent_per_plan=1)
    fake = _FakeCallTool()

    line = _run(tmp_path, fake)

    assert fake.calls == []
    assert line.startswith(_NO_FIRE_PREFIX)
    assert not mod.default_state_path(PROJECT_ID).exists()
    assert [record.getMessage() for record in _census_records(caplog)] == [line]


def test_run_reads_both_corpora_into_one_count(tmp_path):
    _write_plan(
        _meta_root(tmp_path), '7001', finalized_at=NOW - timedelta(days=2),
        steps=[[_deviation(recorded_at=NOW - timedelta(days=1))]],
    )
    _write_escalation(tmp_path / 'data' / 'escalations' / 'archive' / '2026-10-24', _escalation(
        'esc-7001-1', task_id='7001', resolution_class=NOTE_TO_FILE_CLASS, status='resolved',
        timestamp=NOW - timedelta(days=1),
    ))

    line = _run(tmp_path, _FakeCallTool())

    assert line.startswith(_NO_FIRE_PREFIX)
    assert (
        'corpus: 1 plan-step + 1 escalation record(s), 1 finalized plan(s), 0 skipped' in line
    )


def test_run_reports_plan_document_task_ids_not_directory_names(tmp_path):
    for lane, task_id in (('task-9001', '9001'), ('_lane-4', '9002')):
        _write_plan(
            _meta_root(tmp_path), lane, task_id=task_id, finalized_at=NOW - timedelta(days=2),
            steps=[[
                _deviation(recorded_at=NOW - timedelta(days=1, minutes=n), kind='wrong_inference')
                for n in range(6)
            ]],
        )
    fake = _FakeCallTool()

    line = _run(tmp_path, fake)

    assert line.startswith(_FIRE_PREFIX)
    assert fake.tool_names == ['get_pending_escalations', 'escalate_info']
    (top,) = [entry for entry in fake.calls[1][1]['evidence'] if entry['ref'] == 'top_task_ids']
    assert sorted(entry['task_id'] for entry in top['top_task_ids']) == ['9001', '9002']


@pytest.mark.parametrize(
    ('deviations', 'prefix'), [(1, _NO_FIRE_PREFIX), (12, _FIRE_PREFIX)], ids=['no-fire', 'fire'],
)
def test_run_plan_step_records_without_any_finalized_plan_warn_naming_the_break(
    tmp_path, caplog, deviations, prefix,
):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)
    _write_plan(
        _meta_root(tmp_path), '7002',
        steps=[[
            _deviation(recorded_at=NOW - timedelta(days=1, minutes=n), kind='wrong_inference')
            for n in range(deviations)
        ]],
    )

    line = _run(tmp_path, _FakeCallTool())

    assert line.startswith(prefix)
    assert (
        f'reader break: {deviations} plan-step record(s) but no plan with a readable '
        '_finalized_at' in line
    )
    assert [record.levelno for record in _census_records(caplog)] == [logging.WARNING]


def test_run_reports_a_warming_up_source_in_a_firing_run(tmp_path):
    _write_positive_control(tmp_path)
    _write_escalation(tmp_path / 'data' / 'escalations', _escalation(
        'esc-8001-1', task_id='8001', timestamp=NOW - timedelta(days=2),
    ))
    fake = _FakeCallTool()

    line = _run(tmp_path, fake)

    assert line.startswith(_FIRE_PREFIX)
    (sources,) = [entry for entry in fake.calls[1][1]['evidence'] if entry['ref'] == 'sources']
    assert sources['warming_up'] == [mod.RecordSource.ESCALATION.value]
    assert re.search(r'rate-rise\[escalation\]: [^;]*warming up', line)


def test_run_inside_the_cooldown_makes_no_call(tmp_path):
    _write_positive_control(tmp_path)
    state_path = mod.default_state_path(PROJECT_ID)
    _seed_state(state_path, last_filed_at=NOW - timedelta(days=2))
    before = state_path.read_bytes()
    fake = _FakeCallTool()

    line = _run(tmp_path, fake)

    assert fake.calls == []
    assert line.startswith(_FIRE_PREFIX)
    assert 'cooldown' in line
    assert 'esc-old-1' in line
    assert state_path.read_bytes() == before


@pytest.mark.parametrize('days_ago', [7, 8])
def test_run_after_the_cooldown_files_again(tmp_path, days_ago):
    _write_positive_control(tmp_path)
    state_path = mod.default_state_path(PROJECT_ID)
    _seed_state(state_path, last_filed_at=NOW - timedelta(days=days_ago))
    fake = _FakeCallTool()

    line = _run(tmp_path, fake)

    assert fake.tool_names == ['get_pending_escalations', 'escalate_info']
    assert MINTED_ID in line
    assert json.loads(state_path.read_text(encoding='utf-8'))['escalation_id'] == MINTED_ID


def test_run_a_pending_census_escalation_blocks_a_refile(tmp_path):
    _write_positive_control(tmp_path)
    fake = _FakeCallTool(get_pending_escalations={
        'result': [{'id': 'esc-x', 'task_id': SYNTHETIC_TASK_ID, 'status': 'pending'}],
    })

    line = _run(tmp_path, fake)

    assert fake.tool_names == ['get_pending_escalations']
    assert line.startswith(_FIRE_PREFIX)
    assert 'esc-x' in line
    assert not mod.default_state_path(PROJECT_ID).exists()


@pytest.mark.parametrize('response', [
    ConnectionError('connection refused'),
    {'unexpected': 'shape'},
    [{'id': 'esc-x'}],
    {'result': 'not a list'},
])
def test_run_a_failed_pending_check_files_nothing(tmp_path, caplog, response):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)
    _write_positive_control(tmp_path)
    fake = _FakeCallTool(get_pending_escalations=response)

    line = _run(tmp_path, fake)

    assert fake.tool_names == ['get_pending_escalations']
    assert line.startswith(_FIRE_PREFIX)
    assert 'pending check failed' in line
    assert [record.levelno for record in _census_records(caplog)] == [logging.WARNING]


@pytest.mark.parametrize('response', [
    RuntimeError('server down'),
    {'error': 'refused', 'error_type': 'Boom'},
    {'id': MINTED_ID, 'status': 'accepted_unpersisted', 'level': 0},
    ['not', 'a', 'dict'],
])
def test_run_a_failed_filing_writes_no_state(tmp_path, caplog, response):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)
    _write_positive_control(tmp_path)
    fake = _FakeCallTool(escalate_info=response)

    line = _run(tmp_path, fake)

    assert fake.tool_names == ['get_pending_escalations', 'escalate_info']
    assert line.startswith(_FIRE_PREFIX)
    assert 'filing failed' in line
    assert not mod.default_state_path(PROJECT_ID).exists()
    assert [record.levelno for record in _census_records(caplog)] == [logging.WARNING]


class _StateDirBlockedOnFiling(_FakeCallTool):
    """Files normally, but the filing puts a regular file where the state
    directory belongs, so the state write after it fails."""

    def __init__(self, state_dir: Path) -> None:
        super().__init__()
        self.state_dir = state_dir

    def __call__(self, tool_name: str, arguments: dict) -> object:
        if tool_name == 'escalate_info':
            self.state_dir.write_text('not a directory', encoding='utf-8')
        return super().__call__(tool_name, arguments)


def test_run_a_failed_state_write_still_reports_the_filing(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)
    _write_positive_control(tmp_path)
    state_dir = tmp_path / 'census-state'
    fake = _StateDirBlockedOnFiling(state_dir)

    line = _run(tmp_path, fake, state_path=state_dir / 'state.json')

    assert fake.tool_names == ['get_pending_escalations', 'escalate_info']
    assert line.startswith(_FIRE_PREFIX)
    assert f'filed {MINTED_ID}' in line
    assert 'state write failed' in line
    assert [record.levelno for record in _census_records(caplog)] == [logging.WARNING]


def test_run_a_malformed_state_file_files_nothing(tmp_path):
    _write_positive_control(tmp_path)
    state_path = tmp_path / 'census-state.json'
    state_path.write_text('{not json', encoding='utf-8')
    fake = _FakeCallTool()

    line = _run(tmp_path, fake, state_path=state_path)

    assert fake.calls == []
    assert line.startswith(_FIRE_PREFIX)
    assert str(state_path) in line
    assert state_path.read_text(encoding='utf-8') == '{not json'


def test_run_disabled_reads_and_calls_nothing(tmp_path):
    _write_positive_control(tmp_path)
    fake = _FakeCallTool()

    line = _run(tmp_path, fake, block={'enabled': False})

    assert line == 'plan-deviation census: NO-FIRE -- disabled by plan_deviation_census.enabled'
    assert fake.calls == []


class _BrokenTz(tzinfo):
    def utcoffset(self, dt):
        raise RuntimeError('boom')


def test_run_an_evaluation_failure_is_a_no_fire_line_not_a_raise(tmp_path, caplog):
    caplog.set_level(logging.DEBUG, logger=_LOGGER)
    fake = _FakeCallTool()

    line = mod.run(
        _load_cfg(tmp_path),
        now=datetime(2026, 10, 25, 12, 0, tzinfo=_BrokenTz()),
        call_tool=fake,
    )

    assert line.startswith('plan-deviation census: NO-FIRE -- evaluation failed (')
    assert fake.calls == []
    assert [record.levelno for record in _census_records(caplog)] == [logging.WARNING]


# ---------------------------------------------------------------------------
# nightly hook — the census runs from the trickle's one recording point, so a
# red night still carries its line; a retry pass does not run it
# ---------------------------------------------------------------------------

def _never_invoked(prompt, model):
    raise AssertionError('the coder must not be reached on a red night')


def _run_red_night(
    tmp_path: Path, *, pass_kind: nightly.PassKind, **seams: Any,
) -> nightly.NightlyResult:
    projects_root = tmp_path / 'projects'
    projects_root.mkdir()
    posted: list[tuple[str, dict]] = []
    return nightly.run_nightly(
        config_path=_write_config(tmp_path),
        projects_root=projects_root,
        target_date=date(2026, 10, 24),
        now=NOW,
        invoke=_never_invoked,
        poster=lambda url, envelope: posted.append((url, envelope)),
        pass_kind=pass_kind,
        **seams,
    )


def _crashed_extractor(selected, **kwargs):
    return [], [('session-1', 'boom')]


def test_nightly_red_night_early_return_still_runs_the_census(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger=_LOGGER)

    result = _run_red_night(
        tmp_path, pass_kind=nightly.PassKind.MANUAL, digest_builder=_crashed_extractor,
    )

    assert result.exit_code == 1
    assert len(_census_records(caplog)) == 1


def test_nightly_unexpected_raise_still_runs_the_census(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger=_LOGGER)

    def _raise(*args, **kwargs):
        raise RuntimeError('sampler exploded')

    result = _run_red_night(tmp_path, pass_kind=nightly.PassKind.MANUAL, selector=_raise)

    assert result.exit_code == 1
    assert len(_census_records(caplog)) == 1


def test_nightly_retry_pass_does_not_run_the_census(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger=_LOGGER)

    result = _run_red_night(
        tmp_path, pass_kind=nightly.PassKind.RETRY, digest_builder=_crashed_extractor,
    )

    assert result.exit_code == 1
    assert _census_records(caplog) == []
