"""The read-only sweep for found_on_main closes whose host half was never filed (task 4615).

Loaded by path with ``_fm_helpers.load_script_module``. The pure report is
driven on raw ``get_tasks`` rows; the CLI runs against a real task store whose
parent was closed found_on_main through the real interceptor.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from _fm_git_repos import _init_git_repo
from _fm_helpers import load_script_module, make_zero_byte_task_store
from shared.project_layout import tasks_db
from shared.task_tags import DEFAULT_TAG
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import FusedMemoryConfig, ReconciliationConfig, TaskmasterConfig
from fused_memory.middleware.task_interceptor import TaskInterceptor
from fused_memory.reconciliation.event_buffer import EventBuffer
from fused_memory.utils.target_store_preflight import TargetStoreUnpopulated

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / 'audit_found_on_main_host_half.py'
_mod = load_script_module(SCRIPT_PATH, mod_name='audit_found_on_main_host_half')
audit_host_halves = _mod.audit_host_halves
main = _mod.main

COMMIT = '9b0b96b682'
STRANDED_NOTE = 'reconcile: branch already on main when stranded in-progress'
TASK_2901_FILES = [
    'scripts/legibility-transcript-check@.service',
    'scripts/legibility-transcript-check@.timer',
    'scripts/legibility/install-transcript-check-timer.sh',
    'scripts/legibility/check_transcript_check_liveness.sh',
    'scripts/tests/test_install_transcript_check_timer.py',
    'scripts/tests/test_check_transcript_check_liveness.py',
]
TASK_2901_HOST_HALF = [
    'scripts/legibility-transcript-check@.service',
    'scripts/legibility-transcript-check@.timer',
    'scripts/legibility/install-transcript-check-timer.sh',
]
PURE_GATE = {'task_kind': 'deterministic', 'always_escalates': True}
OTHER_TAG = 'feature-x'


def _row(
    task_id: str,
    *,
    status: str = 'done',
    kind: str | None = 'found_on_main',
    files: list[str] | None = TASK_2901_FILES,
    title: str = 'Install the transcript-check timer',
    dependencies: list[int] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = dict(extra_metadata or {})
    if kind is not None:
        metadata['done_provenance'] = {'kind': kind, 'commit': COMMIT, 'note': STRANDED_NOTE}
    if files is not None:
        metadata['files'] = files
    return {
        'id': task_id,
        'title': title,
        'status': status,
        'dependencies': dependencies or [],
        'metadata': metadata,
    }


def _audit(*rows: dict[str, Any]) -> dict[str, Any]:
    return audit_host_halves({DEFAULT_TAG: list(rows)})


def test_unfiled_host_half_is_a_finding():
    report = _audit(_row('2901'))

    assert report['findings'] == [
        {
            'tag': DEFAULT_TAG,
            'task_id': '2901',
            'title': 'Install the transcript-check timer',
            'commit': COMMIT,
            'host_install_paths': TASK_2901_HOST_HALF,
        },
    ]
    assert report['found_on_main_total'] == 1
    assert report['without_files'] == 0


@pytest.mark.parametrize(
    'successor',
    [
        _row('4543', status='pending', kind=None, files=None, dependencies=[2901], extra_metadata=PURE_GATE),
        _row(
            '4543', status='cancelled', kind=None, files=None,
            extra_metadata={**PURE_GATE, 'spawned_from': '2901'},
        ),
    ],
    ids=['deterministic-dependent', 'deterministic-spawned-from'],
)
def test_filed_host_half_is_not_a_finding(successor):
    report = _audit(_row('2901'), successor)

    assert report['findings'] == []
    assert report['found_on_main_total'] == 1


@pytest.mark.parametrize(
    'row',
    [
        _row('10', kind='merged'),
        _row('11', status='pending'),
        _row('12', files=['scripts/legibility/check_transcript_check_liveness.sh']),
    ],
    ids=['merged-close', 'not-done', 'no-host-install-path'],
)
def test_rows_without_an_unexecuted_host_half_are_not_findings(row):
    assert _audit(row)['findings'] == []


def test_found_on_main_without_files_is_counted_not_flagged():
    report = _audit(_row('13', files=None), _row('14'))

    assert report['without_files'] == 1
    assert report['found_on_main_total'] == 2
    assert [f['task_id'] for f in report['findings']] == ['14']


def test_found_on_main_total_counts_every_done_non_deterministic_found_on_main_close():
    rows = [
        _row('1'),
        _row('2', files=None),
        _row('3', files=['docs/x.md']),
        _row('4', kind='merged'),
        _row('5', status='in-progress'),
        _row('6', extra_metadata=PURE_GATE),
        _row('7', files=None, extra_metadata=PURE_GATE),
    ]

    report = _audit(*rows)

    assert report['found_on_main_total'] == 3
    assert report['without_files'] == 1


def test_findings_sort_by_numeric_id():
    report = _audit(_row('100'), _row('9'), _row('10'))

    assert [f['task_id'] for f in report['findings']] == ['9', '10', '100']


def test_every_tag_is_swept_and_a_successor_counts_only_within_its_tag():
    successor = _row('4543', status='pending', kind=None, files=None, dependencies=[2901], extra_metadata=PURE_GATE)

    report = audit_host_halves({DEFAULT_TAG: [_row('2901')], OTHER_TAG: [successor, _row('7')]})

    assert [(f['tag'], f['task_id']) for f in report['findings']] == [(OTHER_TAG, '7'), (DEFAULT_TAG, '2901')]
    assert report['found_on_main_total'] == 2


async def _seed_closed_parent(root: str, commit: str, event_db: Path) -> str:
    """A normal task with units and an installer, closed found_on_main with the live arm off."""
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=root))
    buffer = EventBuffer(db_path=event_db, buffer_size_threshold=100)
    await backend.start()
    await buffer.initialize()
    try:
        config = FusedMemoryConfig(
            reconciliation=ReconciliationConfig.model_validate({'file_host_half_successors': False}),
        )
        interceptor = TaskInterceptor(backend, None, buffer, config=config)
        added = await backend.add_task(
            project_root=root,
            title='Install the transcript-check timer',
            metadata=json.dumps({'files': TASK_2901_FILES}),
        )
        pid = str(added['id'])
        assert 'error' not in await interceptor.set_task_status(pid, 'in-progress', root)
        closed = await interceptor.set_task_status(
            pid,
            'done',
            root,
            done_provenance={'kind': 'found_on_main', 'commit': commit, 'note': STRANDED_NOTE},
            agent_id='orchestrator',
        )
        assert 'error' not in closed, closed
        return pid
    finally:
        await buffer.close()
        await backend.close()


async def _add_pure_gate_on(root: str, parent_id: str) -> None:
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=root))
    await backend.start()
    try:
        await backend.add_task(
            project_root=root,
            title='Run the transcript-check installer on the host',
            dependencies=parent_id,
            metadata=json.dumps({**PURE_GATE, 'execution_class': 'operational'}),
        )
    finally:
        await backend.close()


def _store_rows(root: str) -> list[tuple[Any, ...]]:
    connection = sqlite3.connect(f'file:{tasks_db(Path(root))}?mode=ro', uri=True)
    try:
        return connection.execute('SELECT * FROM tasks ORDER BY id').fetchall()
    finally:
        connection.close()


def _run_cli(root: str, capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    before = _store_rows(root)
    exit_code = main(['--project-root', root])
    assert _store_rows(root) == before
    return exit_code, json.loads(capsys.readouterr().out)


def test_cli_reports_an_unfiled_host_half_until_one_is_filed(tmp_path, capsys):
    root_path = tmp_path / 'repo'
    commit = _init_git_repo(root_path)
    root = str(root_path)
    parent_id = asyncio.run(_seed_closed_parent(root, commit, tmp_path / 'eb.db'))

    exit_code, report = _run_cli(root, capsys)

    assert exit_code == 1
    assert [f['task_id'] for f in report['findings']] == [parent_id]
    assert report['findings'][0]['commit'] == commit
    assert report['findings'][0]['host_install_paths'] == TASK_2901_HOST_HALF

    asyncio.run(_add_pure_gate_on(root, parent_id))

    exit_code, report = _run_cli(root, capsys)

    assert exit_code == 0
    assert report['findings'] == []


async def _insert_found_on_main_close(root: str, tag: str) -> str:
    """A done row closed found_on_main in *tag*, inserted straight into the store the sweep reads."""
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=root))
    await backend.start()
    try:
        added = await backend.add_task(
            project_root=root,
            title='Install the transcript-check timer',
            metadata=json.dumps(_row('0')['metadata']),
            tag=tag,
            status='done',
        )
        return str(added['id'])
    finally:
        await backend.close()


def test_cli_sweeps_a_non_default_tag(tmp_path, capsys):
    root = str(tmp_path)
    parent_id = asyncio.run(_insert_found_on_main_close(root, OTHER_TAG))

    exit_code, report = _run_cli(root, capsys)

    assert exit_code == 1
    assert [(f['tag'], f['task_id']) for f in report['findings']] == [(OTHER_TAG, parent_id)]


def test_cli_refuses_a_zero_byte_store_before_building_a_backend(tmp_path):
    db = make_zero_byte_task_store(tmp_path)

    with pytest.raises(TargetStoreUnpopulated):
        main(['--project-root', str(tmp_path)])

    assert db.stat().st_size == 0
