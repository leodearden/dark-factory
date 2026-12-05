"""A found_on_main close of a task with an unexecuted host half files a pure-gate successor (task 4615).

Driven through the public seam, TaskInterceptor.set_task_status, over a real
SqliteTaskBackend whose project root is a real git repo, so the found_on_main
commit passes the interceptor's ancestor check. Every outcome is read back
through the backend. Rule: shared/src/shared/host_half.py; policy:
docs/task-authoring.md §5 "Filing the host half".
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import pytest
import pytest_asyncio
from _fm_git_repos import _init_git_repo
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from shared.project_layout import escalation_queue_dir
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.backends.task_backend_types import AddTaskResult
from fused_memory.config.schema import FusedMemoryConfig, ReconciliationConfig, TaskmasterConfig
from fused_memory.middleware.host_half_successor import file_host_half_successor
from fused_memory.middleware.host_half_successor_escalation import ANCHOR_TASK_ID
from fused_memory.middleware.task_interceptor import TaskInterceptor
from fused_memory.models.reconciliation import EventType
from fused_memory.models.scope import resolve_project_id
from fused_memory.reconciliation.event_buffer import EventBuffer

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SUCCESSOR_SOURCE = 'host-half-successor'
SUCCESSOR_LOGGER = 'fused_memory.middleware.host_half_successor'
STRANDED_NOTE = 'reconcile: branch already on main when stranded in-progress'
PARENT_TITLE = 'Install the x transcript-check timer'
HOST_HALF = ['scripts/x@.service', 'scripts/x@.timer', 'scripts/install-x-timer.sh']
PARENT_FILES = [*HOST_HALF, 'scripts/tests/test_install_x_timer.py']
_EVENT_WAIT_SECONDS = 30


class _SuccessorInsertFails(SqliteTaskBackend):
    """Backend whose insert of a host-half successor fails; every other insert succeeds."""

    async def add_task(
        self,
        project_root: str,
        prompt: str | None = None,
        title: str | None = None,
        description: str | None = None,
        details: str | None = None,
        dependencies: str | None = None,
        priority: str | None = None,
        metadata: str | None = None,
        tag: str | None = None,
        status: str = 'pending',
    ) -> AddTaskResult:
        if metadata is not None and json.loads(metadata).get('source') == SUCCESSOR_SOURCE:
            raise RuntimeError('boom')
        return await super().add_task(
            project_root, prompt, title, description, details, dependencies,
            priority, metadata, tag, status,
        )


class _SuccessorInsertWaits(SqliteTaskBackend):
    """Backend whose insert of a host-half successor waits for the test to release it."""

    def __init__(self, config: TaskmasterConfig) -> None:
        super().__init__(config)
        self.successor_insert_reached = asyncio.Event()
        self.release_successor_insert = asyncio.Event()

    async def add_task(
        self,
        project_root: str,
        prompt: str | None = None,
        title: str | None = None,
        description: str | None = None,
        details: str | None = None,
        dependencies: str | None = None,
        priority: str | None = None,
        metadata: str | None = None,
        tag: str | None = None,
        status: str = 'pending',
    ) -> AddTaskResult:
        if metadata is not None and json.loads(metadata).get('source') == SUCCESSOR_SOURCE:
            self.successor_insert_reached.set()
            await self.release_successor_insert.wait()
        return await super().add_task(
            project_root, prompt, title, description, details, dependencies,
            priority, metadata, tag, status,
        )


@pytest.fixture
def repo(tmp_path) -> tuple[str, str]:
    """A git repo whose working tree holds the parent's repo half, so the phantom-done gate passes."""
    path = tmp_path / 'repo'
    sha = _init_git_repo(path)
    for name in PARENT_FILES:
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text('landed\n')
    return str(path), sha


@pytest.fixture
def root(repo) -> str:
    return repo[0]


@pytest.fixture
def commit(repo) -> str:
    return repo[1]


@pytest_asyncio.fixture
async def event_buffer(tmp_path):
    buf = EventBuffer(db_path=tmp_path / 'host_half_successor_eb.db', buffer_size_threshold=100)
    await buf.initialize()
    yield buf
    await buf.close()


@pytest_asyncio.fixture
async def backend(root):
    b = SqliteTaskBackend(TaskmasterConfig(project_root=root))
    await b.start()
    yield b
    await b.close()


@pytest.fixture
def interceptor(backend, event_buffer):
    return TaskInterceptor(backend, None, event_buffer)


async def _seed(
    backend: SqliteTaskBackend,
    root: str,
    *,
    title: str = PARENT_TITLE,
    metadata: dict[str, Any] | None = None,
    dependencies: str | None = None,
) -> str:
    added = await backend.add_task(
        project_root=root,
        title=title,
        description='Ship the units and their installer',
        priority='high',
        metadata=json.dumps({'files': PARENT_FILES} if metadata is None else metadata),
        dependencies=dependencies,
    )
    return str(added['id'])


async def _seed_in_progress_parent(
    interceptor: TaskInterceptor,
    backend: SqliteTaskBackend,
    root: str,
    *,
    metadata: dict[str, Any] | None = None,
) -> str:
    pid = await _seed(backend, root, metadata=metadata)
    result = await interceptor.set_task_status(pid, 'in-progress', root)
    assert 'error' not in result, result
    return pid


async def _close_found_on_main(
    interceptor: TaskInterceptor, root: str, pid: str, commit: str,
) -> dict[str, Any]:
    return await interceptor.set_task_status(
        pid,
        'done',
        root,
        done_provenance={'kind': 'found_on_main', 'commit': commit, 'note': STRANDED_NOTE},
        agent_id='orchestrator',
    )


async def _all_tasks(backend: SqliteTaskBackend, root: str) -> list[dict[str, Any]]:
    return list((await backend.get_tasks(root))['tasks'])


async def _successors(backend: SqliteTaskBackend, root: str) -> list[dict[str, Any]]:
    return [
        t for t in await _all_tasks(backend, root)
        if (t.get('metadata') or {}).get('source') == SUCCESSOR_SOURCE
    ]


async def _status_of(backend: SqliteTaskBackend, root: str, task_id: str) -> str:
    return (await backend.get_task(task_id, project_root=root))['status']


def _successor_failures(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.ERROR and r.getMessage().startswith('host_half_successor_failed:')
    ]


def _successor_skips(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith('host_half_successor_skipped:')
    ]


def _failure_escalations(root: str) -> list[Escalation]:
    return EscalationQueue(escalation_queue_dir(root)).get_by_task(ANCHOR_TASK_ID, status='pending')


@pytest.mark.asyncio
async def test_found_on_main_close_files_one_pure_gate_successor(interceptor, backend, root, commit):
    pid = await _seed_in_progress_parent(interceptor, backend, root)

    result = await _close_found_on_main(interceptor, root, pid, commit)

    assert 'error' not in result, result
    assert await _status_of(backend, root, pid) == 'done'
    [successor] = await _successors(backend, root)
    md = successor['metadata']
    assert md['task_kind'] == 'deterministic'
    assert md['always_escalates'] is True
    assert 'before_done' not in md
    assert md['execution_class'] == 'operational'
    assert md['pure_gate_from'] == 'execution_class=operational'
    assert md['spawned_from'] == pid
    assert md['files'] == HOST_HALF
    assert [str(d) for d in successor['dependencies']] == [pid]
    assert successor['status'] == 'pending'
    assert pid in successor['title']
    assert successor['title'] != PARENT_TITLE
    for named in (commit, *HOST_HALF):
        assert named in successor['description'], named


@pytest.mark.asyncio
async def test_reopen_and_reclose_keeps_exactly_one_successor(
    interceptor, backend, root, commit, caplog,
):
    pid = await _seed_in_progress_parent(interceptor, backend, root)
    assert 'error' not in await _close_found_on_main(interceptor, root, pid, commit)
    [first] = await _successors(backend, root)

    reopened = await interceptor.set_task_status(
        pid, 'pending', root, reopen_reason='re-check the landed branch',
    )
    assert 'error' not in reopened, reopened
    assert 'error' not in await interceptor.set_task_status(pid, 'in-progress', root)
    with caplog.at_level(logging.INFO, logger=SUCCESSOR_LOGGER):
        assert 'error' not in await _close_found_on_main(interceptor, root, pid, commit)

    assert len(await _successors(backend, root)) == 1
    assert _successor_failures(caplog) == []
    assert _successor_skips(caplog) == [
        f'host_half_successor_skipped: parent={pid} existing={first["id"]}',
    ]


@pytest.mark.asyncio
async def test_done_without_provenance_files_nothing(interceptor, backend, root):
    pid = await _seed_in_progress_parent(interceptor, backend, root)
    count_before = len(await _all_tasks(backend, root))

    result = await interceptor.set_task_status(pid, 'done', root)

    assert 'error' not in result, result
    assert len(await _all_tasks(backend, root)) == count_before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'metadata',
    [
        {'task_kind': 'deterministic', 'always_escalates': True, 'files': PARENT_FILES},
        {'files': ['scripts/legibility/check_x_liveness.sh', 'scripts/tests/test_x.py']},
    ],
    ids=['deterministic-parent', 'no-host-install-path'],
)
async def test_parent_without_an_unexecuted_host_half_files_nothing(
    metadata, interceptor, backend, root, commit,
):
    pid = await _seed_in_progress_parent(interceptor, backend, root, metadata=metadata)
    count_before = len(await _all_tasks(backend, root))

    result = await _close_found_on_main(interceptor, root, pid, commit)

    assert 'error' not in result, result
    assert await _status_of(backend, root, pid) == 'done'
    assert len(await _all_tasks(backend, root)) == count_before


@pytest.mark.asyncio
@pytest.mark.parametrize('link', ['dependency', 'spawned_from'])
async def test_existing_host_half_task_suppresses_the_successor(
    link, interceptor, backend, root, commit, caplog,
):
    pid = await _seed_in_progress_parent(interceptor, backend, root)
    gate_metadata: dict[str, Any] = {'task_kind': 'deterministic', 'always_escalates': True}
    if link == 'spawned_from':
        gate_metadata['spawned_from'] = pid
    gate_id = await _seed(
        backend,
        root,
        title='Run the x installer on the host',
        metadata=gate_metadata,
        dependencies=pid if link == 'dependency' else None,
    )
    count_before = len(await _all_tasks(backend, root))

    with caplog.at_level(logging.INFO, logger=SUCCESSOR_LOGGER):
        result = await _close_found_on_main(interceptor, root, pid, commit)

    assert 'error' not in result, result
    assert len(await _all_tasks(backend, root)) == count_before
    assert await _successors(backend, root) == []
    assert _successor_failures(caplog) == []
    assert _successor_skips(caplog) == [f'host_half_successor_skipped: parent={pid} existing={gate_id}']


@pytest.mark.asyncio
async def test_successor_insert_failure_fails_soft(repo, event_buffer, caplog):
    root, commit = repo
    failing_backend = _SuccessorInsertFails(TaskmasterConfig(project_root=root))
    await failing_backend.start()
    try:
        interceptor = TaskInterceptor(failing_backend, None, event_buffer)
        pid = await _seed_in_progress_parent(interceptor, failing_backend, root)

        with caplog.at_level(logging.ERROR, logger=SUCCESSOR_LOGGER):
            result = await _close_found_on_main(interceptor, root, pid, commit)

        assert 'error' not in result, result
        assert await _status_of(failing_backend, root, pid) == 'done'
        assert await _successors(failing_backend, root) == []
    finally:
        await failing_backend.close()
    failures = _successor_failures(caplog)
    assert len(failures) == 1, failures
    assert f'parent={pid}' in failures[0]


@pytest.mark.asyncio
@pytest.mark.defect('explore:20261204T182500:2')
async def test_a_failed_filing_files_one_escalation_and_the_close_still_succeeds(repo, event_buffer):
    root, commit = repo
    failing_backend = _SuccessorInsertFails(TaskmasterConfig(project_root=root))
    await failing_backend.start()
    try:
        interceptor = TaskInterceptor(failing_backend, None, event_buffer)
        pid = await _seed_in_progress_parent(interceptor, failing_backend, root)

        result = await _close_found_on_main(interceptor, root, pid, commit)

        assert 'error' not in result, result
        assert await _status_of(failing_backend, root, pid) == 'done'
        assert await _successors(failing_backend, root) == []
    finally:
        await failing_backend.close()
    [record] = _failure_escalations(root)
    assert record.category == 'host_half_successor_failed'
    assert pid in record.summary
    for named in (*HOST_HALF, 'boom'):
        assert named in record.detail, named


@pytest.mark.asyncio
async def test_a_filed_or_skipped_successor_files_no_escalation(interceptor, backend, root, commit):
    pid = await _seed_in_progress_parent(interceptor, backend, root)
    assert 'error' not in await _close_found_on_main(interceptor, root, pid, commit)
    assert len(await _successors(backend, root)) == 1
    assert _failure_escalations(root) == []

    reopened = await interceptor.set_task_status(
        pid, 'pending', root, reopen_reason='re-check the landed branch',
    )
    assert 'error' not in reopened, reopened
    assert 'error' not in await interceptor.set_task_status(pid, 'in-progress', root)
    assert 'error' not in await _close_found_on_main(interceptor, root, pid, commit)

    assert len(await _successors(backend, root)) == 1
    assert _failure_escalations(root) == []


@pytest.mark.asyncio
async def test_cancelled_request_still_files_the_successor(repo, event_buffer, caplog):
    root, commit = repo
    waiting_backend = _SuccessorInsertWaits(TaskmasterConfig(project_root=root))
    await waiting_backend.start()
    try:
        interceptor = TaskInterceptor(waiting_backend, None, event_buffer)
        pid = await _seed_in_progress_parent(interceptor, waiting_backend, root)
        request = asyncio.create_task(_close_found_on_main(interceptor, root, pid, commit))
        await waiting_backend.successor_insert_reached.wait()

        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        with caplog.at_level(logging.ERROR, logger=SUCCESSOR_LOGGER):
            waiting_backend.release_successor_insert.set()
            await asyncio.wait_for(interceptor.drain(), _EVENT_WAIT_SECONDS)

        assert await _status_of(waiting_backend, root, pid) == 'done'
        [successor] = await _successors(waiting_backend, root)
        assert successor['metadata']['spawned_from'] == pid
    finally:
        await waiting_backend.close()
    assert _successor_failures(caplog) == []


@pytest.mark.asyncio
async def test_cancelled_filing_is_logged_escalated_and_reraised(root, caplog):
    waiting_backend = _SuccessorInsertWaits(TaskmasterConfig(project_root=root))
    await waiting_backend.start()
    try:
        pid = await _seed(waiting_backend, root)
        filing = asyncio.create_task(file_host_half_successor(
            waiting_backend,
            write_lock=asyncio.Lock(),
            parent_id=pid,
            project_root=root,
            tag=None,
            host_paths=tuple(HOST_HALF),
        ))
        await waiting_backend.successor_insert_reached.wait()

        with caplog.at_level(logging.ERROR, logger=SUCCESSOR_LOGGER):
            filing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await filing

        assert await _successors(waiting_backend, root) == []
    finally:
        await waiting_backend.close()
    assert _successor_failures(caplog) == [f'host_half_successor_failed: parent={pid} reason=cancelled']
    [record] = _failure_escalations(root)
    assert pid in record.summary
    assert 'cancelled' in record.detail


@pytest.mark.asyncio
async def test_filed_successor_is_journaled_as_task_created(
    interceptor, backend, root, commit, event_buffer,
):
    pid = await _seed_in_progress_parent(interceptor, backend, root)
    assert 'error' not in await _close_found_on_main(interceptor, root, pid, commit)
    [successor] = await _successors(backend, root)

    events = await event_buffer.peek_buffered(resolve_project_id(root), limit=100)

    created = [
        e for e in events
        if e.type == EventType.task_created and e.payload.get('task_id') == str(successor['id'])
    ]
    assert len(created) == 1, events
    assert created[0].payload['source'] == SUCCESSOR_SOURCE
    assert created[0].payload['spawned_from'] == pid
    assert created[0].payload['operation'] == 'add_task'


def test_kill_switch_defaults_to_filing():
    assert ReconciliationConfig().file_host_half_successors is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('reconciliation', 'expected_successors'),
    [({'file_host_half_successors': False}, 0), ({}, 1)],
    ids=['switched-off', 'default'],
)
async def test_kill_switch_governs_the_filing(
    reconciliation, expected_successors, backend, event_buffer, root, commit,
):
    config = FusedMemoryConfig(reconciliation=ReconciliationConfig.model_validate(reconciliation))
    interceptor = TaskInterceptor(backend, None, event_buffer, config=config)
    pid = await _seed_in_progress_parent(interceptor, backend, root)

    result = await _close_found_on_main(interceptor, root, pid, commit)

    assert 'error' not in result, result
    assert await _status_of(backend, root, pid) == 'done'
    assert len(await _successors(backend, root)) == expected_successors
