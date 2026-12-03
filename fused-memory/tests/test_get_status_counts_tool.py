"""get_status_counts over a real SQLite task store.

The tool answers a status census in one request, so its counts must always
equal a tally of ``get_statuses`` over the same store. Every case arranges its
store through the backend's public writes, or through the
``shared.project_layout.tasks_db`` file for states no writer produces.
"""

from __future__ import annotations

import collections
import contextlib
import re
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from _real_git_task_stack import RealGitTaskStack, real_git_task_stack
from shared.project_layout import tasks_db
from shared.task_store_schema import TASK_STORE_DDL
from shared.task_tags import DEFAULT_TAG
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]


def _tally(statuses_reply: dict[str, Any]) -> dict[str, int]:
    return dict(collections.Counter(statuses_reply['statuses'].values()))


@pytest_asyncio.fixture
async def count_stack(tmp_path: Path) -> AsyncIterator[RealGitTaskStack]:
    async with real_git_task_stack(tmp_path) as stack:
        yield stack


@pytest.mark.asyncio
async def test_counts_equal_a_tally_of_get_statuses(count_stack):
    for status, n in (
        ('pending', 2), ('done', 3), ('in-progress', 1), ('cancelled', 1), ('blocked', 1),
    ):
        for _ in range(n):
            await count_stack.seed(status)

    reply = await count_stack.call('get_status_counts')
    statuses = await count_stack.call('get_statuses')

    assert set(reply) == {'counts', 'total'}
    assert reply['counts'] == _tally(statuses)
    assert reply['total'] == len(statuses['statuses'])
    assert reply['counts'] == {
        'pending': 2, 'done': 3, 'in-progress': 1, 'cancelled': 1, 'blocked': 1,
    }


@pytest.mark.asyncio
async def test_an_empty_project_counts_zero(count_stack):
    assert await count_stack.call('get_status_counts') == {'counts': {}, 'total': 0}


@pytest.mark.asyncio
async def test_tag_scopes_the_count(count_stack):
    await count_stack.seed('pending')
    await count_stack.seed('done')
    await count_stack.seed('pending', tag='feature-x')

    tagged = await count_stack.call('get_status_counts', tag='feature-x')
    default = await count_stack.call('get_status_counts')

    assert tagged == {'counts': {'pending': 1}, 'total': 1}
    assert default == {'counts': {'pending': 1, 'done': 1}, 'total': 2}


@pytest.mark.asyncio
async def test_a_null_status_counts_as_unknown(count_stack):
    ddl, n = re.subn(r'(status\s+TEXT) NOT NULL', r'\1', TASK_STORE_DDL, count=1)
    assert n == 1
    db = tasks_db(count_stack.root)
    db.parent.mkdir(parents=True)
    with contextlib.closing(sqlite3.connect(db)) as conn, conn:
        conn.executescript(ddl)
        conn.executemany(
            'INSERT INTO tasks (tag, id, title, status, updated_at) VALUES (?, ?, ?, ?, ?)',
            [
                (DEFAULT_TAG, 1, 'pending task', 'pending', '2026-12-01T00:00:00+00:00'),
                (DEFAULT_TAG, 2, 'null-status task', None, '2026-12-01T00:00:00+00:00'),
                (DEFAULT_TAG, 3, 'unknown-status task', 'unknown', '2026-12-01T00:00:00+00:00'),
            ],
        )

    reply = await count_stack.call('get_status_counts')
    statuses = await count_stack.call('get_statuses')

    assert reply == {'counts': {'pending': 1, 'unknown': 2}, 'total': 3}
    assert reply['counts'] == _tally(statuses)


@pytest.mark.asyncio
@pytest.mark.parametrize('bad_root_kind', ['non-git-dir', 'relative'])
async def test_a_non_git_or_relative_root_is_rejected_like_get_statuses(
    count_stack, tmp_path, bad_root_kind,
):
    if bad_root_kind == 'non-git-dir':
        not_a_repo = tmp_path / 'not-a-repo'
        not_a_repo.mkdir()
        bad_root = str(not_a_repo)
    else:
        bad_root = 'relative/root'

    reply = await count_stack.call('get_status_counts', project_root=bad_root)
    statuses = await count_stack.call('get_statuses', project_root=bad_root)

    assert reply == statuses
    assert reply['error_type'] == 'ValidationError'
    if bad_root_kind == 'non-git-dir':
        assert not tasks_db(bad_root).exists()
