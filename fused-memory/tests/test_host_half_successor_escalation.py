"""A host-half successor that could not be filed files one folded escalation per project (task 12750).

The found_on_main close has already committed when its host-half gate is filed, so a failure
cannot fail the close and nothing retries it; this alarm is what keeps it from being silent.
Records are read back from the real queue under ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from escalation.models import Escalation
from escalation.queue import EscalationQueue
from shared.project_layout import escalation_queue_dir
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.middleware.host_half_successor_escalation import (
    ANCHOR_TASK_ID,
    file_host_half_successor_failure,
)

pytestmark = pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT)

_AUDIT_SCRIPT = 'fused-memory/scripts/audit_found_on_main_host_half.py'


def _pending(root: str) -> list[Escalation]:
    return EscalationQueue(escalation_queue_dir(root)).get_by_task(ANCHOR_TASK_ID, status='pending')


def test_a_failure_files_one_blocking_level_1_record_in_the_projects_queue(tmp_path: Path) -> None:
    root = str(tmp_path)
    host_paths = ('scripts/x@.service', 'scripts/install-x-timer.sh')

    filed = file_host_half_successor_failure(
        root, parent_id='42', tag=None, host_paths=host_paths, reason='RuntimeError: table locked',
    )

    [record] = _pending(root)
    assert filed == record.id
    assert record.severity == 'blocking'
    assert record.level == 1
    assert record.category == 'host_half_successor_failed'
    assert '42' in record.summary
    for named in ('42', *host_paths, 'RuntimeError: table locked'):
        assert named in record.detail
    assert _AUDIT_SCRIPT in record.suggested_action


def test_a_second_failure_folds_into_the_pending_record(tmp_path: Path) -> None:
    root = str(tmp_path)

    first = file_host_half_successor_failure(
        root, parent_id='42', tag=None, host_paths=('scripts/x@.timer',), reason='RuntimeError: table locked',
    )
    second = file_host_half_successor_failure(
        root, parent_id='43', tag=None, host_paths=('scripts/y@.timer',), reason='cancelled',
    )

    assert second == first
    assert len(_pending(root)) == 1


def test_no_project_root_files_nothing_and_raises_nothing() -> None:
    assert file_host_half_successor_failure(
        None, parent_id='42', tag=None, host_paths=('scripts/x@.timer',), reason='x',
    ) is None
