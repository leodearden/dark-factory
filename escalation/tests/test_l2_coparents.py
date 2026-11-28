"""An L1 belongs to at most one pending L2 (task 3587).

The regression: L1 esc-3713-9 was listed by two pending L2s, esc-3713-10 and
esc-3713-12, filed under different root causes.  ``promote_to_l2`` deduped on
the canonical root cause alone, so nothing stopped the second promote from
claiming a member the first already held.  Resolution cascades only downward,
so when esc-3713-10 closed and dismissed esc-3713-9, esc-3713-12 stayed pending
over a cluster with every member closed.

``index_pending_l2_parents`` and ``EscalationQueue.pending_l2_parents`` are the
one definition of "co-parent"; the promote prevention and the orchestrator's
moot sweep both read it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from escalation.models import Escalation
from escalation.queue import EscalationQueue, index_pending_l2_parents


def _l1(esc_id: str, *, task_id: str = '3713') -> Escalation:
    return Escalation(
        id=esc_id,
        task_id=task_id,
        agent_role='harness-orphan-reaper',
        severity='blocking',
        category='design_concern',
        summary=f'cluster member {esc_id}',
        level=1,
    )


def _l2(esc_id: str, members: list[str], *, root_cause: str) -> Escalation:
    return Escalation(
        id=esc_id,
        task_id='3713',
        agent_role='escalation-watcher-auto',
        severity='blocking',
        category='design_concern',
        summary=f'cluster {esc_id}',
        level=2,
        members=members,
        root_cause=root_cause,
    )


@pytest.fixture
def queue(tmp_path: Path) -> EscalationQueue:
    return EscalationQueue(tmp_path / 'esc')


class TestPendingL2Parents:
    def test_two_pending_l2s_listing_one_member_are_both_its_parents(self, queue):
        queue.submit(_l1('esc-3713-9'))
        queue.submit(_l2('esc-3713-10', ['esc-3713-9'], root_cause='cause one'))
        queue.submit(_l2('esc-3713-12', ['esc-3713-9'], root_cause='cause two'))

        assert queue.pending_l2_parents(['esc-3713-9']) == {
            'esc-3713-9': frozenset({'esc-3713-10', 'esc-3713-12'}),
        }

    @pytest.mark.parametrize('dismiss', [False, True], ids=['resolved', 'dismissed'])
    def test_a_closed_l2_is_not_a_parent(self, queue, dismiss):
        queue.submit(_l1('esc-3713-9'))
        queue.submit(_l2('esc-3713-10', ['esc-3713-9'], root_cause='cause one'))
        queue.submit(_l2('esc-3713-12', ['esc-3713-9'], root_cause='cause two'))
        queue.resolve(
            'esc-3713-10', 'closed', dismiss=dismiss, resolution_class='benign',
        )

        assert queue.pending_l2_parents(['esc-3713-9']) == {
            'esc-3713-9': frozenset({'esc-3713-12'}),
        }

    @pytest.mark.parametrize('level', [0, 1])
    def test_a_record_below_l2_with_members_is_not_a_parent(self, queue, level):
        queue.submit(_l1('esc-3713-9'))
        lower = _l2('esc-3713-11', ['esc-3713-9'], root_cause='cause one')
        lower.level = level
        queue.submit(lower)

        assert queue.pending_l2_parents(['esc-3713-9']) == {}

    def test_a_member_no_pending_l2_lists_is_absent(self, queue):
        queue.submit(_l1('esc-3713-9'))
        queue.submit(_l1('esc-3713-8'))
        queue.submit(_l2('esc-3713-10', ['esc-3713-9'], root_cause='cause one'))

        assert queue.pending_l2_parents(['esc-3713-8', 'esc-3713-9']) == {
            'esc-3713-9': frozenset({'esc-3713-10'}),
        }


def test_index_over_an_explicit_record_list_needs_no_queue():
    closed = _l2('esc-3713-13', ['esc-3713-9'], root_cause='cause three')
    closed.status = 'dismissed'
    records = [
        _l1('esc-3713-9'),
        _l2('esc-3713-10', ['esc-3713-9', 'esc-3713-8'], root_cause='cause one'),
        _l2('esc-3713-12', ['esc-3713-9'], root_cause='cause two'),
        closed,
    ]

    assert index_pending_l2_parents(records) == {
        'esc-3713-9': frozenset({'esc-3713-10', 'esc-3713-12'}),
        'esc-3713-8': frozenset({'esc-3713-10'}),
    }
