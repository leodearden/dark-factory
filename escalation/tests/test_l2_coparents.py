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
import pytest_asyncio
from _filing_tools import call_promote

from escalation.models import Escalation
from escalation.queue import EscalationQueue, index_pending_l2_parents
from escalation.server import create_server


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


ROLE = 'escalation-watcher-auto'
# Minted L2 ids come from make_id(CLUSTER_TASK_ID); a namespace apart from the
# seeded esc-3713-N members keeps a later seed from overwriting a minted L2.
CLUSTER_TASK_ID = '3700'


def _promote_args(member_ids: list[str], root_cause: str) -> dict[str, object]:
    return {
        'task_id': CLUSTER_TASK_ID,
        'agent_role': ROLE,
        'member_ids': member_ids,
        'root_cause': root_cause,
        'evidence': 'members share one cause',
        'options': ['A: fix forward', 'B: close'],
        'summary': f'cluster for {root_cause}',
    }


def _seed(queue: EscalationQueue, esc_id: str, *, severity: str = 'blocking') -> None:
    member = _l1(esc_id)
    member.severity = severity
    queue.submit(member)


def _pending_l2_ids(queue: EscalationQueue) -> set[str]:
    return {record.id for record in queue.get_pending() if record.level == 2}


@pytest.fixture
def server(queue: EscalationQueue):
    return create_server(queue, startup_sweep=False)


@pytest_asyncio.fixture
async def cluster_a(queue, server) -> str:
    _seed(queue, 'esc-3713-1')
    created = await call_promote(server, **_promote_args(['esc-3713-1'], 'cause-a'))
    assert created['status'] == 'created', created
    return created['id']


@pytest.mark.asyncio
class TestPromoteNeverMintsACoParent:
    async def test_a_promote_of_only_claimed_members_is_refused(
        self, queue, server, cluster_a,
    ):
        before = queue.get(cluster_a)

        result = await call_promote(server, **_promote_args(['esc-3713-1'], 'cause-b'))

        assert result['status'] == 'refused', result
        assert result['code'] == 'members_already_clustered'
        assert result['claimed'] == {'esc-3713-1': [cluster_a]}
        assert result['next_action']
        assert _pending_l2_ids(queue) == {cluster_a}
        after = queue.get(cluster_a)
        assert after is not None and before is not None
        assert after.members == before.members == ['esc-3713-1']
        assert after.updated_at == before.updated_at

    async def test_a_create_mints_only_the_unclaimed_members(
        self, queue, server, cluster_a,
    ):
        _seed(queue, 'esc-3713-2')

        result = await call_promote(
            server, **_promote_args(['esc-3713-1', 'esc-3713-2'], 'cause-b'),
        )

        assert result['status'] == 'created', result
        assert result['members'] == ['esc-3713-2']
        assert result['already_clustered'] == {'esc-3713-1': [cluster_a]}
        minted = queue.get(result['id'])
        assert minted is not None
        assert minted.members == ['esc-3713-2']

    async def test_severity_is_derived_from_the_joining_members_only(
        self, queue, server,
    ):
        _seed(queue, 'esc-3713-1', severity='critical')
        claimed = await call_promote(server, **_promote_args(['esc-3713-1'], 'cause-a'))
        assert claimed['severity'] == 'critical', claimed
        _seed(queue, 'esc-3713-2', severity='blocking')

        result = await call_promote(
            server, **_promote_args(['esc-3713-1', 'esc-3713-2'], 'cause-b'),
        )

        assert result['status'] == 'created', result
        assert result['severity'] == 'blocking'

    async def test_info_refusal_is_judged_over_the_joining_members(
        self, queue, server, cluster_a,
    ):
        _seed(queue, 'esc-3713-2', severity='info')

        result = await call_promote(
            server, **_promote_args(['esc-3713-1', 'esc-3713-2'], 'cause-b'),
        )

        assert result['code'] == 'info_only_cluster', result
        assert result['members'] == ['esc-3713-2']
        assert _pending_l2_ids(queue) == {cluster_a}

    async def test_the_fold_target_is_not_a_co_parent_of_itself(
        self, queue, server, cluster_a,
    ):
        result = await call_promote(server, **_promote_args(['esc-3713-1'], 'Cause-A.'))

        assert result['status'] == 'updated', result
        assert result['id'] == cluster_a
        assert result['members'] == ['esc-3713-1']
        assert 'already_clustered' not in result

    async def test_a_fold_appends_only_the_unclaimed_members(
        self, queue, server, cluster_a,
    ):
        _seed(queue, 'esc-3713-3')
        cluster_c = await call_promote(server, **_promote_args(['esc-3713-3'], 'cause-c'))
        assert cluster_c['status'] == 'created', cluster_c
        _seed(queue, 'esc-3713-4')

        result = await call_promote(
            server, **_promote_args(['esc-3713-1', 'esc-3713-4'], 'cause-c'),
        )

        assert result['status'] == 'updated', result
        assert result['id'] == cluster_c['id']
        assert result['members'] == ['esc-3713-3', 'esc-3713-4']
        assert result['already_clustered'] == {'esc-3713-1': [cluster_a]}
        a = queue.get(cluster_a)
        assert a is not None and a.members == ['esc-3713-1']

    async def test_an_unfiltered_create_keeps_its_existing_response_shape(
        self, queue, server,
    ):
        _seed(queue, 'esc-3713-1')

        result = await call_promote(server, **_promote_args(['esc-3713-1'], 'cause-a'))

        assert set(result) == {'id', 'status', 'members', 'severity'}


@pytest.mark.asyncio
async def test_every_member_keeps_at_most_one_pending_parent(queue, server):
    for esc_id in ('esc-3713-1', 'esc-3713-2', 'esc-3713-3', 'esc-3713-4'):
        _seed(queue, esc_id)
    sequence = [
        (['esc-3713-1'], 'cause-a'),
        (['esc-3713-1'], 'cause-b'),
        (['esc-3713-1', 'esc-3713-2'], 'cause-b'),
        (['esc-3713-1'], 'CAUSE-A'),
        (['esc-3713-3'], 'cause-c'),
        (['esc-3713-1', 'esc-3713-2', 'esc-3713-4'], 'cause-c'),
        (['esc-3713-1', 'esc-3713-2', 'esc-3713-3', 'esc-3713-4'], 'cause-d'),
    ]
    for member_ids, root_cause in sequence:
        await call_promote(server, **_promote_args(member_ids, root_cause))

    parents = queue.pending_l2_parents(
        ['esc-3713-1', 'esc-3713-2', 'esc-3713-3', 'esc-3713-4'],
    )

    assert set(parents) == {'esc-3713-1', 'esc-3713-2', 'esc-3713-3', 'esc-3713-4'}
    assert all(len(ids) == 1 for ids in parents.values()), parents
