"""The /prds fetch budget must be structurally deliverable (boundary row 12a).

Written in the idiom of ``test_tasks_budget.py``: shipped constants only, no
fakes and no event loop, the browser's fetch abort taken from the abort the
shipped ``data.js`` arms for /prds (read by running its production poll
through ``dashboard/tests/js/_abort_delay_probe.mjs``, never parsed out of its
source), and every name read is public. The /prds handler acquires each
root's snapshot unit, lineage index, scheduler state and task activity
together, then that root's population confirmation read, then its PRD
documents, inside a per-root share of a whole-handler deadline, so the same arithmetic must hold here: each part
fits the layer above it, and the whole fits the browser's abort.
"""

from __future__ import annotations

from _browser_abort import browser_abort_ms

from dashboard.api import prds
from dashboard.data import (
    escalation_corpus,
    prd_population,
    prd_signal,
    scheduler,
    task_activity,
    task_lineage,
    task_snapshot,
    tasks,
)

_PRDS_ENDPOINT = '/api/v2/dashboard/prds'


def _snapshot_reads() -> float:
    """The snapshot unit's worst case: its stages run one after another."""
    stages = task_snapshot.UNIT_MCP_STAGES
    assert stages and all(stages), 'every stage names at least one bounded operation'
    return task_snapshot.PER_CALL_TIMEOUT * len(stages)


def test_prds_budget_is_structurally_deliverable() -> None:
    budget = prds.PRDS_BUDGET
    snapshot_reads = _snapshot_reads()

    assert snapshot_reads <= budget.per_project, (
        f'the snapshot unit costs up to {snapshot_reads}s per root, beyond the '
        f'{budget.per_project}s per-root share'
    )
    assert budget.per_project > task_lineage.LINEAGE_REQUEST_WAIT_SECONDS, (
        'a slow lineage read must land as stale or unknown lineage, never as a '
        'budget-degraded root'
    )
    assert budget.per_project <= budget.total
    assert budget.total * 1000 < browser_abort_ms(_PRDS_ENDPOINT), (
        f'the {budget.total}s /prds deadline would be aborted by the browser before '
        'its degraded payload could render'
    )
    assert 1 < budget.root_concurrency <= 8


_REQUEST_WAITS = {
    'request-wide reads': prds.REQUEST_READS_WAIT_SECONDS,
    'lineage': task_lineage.LINEAGE_REQUEST_WAIT_SECONDS,
    'scheduler state': scheduler.SCHEDULER_STATE_REQUEST_WAIT_SECONDS,
    'activity': task_activity.ACTIVITY_REQUEST_WAIT_SECONDS,
    'documents': prd_signal.PRD_DOCUMENTS_REQUEST_WAIT_SECONDS,
}


def test_every_request_wait_lands_as_a_degraded_input_not_a_degraded_root() -> None:
    per_project = prds.PRDS_BUDGET.per_project
    over = {name: wait for name, wait in _REQUEST_WAITS.items() if wait >= per_project}
    assert not over, (
        f'request waits {over} reach the {per_project}s per-root share, so a slow read '
        'would degrade the whole root instead of landing for the next poll'
    )


def test_the_request_wide_stage_leaves_every_root_its_full_share() -> None:
    budget = prds.PRDS_BUDGET
    assert prds.REQUEST_READS_WAIT_SECONDS + budget.per_project <= budget.total, (
        f'the {prds.REQUEST_READS_WAIT_SECONDS}s request-wide stage runs before the fan-out, '
        f'so it would eat into a root\'s {budget.per_project}s share of the '
        f'{budget.total}s deadline'
    )


def test_the_confirmation_and_documents_stages_fit_after_the_snapshot_reads() -> None:
    sequential = (
        _snapshot_reads()
        + prd_population.CONFIRMATION_READ_TIMEOUT
        + prd_signal.PRD_DOCUMENTS_REQUEST_WAIT_SECONDS
    )
    assert sequential <= prds.PRDS_BUDGET.per_project, (
        f'the confirmation read and the documents read wait after the snapshot unit, '
        f'{sequential}s in all, beyond the {prds.PRDS_BUDGET.per_project}s per-root share'
    )


def test_the_lineage_read_releases_its_slot_before_the_next_refresh() -> None:
    cold_read = len(tasks.COLD_SESSION_POSTS) * task_lineage.LINEAGE_PER_CALL_TIMEOUT
    assert task_lineage.LINEAGE_TTL_SECONDS < task_lineage.LINEAGE_FRESHNESS_BOUND_SECONDS
    assert cold_read <= task_lineage.LINEAGE_READ_TIMEOUT < task_lineage.LINEAGE_TTL_SECONDS
    assert task_lineage.LINEAGE_PER_CALL_TIMEOUT < 10


def test_a_stand_in_view_states_the_loosest_input_bound() -> None:
    loosest = max(
        task_snapshot.FRESHNESS_BOUND_SECONDS,
        task_lineage.LINEAGE_FRESHNESS_BOUND_SECONDS,
        escalation_corpus.CORPUS_FRESHNESS_BOUND_SECONDS,
        scheduler.SCHEDULER_STATE_FRESHNESS_BOUND_SECONDS,
        task_activity.ACTIVITY_FRESHNESS_BOUND_SECONDS,
        prd_signal.PRD_DOCUMENTS_FRESHNESS_BOUND_SECONDS,
    )
    assert loosest == prds.STAND_IN_VIEW_BOUND_SECONDS


def test_the_open_question_1_figures_are_pinned() -> None:
    assert task_lineage.LINEAGE_TTL_SECONDS == 300
    assert task_lineage.LINEAGE_FRESHNESS_BOUND_SECONDS == 900
    assert task_lineage.LINEAGE_PER_CALL_TIMEOUT == 6.0
    assert prds.PRDS_BUDGET.total == 20.0
    assert prds.REQUEST_READS_WAIT_SECONDS == 2.0
    assert prds.PRDS_BUDGET.root_concurrency == 4
