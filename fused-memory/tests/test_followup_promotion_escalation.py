"""A follow-up promotion that fails after its trigger's write files one folded escalation (task 11541).

The trigger's write has already committed when its promotion runs, so the failure cannot fail
the call; this alarm is what keeps it from being silent. Records are read back from the real
queue under ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

from _submit_stack import pending_promotion_escalations

from fused_memory.middleware.followup_promotion_escalation import file_followup_promotion_failure


def test_a_failure_files_one_blocking_record_in_the_projects_queue(tmp_path: Path) -> None:
    filed = file_followup_promotion_failure(
        str(tmp_path), stage='promote_dependencies', task_id='42', error=RuntimeError('table locked'),
    )

    [record] = pending_promotion_escalations(str(tmp_path))
    assert filed == record.id
    assert record.severity == 'blocking'
    assert record.category == 'followup_promotion_failed'
    for named in ('promote_dependencies', '42', 'RuntimeError', 'table locked'):
        assert named in record.detail


def test_a_second_failure_folds_into_the_pending_record(tmp_path: Path) -> None:
    first = file_followup_promotion_failure(
        str(tmp_path), stage='promote_dependencies', task_id='42', error=RuntimeError('table locked'),
    )
    second = file_followup_promotion_failure(
        str(tmp_path), stage='promote_on_transition', task_id='43', error=OSError('disk full'),
    )

    assert second == first
    assert len(pending_promotion_escalations(str(tmp_path))) == 1


def test_a_sweep_failure_names_no_single_task(tmp_path: Path) -> None:
    file_followup_promotion_failure(str(tmp_path), stage='repromote_sweep', task_id=None, error=RuntimeError('x'))

    [record] = pending_promotion_escalations(str(tmp_path))
    assert 'no single task' in record.detail


def test_no_project_root_files_nothing_and_raises_nothing() -> None:
    assert file_followup_promotion_failure(
        None, stage='promote_dependencies', task_id='42', error=RuntimeError('x'),
    ) is None
