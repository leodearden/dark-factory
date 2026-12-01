"""Tests for scripts/check_auto_consolidation.py (task 10609).

Every ledger row and queue record the checks read is written by a production
writer, never by hand: Stage 1 summaries by
``memory_consolidator.py::write_stage1_cycle_summary`` over the report a REAL
``run_auto_consolidation`` cycle filled (or an executor-less report, the
harness backstop's shape), proposals through ``record_proposal``, calibration
rows by the executor's own calibration run, and queue records by the
executor's own filings. The fused-memory test helpers are loaded by path
(``fused_memory_test_helpers.py``).
"""

from __future__ import annotations

import dataclasses
import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import check_auto_consolidation as mod
import pytest
import pytest_asyncio
import yaml
from escalation.queue import EscalationQueue
from fused_memory.config.schema import ConsolidationAutoConfig, ReconciliationConfig
from fused_memory.models.reconciliation import StageId, StageReport
from fused_memory.reconciliation.consolidation_adjudicator_calibration import (
    EVAL_SET_PATH,
    MAX_UNANSWERED,
    STALL_BACKOFF,
    TRANSPORT_ATTEMPTS,
    CalibrationRecord,
    case_exclusion,
    load_eval_set,
    mark_stale_if_drifted,
)
from fused_memory.reconciliation.consolidation_auto_executor import (
    REFUSED_CATEGORY,
    run_auto_consolidation,
)
from fused_memory.reconciliation.recon_ledger import ReconLedgerStore
from fused_memory.reconciliation.stages.memory_consolidator import write_stage1_cycle_summary
from fused_memory.reconciliation.stages.task_knowledge_sync import write_stage2_cycle_summary
from fused_memory_test_helpers import load_fused_memory_test_helper
from shared.project_layout import reconciliation_escalation_queue_dir, reconciliation_ledger_db

fakes = load_fused_memory_test_helper('_auto_consolidation_fakes')
doubles = load_fused_memory_test_helper('_adjudicator_doubles')
wiring = load_fused_memory_test_helper('_auto_consolidation_wiring')

PROJECT_ID: str = fakes.PROJECT_ID
NOW: datetime = fakes.NOW
SCRIPT = Path(mod.__file__).resolve()
SUBPROCESS_TIMEOUT_SECS = 60


def unstaged_config() -> ConsolidationAutoConfig:
    """A config that leaves the project out of ``enabled_projects``."""
    return fakes.enabled_config(enabled_projects=[])


def identity_of(config: ConsolidationAutoConfig) -> str:
    """The identity a :func:`stage1_cycle` under *config* publishes."""
    return wiring.scripted_wiring(config=config).identity


def calibrating_answer() -> Any:
    """Calibration requests answered as the eval set expects; any other request kept whole."""
    return wiring.answer_eval_cases(doubles.EvalAnswerKey(load_eval_set()))


# --------------------------------------------------------------------------- #
# The world: a fake main checkout holding the live stores
# --------------------------------------------------------------------------- #


@dataclass
class World:
    root: Path
    ledger: ReconLedgerStore
    svc: Any
    queue: EscalationQueue

    @property
    def db(self) -> Path:
        return reconciliation_ledger_db(self.root)


async def open_world(root: Path) -> World:
    """The recon ledger and queue of the main checkout *root*, created empty."""
    db = reconciliation_ledger_db(root)
    db.parent.mkdir(parents=True, exist_ok=True)
    ledger = ReconLedgerStore(db)
    await ledger.initialize()
    return World(
        root=root,
        ledger=ledger,
        svc=fakes.FakeMemoryService(ledger),
        queue=EscalationQueue(reconciliation_escalation_queue_dir(root)),
    )


def make_main_checkout(tmp_path: Path) -> Path:
    """A main checkout named for the project: a ``.git`` directory is all main_checkout_of needs."""
    root = tmp_path / 'dark-factory'
    (root / '.git').mkdir(parents=True)
    return root


@pytest_asyncio.fixture
async def world(tmp_path) -> AsyncIterator[World]:
    opened = await open_world(make_main_checkout(tmp_path))
    yield opened
    await opened.ledger.close()


async def stage1_cycle(
    world: World,
    run_id: str,
    *,
    config: ConsolidationAutoConfig,
    answer: Any = None,
    eval_set_path: Path = EVAL_SET_PATH,
    now: datetime = NOW,
) -> StageReport:
    """One Stage 1 cycle: the real executor fills the report, the production writer persists it."""
    report = StageReport(stage=StageId.memory_consolidator, started_at=now, completed_at=now)
    await run_auto_consolidation(
        world.svc,
        fakes.FakeTaskBackend(),
        world.queue,
        project_id=PROJECT_ID,
        project_root=str(world.root),
        run_id=run_id,
        config=config,
        active_tasks=[],
        report=report,
        now=now,
        adjudicator=wiring.scripted_wiring(answer, config=config, eval_set_path=eval_set_path),
    )
    assert await write_stage1_cycle_summary(world.svc, PROJECT_ID, report, run_id)
    return report


async def backstop_summary(world: World, run_id: str, *, now: datetime = NOW) -> None:
    """A Stage 1 summary without executor stats: the harness backstop after Stage 1 raised early."""
    report = StageReport(stage=StageId.memory_consolidator, started_at=now, completed_at=now)
    assert await write_stage1_cycle_summary(world.svc, PROJECT_ID, report, run_id)


async def stage2_summary(world: World, run_id: str, *, now: datetime = NOW) -> None:
    report = StageReport(stage=StageId.task_knowledge_sync, started_at=now, completed_at=now)
    assert await write_stage2_cycle_summary(world.svc, PROJECT_ID, report, run_id)


def check(capsys, argv: Sequence[str], *, now: datetime = NOW) -> tuple[int, dict[str, Any]]:
    """The script's run() in-process: its exit code and its one JSON line, parsed."""
    code = mod.run(mod.build_parser().parse_args(list(argv)), now=now)
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert len(lines) == 1, out
    return code, json.loads(lines[0])


def args(name: str, root: Path, *extra: str) -> list[str]:
    return [name, '--project-root', str(root), '--project-id', PROJECT_ID, *extra]


# --------------------------------------------------------------------------- #
# code-live
# --------------------------------------------------------------------------- #


class TestCodeLive:
    async def test_an_unstaged_cycle_publishes_the_identity(self, world, capsys):
        config = unstaged_config()
        report = await stage1_cycle(world, 'cycle-01', config=config)
        assert report.stats['auto_consolidation_mode'] == 'unstaged'

        code, result = check(capsys, args('code-live', world.root))

        assert code == 0
        assert result['check'] == 'code-live'
        assert result['verdict'] == 'pass'
        assert result['reasons'] == ['identity_published']
        assert result['read']['identity'] == identity_of(config)
        assert result['read']['executor_summary'] == 'cycle-01'
        assert result['read']['summaries'] == ['cycle-01']
        assert result['producers']['stage1_summaries'] == 'written'

    async def test_the_fifth_newest_summary_is_enough(self, world, capsys):
        await stage1_cycle(world, 'cycle-01', config=unstaged_config())
        for n in range(2, 6):
            await backstop_summary(world, f'cycle-0{n}')

        code, result = check(capsys, args('code-live', world.root))

        assert code == 0
        assert result['reasons'] == ['identity_published']
        assert result['read']['summaries'] == ['cycle-05', 'cycle-04', 'cycle-03', 'cycle-02', 'cycle-01']
        assert result['read']['executor_summary'] == 'cycle-01'

    async def test_the_sixth_newest_summary_is_not_read(self, world, capsys):
        await stage1_cycle(world, 'cycle-01', config=unstaged_config())
        for n in range(2, 7):
            await backstop_summary(world, f'cycle-0{n}')

        code, result = check(capsys, args('code-live', world.root))

        assert code == 1
        assert result['verdict'] == 'fail'
        assert result['reasons'] == ['identity_absent']
        assert result['producers']['stage1_summaries'] == 'written'
        assert 'cycle-01' not in result['read']['summaries']
        assert result['read']['executor_summary'] is None

    async def test_an_empty_ledger_has_no_producer(self, world, capsys):
        code, result = check(capsys, args('code-live', world.root))

        assert code == 1
        assert result['reasons'] == ['no_producer']
        assert result['producers']['stage1_summaries'] == 'no_producer'

    async def test_a_stage2_summary_is_not_a_stage1_producer(self, world, capsys):
        await stage2_summary(world, 'cycle-01')

        code, result = check(capsys, args('code-live', world.root))

        assert code == 1
        assert result['reasons'] == ['no_producer']
        assert result['producers']['stage1_summaries'] == 'no_producer'

    async def test_another_projects_summary_is_not_read(self, world, capsys):
        await stage1_cycle(world, 'cycle-01', config=unstaged_config())

        code, result = check(capsys, ['code-live', '--project-root', str(world.root), '--project-id', 'reify'])

        assert code == 1
        assert result['reasons'] == ['no_producer']

    async def test_the_project_id_defaults_to_the_checkouts(self, world, capsys):
        await stage1_cycle(world, 'cycle-01', config=unstaged_config())

        code, result = check(capsys, ['code-live', '--project-root', str(world.root)])

        assert code == 0
        assert result['read']['project_id'] == PROJECT_ID


class TestUnreadableLedger:
    def test_a_missing_ledger_is_unreadable_and_not_created(self, tmp_path, capsys):
        root = make_main_checkout(tmp_path)

        code, result = check(capsys, args('code-live', root))

        assert code == 1
        assert result['reasons'] == ['ledger_unreadable']
        assert not reconciliation_ledger_db(root).exists()

    def test_a_file_without_a_recon_ledger_table_is_unreadable(self, tmp_path, capsys):
        root = make_main_checkout(tmp_path)
        db = reconciliation_ledger_db(root)
        db.parent.mkdir(parents=True)
        with sqlite3.connect(db) as conn:
            conn.execute('CREATE TABLE something_else (x INTEGER)')
        conn.close()

        code, result = check(capsys, args('code-live', root))

        assert code == 1
        assert result['reasons'] == ['ledger_unreadable']

    def test_a_path_in_no_checkout_is_unreadable(self, tmp_path, capsys):
        outside = tmp_path / 'not-a-checkout'
        outside.mkdir()

        code, result = check(capsys, args('code-live', outside))

        assert code == 1
        assert result['reasons'] == ['ledger_unreadable']


class TestStandalone:
    async def test_it_runs_on_the_standard_library_alone(self, world):
        await stage1_cycle(world, 'cycle-01', config=unstaged_config())
        env = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}

        completed = subprocess.run(
            [sys.executable, '-S', str(SCRIPT), *args('code-live', world.root)],
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_SECS,
            env=env,
        )

        assert completed.returncode == 0, completed.stderr
        (line,) = completed.stdout.splitlines()
        assert json.loads(line)['verdict'] == 'pass'

    def test_it_is_executable(self):
        assert os.access(SCRIPT, os.X_OK)

    def test_an_unknown_check_is_a_usage_error(self, capsys):
        with pytest.raises(SystemExit) as exc:
            mod.build_parser().parse_args(['code_live'])
        assert exc.value.code == 2
        assert capsys.readouterr().out == ''

    def test_the_checks_are_named_as_their_callers_type_them(self):
        assert [check.value for check in mod.Check] == ['code-live', 'live-clean', 'rejections']


def _git(cwd: Path, *argv: str) -> None:
    subprocess.run(['git', '-C', str(cwd), *argv], check=True, capture_output=True, text=True)


@pytest.fixture
def linked_worktree(tmp_path) -> tuple[Path, Path]:
    """A temp main repository and a linked worktree of it, returned as (main, worktree)."""
    main = tmp_path / 'main-repo'
    main.mkdir()
    _git(main, 'init', '-q', '-b', 'main')
    for key, value in (('user.name', 'Test'), ('user.email', 'test@example.invalid'), ('commit.gpgsign', 'false')):
        _git(main, 'config', key, value)
    _git(main, 'commit', '-q', '--allow-empty', '-m', 'root')
    worktree = main / '.worktrees' / 'task-1'
    _git(main, 'worktree', 'add', '-q', '-b', 'task-1', str(worktree))
    return main, worktree


class TestLedgerResolution:
    async def test_a_worktree_project_root_reads_the_main_checkouts_ledger(self, linked_worktree, capsys):
        main, worktree = linked_worktree
        opened = await open_world(main)
        try:
            await stage1_cycle(opened, 'cycle-01', config=unstaged_config())
        finally:
            await opened.ledger.close()
        inside = worktree / 'some' / 'subdir'
        inside.mkdir(parents=True)

        code, result = check(capsys, args('code-live', inside))

        assert code == 0
        assert result['read']['ledger'] == str(reconciliation_ledger_db(main))
        assert not (worktree / 'data').exists()


# --------------------------------------------------------------------------- #
# live-clean
# --------------------------------------------------------------------------- #

TOPIC = 'retry-budget-rule'
#: More eval cases than MAX_UNANSWERED time out on every transport attempt of three runs.
UNANSWERED_CASES = MAX_UNANSWERED + 1
TIMED_OUT_RUNS = 3
MEMBER_GONE = {'error': 'gone', 'error_type': 'MemoryNotFound'}


def test_the_recon_queue_lives_where_the_server_puts_it_by_default(tmp_path):
    queue = reconciliation_escalation_queue_dir(tmp_path)

    assert queue == tmp_path / Path(ReconciliationConfig().escalation_queue_dir)
    assert queue.parent == reconciliation_ledger_db(tmp_path).parent


async def seed_pass(world: World, config: ConsolidationAutoConfig) -> CalibrationRecord:
    """The ``pass`` calibration row of *config*'s identity, as the calibration writes it."""
    return await wiring.seed_passed_calibration(
        world.ledger, wiring.settings_for(config), now=NOW - timedelta(hours=2),
    )


def pending_findings(world: World, finding: str) -> list[Any]:
    """The pending executor records naming *finding* (test-side, as the e2e suite reads them)."""
    return [esc for esc in world.queue.get_pending() if esc.category == REFUSED_CATEGORY and finding in esc.summary]


def open_record_findings(result: dict[str, Any]) -> list[str]:
    return [record['finding'] for record in result['read']['open_records']]


class TestLiveClean:
    async def test_a_calibrated_live_project_is_clean(self, world, capsys):
        config = fakes.enabled_config()
        answer = calibrating_answer()
        first = await stage1_cycle(world, 'cycle-01', config=config, answer=answer)
        assert first.stats['auto_consolidation_calibration'] == 'pass'
        second = await stage1_cycle(world, 'cycle-02', config=config, answer=answer)
        assert second.stats['auto_consolidation_mode'] == 'live'

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 0
        assert result['check'] == 'live-clean'
        assert result['verdict'] == 'pass'
        assert result['reasons'] == ['live_and_clean']
        assert result['read']['mode'] == 'live'
        assert result['read']['calibration_state'] == 'pass'
        assert result['read']['open_records'] == []
        assert result['read']['executor_summary'] == 'cycle-02'
        assert result['producers']['calibrations'] == 'written'

    async def test_an_unstaged_project_is_not_live(self, world, capsys):
        await stage1_cycle(world, 'cycle-01', config=unstaged_config())

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 1
        assert 'not_live' in result['reasons']
        assert result['read']['mode'] == 'unstaged'

    async def test_a_dry_run_is_not_live(self, world, capsys):
        config = fakes.enabled_config(enabled=False)
        await seed_pass(world, config)
        await stage1_cycle(world, 'cycle-01', config=config)

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 1
        assert result['reasons'] == ['not_live']
        assert result['read']['mode'] == 'dry_run'
        assert result['read']['calibration_state'] == 'pass'

    async def test_backstop_summaries_alone_carry_no_executor_stats(self, world, capsys):
        await backstop_summary(world, 'cycle-01')
        await backstop_summary(world, 'cycle-02')

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 1
        assert result['reasons'] == ['no_executor_stats']
        assert result['producers']['stage1_summaries'] == 'written'

    async def test_a_newer_backstop_does_not_hide_the_live_summary(self, world, capsys):
        config = fakes.enabled_config()
        await seed_pass(world, config)
        await stage1_cycle(world, 'cycle-01', config=config)
        await backstop_summary(world, 'cycle-02')

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 0
        assert result['read']['executor_summary'] == 'cycle-01'

    async def test_an_empty_ledger_has_no_producer(self, world, capsys):
        code, result = check(capsys, args('live-clean', world.root))

        assert code == 1
        assert result['reasons'] == ['no_producer']

    async def test_a_stale_calibration_is_not_a_pass(self, world, capsys):
        config = fakes.enabled_config()
        record = await seed_pass(world, config)
        await stage1_cycle(world, 'cycle-01', config=config)
        assert await mark_stale_if_drifted(world.ledger, record, 'gpt-drifted-model', now=NOW)

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 1
        assert result['reasons'] == ['no_pass_calibration']
        assert result['read']['calibration_state'] == 'stale'

    async def test_no_calibration_row_at_all(self, world, capsys):
        await stage1_cycle(world, 'cycle-01', config=unstaged_config())

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 1
        assert 'no_pass_calibration' in result['reasons']
        assert result['read']['calibration_state'] is None
        assert result['producers']['calibrations'] == 'no_producer'

    async def test_another_identitys_calibration_is_not_the_running_ones(self, world, capsys):
        await seed_pass(world, fakes.enabled_config(adjudicator_reasoning_effort='high'))
        await stage1_cycle(world, 'cycle-01', config=unstaged_config())

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 1
        assert 'no_pass_calibration' in result['reasons']
        assert result['read']['calibration_state'] is None
        assert result['producers']['calibrations'] == 'written'

    async def test_an_open_stall_record_fails_until_resolved(self, world, capsys):
        config = fakes.enabled_config()
        cases = load_eval_set()
        settings = wiring.settings_for(config)
        adjudicated = [case.case_id for case in cases if case_exclusion(case, settings) is None]
        assert len(adjudicated) >= UNANSWERED_CASES
        timeouts = [doubles.sdk_timeout()] * (TRANSPORT_ATTEMPTS * TIMED_OUT_RUNS)
        key = doubles.EvalAnswerKey(cases, deviations={cid: timeouts for cid in adjudicated[:UNANSWERED_CASES]})
        answer = wiring.answer_eval_cases(key)
        for n in (1, 2, 3):
            await stage1_cycle(world, f'cycle-0{n}', config=config, answer=answer)
        (stalled,) = pending_findings(world, 'adjudicator_calibration_stalled')
        restart = NOW + STALL_BACKOFF
        await stage1_cycle(world, 'cycle-04', config=config, answer=answer, now=restart)
        live = await stage1_cycle(world, 'cycle-05', config=config, answer=answer, now=restart + timedelta(minutes=5))
        assert live.stats['auto_consolidation_mode'] == 'live'

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 1
        assert result['reasons'] == ['open_record']
        assert result['read']['open_records'] == [
            {'id': stalled.id, 'finding': 'adjudicator_calibration_stalled', 'subject': identity_of(config)},
        ]

        world.queue.resolve(stalled.id, 'calibration restarted and passed')

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 0
        assert result['reasons'] == ['live_and_clean']

    async def test_an_open_eval_set_record_fails(self, world, capsys, tmp_path):
        config = fakes.enabled_config()
        tampered = tmp_path / 'eval.jsonl'
        tampered.write_bytes(EVAL_SET_PATH.read_bytes() + b'\n')
        answer = calibrating_answer()
        await stage1_cycle(world, 'cycle-01', config=config, answer=answer, eval_set_path=tampered)
        (invalid,) = pending_findings(world, 'adjudicator_eval_set_invalid')
        await stage1_cycle(world, 'cycle-02', config=config, answer=answer)
        live = await stage1_cycle(world, 'cycle-03', config=config, answer=answer)
        assert live.stats['auto_consolidation_mode'] == 'live'

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 1
        assert result['reasons'] == ['open_record']
        assert open_record_findings(result) == ['adjudicator_eval_set_invalid']
        assert result['read']['open_records'][0]['id'] == invalid.id

    async def test_an_open_revert_failure_fails(self, world, capsys):
        config = fakes.enabled_config()
        await seed_pass(world, config)
        await revert_failure(world, config)

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 1
        assert result['reasons'] == ['open_record']
        assert result['read']['open_records'] == [{
            'id': pending_findings(world, 'closure_failed_revert_failed')[0].id,
            'finding': 'closure_failed_revert_failed',
            'subject': f'{PROJECT_ID}:{TOPIC}',
        }]

    async def test_an_info_record_of_another_finding_does_not_fail(self, world, capsys):
        config = fakes.enabled_config()
        await seed_pass(world, config)
        members = world.svc.seed_many(4)
        world.svc.update_returns[members[1]] = MEMBER_GONE
        await fakes.propose(world.ledger, topic=TOPIC, member_ids=members)
        await stage1_cycle(world, 'cycle-01', config=config)
        (reverted,) = pending_findings(world, 'closure_failed_reverted')
        assert reverted.severity == 'info'

        code, result = check(capsys, args('live-clean', world.root))

        assert code == 0
        assert result['reasons'] == ['live_and_clean']


async def revert_failure(world: World, config: ConsolidationAutoConfig, *, run_id: str = 'cycle-01') -> StageReport:
    """A live cycle whose execution leaves the topic unclosed and whose revert cannot delete the canonical.

    The second member cannot be tagged, so closure fails; every canonical the
    cycle mints refuses its delete, so the revert fails and the executor files
    ``closure_failed_revert_failed``.
    """
    members = world.svc.seed_many(4)
    world.svc.update_returns[members[1]] = MEMBER_GONE
    add = world.svc.add_memory.side_effect

    async def add_undeletable(*a: Any, **kw: Any) -> Any:
        added = await add(*a, **kw)
        for memory_id in added.memory_ids:
            world.svc.delete_errors[memory_id] = RuntimeError('delete refused')
        return added

    world.svc.add_memory.side_effect = add_undeletable
    await fakes.propose(world.ledger, topic=TOPIC, member_ids=members)
    report = await stage1_cycle(world, run_id, config=config)
    assert pending_findings(world, 'closure_failed_revert_failed'), 'no revert failure was filed'
    return report


# --------------------------------------------------------------------------- #
# The thresholds file
# --------------------------------------------------------------------------- #

COMMITTED_THRESHOLDS = Path(__file__).resolve().parents[2] / 'fused-memory' / 'config' / 'consolidation-review.yaml'

VALID_THRESHOLDS = """\
# a comment line
window_days: 30
min_ruled_proposals: 20  # trailing comment

rejected_share_alarm: 0.60
reason_code_original_rejections_alarm: 25
members_key_fresh_rejections_alarm: 3
open_blocking_records_alarm: 1
"""


def thresholds_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / 'consolidation-review.yaml'
    path.write_text(text)
    return path


class TestThresholdsFile:
    def test_the_committed_file_reads_as_yaml_does(self):
        read = mod.read_thresholds(COMMITTED_THRESHOLDS)

        assert dataclasses.asdict(read) == yaml.safe_load(COMMITTED_THRESHOLDS.read_text())

    def test_the_default_is_this_checkouts_file(self):
        assert mod.DEFAULT_THRESHOLDS == COMMITTED_THRESHOLDS

    def test_a_well_formed_file_reads_with_its_comments(self, tmp_path):
        path = thresholds_file(tmp_path, VALID_THRESHOLDS)

        assert dataclasses.asdict(mod.read_thresholds(path)) == yaml.safe_load(VALID_THRESHOLDS)

    @pytest.mark.parametrize(
        ('text', 'named'),
        [
            pytest.param(VALID_THRESHOLDS + 'surprise_alarm: 3\n', 'surprise_alarm', id='unknown-key'),
            pytest.param(VALID_THRESHOLDS.replace('window_days: 30\n', ''), 'window_days', id='missing-key'),
            pytest.param(VALID_THRESHOLDS + 'window_days: 7\n', 'window_days', id='duplicate-key'),
            pytest.param(
                VALID_THRESHOLDS.replace('min_ruled_proposals: 20', 'min_ruled_proposals: twenty'),
                'min_ruled_proposals', id='non-numeric',
            ),
            pytest.param(
                VALID_THRESHOLDS.replace('window_days: 30', 'window_days: 30.5'), 'window_days', id='fractional-count',
            ),
            pytest.param(
                VALID_THRESHOLDS.replace('rejected_share_alarm: 0.60', 'rejected_share_alarm: 1.5'),
                'rejected_share_alarm', id='share-above-one',
            ),
            pytest.param(
                VALID_THRESHOLDS.replace('open_blocking_records_alarm: 1', 'open_blocking_records_alarm: -1'),
                'open_blocking_records_alarm', id='negative-count',
            ),
            pytest.param(
                VALID_THRESHOLDS.replace('window_days: 30', 'window_days: [30]'), 'window_days', id='flow-list',
            ),
            pytest.param(
                VALID_THRESHOLDS.replace('window_days: 30\n', 'window_days:\n  days: 30\n'), 'line 2', id='nested',
            ),
            pytest.param(VALID_THRESHOLDS + '- 30\n', 'line 9', id='block-list'),
        ],
    )
    def test_a_malformed_file_is_refused_naming_what(self, tmp_path, text, named):
        path = thresholds_file(tmp_path, text)

        with pytest.raises(mod.ThresholdsUnreadable) as refused:
            mod.read_thresholds(path)

        assert named in str(refused.value)
        assert str(path) in str(refused.value)

    def test_a_missing_file_is_refused(self, tmp_path):
        with pytest.raises(mod.ThresholdsUnreadable):
            mod.read_thresholds(tmp_path / 'absent.yaml')


class TestRejectionsThresholds:
    async def live(self, world: World) -> None:
        config = fakes.enabled_config()
        await seed_pass(world, config)
        await stage1_cycle(world, 'cycle-01', config=config)

    async def test_an_unreadable_thresholds_file_fails(self, world, capsys, tmp_path):
        await self.live(world)
        path = thresholds_file(tmp_path, VALID_THRESHOLDS + 'surprise_alarm: 3\n')

        code, result = check(capsys, args('rejections', world.root, '--thresholds', str(path)))

        assert code == 1
        assert result['reasons'] == ['thresholds_unreadable']
        assert 'surprise_alarm' in result['read']['thresholds_error']

    async def test_a_missing_thresholds_file_fails(self, world, capsys, tmp_path):
        await self.live(world)

        code, result = check(capsys, args('rejections', world.root, '--thresholds', str(tmp_path / 'absent.yaml')))

        assert code == 1
        assert result['reasons'] == ['thresholds_unreadable']
