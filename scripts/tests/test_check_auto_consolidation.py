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

import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import check_auto_consolidation as mod
import pytest
import pytest_asyncio
from escalation.queue import EscalationQueue
from fused_memory.config.schema import ConsolidationAutoConfig
from fused_memory.models.reconciliation import StageId, StageReport
from fused_memory.reconciliation.consolidation_adjudicator_calibration import EVAL_SET_PATH
from fused_memory.reconciliation.consolidation_auto_executor import run_auto_consolidation
from fused_memory.reconciliation.recon_ledger import ReconLedgerStore
from fused_memory.reconciliation.stages.memory_consolidator import write_stage1_cycle_summary
from fused_memory.reconciliation.stages.task_knowledge_sync import write_stage2_cycle_summary
from fused_memory_test_helpers import load_fused_memory_test_helper
from shared.project_layout import reconciliation_ledger_db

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


def queue_dir(root: Path) -> Path:
    return root / 'data' / 'reconciliation' / 'escalations'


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
        queue=EscalationQueue(queue_dir(root)),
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
