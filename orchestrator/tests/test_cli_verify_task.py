"""`orchestrator verify-task` and the remote-verify worktree hygiene it shares.

A remote verify (``verify-merge`` or ``verify-task``) records its worktree
beside its pgid file; ``cancel-verify`` SIGKILLs the tree, which skips the
subcommand's own ``finally``, so it reaps the recorded worktree instead.
PRD: plans/remote-task-leg-verify-prd.md §4.2, §5.3.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from _orch_helpers import VERIFY_CLI_PER_TEST_TIMEOUT
from _task_verify_fixtures import seed_verify_repo, task_verify_spec
from _verify_merge_cli_fixtures import (
    _patched_verify_merge,
    _wait_for_pgid_file_or_report_crash,
    _wait_pgid_gone,
)
from _verify_task_cli import (
    FAKE_PGID,
    copy_record_command,
    fake_dispatch_seams,
    invoke_cancel_verify,
    invoke_verify_task,
    merge_entries,
    registered_worktrees,
    use_host_config,
    verify_task_child_env,
    wait_for_recorded_cold_worktree,
)
from _xdist_crash_fixtures import XDIST_WORKER_CRASH_OUTPUT

import orchestrator.cli as cli_module
import orchestrator.cli_config as cli_config
from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps
from orchestrator.task_verify_spec import task_spec_to_json
from orchestrator.verify_cancel import (
    PGID_DIR_NAME,
    WatchdogTrigger,
    acquire_merge_verify_flock,
    kill_process_tree,
    lane_lock_path,
    pgid_file,
    read_worktree_path,
    release_merge_verify_flock,
    worktree_path_file,
    write_pgid_file,
    write_worktree_path,
)
from orchestrator.verify_runner import is_flock_contention_failure, result_from_json

pytestmark = pytest.mark.medium

NONEXISTENT_PID = 2 ** 22  # no process can hold this pid: it is at pid_max


class TestCancelVerifyReapsRecordedWorktree:
    @pytest.fixture
    def repo_setup(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        repo, head_sha = seed_verify_repo(tmp_path)
        config = OrchestratorConfig(project_root=repo)
        monkeypatch.setattr(cli_config, 'load_config', lambda _: config)
        return repo, head_sha, GitOps(config.git, repo)

    def _record_dead_run(self, git_ops: GitOps, request_id: str, worktree: Path) -> Path:
        pgf = pgid_file(git_ops.worktree_base, request_id)
        write_pgid_file(pgf, NONEXISTENT_PID)
        write_worktree_path(pgf, worktree)
        return pgf

    def test_reaps_recorded_ephemeral_merge_worktree(self, tmp_path: Path, repo_setup) -> None:
        repo, head_sha, git_ops = repo_setup
        wt = asyncio.run(git_ops.create_ephemeral_verify_worktree(head_sha))
        pgf = self._record_dead_run(git_ops, 'req-reap', wt)

        r = invoke_cancel_verify(tmp_path, 'req-reap')

        assert r.exit_code == 0, r.output
        assert not wt.exists()
        assert str(wt) not in registered_worktrees(repo)
        assert not pgf.exists()
        assert not worktree_path_file(pgf).exists()

    def test_refuses_to_reap_a_task_shaped_path(self, tmp_path: Path, repo_setup) -> None:
        _, _, git_ops = repo_setup
        task_dir = git_ops.worktree_base / '1234'
        task_dir.mkdir(parents=True)
        sentinel = task_dir / 'sentinel'
        sentinel.write_text('keep me')
        pgf = self._record_dead_run(git_ops, 'req-task', task_dir)

        r = invoke_cancel_verify(tmp_path, 'req-task')

        assert r.exit_code == 0, r.output
        assert sentinel.read_text() == 'keep me'
        assert str(task_dir) in r.stderr
        assert read_worktree_path(pgf) is None

    def test_refuses_a_merge_named_path_outside_worktree_base(
        self, tmp_path: Path, repo_setup,
    ) -> None:
        _, _, git_ops = repo_setup
        stray = tmp_path / 'elsewhere' / '_merge-stray'
        stray.mkdir(parents=True)
        sentinel = stray / 'sentinel'
        sentinel.write_text('keep me')
        self._record_dead_run(git_ops, 'req-stray', stray)

        r = invoke_cancel_verify(tmp_path, 'req-stray')

        assert r.exit_code == 0, r.output
        assert sentinel.read_text() == 'keep me'
        assert str(stray) in r.stderr


class TestVerifyMergeRecordsItsWorktree:
    def test_records_acquired_worktree_mid_run_and_clears_it_on_exit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        invoke = _patched_verify_merge(tmp_path, monkeypatch).invoke
        pgf = pgid_file(tmp_path / '.worktrees', 'req-merge')
        recorded_mid_run: list[Path | None] = []

        async def fake_run_merge_verify(wt, cfg, spec, merge_sha=None):
            recorded_mid_run.append(read_worktree_path(pgf))
            return object()

        monkeypatch.setattr(
            'orchestrator.verify_runner.run_merge_verify_on_worktree', fake_run_merge_verify,
        )

        r = invoke('--request-id', 'req-merge')

        assert r.exit_code == 0, r.output
        assert recorded_mid_run == [tmp_path / '_merge-verify']
        assert not worktree_path_file(pgf).exists()
        assert not pgf.exists()

    def test_without_request_id_records_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        invoke = _patched_verify_merge(tmp_path, monkeypatch).invoke

        r = invoke()

        assert r.exit_code == 0, r.output
        assert not (tmp_path / '.worktrees' / PGID_DIR_NAME).exists()


# ---------------------------------------------------------------------------
# `orchestrator verify-task`
# ---------------------------------------------------------------------------


@pytest.fixture
def verify_repo(tmp_path: Path) -> tuple[Path, str]:
    return seed_verify_repo(tmp_path)


class TestVerifyTaskVerdict:
    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    @pytest.mark.parametrize('test_command,expect_pass', [('true', True), ('false', False)])
    def test_emits_the_test_commands_verdict_without_host_log_paths(
        self, tmp_path, monkeypatch, verify_repo, test_command, expect_pass,
    ) -> None:
        repo, head_sha = verify_repo
        use_host_config(monkeypatch, repo)
        spec = task_verify_spec(head_sha, test_command)

        r = invoke_verify_task(tmp_path, head_sha, task_spec_to_json(spec))

        assert r.exit_code == 0, r.output
        result = result_from_json(r.stdout)
        assert result.passed is expect_pass
        assert not result.timed_out
        assert result.worktree_log_paths == []
        assert result.archive_log_paths == []

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    @pytest.mark.parametrize(
        'spec_carries_command,expected_marker',
        [(True, 'spec.marker'), (False, 'host.marker')],
        ids=['spec_command_replaces_host', 'empty_spec_command_keeps_host'],
    )
    def test_cold_worktree_runs_the_effective_preprovision_command(
        self, tmp_path, monkeypatch, verify_repo, spec_carries_command, expected_marker,
    ) -> None:
        repo, head_sha = verify_repo
        use_host_config(
            monkeypatch, repo, preprovision=f'touch {shlex.quote(str(tmp_path / "host.marker"))}',
        )
        spec_command = (
            f'touch {shlex.quote(str(tmp_path / "spec.marker"))}' if spec_carries_command else ''
        )
        spec = task_verify_spec(head_sha, 'true', preprovision=spec_command)

        r = invoke_verify_task(tmp_path, head_sha, task_spec_to_json(spec))

        assert r.exit_code == 0, r.output
        assert sorted(p.name for p in tmp_path.glob('*.marker')) == [expected_marker]


class TestVerifyTaskRequestId:
    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_records_its_ephemeral_worktree_mid_run_and_removes_both_on_exit(
        self, tmp_path, monkeypatch, verify_repo,
    ) -> None:
        repo, head_sha = verify_repo
        config = use_host_config(monkeypatch, repo)
        watchdog_pgids = fake_dispatch_seams(monkeypatch)
        git_ops = GitOps(config.git, repo)
        seen = tmp_path / 'seen.record'
        spec = task_verify_spec(head_sha, copy_record_command(git_ops, 'req-task', seen))

        r = invoke_verify_task(
            tmp_path, head_sha, task_spec_to_json(spec), '--request-id', 'req-task',
        )

        assert r.exit_code == 0, r.output
        assert result_from_json(r.stdout).passed
        assert watchdog_pgids == [FAKE_PGID]
        wt = Path(seen.read_text().strip())
        assert wt.name.startswith('_merge-')
        assert wt.name != '_merge-verify'
        assert not wt.exists()
        assert str(wt) not in registered_worktrees(repo)
        pgf = pgid_file(git_ops.worktree_base, 'req-task')
        assert not pgf.exists()
        assert not worktree_path_file(pgf).exists()

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_a_fired_watchdog_owns_the_exit(self, tmp_path, monkeypatch, verify_repo) -> None:
        repo, head_sha = verify_repo
        use_host_config(monkeypatch, repo)
        log: list[str] = []

        class _FakeWatchdogThread:
            def join(self, timeout=None) -> None:
                log.append('watchdog_joined')

        def fake_start_stdin_watchdog(pgid, *, fire, **kwargs) -> _FakeWatchdogThread:
            fire(WatchdogTrigger.EOF)
            return _FakeWatchdogThread()

        monkeypatch.setattr(cli_module, 'start_own_process_group', lambda: FAKE_PGID)
        monkeypatch.setattr(
            cli_module, 'fire_watchdog_kill', lambda pgid, **kw: log.append('escalation_started'),
        )
        monkeypatch.setattr(cli_module, 'start_stdin_watchdog', fake_start_stdin_watchdog)

        r = invoke_verify_task(
            tmp_path, head_sha, task_spec_to_json(task_verify_spec(head_sha, 'true')),
            '--request-id', 'req-watchdog',
        )

        assert log == ['escalation_started', 'watchdog_joined']
        assert r.exit_code == 1, r.output
        with pytest.raises(ValueError):
            result_from_json(r.stdout)

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_a_worktree_record_that_cannot_be_written_still_removes_the_worktree(
        self, tmp_path, monkeypatch, verify_repo,
    ) -> None:
        repo, head_sha = verify_repo
        config = use_host_config(monkeypatch, repo)
        fake_dispatch_seams(monkeypatch)

        def unwritable(pgid_path: Path, worktree: Path) -> None:
            raise OSError('no space left on device')

        monkeypatch.setattr(cli_module, 'write_worktree_path', unwritable)

        r = invoke_verify_task(
            tmp_path, head_sha, task_spec_to_json(task_verify_spec(head_sha, 'true')),
            '--request-id', 'req-unrecorded',
        )

        assert r.exit_code == 1, r.output
        assert merge_entries(GitOps(config.git, repo).worktree_base) == []

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_a_failed_worktree_cleanup_still_drops_the_record(
        self, tmp_path, monkeypatch, verify_repo,
    ) -> None:
        repo, head_sha = verify_repo
        config = use_host_config(monkeypatch, repo)
        fake_dispatch_seams(monkeypatch)

        async def failing_cleanup(self: GitOps, worktree: Path) -> None:
            raise RuntimeError('cleanup failed')

        monkeypatch.setattr(GitOps, 'cleanup_merge_worktree', failing_cleanup)

        r = invoke_verify_task(
            tmp_path, head_sha, task_spec_to_json(task_verify_spec(head_sha, 'true')),
            '--request-id', 'req-cleanup',
        )

        assert r.exit_code == 1, r.output
        pgf = pgid_file(GitOps(config.git, repo).worktree_base, 'req-cleanup')
        assert not worktree_path_file(pgf).exists()


class TestVerifyTaskWithLanesOff:
    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_runs_while_the_merge_lane_lock_is_held(
        self, tmp_path, monkeypatch, verify_repo,
    ) -> None:
        repo, head_sha = verify_repo
        config = use_host_config(
            monkeypatch, repo,
            git=GitConfig(persistent_merge_worktree=True, task_verify_lanes=0),
        )
        fake_dispatch_seams(monkeypatch)
        git_ops = GitOps(config.git, repo)
        seen = tmp_path / 'seen.record'
        spec = task_verify_spec(head_sha, copy_record_command(git_ops, 'req-lane', seen))
        lane_fd = acquire_merge_verify_flock(
            lane_lock_path(git_ops.persistent_merge_worktree_path), 1.0,
        )
        assert lane_fd is not None
        try:
            r = invoke_verify_task(
                tmp_path, head_sha, task_spec_to_json(spec), '--request-id', 'req-lane',
            )
        finally:
            release_merge_verify_flock(lane_fd)

        assert r.exit_code == 0, r.output
        result = result_from_json(r.stdout)
        assert result.passed
        assert not is_flock_contention_failure(result)
        assert (result.host_lane, result.host_lane_kept, result.host_lane_note) == ('', False, '')
        wt_name = Path(seen.read_text().strip()).name
        assert wt_name.startswith('_merge-')
        assert wt_name != '_merge-verify'


def _malformed_json(sha: str) -> tuple[str, str]:
    return sha, '{not json'


def _unknown_spec_key(sha: str) -> tuple[str, str]:
    spec = json.loads(task_spec_to_json(task_verify_spec(sha, 'true')))
    spec['surprise'] = 1
    return sha, json.dumps(spec)


def _tip_differs_from_sha(sha: str) -> tuple[str, str]:
    return sha, task_spec_to_json(task_verify_spec(sha, 'true', tip_sha='f' * 40))


def _absent_sha(sha: str) -> tuple[str, str]:
    absent = '0' * 40
    return absent, task_spec_to_json(task_verify_spec(absent, 'true'))


class TestVerifyTaskRefusals:
    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    @pytest.mark.parametrize(
        'bad_request',
        [_malformed_json, _unknown_spec_key, _tip_differs_from_sha, _absent_sha],
    )
    def test_bad_request_exits_nonzero_without_a_result(
        self, tmp_path, monkeypatch, verify_repo,
        bad_request: Callable[[str], tuple[str, str]],
    ) -> None:
        repo, head_sha = verify_repo
        config = use_host_config(monkeypatch, repo)
        sha, spec_json = bad_request(head_sha)

        r = invoke_verify_task(tmp_path, sha, spec_json)

        assert r.exit_code != 0
        with pytest.raises(ValueError):
            result_from_json(r.stdout)
        assert r.stderr.strip()
        assert r.exception is None or isinstance(r.exception, SystemExit)
        assert merge_entries(GitOps(config.git, repo).worktree_base) == []

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_xdist_worker_crash_exits_1_without_a_result(
        self, tmp_path, monkeypatch, verify_repo,
    ) -> None:
        repo, head_sha = verify_repo
        config = use_host_config(monkeypatch, repo)
        crash = f'printf %s {shlex.quote(XDIST_WORKER_CRASH_OUTPUT)} && exit 1'

        r = invoke_verify_task(
            tmp_path, head_sha, task_spec_to_json(task_verify_spec(head_sha, crash)),
        )

        assert r.exit_code == 1, r.output
        with pytest.raises(ValueError):
            result_from_json(r.stdout)
        assert merge_entries(GitOps(config.git, repo).worktree_base) == []


@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
def test_cancel_verify_kills_a_real_verify_task_and_reaps_its_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verify_repo,
) -> None:
    repo, head_sha = verify_repo
    cfg_file = tmp_path / 'config.yaml'
    cfg_file.write_text(f"project_root: {repo}\nverify_cold_preprovision_command: ''\n")
    config = OrchestratorConfig(project_root=repo)
    pgf = pgid_file(GitOps(config.git, repo).worktree_base, 'req-e2e')
    child = subprocess.Popen(
        [sys.executable, '-c', 'from orchestrator.cli import main; main()',
         'verify-task',
         '--sha', head_sha,
         '--spec', task_spec_to_json(task_verify_spec(head_sha, 'sleep 300')),
         '--config', str(cfg_file),
         '--request-id', 'req-e2e'],
        env=verify_task_child_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    pgid: int | None = None
    try:
        _wait_for_pgid_file_or_report_crash(pgf, child, timeout=30)
        pgid = int(pgf.read_text().strip())
        wt = wait_for_recorded_cold_worktree(pgf, child)
        monkeypatch.setattr(cli_config, 'load_config', lambda _: config)

        r = invoke_cancel_verify(tmp_path, 'req-e2e')

        assert r.exit_code == 0, r.output
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pytest.fail('verify-task did not exit within 20s of cancel-verify')
        _wait_pgid_gone(pgid, timeout=20)
        assert not (wt / '.task').exists()
        assert not wt.exists()
        assert str(wt) not in registered_worktrees(repo)
        assert not pgf.exists()
        assert not worktree_path_file(pgf).exists()
    finally:
        if child.stdin is not None:
            child.stdin.close()
        if child.poll() is None:
            kill_process_tree(child.pid, backstop_pgid=pgid)
            child.wait(timeout=5)
