"""Task-verify lanes on the executing host: PRD plans/task-verify-lanes-prd.md §6 rows 1–17."""

from __future__ import annotations

import dataclasses
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

import pytest
from _orch_helpers import VERIFY_CLI_PER_TEST_TIMEOUT
from _task_verify_fixtures import VERIFY_TASK_FILE, seed_verify_repo, task_verify_spec
from _verify_merge_cli_fixtures import _wait_for_pgid_file_or_report_crash, _wait_pgid_gone
from _verify_task_cli import (
    copy_record_command,
    fake_dispatch_seams,
    invoke_cancel_verify,
    invoke_verify_lanes,
    invoke_verify_task,
    registered_worktrees,
    use_host_config,
    verify_task_child_env,
    wait_for_child,
    wait_for_exit,
    wait_for_recorded_cold_worktree,
)
from _xdist_crash_fixtures import XDIST_WORKER_CRASH_OUTPUT
from click.testing import Result
from pydantic import ValidationError
from shared.testing_fake_clock import FakeClock

import orchestrator.task_verify_lane as task_verify_lane
from orchestrator.config import GitConfig
from orchestrator.git_ops import GitOps
from orchestrator.task_verify_lane import (
    LANE_NAME_PREFIX,
    LANE_ROOT_MARKER,
    DrainClock,
    LaneNote,
    LaneResetOutcome,
    is_lane_name,
    lane_path,
)
from orchestrator.task_verify_spec import task_spec_to_json
from orchestrator.verify import VerifyResult
from orchestrator.verify_cancel import (
    acquire_merge_verify_flock,
    kill_process_tree,
    lane_lock_path,
    pgid_file,
    release_merge_verify_flock,
    worktree_path_file,
)
from orchestrator.verify_runner import result_from_dict, result_from_json, result_to_json

pytestmark = pytest.mark.medium

_LANE_WIRE_KEYS = ('host_lane', 'host_lane_kept', 'host_lane_note')
_LANE_0_NAME = lane_path(Path(), 0).name


def _plain_result() -> VerifyResult:
    return VerifyResult(passed=True, test_output='', lint_output='', type_output='', summary='ok')


class TestLaneConfigKeys:
    def test_lanes_are_off_by_default(self) -> None:
        git = GitConfig()
        assert git.task_verify_lanes == 0
        assert git.task_verify_lane_root == ''
        assert git.task_verify_lane_min_free_gib == 0

    @pytest.mark.parametrize('field', ['task_verify_lanes', 'task_verify_lane_min_free_gib'])
    def test_a_negative_count_is_a_load_error(self, field: str) -> None:
        with pytest.raises(ValidationError):
            GitConfig.model_validate({field: -1})

    @pytest.mark.parametrize('root', ['relative/dir', ''])
    def test_a_bad_root_loads_and_is_reported_at_use(self, root: str) -> None:
        git = GitConfig(task_verify_lanes=1, task_verify_lane_root=root)
        assert git.task_verify_lane_root == root


class TestLaneFactsOnTheWire:
    def test_a_result_built_without_lane_facts_carries_the_defaults(self) -> None:
        result = _plain_result()
        assert result.host_lane == ''
        assert result.host_lane_kept is False
        assert result.host_lane_note == ''

    def test_lane_facts_survive_the_wire(self) -> None:
        result = dataclasses.replace(
            _plain_result(),
            host_lane='_task-verify-0', host_lane_kept=True, host_lane_note='lane_recreated',
        )
        assert result_from_json(result_to_json(result)) == result

    def test_a_payload_without_lane_keys_decodes_to_the_defaults(self) -> None:
        payload = json.loads(result_to_json(_plain_result()))
        for key in _LANE_WIRE_KEYS:
            del payload[key]
        decoded = result_from_dict(payload)
        assert (decoded.host_lane, decoded.host_lane_kept, decoded.host_lane_note) == ('', False, '')


@pytest.fixture
def lane_host(tmp_path: Path) -> tuple[Path, str, Path]:
    """A seeded repo and a lane root whose marker names it."""
    repo, head_sha = seed_verify_repo(tmp_path)
    lane_root = tmp_path / 'lanes'
    lane_root.mkdir()
    (lane_root / LANE_ROOT_MARKER).write_text(str(repo.resolve()))
    return repo, head_sha, lane_root


spoiled_markers = pytest.mark.parametrize(
    'marker_bytes', [None, b'/somewhere/else', b'\xff\xfe'],
    ids=['absent', 'another_checkout', 'not_utf8'],
)


def _spoil_marker(lane_root: Path, marker_bytes: bytes | None) -> None:
    marker = lane_root / LANE_ROOT_MARKER
    if marker_bytes is None:
        marker.unlink()
    else:
        marker.write_bytes(marker_bytes)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ['git', '-C', str(cwd), *args], check=True, capture_output=True, text=True,
    ).stdout.strip()


def _commit_second_change(repo: Path) -> str:
    (repo / VERIFY_TASK_FILE).write_text('# second change\n')
    _git(repo, 'commit', '-q', '-am', 'second change')
    return _git(repo, 'rev-parse', 'HEAD')


def _lane_git(lane_root: Path | str, *, lanes: int = 1, min_free_gib: int = 0) -> GitConfig:
    return GitConfig(
        task_verify_lanes=lanes, task_verify_lane_root=str(lane_root),
        task_verify_lane_min_free_gib=min_free_gib,
    )


def _verify(tmp_path: Path, sha: str, test_command: str, *extra: str) -> VerifyResult:
    """Run the real verify-task in-process; return its passing verdict."""
    r = invoke_verify_task(
        tmp_path, sha, task_spec_to_json(task_verify_spec(sha, test_command)), *extra,
    )
    assert r.exit_code == 0, r.output
    result = result_from_json(r.stdout)
    assert result.passed, result.summary
    return result


_WRITE_KEPT_AND_STRAY = (
    'top=$(git rev-parse --show-toplevel) && mkdir -p "$top/target" && '
    'touch "$top/target/kept" "$top/stray"'
)


def _observe_tree_command(out: Path) -> str:
    """A test command recording, as files under *out*, what the run's tree held."""
    o = shlex.quote(str(out))
    return (
        f'mkdir -p {o} && top=$(git rev-parse --show-toplevel) && '
        f'git -C "$top" rev-parse HEAD > {o}/head && '
        f'if [ -e "$top/target/kept" ]; then touch {o}/saw_kept; fi && '
        f'if [ -e "$top/stray" ]; then touch {o}/saw_stray; fi'
    )


def _lane_facts(result: VerifyResult) -> tuple[str, bool, str]:
    return result.host_lane, result.host_lane_kept, result.host_lane_note


class TestLaneRuns:
    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row1_lanes_off_runs_throwaway_and_leaves_the_lane_root_alone(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, head_sha, lane_root = lane_host
        config = use_host_config(monkeypatch, repo, git=_lane_git(lane_root, lanes=0))
        fake_dispatch_seams(monkeypatch)
        seen = tmp_path / 'seen.record'

        result = _verify(
            tmp_path, head_sha, copy_record_command(GitOps(config.git, repo), 'req-off', seen),
            '--request-id', 'req-off',
        )

        wt = Path(seen.read_text().strip())
        assert wt.name.startswith('_merge-')
        assert not wt.exists()
        assert _lane_facts(result) == ('', False, '')
        assert sorted(p.name for p in lane_root.iterdir()) == [LANE_ROOT_MARKER]

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_rows2_3_two_runs_share_lane_0_and_keep_its_build_directory(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, sha_a, lane_root = lane_host
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
        first = _verify(tmp_path, sha_a, _WRITE_KEPT_AND_STRAY)
        sha_b = _commit_second_change(repo)
        seen = tmp_path / 'seen'

        second = _verify(tmp_path, sha_b, _observe_tree_command(seen))

        assert _lane_facts(first) == (_LANE_0_NAME, False, '')
        assert _lane_facts(second) == (_LANE_0_NAME, True, '')
        assert (seen / 'saw_kept').exists()
        assert not (seen / 'saw_stray').exists()
        assert (seen / 'head').read_text().strip() == sha_b
        lane = lane_path(lane_root, 0)
        assert lane.is_dir()
        assert f'worktree {lane.resolve()}\n' in registered_worktrees(repo)

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row15_a_warm_marker_left_in_the_lane_still_runs_cold(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, head_sha, lane_root = lane_host
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
        _verify(tmp_path, head_sha, 'true')
        warm = lane_path(lane_root, 0) / '.task'
        warm.mkdir(exist_ok=True)
        (warm / 'verify_warmed').touch()
        marker = tmp_path / 'host.marker'
        use_host_config(
            monkeypatch, repo, preprovision=f'touch {shlex.quote(str(marker))}',
            git=_lane_git(lane_root),
        )

        result = _verify(tmp_path, head_sha, 'true')

        assert result.host_lane == _LANE_0_NAME
        assert marker.exists()

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_a_lane_run_whose_verify_raises_exits_1_and_frees_the_lane(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, head_sha, lane_root = lane_host
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
        crash = f'printf %s {shlex.quote(XDIST_WORKER_CRASH_OUTPUT)} && exit 1'

        r = invoke_verify_task(tmp_path, head_sha, task_spec_to_json(task_verify_spec(head_sha, crash)))

        assert r.exit_code == 1, r.output
        with pytest.raises(ValueError):
            result_from_json(r.stdout)
        assert lane_path(lane_root, 0).is_dir()
        assert _verify(tmp_path, head_sha, 'true').host_lane == _LANE_0_NAME


def _spawn_lane_verify_task(
    tmp_path: Path, repo: Path, lane_root: Path, lanes: int, sha: str, test_command: str,
    *extra: str,
) -> subprocess.Popen:
    """Start a real child verify-task whose host yaml turns *lanes* lanes on."""
    cfg_file = tmp_path / 'child-config.yaml'
    cfg_file.write_text(
        f"project_root: {repo}\nverify_cold_preprovision_command: ''\n"
        f'git:\n  task_verify_lanes: {lanes}\n  task_verify_lane_root: {lane_root}\n'
    )
    return subprocess.Popen(
        [sys.executable, '-c', 'from orchestrator.cli import main; main()',
         'verify-task',
         '--sha', sha,
         '--spec', task_spec_to_json(task_verify_spec(sha, test_command)),
         '--config', str(cfg_file),
         *extra],
        env=verify_task_child_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
def test_row14_cancel_verify_kills_a_lane_run_and_keeps_the_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane_host,
) -> None:
    repo, head_sha, lane_root = lane_host
    config = use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
    pgf = pgid_file(GitOps(config.git, repo).worktree_base, 'req-lane')
    started = tmp_path / 'started'
    child = _spawn_lane_verify_task(
        tmp_path, repo, lane_root, 1, head_sha,
        f'touch {shlex.quote(str(started))} && exec sleep 300', '--request-id', 'req-lane',
    )
    pgid: int | None = None
    try:
        _wait_for_pgid_file_or_report_crash(pgf, child)
        pgid = int(pgf.read_text().strip())
        lane = wait_for_recorded_cold_worktree(pgf, child)
        assert lane == lane_path(lane_root, 0)
        # cancel-verify's tree snapshot misses a test command spawned after it is taken.
        assert wait_for_child(child, started.exists), 'the lane run never started its test command'

        r = invoke_cancel_verify(tmp_path, 'req-lane')

        assert r.exit_code == 0, r.output
        assert wait_for_exit(child), 'verify-task outlived cancel-verify'
        _wait_pgid_gone(pgid)
        assert lane.is_dir()
        assert not pgf.exists()
        assert not worktree_path_file(pgf).exists()
        assert _verify(tmp_path, head_sha, 'true').host_lane == _LANE_0_NAME
    finally:
        if child.stdin is not None:
            child.stdin.close()
        if child.poll() is None:
            kill_process_tree(child.pid, backstop_pgid=pgid)
            child.wait()


def _verify_throwaway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_ops: GitOps, sha: str,
) -> VerifyResult:
    """Run verify-task in-process and check it ran, and removed, a throwaway ``_merge-`` tree."""
    fake_dispatch_seams(monkeypatch)
    seen = tmp_path / 'throwaway.record'
    result = _verify(
        tmp_path, sha, copy_record_command(git_ops, 'req-throwaway', seen),
        '--request-id', 'req-throwaway',
    )
    wt = Path(seen.read_text().strip())
    assert wt.name.startswith('_merge-')
    assert not wt.exists()
    assert (result.host_lane, result.host_lane_kept) == ('', False)
    return result


def _lane_root_untouched(lane_root: Path) -> bool:
    return not any(lane_root.glob('*.lock')) and not any(lane_root.glob(f'{LANE_NAME_PREFIX}*'))


class TestLaneFallbacks:
    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row4_a_held_lane_lock_falls_back_and_leaves_the_lane_alone(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, sha_a, lane_root = lane_host
        config = use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
        _verify(tmp_path, sha_a, 'true')
        lane = lane_path(lane_root, 0)
        (lane / 'sentinel').write_text('keep me')
        sha_b = _commit_second_change(repo)
        held = acquire_merge_verify_flock(lane_lock_path(lane), 0.0)
        assert held is not None
        try:
            result = _verify_throwaway(tmp_path, monkeypatch, GitOps(config.git, repo), sha_b)
        finally:
            release_merge_verify_flock(held)

        assert result.host_lane_note == LaneNote.NO_FREE_LANE
        assert (lane / 'sentinel').read_text() == 'keep me'
        assert _git(lane, 'rev-parse', 'HEAD') == sha_a

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row5_two_overlapping_runs_take_different_lanes(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, head_sha, lane_root = lane_host
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root, lanes=2))
        where, go = tmp_path / 'a.where', tmp_path / 'go'
        hold_until_go = (
            f'git rev-parse --show-toplevel > {shlex.quote(str(where))}.tmp && '
            f'mv {shlex.quote(str(where))}.tmp {shlex.quote(str(where))} && '
            f'while [ ! -e {shlex.quote(str(go))} ]; do sleep 0.1; done'
        )
        child = _spawn_lane_verify_task(tmp_path, repo, lane_root, 2, head_sha, hold_until_go)
        try:
            assert wait_for_child(child, where.exists), 'run A never started its test command'

            run_b = _verify(tmp_path, head_sha, 'true')

            go.touch()
            stdout, stderr = child.communicate()
        finally:
            go.touch()
            if child.poll() is None:
                # No --request-id: the child shares pytest's process group, so no group backstop.
                kill_process_tree(child.pid, backstop_pgid=None)
                child.wait()
        assert child.returncode == 0, stderr.decode()[-2000:]
        run_a = result_from_json(stdout.decode())
        assert is_lane_name(run_a.host_lane) and is_lane_name(run_b.host_lane)
        assert run_a.host_lane != run_b.host_lane

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    @spoiled_markers
    def test_row6_a_marker_not_naming_this_checkout_falls_back_without_a_lock(
        self, tmp_path, monkeypatch, lane_host, marker_bytes: bytes | None,
    ) -> None:
        repo, head_sha, lane_root = lane_host
        _spoil_marker(lane_root, marker_bytes)
        config = use_host_config(monkeypatch, repo, git=_lane_git(lane_root))

        result = _verify_throwaway(tmp_path, monkeypatch, GitOps(config.git, repo), head_sha)

        assert result.host_lane_note == LaneNote.LANE_ROOT_UNAVAILABLE
        assert _lane_root_untouched(lane_root)

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row7_a_lane_root_inside_the_worktree_base_falls_back(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, head_sha, _ = lane_host
        inside = GitOps(GitConfig(), repo).worktree_base / 'lanes'
        inside.mkdir(parents=True)
        (inside / LANE_ROOT_MARKER).write_text(str(repo.resolve()))
        config = use_host_config(monkeypatch, repo, git=_lane_git(inside))

        result = _verify_throwaway(tmp_path, monkeypatch, GitOps(config.git, repo), head_sha)

        assert result.host_lane_note == LaneNote.LANE_ROOT_UNAVAILABLE
        assert _lane_root_untouched(inside)

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    @pytest.mark.parametrize(
        ('root', 'cwd'), [('', 'lanes'), ('relative/lanes', '.')], ids=['empty', 'relative'],
    )
    def test_row7b_a_root_that_is_not_absolute_falls_back(
        self, tmp_path, monkeypatch, lane_host, root: str, cwd: str,
    ) -> None:
        """The cwd holds a valid marker at *root*, so only the absolute-path rule can refuse it."""
        repo, head_sha, _ = lane_host
        resolved_root = tmp_path / cwd / root
        resolved_root.mkdir(parents=True, exist_ok=True)
        (resolved_root / LANE_ROOT_MARKER).write_text(str(repo.resolve()))
        monkeypatch.chdir(tmp_path / cwd)
        config = use_host_config(monkeypatch, repo, git=_lane_git(root))

        result = _verify_throwaway(tmp_path, monkeypatch, GitOps(config.git, repo), head_sha)

        assert result.host_lane_note == LaneNote.LANE_ROOT_UNAVAILABLE
        assert _lane_root_untouched(resolved_root)

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row13_a_lane_lock_that_cannot_be_opened_falls_back(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, head_sha, lane_root = lane_host
        lane_lock_path(lane_path(lane_root, 0)).mkdir()
        config = use_host_config(monkeypatch, repo, git=_lane_git(lane_root))

        result = _verify_throwaway(tmp_path, monkeypatch, GitOps(config.git, repo), head_sha)

        assert result.host_lane_note == LaneNote.LANE_PREPARE_FAILED

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_an_unexpected_error_before_any_lane_is_locked_falls_back(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, head_sha, lane_root = lane_host
        config = use_host_config(monkeypatch, repo, git=_lane_git(lane_root))

        def unexpected(*_args: object) -> NoReturn:
            raise RuntimeError('an error the claim does not foresee')

        monkeypatch.setattr(task_verify_lane, 'check_lane_root', unexpected)

        result = _verify_throwaway(tmp_path, monkeypatch, GitOps(config.git, repo), head_sha)

        assert result.host_lane_note == LaneNote.LANE_PREPARE_FAILED
        assert _lane_root_untouched(lane_root)

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_an_absent_sha_exits_nonzero_without_touching_a_lane(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, _, lane_root = lane_host
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
        absent = '0' * 40

        r = invoke_verify_task(tmp_path, absent, task_spec_to_json(task_verify_spec(absent, 'true')))

        assert r.exit_code != 0
        with pytest.raises(ValueError):
            result_from_json(r.stdout)
        assert not lane_path(lane_root, 0).exists()


def _porcelain_entry(repo: Path, lane: Path) -> list[str]:
    """The lines of `git worktree list --porcelain` describing *lane*; [] when unregistered."""
    for block in registered_worktrees(repo).split('\n\n'):
        lines = block.strip().splitlines()
        if lines and lines[0] == f'worktree {lane.resolve()}':
            return lines
    return []


class TestLanePrepare:
    @pytest.fixture
    def kept_lane(self, tmp_path, monkeypatch, lane_host) -> tuple[Path, str, Path]:
        """lane_host, after one lane run that wrote ``target/kept``; returns (repo, sha, lane)."""
        repo, head_sha, lane_root = lane_host
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
        _verify(tmp_path, head_sha, _WRITE_KEPT_AND_STRAY)
        lane = lane_path(lane_root, 0)
        assert (lane / 'target' / 'kept').exists()
        return repo, head_sha, lane

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row8_below_the_free_space_floor_the_kept_directory_is_dropped(
        self, tmp_path, monkeypatch, kept_lane,
    ) -> None:
        repo, head_sha, lane = kept_lane
        use_host_config(
            monkeypatch, repo, git=_lane_git(lane.parent, min_free_gib=10 ** 9),
        )
        seen = tmp_path / 'seen'

        result = _verify(tmp_path, head_sha, _observe_tree_command(seen))

        assert not (seen / 'saw_kept').exists()
        assert _lane_facts(result) == (_LANE_0_NAME, False, LaneNote.KEPT_DROPPED_LOW_DISK)

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row9_a_present_but_unregistered_lane_is_added_again(
        self, tmp_path, kept_lane,
    ) -> None:
        repo, head_sha, lane = kept_lane
        subprocess.run(['rm', '-rf', _git(lane, 'rev-parse', '--absolute-git-dir')], check=True)
        assert _porcelain_entry(repo, lane) == []

        result = _verify(tmp_path, head_sha, 'true')

        assert result.host_lane == _LANE_0_NAME
        assert _porcelain_entry(repo, lane) != []

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row10a_a_registered_lane_whose_directory_is_gone_is_added_again(
        self, tmp_path, kept_lane,
    ) -> None:
        repo, head_sha, lane = kept_lane
        subprocess.run(['rm', '-rf', str(lane)], check=True)

        result = _verify(tmp_path, head_sha, 'true')

        assert result.host_lane == _LANE_0_NAME
        assert lane.is_dir()

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row10b_a_half_made_lane_under_a_locked_registration_is_added_again(
        self, tmp_path, kept_lane,
    ) -> None:
        repo, head_sha, lane = kept_lane
        _git(repo, 'worktree', 'lock', '--reason', 'initializing', str(lane))
        (lane / '.git').unlink()
        (lane / VERIFY_TASK_FILE).unlink()

        result = _verify(tmp_path, head_sha, 'true')

        assert result.host_lane == _LANE_0_NAME
        entry = _porcelain_entry(repo, lane)
        assert entry != []
        assert not any(line.startswith('locked') for line in entry)

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    @pytest.mark.parametrize('min_free_gib', [0, 10 ** 9], ids=['room', 'below_the_floor'])
    def test_row11_a_lane_whose_checkout_fails_is_recreated(
        self, tmp_path, monkeypatch, kept_lane, min_free_gib: int,
    ) -> None:
        repo, head_sha, lane = kept_lane
        use_host_config(monkeypatch, repo, git=_lane_git(lane.parent, min_free_gib=min_free_gib))
        (lane / '.git').write_text(f'gitdir: {tmp_path / "nonexistent"}\n')

        result = _verify(tmp_path, head_sha, 'true')

        assert _lane_facts(result) == (_LANE_0_NAME, False, LaneNote.LANE_RECREATED)
        assert not (lane / 'target' / 'kept').exists()


@pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
def test_row12_a_lane_a_live_process_still_uses_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane_host, fake_clock: FakeClock,
) -> None:
    repo, sha_a, lane_root = lane_host
    config = use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
    _verify(tmp_path, sha_a, 'true')
    lane = lane_path(lane_root, 0)
    (lane / 'sentinel').write_text('keep me')
    sha_b = _commit_second_change(repo)

    async def poll_once_then_pass_the_deadline(seconds: float) -> None:
        await fake_clock.async_sleep(seconds)
        fake_clock.advance(task_verify_lane.LANE_DRAIN_WAIT_SECS)

    monkeypatch.setattr(
        task_verify_lane, 'LANE_DRAIN_CLOCK',
        DrainClock(fake_clock.monotonic, poll_once_then_pass_the_deadline),
    )
    # Its own process group: the drain scan excludes the caller's, which the in-process CLI shares.
    straggler = subprocess.Popen(['sleep', '300'], cwd=lane, start_new_session=True)
    try:
        result = _verify_throwaway(tmp_path, monkeypatch, GitOps(config.git, repo), sha_b)

        assert result.host_lane_note == LaneNote.LANE_PREPARE_FAILED
        assert fake_clock.sleeps == (task_verify_lane.LANE_DRAIN_POLL_SECS,)
        assert straggler.poll() is None
        assert (lane / 'sentinel').read_text() == 'keep me'
        assert _git(lane, 'rev-parse', 'HEAD') == sha_a
    finally:
        straggler.kill()
        straggler.wait()


def _kept_file(lane: Path) -> Path:
    kept = lane / 'target' / 'f'
    kept.parent.mkdir(parents=True)
    kept.write_text('built')
    return kept


def _reset_outcomes(r: Result) -> dict[str, str]:
    return {entry['name']: entry['outcome'] for entry in json.loads(r.stdout)['lanes']}


class TestVerifyLanesStatus:
    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row17_status_after_a_lane_run_names_the_kept_lane(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, head_sha, lane_root = lane_host
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
        _verify(tmp_path, head_sha, _WRITE_KEPT_AND_STRAY)

        r = invoke_verify_lanes(tmp_path, 'status')

        assert r.exit_code == 0, r.output
        assert json.loads(r.stdout) == {
            'lane_root': str(lane_root),
            'marker_valid': True,
            'root_usable': True,
            'lanes': [{
                'name': _LANE_0_NAME, 'exists': True, 'locked': False,
                'referenced': False, 'has_kept_dirs': True,
            }],
        }

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_status_reports_a_held_lane_lock_without_taking_it(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, _, lane_root = lane_host
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
        held = acquire_merge_verify_flock(lane_lock_path(lane_path(lane_root, 0)), 0.0)
        assert held is not None
        try:
            r = invoke_verify_lanes(tmp_path, 'status')
        finally:
            release_merge_verify_flock(held)

        assert r.exit_code == 0, r.output
        assert [lane['locked'] for lane in json.loads(r.stdout)['lanes']] == [True]

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    @spoiled_markers
    def test_status_with_a_spoiled_marker_reports_the_root_unusable_and_creates_nothing(
        self, tmp_path, monkeypatch, lane_host, marker_bytes: bytes | None,
    ) -> None:
        repo, _, lane_root = lane_host
        _spoil_marker(lane_root, marker_bytes)
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root))

        r = invoke_verify_lanes(tmp_path, 'status')

        assert r.exit_code == 0, r.output
        status = json.loads(r.stdout)
        assert (status['marker_valid'], status['root_usable']) == (False, False)
        assert not any(lane_root.glob('*.lock'))


class TestVerifyLanesReset:
    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_row16_reset_drops_a_free_lanes_kept_dirs_and_skips_a_locked_one(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, _, lane_root = lane_host
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root, lanes=2))
        free, locked = lane_path(lane_root, 0), lane_path(lane_root, 1)
        _kept_file(free)
        locked_kept = _kept_file(locked)
        held = acquire_merge_verify_flock(lane_lock_path(locked), 0.0)
        assert held is not None
        try:
            r = invoke_verify_lanes(tmp_path, 'reset')
        finally:
            release_merge_verify_flock(held)

        assert r.exit_code == 3, r.output
        assert not (free / 'target').exists()
        assert locked_kept.read_text() == 'built'
        assert _reset_outcomes(r) == {
            free.name: LaneResetOutcome.RESET, locked.name: LaneResetOutcome.SKIPPED_LOCKED,
        }

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    @spoiled_markers
    def test_reset_with_a_spoiled_marker_refuses_and_touches_nothing(
        self, tmp_path, monkeypatch, lane_host, marker_bytes: bytes | None,
    ) -> None:
        repo, _, lane_root = lane_host
        _spoil_marker(lane_root, marker_bytes)
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root, lanes=2))
        kept = [_kept_file(lane_path(lane_root, k)) for k in range(2)]

        r = invoke_verify_lanes(tmp_path, 'reset')

        assert r.exit_code == 1, r.output
        assert LaneNote.LANE_ROOT_UNAVAILABLE in r.stderr
        assert all(f.exists() for f in kept)

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_reset_skips_a_lane_a_live_process_still_uses(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, _, lane_root = lane_host
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
        lane = lane_path(lane_root, 0)
        kept = _kept_file(lane)
        straggler = subprocess.Popen(['sleep', '300'], cwd=lane, start_new_session=True)
        try:
            r = invoke_verify_lanes(tmp_path, 'reset')

            assert r.exit_code == 3, r.output
            assert _reset_outcomes(r) == {lane.name: LaneResetOutcome.SKIPPED_REFERENCED}
            assert straggler.poll() is None
            assert kept.read_text() == 'built'
        finally:
            straggler.kill()
            straggler.wait()

    @pytest.mark.timeout(VERIFY_CLI_PER_TEST_TIMEOUT)
    def test_reset_skips_a_lane_whose_lock_cannot_be_opened(
        self, tmp_path, monkeypatch, lane_host,
    ) -> None:
        repo, _, lane_root = lane_host
        use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
        lane = lane_path(lane_root, 0)
        kept = _kept_file(lane)
        lane_lock_path(lane).mkdir()

        r = invoke_verify_lanes(tmp_path, 'reset')

        assert r.exit_code == 3, r.output
        assert _reset_outcomes(r) == {lane.name: LaneResetOutcome.SKIPPED_LOCK_ERROR}
        assert kept.read_text() == 'built'
