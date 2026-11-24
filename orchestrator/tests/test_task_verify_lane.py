"""Task-verify lanes on the executing host: PRD plans/task-verify-lanes-prd.md §6 rows 1–17."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from _orch_helpers import VERIFY_CLI_PER_TEST_TIMEOUT
from _task_verify_fixtures import VERIFY_TASK_FILE, seed_verify_repo, task_verify_spec
from _verify_merge_cli_fixtures import _wait_for_pgid_file_or_report_crash, _wait_pgid_gone
from _verify_task_cli import (
    copy_record_command,
    fake_dispatch_seams,
    invoke_cancel_verify,
    invoke_verify_task,
    registered_worktrees,
    use_host_config,
    verify_task_child_env,
    wait_for_recorded_cold_worktree,
)
from pydantic import ValidationError

from orchestrator.config import GitConfig
from orchestrator.git_ops import GitOps
from orchestrator.task_verify_lane import LANE_ROOT_MARKER, lane_path
from orchestrator.task_verify_spec import task_spec_to_json
from orchestrator.verify import VerifyResult
from orchestrator.verify_cancel import kill_process_tree, pgid_file, worktree_path_file
from orchestrator.verify_runner import result_from_dict, result_from_json, result_to_json

_LANE_WIRE_KEYS = ('host_lane', 'host_lane_kept', 'host_lane_note')
_LANE_0_NAME = lane_path(Path(), 0).name


def _plain_result(**overrides: object) -> VerifyResult:
    return VerifyResult(
        passed=True, test_output='', lint_output='', type_output='', summary='ok', **overrides,
    )


class TestLaneConfigKeys:
    def test_lanes_are_off_by_default(self) -> None:
        git = GitConfig()
        assert git.task_verify_lanes == 0
        assert git.task_verify_lane_root == ''
        assert git.task_verify_lane_min_free_gib == 0

    @pytest.mark.parametrize('field', ['task_verify_lanes', 'task_verify_lane_min_free_gib'])
    def test_a_negative_count_is_a_load_error(self, field: str) -> None:
        with pytest.raises(ValidationError):
            GitConfig(**{field: -1})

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
        result = _plain_result(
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


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ['git', '-C', str(cwd), *args], check=True, capture_output=True, text=True,
    ).stdout.strip()


def _commit_second_change(repo: Path) -> str:
    (repo / VERIFY_TASK_FILE).write_text('# second change\n')
    _git(repo, 'commit', '-q', '-am', 'second change')
    return _git(repo, 'rev-parse', 'HEAD')


def _lane_git(lane_root: Path | str, *, lanes: int = 1, **extra: object) -> GitConfig:
    return GitConfig(task_verify_lanes=lanes, task_verify_lane_root=str(lane_root), **extra)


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
def test_row14_cancel_verify_kills_a_lane_run_and_keeps_the_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lane_host,
) -> None:
    repo, head_sha, lane_root = lane_host
    cfg_file = tmp_path / 'config.yaml'
    cfg_file.write_text(
        f"project_root: {repo}\nverify_cold_preprovision_command: ''\n"
        f'git:\n  task_verify_lanes: 1\n  task_verify_lane_root: {lane_root}\n'
    )
    config = use_host_config(monkeypatch, repo, git=_lane_git(lane_root))
    pgf = pgid_file(GitOps(config.git, repo).worktree_base, 'req-lane')
    child = subprocess.Popen(
        [sys.executable, '-c', 'from orchestrator.cli import main; main()',
         'verify-task',
         '--sha', head_sha,
         '--spec', task_spec_to_json(task_verify_spec(head_sha, 'sleep 300')),
         '--config', str(cfg_file),
         '--request-id', 'req-lane'],
        env=verify_task_child_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    pgid: int | None = None
    try:
        _wait_for_pgid_file_or_report_crash(pgf, child, timeout=30)
        pgid = int(pgf.read_text().strip())
        lane = wait_for_recorded_cold_worktree(pgf, child)
        assert lane == lane_path(lane_root, 0)

        r = invoke_cancel_verify(tmp_path, 'req-lane')

        assert r.exit_code == 0, r.output
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            pytest.fail('verify-task did not exit within 20s of cancel-verify')
        _wait_pgid_gone(pgid, timeout=20)
        assert lane.is_dir()
        assert not pgf.exists()
        assert not worktree_path_file(pgf).exists()
        assert _verify(tmp_path, head_sha, 'true').host_lane == _LANE_0_NAME
    finally:
        if child.stdin is not None:
            child.stdin.close()
        if child.poll() is None:
            kill_process_tree(child.pid, backstop_pgid=pgid)
            child.wait(timeout=5)
