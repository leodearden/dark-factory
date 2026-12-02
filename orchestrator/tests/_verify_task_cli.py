"""Drive the real `orchestrator verify-task` / `cancel-verify` / `verify-lanes` commands from a test.

In-process through CliRunner with the host config patched in, or as a real child
process for the cancel paths. Shared by test_cli_verify_task.py and
test_task_verify_lane.py.
"""

from __future__ import annotations

import contextlib
import os
import shlex
import subprocess
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from _verify_merge_cli_fixtures import _communicate_or_empty
from click.testing import CliRunner, Result
from shared.testing_own_time import (
    OwnTimeExceeded,
    WallLimitExceeded,
    exited_unreaped,
    wait_on_own_time,
)

import orchestrator.cli as cli_module
import orchestrator.cli_config as cli_config
from orchestrator.cli import main
from orchestrator.config import GitConfig, OrchestratorConfig
from orchestrator.git_ops import GitOps
from orchestrator.verify_cancel import pgid_file, read_worktree_path, worktree_path_file

FAKE_PGID = 55555
CHILD_OWN_TIME_BUDGET = 30.0


def use_host_config(
    monkeypatch: pytest.MonkeyPatch, repo: Path, *, preprovision: str = '',
    git: GitConfig | None = None,
) -> OrchestratorConfig:
    """Hand the CLI this host config; the preprovision knob is ALWAYS explicit.

    The autouse ORCH_CONFIG_PATH pin would otherwise hand every config the
    operational `uv sync … && npm ci …`, and a verify-task worktree is cold.
    """
    config = OrchestratorConfig(project_root=repo, verify_cold_preprovision_command=preprovision)
    if git is not None:
        config = config.model_copy(update={'git': git})
    monkeypatch.setattr(cli_config, 'load_config', lambda _: config)
    return config


def _dummy_config_file(tmp_path: Path) -> Path:
    cfg_file = tmp_path / 'dummy.yaml'
    cfg_file.write_text('')
    return cfg_file


def invoke_verify_task(tmp_path: Path, sha: str, spec_json: str, *extra: str) -> Result:
    return CliRunner().invoke(main, [
        'verify-task', '--sha', sha, '--spec', spec_json,
        '--config', str(_dummy_config_file(tmp_path)), *extra,
    ])


def invoke_cancel_verify(tmp_path: Path, request_id: str) -> Result:
    return CliRunner().invoke(
        main,
        ['cancel-verify', '--request-id', request_id, '--config', str(_dummy_config_file(tmp_path))],
    )


def invoke_verify_lanes(tmp_path: Path, subcommand: str) -> Result:
    return CliRunner().invoke(
        main, ['verify-lanes', subcommand, '--config', str(_dummy_config_file(tmp_path))],
    )


def fake_dispatch_seams(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Keep setsid off the test process and the watchdog off its stdin; return watchdog pgids."""
    watchdog_pgids: list[int] = []

    def fake_start_stdin_watchdog(pgid: int, *args, **kwargs) -> MagicMock:
        watchdog_pgids.append(pgid)
        return MagicMock()

    monkeypatch.setattr(cli_module, 'start_own_process_group', lambda: FAKE_PGID)
    monkeypatch.setattr(cli_module, 'start_stdin_watchdog', fake_start_stdin_watchdog)
    return watchdog_pgids


def copy_record_command(git_ops: GitOps, request_id: str, seen: Path) -> str:
    """A test command proving the worktree record existed mid-run, by copying it to *seen*."""
    record = worktree_path_file(pgid_file(git_ops.worktree_base, request_id))
    return f'cp {shlex.quote(str(record))} {shlex.quote(str(seen))}'


def registered_worktrees(repo: Path) -> str:
    return subprocess.run(
        ['git', '-C', str(repo), 'worktree', 'list', '--porcelain'],
        check=True, capture_output=True, text=True,
    ).stdout


def merge_entries(worktree_base: Path) -> list[str]:
    if not worktree_base.exists():
        return []
    return sorted(p.name for p in worktree_base.iterdir() if p.name.startswith('_merge-'))


def verify_task_child_env() -> dict[str, str]:
    """The env of test_cli_verify_merge.py::test_verify_merge_cancel_end_to_end, plus a hermetic cold verify."""
    env = dict(os.environ)
    worktree_src = str(Path(__file__).parent.parent / 'src')
    existing_pp = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = f'{worktree_src}:{existing_pp}' if existing_pp else worktree_src
    env.pop('ORCH_PROJECT_ROOT', None)
    env.pop('ORCH_VERIFY_COLD_PREPROVISION_COMMAND', None)
    env['ORCH_WATCHDOG_HEARTBEAT_TIMEOUT_SECS'] = '600'
    return env


def wait_for_child(
    child: subprocess.Popen, done: Callable[[], bool], *, budget: float = CHILD_OWN_TIME_BUDGET,
) -> bool:
    """Wait until *done* holds or *child* exits, bounded by the child's own time; return ``done()``.

    The child is left unreaped (shared/src/shared/testing_own_time.py::wait_on_own_time).
    """
    with contextlib.suppress(OwnTimeExceeded, WallLimitExceeded):
        wait_on_own_time(child.pid, lambda: done() or exited_unreaped(child.pid), budget=budget)
    return done()


def wait_for_exit(child: subprocess.Popen) -> bool:
    """Whether *child* exited within its own-time budget, reaping it if so.

    Reaping matters: an unreaped group leader keeps its process group alive.
    """
    exited = wait_for_child(child, lambda: exited_unreaped(child.pid))
    if exited:
        child.wait()
    return exited


def wait_for_recorded_cold_worktree(pgf: Path, child: subprocess.Popen) -> Path:
    """Wait until the child has recorded its worktree and given it the cold ``.task/``."""

    def recorded_cold_worktree() -> Path | None:
        wt = read_worktree_path(pgf)
        return wt if wt is not None and (wt / '.task').is_dir() else None

    if wait_for_child(child, lambda: recorded_cold_worktree() is not None):
        wt = recorded_cold_worktree()
        assert wt is not None
        return wt
    stdout, stderr = _communicate_or_empty(child) if child.poll() is not None else (b'', b'')
    pytest.fail(
        f'verify-task never recorded a worktree holding .task/ (poll={child.poll()!r})\n'
        f'STDOUT: {stdout.decode()[:2000]!r}\nSTDERR: {stderr.decode()[:2000]!r}'
    )
