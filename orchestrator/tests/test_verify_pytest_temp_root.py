"""run_verification runs every leg under its own private PYTEST_DEBUG_TEMPROOT, so a
nested pytest session in a leg leaves the host's default temp root untouched (task 10939).

Drives the real ``orchestrator.verify.run_verification`` over a real bash leg that
runs a real nested pytest session, against a stand-in host temp root seeded with a
dead session's dirs.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pytest
from _held_private_root_call import LEG_STEP_TIMEOUT_SECS, held_under_private_roots
from _host_pytest_temp_root import listing, seed_dead_session_dirs
from _orch_helpers import wait_responsive

from orchestrator.config import ModuleConfig, OrchestratorConfig
from orchestrator.pytest_temp_root import KEEP_EVERY_SESSION_ADDOPTS, private_roots_dir
from orchestrator.verify import run_verification

pytestmark = [pytest.mark.usefixtures('code_default_config'), pytest.mark.medium]


@pytest.fixture
def temp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / 'tmp'
    directory.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(directory))
    return directory


@pytest.fixture
def worktree(tmp_path: Path) -> Path:
    directory = tmp_path / 'worktree'
    directory.mkdir()
    return directory


def verify_config(
    worktree: Path, test_command: str, *, verify_env: dict[str, str] | None = None,
) -> tuple[OrchestratorConfig, ModuleConfig]:
    config = OrchestratorConfig(
        project_root=worktree,
        verify_admission_enabled=False,
        verify_use_cgroup_scope=False,
        verify_cold_preprovision_command='',
        verify_env=verify_env or {},
    )
    module = ModuleConfig(
        prefix='__fallback__',
        test_command=test_command,
        lint_command=None,
        type_check_command=None,
    )
    return config, module

TEMPROOT_RECORDER = '''\
import os
from pathlib import Path


def test_records_the_inherited_temproot(tmp_path):
    record = Path(__file__).resolve().parent / 'inherited-temproot'
    record.write_text(os.environ.get('PYTEST_DEBUG_TEMPROOT', ''))
'''


@dataclass(frozen=True)
class LegShape:
    test_command: str
    segment_chained_test: bool
    probe_dirs: tuple[str, ...]


LEG_SHAPES = {
    'plain': LegShape('cd a && bash ../test_leg.sh', False, ('a',)),
    'segmented': LegShape(
        'cd a && bash ../test_leg.sh && cd ../b && bash ../test_leg.sh', True, ('a', 'b'),
    ),
}


def write_nested_project(worktree: Path, probe_dirs: tuple[str, ...]) -> None:
    (worktree / 'test_leg.sh').write_text(
        '#!/usr/bin/env bash\n'
        f'{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider .\n'
    )
    for name in probe_dirs:
        probe = worktree / name
        probe.mkdir()
        (probe / 'pytest.ini').write_text('[pytest]\n')
        (probe / 'test_records_temproot.py').write_text(TEMPROOT_RECORDER)


@pytest.mark.asyncio
@pytest.mark.parametrize('shape', LEG_SHAPES.values(), ids=LEG_SHAPES.keys())
async def test_a_nested_session_in_a_leg_leaves_the_hosts_default_temp_root_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, temp_dir: Path, worktree: Path, shape: LegShape,
) -> None:
    host = tmp_path / 'host-temp'
    seed_dead_session_dirs(host)
    before = listing(host)
    monkeypatch.setenv('PYTEST_DEBUG_TEMPROOT', str(host))
    write_nested_project(worktree, shape.probe_dirs)
    config, module = verify_config(worktree, shape.test_command)

    result = await run_verification(
        worktree, config, module, allow_cold_cache=False, max_retries=0, role='task',
        segment_chained_test=shape.segment_chained_test,
    )

    assert result.passed, result.summary
    recorded = [
        (worktree / name / 'inherited-temproot').read_text() for name in shape.probe_dirs
    ]
    for root in recorded:
        assert root and root != str(host) and Path(root).parent == private_roots_dir(), (
            f'the nested session never got a private temp root: it inherited {root!r}'
        )
    after = listing(host)
    assert after == before, (
        "the nested session ran cleanup in the host's default temp root\n"
        f'before: {before}\nafter:  {after}'
    )
    for root in recorded:
        assert not Path(root).exists(), f'the leg ended but its temp root {root} remains'
    assert list(private_roots_dir().iterdir()) == []


ADDOPTS_RECORDER = '''\
import os
from pathlib import Path


def test_records_the_inherited_addopts():
    record = Path(__file__).resolve().parent / 'inherited-addopts'
    record.write_text(os.environ.get('PYTEST_ADDOPTS', ''))
'''

AMBIENT_ADDOPTS = '-o console_output_style=classic'
VERIFY_ENV_ADDOPTS = '-o console_output_style=count'


@dataclass(frozen=True)
class AddoptsSource:
    verify_env: dict[str, str]
    seen_without_the_retention_option: str


ADDOPTS_SOURCES = {
    'ambient': AddoptsSource({}, AMBIENT_ADDOPTS),
    'verify_env wins': AddoptsSource({'PYTEST_ADDOPTS': VERIFY_ENV_ADDOPTS}, VERIFY_ENV_ADDOPTS),
}


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ADDOPTS_SOURCES.values(), ids=ADDOPTS_SOURCES.keys())
async def test_a_nested_session_in_a_leg_sees_its_own_addopts_followed_by_the_retention_option(
    monkeypatch: pytest.MonkeyPatch, temp_dir: Path, worktree: Path, source: AddoptsSource,
) -> None:
    monkeypatch.setenv('PYTEST_ADDOPTS', AMBIENT_ADDOPTS)
    write_nested_project(worktree, ('a',))
    (worktree / 'a' / 'test_records_addopts.py').write_text(ADDOPTS_RECORDER)
    config, module = verify_config(
        worktree, LEG_SHAPES['plain'].test_command, verify_env=source.verify_env,
    )

    result = await run_verification(
        worktree, config, module, allow_cold_cache=False, max_retries=0, role='task',
        segment_chained_test=False,
    )

    assert result.passed, result.summary
    recorded = (worktree / 'a' / 'inherited-addopts').read_text()
    assert shlex.split(recorded) == [
        *shlex.split(source.seen_without_the_retention_option), *KEEP_EVERY_SESSION_ADDOPTS,
    ], f'the nested session saw PYTEST_ADDOPTS={recorded!r}'


BASETEMP_RECORDER = '''\
from pathlib import Path


def test_records_its_basetemp(tmp_path_factory):
    record = Path(__file__).resolve().parent / 'basetemp'
    record.write_text(str(tmp_path_factory.getbasetemp()))
'''

CHAINED_SESSIONS = ('a', 'b', 'c', 'd')


def write_chained_sessions_leg(worktree: Path) -> str:
    (worktree / 'test_leg.sh').write_text(
        '#!/usr/bin/env bash\n'
        f'{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider .\n'
    )
    for name in CHAINED_SESSIONS:
        probe = worktree / name
        probe.mkdir()
        (probe / 'pytest.ini').write_text('[pytest]\n')
        (probe / 'test_records_basetemp.py').write_text(BASETEMP_RECORDER)
    sessions = ' && '.join(f'cd {name} && bash ../test_leg.sh && cd ..' for name in CHAINED_SESSIONS)
    witness = (
        f'if test -d "$(cat {CHAINED_SESSIONS[0]}/basetemp)"; then echo present; else echo absent; fi'
        ' > first-session-tree'
    )
    return f'{sessions} && {witness}'


@pytest.mark.asyncio
async def test_a_later_session_in_a_chained_leg_keeps_an_earlier_sessions_tree_until_the_leg_ends(
    monkeypatch: pytest.MonkeyPatch, temp_dir: Path, worktree: Path,
) -> None:
    monkeypatch.delenv('PYTEST_ADDOPTS', raising=False)
    config, module = verify_config(worktree, write_chained_sessions_leg(worktree))

    result = await run_verification(
        worktree, config, module, allow_cold_cache=False, max_retries=0, role='task',
        segment_chained_test=False,
    )

    assert result.passed, result.summary
    basetemps = [(worktree / name / 'basetemp').read_text() for name in CHAINED_SESSIONS]
    assert len(set(basetemps)) == len(CHAINED_SESSIONS), basetemps
    assert (worktree / 'first-session-tree').read_text().strip() == 'present', (
        f'a later pytest session in the same leg deleted {basetemps[0]} before the leg ended: '
        'the leg shares one PYTEST_DEBUG_TEMPROOT, and each session exit cleans the dead '
        'numbered dirs more than tmp_path_retention_count behind it'
    )


@pytest.mark.asyncio
async def test_a_verify_cancelled_while_its_leg_root_is_being_allocated_leaves_no_root(
    temp_dir: Path, worktree: Path,
) -> None:
    config, module = verify_config(worktree, 'true')

    with held_under_private_roots(os, 'mkdir') as hold:
        task = asyncio.create_task(run_verification(
            worktree, config, module, allow_cold_cache=False, max_retries=0, role='task',
        ))
        await hold.entered()
        task.cancel()
        hold.release()
        await wait_responsive(asyncio.wait([task]), timeout=LEG_STEP_TIMEOUT_SECS, label='the cancelled verify to end')
        await hold.finished()

    assert task.done()
    assert list(private_roots_dir().iterdir()) == []
