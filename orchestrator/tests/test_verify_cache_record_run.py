"""`orchestrator verify-cache record-run`: the merge role's module test legs with per-test
recording on, each green module's tests recorded into the registry (task 5656).

Fixtures are kept MODULE-LOCAL, as in test_verify_cache_audit_run.py: conftest's autouse
``_isolate_orch_config`` pins ``ORCH_PROJECT_ROOT`` to ``tmp_path``, so the fixture tree IS
``tmp_path``, here a git repository whose committed files the fake shards name.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import df_verify_cache_plugin as plugin
import pytest
import yaml
from _git_fixtures import RepoSeed, build_repo
from _held_loop_clock import held_loop_clock, step_held_loop_clock
from _off_loop_wait import await_off_loop
from _orch_helpers import git_env_with_ceiling
from click.testing import CliRunner

from orchestrator.cli import main
from orchestrator.config import OrchestratorConfig, load_config
from orchestrator.verify_cache import record_run, recording, registry

pytestmark = pytest.mark.medium

_FAKE_SESSION = '''\
import json, os, pathlib, socket, sys, time
module = pathlib.Path(sys.argv[1])
(module / 'env.json').write_text(json.dumps(dict(os.environ)))
if (module / 'start_delay').exists():
    time.sleep(float((module / 'start_delay').read_text()))
if (module / 'progress').exists():
    sys.stdout.write((module / 'progress').read_text())
    sys.stdout.flush()
if (module / 'park').exists():
    parked = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    parked.connect(chr(0) + (module / 'park').read_text())
    while parked.recv(1):
        pass
if (module / 'sleep').exists():
    time.sleep(float((module / 'sleep').read_text()))
if (module / 'shard.json').exists():
    record_dir = pathlib.Path(os.environ['DF_VERIFY_CACHE_RECORD_DIR'])
    record_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / f'shard-main-{os.getpid()}.json').write_text((module / 'shard.json').read_text())
sys.stdout.write((module / 'output.txt').read_text())
sys.exit(int((module / 'rc').read_text()))
'''

_FAKE_PROVISION = '''\
import pathlib, sys
root = pathlib.Path(__file__).parent
sys.exit(int((root / 'provision_rc').read_text()))
'''

_GREEN = '. [100%]\n== 1 passed in 1.0s ==\n'
_RED = (
    'F [100%]\n'
    '=========================== short test summary info ============================\n'
    'FAILED tests/test_b.py::test_one - AssertionError: one\n'
    '== 1 failed in 1.0s ==\n'
)
_TEST_FILES = {'alpha': 'alpha/tests/test_a.py', 'beta': 'beta/tests/test_b.py'}
_CODE_FILES = {'alpha': 'alpha/src/a.py', 'beta': 'beta/src/b.py'}
_QUOTED = '#   | '


def _shard_test(module: str, name: str = 'test_one', **changed: Any) -> dict[str, Any]:
    test_file = _TEST_FILES[module]
    return {
        'nodeid': f'{test_file}::{name}',
        'test_file': test_file,
        'conftests': [],
        'covered': [_CODE_FILES[module]],
        'reads': [],
        'unkeyable': [],
        'repo_state': False,
        'outcome': 'passed',
        **changed,
    }


def _shard(*tests: dict[str, Any]) -> str:
    return json.dumps({
        'format': recording.SHARD_FORMAT, 'session_reads': [], 'import_time': [], 'session_unkeyable': [],
        'tests': list(tests),
    })


class _Tree:
    """A git repository at ``tmp_path`` with fake-session modules: ``alpha`` and ``beta``
    green, each writing a shard naming its committed test file, and ``guards``, never cached."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.script = root / 'fake_session.py'
        self.script.write_text(_FAKE_SESSION)
        self.config_path = root / 'dark-factory-orchestrator.yaml'
        self.config_path.write_text(yaml.safe_dump({'project_root': str(root)}))
        for prefix in ('alpha', 'beta'):
            self.module(prefix, output=_GREEN, rc=0, shard=_shard(_shard_test(prefix)))
        self.module('guards', output=_GREEN, rc=0, verify_cache='never')
        committed = (*_TEST_FILES.values(), *_CODE_FILES.values())
        build_repo(root, RepoSeed(files=tuple((path, 'X = 1\n') for path in committed), message='record fixture'))
        self.registry = registry.Registry(root / 'state' / 'verify_cache.db')

    def module(self, prefix: str, *, output: str, rc: int, shard: str | None = None, **settings: object) -> Path:
        directory = self.root / prefix
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'orchestrator.yaml').write_text(yaml.safe_dump({
            'test_command': f'{sys.executable} {self.script} {directory}',
            **settings,
        }))
        (directory / 'output.txt').write_text(output)
        (directory / 'rc').write_text(str(rc))
        if shard is None:
            (directory / 'shard.json').unlink(missing_ok=True)
        else:
            (directory / 'shard.json').write_text(shard)
        return directory

    def config(self) -> OrchestratorConfig:
        return load_config(self.config_path)

    def provisioning_config(self, rc: int) -> OrchestratorConfig:
        """The tree's config with a fake cold-preprovision command that exits *rc*; see
        test_verify_cache_audit_run.py::_Tree.provisioning_config for why it is set on the model."""
        script = self.root / 'fake_provision.py'
        script.write_text(_FAKE_PROVISION)
        (self.root / 'provision_rc').write_text(str(rc))
        return self.config().model_copy(update={'verify_cold_preprovision_command': f'{sys.executable} {script}'})

    def ran(self, prefix: str) -> bool:
        return (self.root / prefix / 'env.json').exists()

    def env_of(self, prefix: str) -> dict[str, str]:
        return json.loads((self.root / prefix / 'env.json').read_text())

    async def recorded(self, prefix: str) -> set[str]:
        return set(await self.registry.test_recordings(prefix))


@pytest.fixture
def tree(tmp_path: Path) -> _Tree:
    return _Tree(tmp_path)


async def _record(
    tree: _Tree, capsys: pytest.CaptureFixture[str], config: OrchestratorConfig | None = None,
) -> tuple[int, list[str]]:
    rc = await record_run.run_record(tree.root, config or tree.config(), tree.root / 'logs', tree.registry)
    return rc, capsys.readouterr().out.splitlines()


def _log_holding(log_root: Path, module: str, text: str) -> Path | None:
    """The ``<module>.log`` under *log_root* that holds *text*, if any."""
    return next((log for log in log_root.rglob(f'{module}.log') if text in log.read_text(errors='replace')), None)


async def _record_from_logged(
    tree: _Tree, capsys: pytest.CaptureFixture[str], module: str, logged: str,
) -> tuple[int, list[str]]:
    """_record with the loop clock held until *module*'s log holds *logged*, so its budget counts from there."""
    log_root = tree.root / 'logs'
    with held_loop_clock() as release:
        run = asyncio.ensure_future(_record(tree, capsys))
        try:
            await await_off_loop(
                lambda: _log_holding(log_root, module, logged), run, what=f'{module} logged {logged!r} under {log_root}',
            )
        finally:
            release()
            await asyncio.wait({run})
    return run.result()


class _ParkedSession:
    """A fake session's park: an abstract Unix socket *name* it connects to once started and leaves at EOF."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._writer: asyncio.StreamWriter | None = None

    def accept(self, _reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._writer = writer

    def connected(self) -> asyncio.StreamWriter | None:
        return self._writer

    def release(self) -> None:
        if self._writer is not None:
            self._writer.close()


@contextlib.asynccontextmanager
async def _parked_session(module: Path) -> AsyncIterator[_ParkedSession]:
    """Serve a park for *module*'s fake session, which waits there once started until released."""
    session = _ParkedSession(f'df-session-park-{uuid.uuid4().hex}')
    server = await asyncio.start_unix_server(session.accept, path='\0' + session.name)
    (module / 'park').write_text(session.name)
    try:
        yield session
    finally:
        session.release()
        server.close()
        await server.wait_closed()


async def _record_stepped(
    tree: _Tree, capsys: pytest.CaptureFixture[str], module: Path, seconds: float,
) -> tuple[int, list[str]]:
    """_record on a loop clock held for the whole run and stepped *seconds* forward while *module*'s session is parked, then the session let finish."""
    with held_loop_clock() as release_clock:
        async with _parked_session(module) as session:
            run = asyncio.ensure_future(_record(tree, capsys))
            try:
                await await_off_loop(session.connected, run, what=f'{module.name} session connected to {session.name}')
                await step_held_loop_clock(seconds)
            except BaseException:
                release_clock()
                raise
            finally:
                session.release()
                await asyncio.wait({run})
    return run.result()


def _failure_line(lines: list[str], module: str) -> str:
    [line] = [line for line in lines if line.startswith(f'# {module}: recording failed')]
    return line


def _tail_under(lines: list[str], module: str) -> list[str]:
    after = lines[lines.index(f'# {module} reached no verdict; its output ended:') + 1:]
    return list(itertools.takewhile(lambda line: line.startswith(_QUOTED), after))


class TestRunRecord:
    @pytest.mark.asyncio
    async def test_each_module_records_into_its_own_dir_under_the_audit_overlay(self, tree, capsys):
        await _record(tree, capsys)

        alpha, beta = tree.env_of('alpha'), tree.env_of('beta')
        for env in (alpha, beta):
            assert env[recording.RECORD_ENV] == '1'
            assert Path(env[recording.RECORD_DIR_ENV]).is_absolute()
            rc_path = Path(env[recording.COVERAGE_ENV])
            assert rc_path.is_file()
            assert rc_path.is_relative_to(env[recording.RECORD_DIR_ENV])
            assert (env['DF_VERIFY_CACHE'], env['DF_VERIFY_ROLE']) == ('off', 'merge')
            assert 'PROJECT_ROOT' not in env
        assert alpha[recording.RECORD_DIR_ENV] != beta[recording.RECORD_DIR_ENV]

    @pytest.mark.asyncio
    async def test_a_module_never_cached_never_runs_and_the_report_says_so(self, tree, capsys):
        _rc, lines = await _record(tree, capsys)

        assert not tree.ran('guards')
        assert '# guards: not recorded: verify_cache never' in lines, lines

    @pytest.mark.asyncio
    async def test_a_green_modules_shard_is_recorded_and_a_red_modules_is_not(self, tree, capsys):
        tree.module('beta', output=_RED, rc=1, shard=_shard(_shard_test('beta')))

        rc, lines = await _record(tree, capsys)

        assert rc == 0, lines
        assert await tree.recorded('alpha') == {f'{_TEST_FILES["alpha"]}::test_one'}
        assert await tree.recorded('beta') == set()
        assert '# alpha: recorded 1' in lines, lines
        assert any(line.startswith('# beta: not recorded') for line in lines), lines

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('rc', 'why'), [(3, 'internal error'), (4, 'usage error')])
    async def test_a_session_the_plugin_broke_fails_the_run_rather_than_reading_as_red(self, tree, capsys, rc, why):
        tree.module('alpha', output=f'INTERNALERROR> {why}\n', rc=rc)

        run_rc, lines = await _record(tree, capsys)

        assert run_rc == 1, lines
        assert f'rc={rc}' in _failure_line(lines, 'alpha'), lines
        assert _tail_under(lines, 'alpha') == [f'{_QUOTED}INTERNALERROR> {why}'], lines
        assert not any(line.startswith('# alpha: not recorded') for line in lines), lines
        assert await tree.recorded('beta') == {f'{_TEST_FILES["beta"]}::test_one'}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(('shard', 'why'), [
        (None, 'recorded no test'),
        ('{"format": 1,', 'shard-main-'),
        (_shard(_shard_test('alpha', outcome='xpassed')), 'outcome'),
    ])
    async def test_a_green_module_with_no_readable_recording_fails_the_run(self, tree, capsys, shard, why):
        tree.module('alpha', output=_GREEN, rc=0, shard=shard)

        rc, lines = await _record(tree, capsys)

        assert rc == 1, lines
        assert why in _failure_line(lines, 'alpha'), lines
        assert await tree.recorded('beta') == {f'{_TEST_FILES["beta"]}::test_one'}

    @pytest.mark.asyncio
    @pytest.mark.timing(reason='the scaled module verify timeout expiring is the behaviour under test')
    async def test_a_timed_out_module_fails_the_run_and_quotes_the_end_of_its_output(self, tree, capsys):
        timeout_secs = 1
        alpha = tree.module('alpha', output=_GREEN, rc=0, shard=_shard(_shard_test('alpha')),
                            verify_command_timeout_secs=timeout_secs)
        progress = '.. [ 40%]\nstill going in tests/test_a.py::test_two\n'
        starved_start = timeout_secs * record_run.RECORD_TIMEOUT_FACTOR + 0.5
        (alpha / 'start_delay').write_text(str(starved_start))
        (alpha / 'progress').write_text(progress)
        (alpha / 'sleep').write_text('60')

        rc, lines = await _record_from_logged(tree, capsys, 'alpha', progress)

        assert rc == 1, lines
        assert 'timeout' in _failure_line(lines, 'alpha'), lines
        assert _tail_under(lines, 'alpha')[:2] == [
            f'{_QUOTED}.. [ 40%]', f'{_QUOTED}still going in tests/test_a.py:test_two',
        ], lines
        assert await tree.recorded('alpha') == set()

    @pytest.mark.asyncio
    async def test_a_failed_provision_runs_no_module_and_records_nothing(self, tree, capsys):
        rc, lines = await _record(tree, capsys, tree.provisioning_config(1))

        assert rc == 1, lines
        assert not tree.ran('alpha') and not tree.ran('beta')
        assert any('provision' in line and 'failed' in line for line in lines), lines
        assert (await tree.registry.summary()).recordings_by_module == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize('settings', [
        pytest.param({'verify_cache': 'never'}, id='every-test-leg-never-cached'),
        pytest.param({'test_command': None}, id='no-test-command'),
    ])
    async def test_a_tree_with_no_module_to_record_fails_rather_than_reading_green(self, tree, capsys, settings):
        for prefix in ('alpha', 'beta'):
            tree.module(prefix, output=_GREEN, rc=0, shard=_shard(_shard_test(prefix)), **settings)

        rc, lines = await _record(tree, capsys)

        assert rc == 1, lines
        assert lines == [f'# no module under {tree.root} declares a test_command that may be recorded'], lines
        assert not tree.ran('alpha') and not tree.ran('beta')

    @pytest.mark.asyncio
    async def test_an_unkeyable_test_is_listed_unlinked_and_no_line_carries_a_node_separator(self, tree, capsys):
        tree.module('alpha', output=_GREEN, rc=0, shard=_shard(
            _shard_test('alpha'),
            _shard_test('alpha', 'test_two', unkeyable=['connect 10.0.0.1:80']),
        ))

        rc, lines = await _record(tree, capsys)

        assert rc == 0, lines
        assert '# alpha: recorded 1, refused unkeyable=1' in lines, lines
        assert '# unkeyable alpha alpha/tests/test_a.py:test_two: unkeyable input: connect 10.0.0.1:80' in lines, lines
        assert not [line for line in lines if '::' in line], lines

    @pytest.mark.asyncio
    @pytest.mark.timing(reason='a module outliving its unscaled verify timeout is the behaviour under test')
    async def test_each_module_runs_under_its_timeout_scaled_for_the_tracer(self, tree, capsys):
        unscaled = 6
        alpha = tree.module('alpha', output=_GREEN, rc=0, shard=_shard(_shard_test('alpha')),
                            verify_command_timeout_secs=unscaled)

        rc, lines = await _record_stepped(tree, capsys, alpha, unscaled * (1 + record_run.RECORD_TIMEOUT_FACTOR) / 2)

        assert rc == 0, lines
        assert await tree.recorded('alpha') == {f'{_TEST_FILES["alpha"]}::test_one'}

    @pytest.mark.asyncio
    async def test_the_report_names_the_registry_it_wrote(self, tree, capsys):
        _rc, lines = await _record(tree, capsys)

        assert lines[-1] == f'# recordings: {tree.root / "state" / "verify_cache.db"}', lines


def _cli(*args: str) -> Any:
    return CliRunner().invoke(main, ['verify-cache', *args])


def _recorded_in(db_path: Path, module: str) -> set[str]:
    return set(asyncio.run(registry.Registry(db_path).test_recordings(module)))


class TestRecordRunCli:
    def test_a_record_run_then_status_counts_the_recorded_tests(self, tree):
        config = str(tree.config_path)

        recorded = _cli('record-run', '--config', config, '--registry', str(registry.registry_db_path(tree.root)))
        status = _cli('status', '--config', config)

        assert recorded.exit_code == 0, recorded.output
        assert status.exit_code == 0, status.output
        assert 'recordings: 2 (alpha=1 beta=1)' in status.output.splitlines(), status.output

    def test_a_linked_worktree_records_into_its_main_checkouts_registry(
        self, tree, tmp_path_factory, monkeypatch,
    ):
        linked = tmp_path_factory.mktemp('linked') / 'wt'
        subprocess.run(
            ['git', 'worktree', 'add', '-q', '--detach', str(linked)], cwd=tree.root,
            env=git_env_with_ceiling(tree.root), check=True, capture_output=True, text=True,
        )
        monkeypatch.setenv('ORCH_PROJECT_ROOT', str(linked))

        result = _cli('record-run', '--config', str(linked / 'dark-factory-orchestrator.yaml'))

        assert result.exit_code == 0, result.output
        assert _recorded_in(registry.registry_db_path(tree.root), 'alpha') == {f'{_TEST_FILES["alpha"]}::test_one'}
        assert not registry.registry_db_path(linked).exists()

    def test_the_lane_commands_project_root_never_reaches_a_child(self, tree, monkeypatch):
        monkeypatch.setenv('PROJECT_ROOT', str(tree.root))

        result = _cli('record-run', '--config', str(tree.config_path), '--registry', str(tree.registry.path))

        assert result.exit_code == 0, result.output
        assert 'PROJECT_ROOT' not in tree.env_of('alpha')


REPO_ROOT = Path(__file__).resolve().parents[2]
DF_CONFIG_PATH = REPO_ROOT / 'dark-factory-orchestrator.yaml'


def _committed_config(monkeypatch: pytest.MonkeyPatch) -> OrchestratorConfig:
    """The COMMITTED yaml through the real model, as test_verify_cache_audit_run.py::_committed_config loads it."""
    assert DF_CONFIG_PATH.exists(), DF_CONFIG_PATH
    monkeypatch.setenv('ORCH_CONFIG_PATH', str(DF_CONFIG_PATH))
    return OrchestratorConfig()


class TestCommittedRecordLaneEntry:
    def test_the_lane_records_uncached_against_the_heads_own_config(self, monkeypatch):
        entries = [
            entry for entry in _committed_config(monkeypatch).git.offline_lane_commands
            if entry.enabled and entry.name == record_run.RECORD_COMMAND
        ]

        assert len(entries) == 1, entries
        entry = entries[0]
        assert entry.command.startswith('DF_VERIFY_CACHE=off '), entry.command
        assert 'PROJECT_ROOT="$PWD"' in entry.command, entry.command
        assert (
            'uv run --project orchestrator orchestrator verify-cache record-run --config dark-factory-orchestrator.yaml'
            in entry.command
        ), entry.command
        assert entry.cwd == '.'

    def test_repo_state_enforcement_stays_off_until_the_markers_land(self, monkeypatch):
        config = _committed_config(monkeypatch)
        entry = next(entry for entry in config.git.offline_lane_commands if entry.name == record_run.RECORD_COMMAND)

        assert plugin.ENFORCE_ENV not in entry.command
        assert plugin.ENFORCE_ENV not in config.verify_env
