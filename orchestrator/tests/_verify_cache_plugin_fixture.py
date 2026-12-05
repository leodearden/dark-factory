"""A throwaway git repository whose pytest sessions arm a copy of df_verify_cache_plugin."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import df_verify_cache_plugin
from _git_fixtures import RepoSeed, build_repo
from _orch_helpers import git_env_with_ceiling
from df_pytest_isolation import git_redirect_env
from shared.testing_own_time import run_on_own_time

from orchestrator.verify_cache import recording

_ROOT_CONFTEST = '''\
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from df_verify_cache_plugin import arm_verify_cache_plugin


def pytest_configure(config):
    arm_verify_cache_plugin(config)
'''

#: CPU seconds one fixture pytest session may spend before it is called hung.
_PYTEST_SESSION_OWN_TIME_BUDGET_SECS = 120.0

#: Variables of the outer session a fixture session must not inherit.
_OUTER_SESSION_PREFIXES = ('DF_VERIFY_', 'PYTEST_', 'COV_CORE_', 'COVERAGE_')


def plugin_seed_files() -> dict[str, str]:
    """The files every plugin-armed fixture repository needs: a copy of
    df_verify_cache_plugin, a root conftest arming it, and a pytest.ini."""
    return {
        'df_verify_cache_plugin.py': Path(df_verify_cache_plugin.__file__).read_text(encoding='utf-8'),
        'pytest.ini': '[pytest]\n',
        'conftest.py': _ROOT_CONFTEST,
    }


@dataclass(frozen=True)
class PluginRepo:
    root: Path

    @classmethod
    def create(cls, root: Path, files: Mapping[str, str]) -> PluginRepo:
        seeded = {**plugin_seed_files(), **files}
        build_repo(root, RepoSeed(files=tuple(seeded.items()), message='fixture'))
        return cls(root)

    def commit(self, files: Mapping[str, str]) -> str:
        """Write *files*, commit them, and return the new HEAD's tree oid."""
        for relpath, text in files.items():
            target = self.root / relpath
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding='utf-8')
        self._git('add', '-A')
        self._git('commit', '-m', 'edit')
        return self._git('rev-parse', 'HEAD^{tree}')

    def run(self, env: Mapping[str, str], *args: str) -> subprocess.CompletedProcess[str]:
        """One pytest session in the repository, under the outer environment
        minus its pytest and verify-cache variables, plus *env*."""
        child_env = {
            name: value for name, value in os.environ.items() if not name.startswith(_OUTER_SESSION_PREFIXES)
        }
        child_env.update(env)
        return run_on_own_time(
            [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', f'--basetemp={self.root}.basetemp', *args],
            budget=_PYTEST_SESSION_OWN_TIME_BUDGET_SECS, cwd=self.root, env=child_env,
        )

    def _git(self, *args: str) -> str:
        env = git_env_with_ceiling(self.root)
        for name in git_redirect_env(env):
            del env[name]
        done = subprocess.run(
            ['git', *args], cwd=self.root, env=env, capture_output=True, text=True, check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(f'git {" ".join(args)} failed in {self.root}: {done.stderr.strip()}')
        return done.stdout.strip()


def record_env(repo: PluginRepo, record_dir: Path) -> dict[str, str]:
    """The environment record-run gives a module session recording into
    *record_dir*, with its coverage rc written there."""
    record_dir.mkdir(parents=True, exist_ok=True)
    rc_path = record_dir / 'coverage.rc'
    rc_path.write_text(recording.coverage_rc(repo.root, record_dir / 'coverage'), encoding='utf-8')
    return {
        df_verify_cache_plugin.RECORD_ENV: '1',
        df_verify_cache_plugin.RECORD_DIR_ENV: str(record_dir),
        df_verify_cache_plugin.ROLE_ENV: 'merge',
        df_verify_cache_plugin.COVERAGE_ENV: str(rc_path),
    }


def outcomes(output: str) -> dict[str, str]:
    """Each node's outcome from a session's ``-rA`` short summary."""
    found = {}
    for line in output.splitlines():
        outcome, _, rest = line.partition(' ')
        if outcome in ('PASSED', 'FAILED', 'ERROR', 'SKIPPED', 'XFAIL', 'XPASS') and '::' in rest:
            found[rest.split(' ')[0]] = outcome
    return found


_TESTS_CONFTEST = (
    'import sys\nfrom pathlib import Path\n\n'
    'sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\n'
)

#: A repository whose tests each exercise one recorded input: t1 runs pkg.a,
#: t2 runs pkg.b and reads plans/x.yaml, t3 spawns git in the repo, t4 is
#: marked repo_state and t5 is skipped.
RECORD_FIXTURE_FILES = {
    'pkg/__init__.py': '',
    'pkg/a.py': 'def f():\n    return 1\n',
    'pkg/b.py': 'def g():\n    return 2\n',
    'pkg/src.py': 'class K:\n    def m(self):\n        return 3\n',
    'plans/x.yaml': 'x: 1\n',
    'tests/conftest.py': _TESTS_CONFTEST,
    'tests/test_x.py': '''\
import inspect
import subprocess
from pathlib import Path

import pytest

import pkg.a
import pkg.b
import pkg.src

REPO = Path(__file__).resolve().parent.parent


def test_t1():
    assert pkg.a.f() == 1


def test_t2():
    assert pkg.b.g() == 2
    (REPO / 'plans' / 'x.yaml').read_text()


def test_t3():
    subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, check=True, capture_output=True)


@pytest.mark.repo_state
def test_t4():
    pass


@pytest.mark.skip(reason='fixture')
def test_t5():
    pass


def test_t6():
    assert 'return 3' in inspect.getsource(pkg.src.K.m)
''',
}
RECORD_FIXTURE_TEST_FILE = 'tests/test_x.py'

#: A repository whose session and shared fixtures, not its tests, run code
#: and read files. Collecting tests/test_limit.py imports pkg.c (only its
#: module lines run), runs pkg.d's build() and reads plans/y.yaml. In
#: tests/test_c.py the module fixture `shared` runs pkg.c.f() and reads
#: plans/z.yaml; the conftest's session fixture `session_data` reads
#: plans/s.yaml; tests/test_shared_git.py's module fixture spawns git in the
#: repository. The two *_check.py files match no default test-file pattern, so
#: only a run naming one collects it: one spawns git in the repository at
#: import, the other imports UNTRACKED_MODULE, which the recording test writes
#: after the commit.
SESSION_FIXTURE_FILES = {
    'pkg/__init__.py': '',
    'pkg/c.py': 'LIMIT = 3\n\n\ndef f():\n    return 1\n',
    'pkg/d.py': 'def build():\n    return 5\n',
    'plans/y.yaml': 'y: 1\n',
    'plans/z.yaml': 'z: 1\n',
    'plans/s.yaml': 's: 1\n',
    'tests/conftest.py': _TESTS_CONFTEST + '''
import pytest


@pytest.fixture(scope='session')
def session_data():
    return (Path(__file__).resolve().parent.parent / 'plans' / 's.yaml').read_text()
''',
    'tests/test_c.py': '''\
from pathlib import Path

import pytest

import pkg.c

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope='module')
def shared():
    (REPO / 'plans' / 'z.yaml').read_text()
    return pkg.c.f()


def test_a(shared):
    assert shared == 1


def test_b(shared, session_data):
    assert shared == 1


def test_plain():
    pass
''',
    'tests/test_shared_git.py': '''\
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope='module')
def head():
    return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, check=True, capture_output=True).stdout


def test_g1(head):
    assert head


def test_g2(head):
    assert head
''',
    'tests/test_limit.py': '''\
from pathlib import Path

import pkg.c
import pkg.d

REPO = Path(__file__).resolve().parent.parent
D = pkg.d.build()
Y = (REPO / 'plans' / 'y.yaml').read_text()


def test_limit():
    assert pkg.c.LIMIT == 3


def test_d():
    assert D == 5
''',
    'tests/collect_git_check.py': '''\
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, check=True, capture_output=True)


def test_collected():
    pass
''',
    'tests/untracked_import_check.py': '''\
import pkg.untracked_mod


def test_imported():
    assert pkg.untracked_mod.X == 1
''',
}
UNTRACKED_MODULE = 'pkg/untracked_mod.py'
