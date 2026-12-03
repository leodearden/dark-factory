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

_ROOT_CONFTEST = '''\
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from df_verify_cache_plugin import arm_verify_cache_plugin


def pytest_configure(config):
    arm_verify_cache_plugin(config)
'''

#: Variables of the outer session a fixture session must not inherit.
_OUTER_SESSION_PREFIXES = ('DF_VERIFY_', 'PYTEST_', 'COV_CORE_')


@dataclass(frozen=True)
class PluginRepo:
    root: Path

    @classmethod
    def create(cls, root: Path, files: Mapping[str, str]) -> PluginRepo:
        seeded = {
            'df_verify_cache_plugin.py': Path(df_verify_cache_plugin.__file__).read_text(encoding='utf-8'),
            'pytest.ini': '[pytest]\n',
            'conftest.py': _ROOT_CONFTEST,
            **files,
        }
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
        return subprocess.run(
            [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', f'--basetemp={self.root}.basetemp', *args],
            cwd=self.root, env=child_env, capture_output=True, text=True, timeout=120, check=False,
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


def outcomes(output: str) -> dict[str, str]:
    """Each node's outcome from a session's ``-rA`` short summary."""
    found = {}
    for line in output.splitlines():
        outcome, _, rest = line.partition(' ')
        if outcome in ('PASSED', 'FAILED', 'ERROR', 'SKIPPED', 'XFAIL', 'XPASS') and '::' in rest:
            found[rest.split(' ')[0]] = outcome
    return found
