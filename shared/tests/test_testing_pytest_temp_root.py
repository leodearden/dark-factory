"""Contract of shared/src/shared/testing_pytest_temp_root.py: a child session that sweeps the seeded root deletes the dead session's dirs."""

from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path

import pytest

from shared.testing_own_time import run_on_own_time
from shared.testing_pytest_temp_root import listing, seed_dead_session_dirs

pytestmark = pytest.mark.large

_CHILD_BUDGET_S = 120.0


def test_a_child_that_sweeps_the_root_at_exit_deletes_all_but_the_newest_seeded_dirs(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    seed_dead_session_dirs(root)
    before = listing(root)
    project = tmp_path / 'project'
    project.mkdir()
    (project / 'pytest.ini').write_text('[pytest]\n')
    (project / 'test_t.py').write_text('def test_t(tmp_path):\n    pass\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith('PYTEST_')}
    env['PYTEST_DEBUG_TEMPROOT'] = str(root)
    env['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'

    result = run_on_own_time(
        [sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '-q'],
        budget=_CHILD_BUDGET_S, cwd=project, env=env,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    after = set(listing(root))
    user_root = Path(f'pytest-of-{getpass.getuser()}')
    assert [path for path in before if path in after] == [
        str(user_root), str(user_root / 'pytest-2'), str(user_root / 'pytest-3'),
    ]
