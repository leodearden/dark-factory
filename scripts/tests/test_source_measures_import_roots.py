"""The scripts pseudo-member's extra import roots are the directories below
scripts/ that this directory's conftest.py puts on ``sys.path`` (task 6458).

The census names a module by each root it imports from, so a root added to
``sys.path`` but not to ``source_measures`` would leave its modules uncounted.

conftest.py is run in a fresh ``-I`` interpreter, so a directory that a module
imported by an earlier test put on ``sys.path`` is not counted, and a root the
environment already has on ``PYTHONPATH`` is not missed.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from cli_subprocess_timeout import cli_timeout_from_env
from source_measures import PSEUDO_MEMBERS

pytestmark = pytest.mark.medium

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent
_TESTS_DIR = _SCRIPTS_DIR / 'tests'

_PROBE = """\
import json, runpy, sys
before = list(sys.path)
runpy.run_path(sys.argv[1])
print(json.dumps([entry for entry in sys.path if entry not in before]))
"""
_PROBE_TIMEOUT = cli_timeout_from_env('SOURCE_MEASURES_IMPORT_ROOTS_TEST_TIMEOUT')


def _roots_conftest_adds_below_scripts() -> set[Path]:
    result = subprocess.run(
        [sys.executable, '-I', '-c', _PROBE, str(_TESTS_DIR / 'conftest.py')],
        capture_output=True,
        text=True,
        timeout=_PROBE_TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    return {
        path
        for entry in json.loads(result.stdout)
        if entry
        and (path := Path(entry).resolve()).is_relative_to(_SCRIPTS_DIR)
        and path != _SCRIPTS_DIR
        and not path.is_relative_to(_TESTS_DIR)
    }


def _declared_extra_import_roots() -> set[Path]:
    (scripts,) = [member for member in PSEUDO_MEMBERS if member.name == 'scripts']
    return {_SCRIPTS_DIR.parent / root for root in scripts.extra_import_roots}


def test_the_extra_import_roots_are_the_roots_conftest_adds_below_scripts():
    assert _roots_conftest_adds_below_scripts() == _declared_extra_import_roots()


def test_a_directory_an_earlier_test_left_on_sys_path_is_not_a_conftest_root(monkeypatch):
    monkeypatch.syspath_prepend(str(_SCRIPTS_DIR / 'left-on-sys-path-by-an-earlier-test'))
    assert _roots_conftest_adds_below_scripts() == _declared_extra_import_roots()


def test_a_root_the_environment_already_has_on_pythonpath_is_still_a_conftest_root(monkeypatch):
    declared = _declared_extra_import_roots()
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join(str(root) for root in declared))
    assert _roots_conftest_adds_below_scripts() == declared
