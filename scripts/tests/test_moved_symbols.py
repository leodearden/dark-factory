"""scripts/moved_symbols.py: which top-level definitions one landing moved between files."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from git_move_fixture import GitMoveRepo
from moved_symbols import MovedSymbol, landing_moves, top_level_symbols


@pytest.fixture
def repo(tmp_path: Path) -> GitMoveRepo:
    return GitMoveRepo(tmp_path / 'repo')


def _defs(*names: str) -> str:
    return ''.join(f'def {name}():\n    return {name!r}\n\n\n' for name in names)


def test_functions_moved_into_a_new_file_are_reported_and_the_source_is_not_vacated(repo):
    repo.write('a.py', _defs('f', 'g', 'h'))
    repo.commit('one')
    repo.write('a.py', _defs('h'))
    repo.write('b.py', _defs('f', 'g'))
    landing = repo.commit('move f and g')

    moves = landing_moves(repo.root, landing)

    assert set(moves.symbols) == {MovedSymbol('a.py', 'f', 'b.py'), MovedSymbol('a.py', 'g', 'b.py')}
    assert 'a.py' not in moves.vacated
    assert moves.destinations('a.py') == {'b.py'}
    assert 'a.py' in moves.sources
    assert moves.landing == landing


def test_a_moved_class_reports_the_class_and_its_methods(repo):
    klass = 'class C:\n    def m(self):\n        return 1\n\n    def n(self):\n        return 2\n\n\n'
    repo.write('a.py', klass + _defs('keep'))
    repo.commit('one')
    repo.write('a.py', _defs('keep'))
    repo.write('b.py', klass)
    landing = repo.commit('move C')

    assert set(landing_moves(repo.root, landing).symbols) == {
        MovedSymbol('a.py', 'C', 'b.py'),
        MovedSymbol('a.py', 'C.m', 'b.py'),
        MovedSymbol('a.py', 'C.n', 'b.py'),
    }


def test_moved_constants_are_reported_and_a_dunder_is_not(repo):
    repo.write('a.py', "__all__ = ['LIMIT', 'TIMEOUT', 'keep']\nLIMIT = 3\nTIMEOUT: int = 5\n\n\n" + _defs('keep'))
    repo.commit('one')
    repo.write('a.py', _defs('keep'))
    repo.write('b.py', "__all__ = ['LIMIT', 'TIMEOUT']\nLIMIT = 3\nTIMEOUT: int = 5\n")
    landing = repo.commit('move the constants')

    assert set(landing_moves(repo.root, landing).symbols) == {
        MovedSymbol('a.py', 'LIMIT', 'b.py'),
        MovedSymbol('a.py', 'TIMEOUT', 'b.py'),
    }


def test_a_function_deleted_and_added_nowhere_is_not_reported(repo):
    repo.write('a.py', _defs('f', 'keep'))
    repo.commit('one')
    repo.write('a.py', _defs('keep'))
    landing = repo.commit('delete f')

    assert landing_moves(repo.root, landing).symbols == ()


def test_a_name_the_destination_already_defined_did_not_appear_there(repo):
    repo.write('a.py', _defs('f', 'keep'))
    repo.write('b.py', _defs('f'))
    repo.commit('one')
    repo.write('a.py', _defs('keep'))
    repo.write('b.py', _defs('f', 'other'))
    landing = repo.commit('drop the duplicate f')

    assert landing_moves(repo.root, landing).symbols == ()


def test_a_symbol_that_appeared_in_two_files_reports_both_destinations(repo):
    repo.write('a.py', _defs('f', 'keep'))
    repo.commit('one')
    repo.write('a.py', _defs('keep'))
    repo.write('b.py', _defs('f'))
    repo.write('c.py', _defs('f'))
    landing = repo.commit('copy f twice')

    moves = landing_moves(repo.root, landing)

    assert set(moves.symbols) == {MovedSymbol('a.py', 'f', 'b.py'), MovedSymbol('a.py', 'f', 'c.py')}
    assert moves.destinations('a.py') == {'b.py', 'c.py'}


def test_a_whole_file_rename_vacates_the_source_and_moves_every_symbol(repo):
    repo.write('a.py', _defs('f', 'g') + 'LIMIT = 3\n')
    repo.commit('one')
    repo.rename('a.py', 'c.py')
    landing = repo.commit('rename')

    moves = landing_moves(repo.root, landing)

    assert 'a.py' in moves.vacated
    assert dict(moves.renames) == {'a.py': 'c.py'}
    assert set(moves.symbols) == {
        MovedSymbol('a.py', 'f', 'c.py'),
        MovedSymbol('a.py', 'g', 'c.py'),
        MovedSymbol('a.py', 'LIMIT', 'c.py'),
    }
    assert moves.destinations('a.py') == {'c.py'}


def test_a_renamed_file_with_no_definitions_still_yields_the_rename(repo):
    repo.write('imports_only.py', 'import os\nimport sys\n\nprint(os.sep, sys.argv)\n')
    repo.commit('one')
    repo.rename('imports_only.py', 'renamed.py')
    landing = repo.commit('rename')

    moves = landing_moves(repo.root, landing)

    assert moves.symbols == ()
    assert dict(moves.renames) == {'imports_only.py': 'renamed.py'}
    assert moves.vacated == {'imports_only.py'}
    assert moves.destinations('imports_only.py') == {'renamed.py'}
    assert 'imports_only.py' in moves.sources


def test_an_unparseable_destination_contributes_no_symbols(repo):
    repo.write('a.py', _defs('f', 'keep'))
    repo.commit('one')
    repo.write('a.py', _defs('keep'))
    repo.write('b.py', _defs('f') + 'def broken(:\n')
    landing = repo.commit('move f into a file that does not parse')

    assert landing_moves(repo.root, landing).symbols == ()


def test_an_unparseable_source_contributes_no_symbols(repo):
    repo.write('a.py', _defs('f') + 'def broken(:\n')
    repo.write('keep.py', _defs('keep'))
    repo.commit('one')
    repo.delete('a.py')
    repo.write('b.py', _defs('f'))
    landing = repo.commit('replace the broken file')

    assert landing_moves(repo.root, landing).symbols == ()


def test_non_python_files_contribute_no_symbols(repo):
    repo.write('a.py', _defs('f', 'keep'))
    repo.write('notes.txt', _defs('g'))
    repo.commit('one')
    repo.write('a.py', _defs('keep'))
    repo.write('b.txt', _defs('f'))
    repo.delete('notes.txt')
    repo.write('c.py', _defs('g'))
    landing = repo.commit('move between a text file and python')

    moves = landing_moves(repo.root, landing)

    assert moves.symbols == ()
    assert 'notes.txt' not in moves.vacated


def test_a_root_commit_moves_nothing(repo):
    repo.write('a.py', _defs('f'))
    landing = repo.commit('root')

    moves = landing_moves(repo.root, landing)

    assert (moves.symbols, moves.vacated, dict(moves.renames)) == ((), frozenset(), {})


_TOP_LEVEL_SOURCE = '''\
import os
from typing import TYPE_CHECKING

LIMIT = 3
TIMEOUT: int = 5
__all__ = ['f']


def f():
    def nested():
        return os.sep
    return nested


async def g():
    return 1


class C:
    X = 1

    def m(self):
        return 1

    async def am(self):
        return 2

    class Inner:
        def deep(self):
            return 3


if TYPE_CHECKING:
    def hidden():
        return 4
'''


def test_top_level_symbols_are_defs_classes_their_methods_and_constants_only():
    assert top_level_symbols(_TOP_LEVEL_SOURCE) == {
        'LIMIT', 'TIMEOUT', 'f', 'g', 'C', 'C.m', 'C.am',
    }


@pytest.mark.skipif(sys.version_info < (3, 12), reason='the type statement is Python 3.12+')
def test_a_type_alias_statement_is_a_top_level_symbol():
    assert top_level_symbols('type Alias = int\n') == {'Alias'}


@pytest.mark.parametrize('source', ['def broken(:\n', 'x = 1\x00\n'])
def test_top_level_symbols_of_source_that_does_not_parse_is_empty(source):
    assert top_level_symbols(source) == frozenset()
