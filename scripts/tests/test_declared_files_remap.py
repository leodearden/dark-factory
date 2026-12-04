"""scripts/declared_files_remap.py: what one task's declared files become after a landing's moves."""

from __future__ import annotations

from collections.abc import Mapping

import pytest
from declared_files_remap import RemapOutcome, decide_remap, declared_files
from moved_symbols import LandingMoves, MovedSymbol

F_TO_B = MovedSymbol('a.py', 'f', 'b.py')
G_TO_B = MovedSymbol('a.py', 'g', 'b.py')

PARENT_SYMBOLS: Mapping[str, frozenset[str]] = {
    'a.py': frozenset({'f', 'g', 'h', 'load_rows', 'run', 'C', 'C.method'}),
    'x.py': frozenset({'x_only'}),
    'y.py': frozenset({'y_only'}),
}


def symbols_of(path: str) -> frozenset[str]:
    return PARENT_SYMBOLS.get(path, frozenset())


def _moves(
    *symbols: MovedSymbol, vacated: tuple[str, ...] = (), renames: Mapping[str, str] | None = None,
) -> LandingMoves:
    return LandingMoves('landing', 'parent', symbols, frozenset(vacated), renames or {})


F_AND_G_MOVED = _moves(F_TO_B, G_TO_B)


def test_every_cited_symbol_moved_replaces_the_file_in_place():
    decision = decide_remap(('x.py', 'a.py', 'y.py'), 'Change `a.py::f`.', F_AND_G_MOVED, symbols_of)

    assert decision.outcome is RemapOutcome.REPLACE
    assert decision.old_files == ('x.py', 'a.py', 'y.py')
    assert decision.new_files == ('x.py', 'b.py', 'y.py')
    assert decision.justification == (F_TO_B,)


def test_a_cited_symbol_that_stayed_keeps_the_file_and_adds_the_destination_after_it():
    decision = decide_remap(
        ('x.py', 'a.py', 'y.py'), 'Change `a.py::f` and `a.py::h`.', F_AND_G_MOVED, symbols_of,
    )

    assert decision.outcome is RemapOutcome.ADD
    assert decision.new_files == ('x.py', 'a.py', 'b.py', 'y.py')
    assert decision.justification == (F_TO_B,)


def test_a_task_citing_nothing_in_the_file_is_unchanged():
    declared = ('x.py', 'a.py', 'y.py')

    decision = decide_remap(declared, 'Tidy `x.py::x_only`.', F_AND_G_MOVED, symbols_of)

    assert decision.outcome is RemapOutcome.UNCHANGED
    assert decision.new_files == declared
    assert decision.justification == ()


LOAD_ROWS_MOVED = _moves(MovedSymbol('a.py', 'load_rows', 'b.py'), MovedSymbol('a.py', 'run', 'b.py'))


def test_a_bare_name_unique_to_the_file_among_the_declared_files_is_a_citation():
    decision = decide_remap(('a.py', 'x.py'), 'Make `load_rows` stream.', LOAD_ROWS_MOVED, symbols_of)

    assert decision.outcome is RemapOutcome.REPLACE
    assert decision.new_files == ('b.py', 'x.py')


def test_a_bare_name_another_declared_file_defines_is_not_a_citation():
    def with_y_defining_it(path: str) -> frozenset[str]:
        return symbols_of(path) | ({'load_rows'} if path == 'y.py' else set())

    decision = decide_remap(('a.py', 'y.py'), 'Make `load_rows` stream.', LOAD_ROWS_MOVED, with_y_defining_it)

    assert decision.outcome is RemapOutcome.UNCHANGED


def test_a_bare_lowercase_single_word_is_not_a_citation():
    decision = decide_remap(('a.py',), 'Make `run` faster.', LOAD_ROWS_MOVED, symbols_of)

    assert decision.outcome is RemapOutcome.UNCHANGED


def test_a_bare_name_inside_another_files_qualified_citation_is_not_a_citation():
    decision = decide_remap(('a.py', 'x.py'), 'See `x.py::load_rows`.', LOAD_ROWS_MOVED, symbols_of)

    assert decision.outcome is RemapOutcome.UNCHANGED


def test_a_dotted_citation_cites_its_class():
    c_moved = _moves(MovedSymbol('a.py', 'C', 'b.py'), MovedSymbol('a.py', 'C.method', 'b.py'))

    decision = decide_remap(('a.py',), 'Fix `a.py::C.method`.', c_moved, symbols_of)

    assert decision.outcome is RemapOutcome.REPLACE
    assert decision.new_files == ('b.py',)


def test_a_renamed_file_is_replaced_even_when_the_task_cites_nothing_in_it():
    renamed = _moves(
        MovedSymbol('a.py', 'f', 'c.py'), vacated=('a.py',), renames={'a.py': 'c.py'},
    )

    decision = decide_remap(('x.py', 'a.py'), 'Nothing specific.', renamed, symbols_of)

    assert decision.outcome is RemapOutcome.REPLACE
    assert decision.new_files == ('x.py', 'c.py')


SPLIT = _moves(
    MovedSymbol('a.py', 'f', 'b.py'), MovedSymbol('a.py', 'g', 'c.py'), vacated=('a.py',),
)


def test_a_split_file_is_replaced_by_the_destinations_of_the_cited_symbols():
    decision = decide_remap(('a.py',), 'Change `a.py::g`.', SPLIT, symbols_of)

    assert decision.outcome is RemapOutcome.REPLACE
    assert decision.new_files == ('c.py',)
    assert decision.justification == (MovedSymbol('a.py', 'g', 'c.py'),)


def test_a_split_file_citing_nothing_is_replaced_by_every_destination_in_sorted_order():
    decision = decide_remap(('a.py', 'x.py'), 'Nothing specific.', SPLIT, symbols_of)

    assert decision.outcome is RemapOutcome.REPLACE
    assert decision.new_files == ('b.py', 'c.py', 'x.py')


def test_a_deleted_file_with_no_destination_is_unchanged():
    deleted = _moves(vacated=('a.py',))

    decision = decide_remap(('a.py',), 'Change `a.py::f`.', deleted, symbols_of)

    assert decision.outcome is RemapOutcome.UNCHANGED


def test_files_that_already_hold_the_result_are_unchanged():
    decision = decide_remap(('a.py', 'b.py'), 'Change `a.py::f` and `a.py::h`.', F_AND_G_MOVED, symbols_of)

    assert decision.outcome is RemapOutcome.UNCHANGED
    assert decision.new_files == ('a.py', 'b.py')


def test_a_task_not_declaring_the_moved_from_file_is_unchanged():
    decision = decide_remap(('b.py',), 'Change `a.py::f`.', F_AND_G_MOVED, symbols_of)

    assert decision.outcome is RemapOutcome.UNCHANGED


def test_a_citation_of_a_longer_path_does_not_cite_the_shorter_one():
    decision = decide_remap(('a.py',), 'Change `other/a.py::f`.', F_AND_G_MOVED, symbols_of)

    assert decision.outcome is RemapOutcome.UNCHANGED


def test_two_moved_from_files_compose_and_a_replace_wins_the_outcome():
    moves = _moves(F_TO_B, MovedSymbol('x.py', 'x_only', 'z.py'))

    decision = decide_remap(
        ('a.py', 'x.py'), 'Change `a.py::f` and `x.py::x_only`, keep `a.py::h`.', moves, symbols_of,
    )

    assert decision.outcome is RemapOutcome.REPLACE
    assert decision.new_files == ('a.py', 'b.py', 'z.py')
    assert set(decision.justification) == {F_TO_B, MovedSymbol('x.py', 'x_only', 'z.py')}


@pytest.mark.parametrize(
    ('metadata', 'expected'),
    [
        ({'files': ['a.py', 'b.py']}, ('a.py', 'b.py')),
        ({'files': ['a.py', 3, None, 'b.py']}, ('a.py', 'b.py')),
        ({}, ()),
        ({'files': 'a.py'}, ()),
        ({'files': []}, ()),
        (None, ()),
        ('{"files": ["a.py"]}', ()),
    ],
)
def test_declared_files_reads_a_list_of_strings_under_files(metadata, expected):
    assert declared_files(metadata) == expected
