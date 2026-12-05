"""``sitting_check.py`` driven through its CLI over the seeded home, with the fixture triage recorded.

The fixture sections and ``carried.json`` are put at their sitting paths and
edited per case; the store is a fake one over a copy of ``fixture/store.json``,
whose program tasks carry the labels α to ζ.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from review_all_program_cli import RUN_ID
from review_all_program_fixture import FIXTURE_DIR, running_fake_store
from review_all_program_sitting_home import (
    UNREACHABLE_STORE,
    WAVE,
    SittingHome,
    sitting_home,
    state,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT = 'sitting_check.py'
PROBLEMS, COULD_NOT_RUN = 1, 2
SECTIONS = ('sections/S1.json', 'sections/S3.json')
PROSE_FIELD = 'questions[0].why_it_matters'
PROSE = 'Two owners would each change the contract'
RULING_MINTED = re.compile(r'^ruling (\S+) recorded', re.MULTILINE)

Data = dict[str, Any]


@pytest.fixture
def store_url(tmp_path: Path) -> Iterator[str]:
    copy = tmp_path / 'store.json'
    shutil.copyfile(FIXTURE_DIR / 'store.json', copy)
    with running_fake_store(store=copy) as running:
        yield running.url


def _triaged(home: SittingHome) -> SittingHome:
    recorded = home.run('triage.py', '--run', RUN_ID, home.put_triage_draft())
    assert recorded.returncode == 0, recorded.stdout + recorded.stderr
    return home


@pytest.fixture
def triaged(tmp_path: Path) -> SittingHome:
    """The seeded home with the fixture triage recorded, its scripts pointed at an unreachable store."""
    return _triaged(sitting_home(tmp_path))


@pytest.fixture
def seeded(triaged: SittingHome, store_url: str) -> SittingHome:
    """The triaged home with every fixture sitting file put, its scripts pointed at the fake store."""
    for name in (*SECTIONS, 'carried.json'):
        triaged.put(name)
    return triaged.with_store(store_url)


def _check(home: SittingHome, *args: str) -> subprocess.CompletedProcess[str]:
    return home.run(SCRIPT, '--run', RUN_ID, '--wave', str(WAVE), *args)


def _output(proc: subprocess.CompletedProcess[str]) -> str:
    return f'rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}'


def _ok_lines(proc: subprocess.CompletedProcess[str]) -> list[str]:
    return [line for line in proc.stdout.splitlines() if line.startswith('OK ')]


def _problems(proc: subprocess.CompletedProcess[str], path: Path) -> list[str]:
    return [line for line in proc.stdout.splitlines() if line.startswith(f'{path}: ')]


def _edit(path: Path, change: Callable[[Data], None]) -> Path:
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return path


def _s1(home: SittingHome) -> Path:
    return home.sitting.section('S1')


def _one_problem(home: SittingHome, path: Path, field: str) -> str:
    proc = _check(home)
    assert proc.returncode == PROBLEMS, _output(proc)
    problems = _problems(proc, path)
    assert len(problems) == 1, _output(proc)
    (problem,) = problems
    assert problem.startswith(f'{path}: {field}: '), _output(proc)
    return problem


def test_the_fixture_sitting_passes(seeded: SittingHome) -> None:
    proc = _check(seeded)

    assert proc.returncode == 0, _output(proc)
    sitting = seeded.sitting
    assert _ok_lines(proc) == [
        f'OK {sitting.section("S1")}', f'OK {sitting.section("S3")}', f'OK {sitting.carried}',
    ], _output(proc)
    assert re.search(r'^store read \S+$', proc.stdout, re.MULTILINE), _output(proc)


def _question(data: Data, index: int = 0) -> Data:
    return data['questions'][index]


def _drop_question(data: Data) -> None:
    del data['questions'][1]


def _extra_question(data: Data) -> None:
    data['questions'].append({**_question(data, 1), 'id': 'Q3'})


def _drop_option(data: Data) -> None:
    del _question(data)['options'][1]


def _swap_options(data: Data) -> None:
    _question(data)['options'].reverse()


def _set(field: str, value: Any) -> Callable[[Data], None]:
    return lambda data: _question(data).update({field: value})


DEFECTS = [
    pytest.param(_drop_question, 'questions', ('Q1, Q2', 'Q1'), id='missing-human-id'),
    pytest.param(_extra_question, 'questions', ('Q1, Q2', 'Q3'), id='extra-id'),
    pytest.param(_drop_option, 'questions[0].options', ('alpha owns C1', 'beta owns C1'), id='option-dropped'),
    pytest.param(_swap_options, 'questions[0].options', ('alpha owns C1', 'beta owns C1'), id='options-swapped'),
    pytest.param(_set('recommended_letter', 'B'), 'questions[0].recommended_letter', ('A', 'B'),
                 id='recommendation-changed'),
    pytest.param(_set('why_it_matters', ''), 'questions[0].why_it_matters', ("''",), id='empty-field'),
    pytest.param(_set('the_issue', 'Which module owns the contract.'), 'questions[0].the_issue',
                 ('The choice:', 'Which module owns the contract.'), id='issue-opening'),
    pytest.param(_set('colour', 'blue'), 'questions[0].colour', ('unknown key',), id='unknown-key'),
]


@pytest.mark.parametrize(('change', 'field', 'named'), DEFECTS)
def test_each_defect_is_one_problem_naming_its_field_and_values(
    seeded: SittingHome, change: Callable[[Data], None], field: str, named: tuple[str, ...],
) -> None:
    path = _edit(_s1(seeded), change)

    problem = _one_problem(seeded, path, field)

    for value in named:
        assert value in problem, problem


def _changed_by_lead(data: Data) -> None:
    _question(data).update({
        'recommended_letter': 'B',
        'recommendation_changed_by_lead': 'The beta plan now grows the new callers, so the lead moved it.',
    })


def test_a_changed_recommendation_passes_once_the_lead_says_why(seeded: SittingHome) -> None:
    _edit(_s1(seeded), _changed_by_lead)

    proc = _check(seeded)

    assert proc.returncode == 0, _output(proc)


def test_a_recommendation_naming_no_option_is_reported(seeded: SittingHome) -> None:
    seeded.amend_question('S1:Q1', recommendation='a third module owns C1')

    problem = _one_problem(seeded, _s1(seeded), 'questions[0].recommended_letter')

    assert 'a third module owns C1' in problem, problem


def test_a_recommendation_naming_no_option_passes_once_the_lead_says_why(seeded: SittingHome) -> None:
    seeded.amend_question('S1:Q1', recommendation='a third module owns C1')
    _edit(_s1(seeded), lambda data: _question(data).update({
        'recommendation_changed_by_lead': 'The source names no option, so the lead chose the first.',
    }))

    proc = _check(seeded)

    assert proc.returncode == 0, _output(proc)


NESTED_OPTIONS = ('alpha owns C1', 'alpha owns C1 and its shim')


def test_a_recommendation_starting_with_nested_options_names_the_longest(seeded: SittingHome) -> None:
    seeded.amend_question('S1:Q1', options=NESTED_OPTIONS,
                          recommendation=f'{NESTED_OPTIONS[1]}, because the shim reads C1')

    def nested(data: Data) -> None:
        for option, source in zip(_question(data)['options'], NESTED_OPTIONS, strict=True):
            option['source_option'] = source
        _question(data)['recommended_letter'] = 'B'

    _edit(_s1(seeded), nested)

    proc = _check(seeded)

    assert proc.returncode == 0, _output(proc)


def _mint_ruling(home: SittingHome) -> str:
    minted = home.run(
        'record.py', 'rule', '--run', RUN_ID, '--by', 'human', '--question', 'Who owns the contract?',
        '--ruling', 'Alpha owns it.', '--source', 'chat', '--option', 'alpha owns it', '--option', 'beta owns it',
        '--consequence', 'Beta reads the contract alpha publishes.',
    )
    assert minted.returncode == 0, _output(minted)
    match = RULING_MINTED.search(minted.stdout)
    assert match, _output(minted)
    return match.group(1)


def _in_prose(token: str) -> Callable[[Data], None]:
    return _set('why_it_matters', f'{PROSE}, as {token} says.')


FAMILY_TOKENS = [
    pytest.param('stream id', 'S2', id='stream-id'),
    pytest.param('task label', 'γ', id='task-label'),
    pytest.param('finding key', 'fk-0000000000a1', id='finding-key'),
    pytest.param('seam id', 'C1', id='seam-id'),
    pytest.param('seam id', 'C7', id='seam-id-prefix-form'),
    pytest.param('question id', 'Q2', id='question-id'),
]


@pytest.mark.parametrize(('family', 'token'), FAMILY_TOKENS)
def test_shorthand_in_prose_is_reported_with_its_family_token_and_field(
    seeded: SittingHome, family: str, token: str,
) -> None:
    path = _edit(_s1(seeded), _in_prose(token))

    problem = _one_problem(seeded, path, PROSE_FIELD)

    assert family in problem and repr(token) in problem, problem


def test_a_ruling_id_minted_in_the_home_is_reported_in_prose(seeded: SittingHome) -> None:
    ruling = _mint_ruling(seeded)
    path = _edit(_s1(seeded), _in_prose(ruling))

    problem = _one_problem(seeded, path, PROSE_FIELD)

    assert 'ruling id' in problem and repr(ruling) in problem, problem


@pytest.mark.parametrize('token', ['S2', 'γ', 'fk-0000000000a1', 'C1', 'C7', 'Q2'])
def test_shorthand_in_a_code_span_is_not_reported(seeded: SittingHome, token: str) -> None:
    _edit(_s1(seeded), _in_prose(f'`{token}`'))

    proc = _check(seeded)

    assert proc.returncode == 0, _output(proc)


def test_a_stream_id_in_parentheses_is_not_reported(seeded: SittingHome) -> None:
    _edit(_s1(seeded), _in_prose('the beta plan (S2)'))

    proc = _check(seeded)

    assert proc.returncode == 0, _output(proc)


def test_ids_in_the_id_and_source_option_fields_are_not_reported(seeded: SittingHome) -> None:
    """S1's ``id`` fields hold question ids and its ``source_option`` texts name the seam C1."""
    section = json.loads(_s1(seeded).read_text())
    assert any('C1' in option['source_option'] for option in _question(section)['options'])

    proc = _check(seeded)

    assert proc.returncode == 0, _output(proc)


def test_a_ruling_minted_after_the_first_check_is_reported_at_the_next(seeded: SittingHome) -> None:
    upcoming = state.next_ruling_id(state.read_rulings(seeded.home), state.RuledBy.HUMAN)
    path = _edit(_s1(seeded), _in_prose(upcoming))
    first = _check(seeded)
    assert first.returncode == 0, _output(first)

    assert _mint_ruling(seeded) == upcoming
    problem = _one_problem(seeded, path, PROSE_FIELD)

    assert repr(upcoming) in problem, problem


def test_a_missing_section_is_reported(triaged: SittingHome, store_url: str) -> None:
    triaged.put('sections/S1.json')
    home = triaged.with_store(store_url)

    problem = _one_problem(home, home.sitting.section('S3'), '<file>')

    assert 'Q1' in problem, problem


def test_a_section_for_a_stream_with_no_human_question_is_reported(seeded: SittingHome) -> None:
    stray = seeded.sitting.section('S2')
    shutil.copyfile(_s1(seeded), stray)
    _edit(stray, lambda data: data.update({'stream': 'S2'}))

    problem = _one_problem(seeded, stray, '<file>')

    assert 'S2' in problem, problem


def test_naming_one_stream_checks_only_that_stream(seeded: SittingHome) -> None:
    _edit(seeded.sitting.section('S3'), _set('why_it_matters', ''))
    _edit(seeded.sitting.carried, lambda data: data.update({'summary': ''}))
    shutil.copyfile(_s1(seeded), seeded.sitting.section('S2'))

    proc = _check(seeded, 'S1')

    assert proc.returncode == 0, _output(proc)
    assert _ok_lines(proc) == [f'OK {_s1(seeded)}'], _output(proc)


def _carried_point(change: Callable[[Data], None]) -> Callable[[Data], None]:
    return lambda data: change(data['points'][0])


@pytest.mark.parametrize(('change', 'field', 'named'), [
    pytest.param(_carried_point(lambda point: point.update({'title': ''})), 'points[0].title', ("''",),
                 id='empty-field'),
    pytest.param(_carried_point(lambda point: point.update({'why_it_matters': 'The beta plan S2 waits.'})),
                 'points[0].why_it_matters', ("'S2'",), id='shorthand'),
])
def test_carried_points_are_checked_for_anatomy_and_shorthand(
    seeded: SittingHome, change: Callable[[Data], None], field: str, named: tuple[str, ...],
) -> None:
    path = _edit(seeded.sitting.carried, change)

    problem = _one_problem(seeded, path, field)

    for value in named:
        assert value in problem, problem


def test_carried_points_are_not_checked_against_the_triage(seeded: SittingHome) -> None:
    """The fixture point's id ``W-1`` is no recorded question, and the point still passes."""
    carried = json.loads(seeded.sitting.carried.read_text())
    assert [point['id'] for point in carried['points']] == ['W-1']

    proc = _check(seeded)

    assert proc.returncode == 0, _output(proc)
    assert f'OK {seeded.sitting.carried}' in _ok_lines(proc), _output(proc)


def test_an_unreachable_store_cannot_run_and_names_it(triaged: SittingHome) -> None:
    for name in SECTIONS:
        triaged.put(name)

    proc = _check(triaged)

    assert proc.returncode == COULD_NOT_RUN, _output(proc)
    assert UNREACHABLE_STORE in proc.stderr, _output(proc)


MALFORMED_SECTIONS = [
    pytest.param('seams_extra', 'C9', 'seams_extra[1]', id='seam-entry-a-string'),
    pytest.param('seams_extra', {'owner': 'S1', 'consumers': ['S3']}, 'seams_extra[1]', id='seam-entry-no-seam'),
    pytest.param('invariants', {'n': 3, 'statement': 'x', 'owner': 'S1', 'inv_id': 11}, 'invariants[2]',
                 id='invariant-id-a-number'),
]


@pytest.mark.parametrize(('section', 'entry', 'named'), MALFORMED_SECTIONS)
def test_a_malformed_seam_or_invariant_entry_cannot_run_and_names_it(
    seeded: SittingHome, section: str, entry: Any, named: str,
) -> None:
    _edit(seeded.home.program_json, lambda data: data[section].append(entry))

    proc = _check(seeded)

    assert proc.returncode == COULD_NOT_RUN, _output(proc)
    assert named in proc.stderr and 'Traceback' not in proc.stderr, _output(proc)
