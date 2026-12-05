"""``sitting_answers.py`` driven through its CLI over a home whose wave 1 sitting is rendered.

The home is the seeded one, triaged, with the fixture sections and carried-over
points rendered by ``sitting_render.py``; the reply is ``fixture/sitting/reply.md``
or a scratch file written per case. The reader's one JSON object is read from
stdout.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from review_all_program_cli import RUN_ID
from review_all_program_sitting_home import SITTING_FIXTURE, WAVE, SittingHome, sitting_home
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT = 'sitting_answers.py'
UNREADABLE, COULD_NOT_RUN = 1, 2
KEYS = ['P0-1', 'S1-1', 'S1-2', 'S3-1']
RECOMMENDED = {'P0-1': 'A', 'S1-1': 'A', 'S1-2': 'B', 'S3-1': 'B'}
ITEMS = {'P0-1': None, 'S1-1': 'S1:Q1', 'S1-2': 'S1:Q2', 'S3-1': 'S3:Q1'}

Answers = dict[str, Any]


def _triaged_home(tmp_path: Path) -> SittingHome:
    home = sitting_home(tmp_path)
    recorded = home.run('triage.py', '--run', RUN_ID, home.put_triage_draft())
    assert recorded.returncode == 0, recorded.stdout + recorded.stderr
    return home


@pytest.fixture
def rendered(tmp_path: Path) -> SittingHome:
    home = _triaged_home(tmp_path)
    for name in ('sections/S1.json', 'sections/S3.json', 'carried.json'):
        home.put(name)
    proc = home.run('sitting_render.py', '--run', RUN_ID, '--wave', str(WAVE))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return home


def _output(proc: subprocess.CompletedProcess[str]) -> str:
    return f'rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}'


def _read(home: SittingHome, reply: Path) -> subprocess.CompletedProcess[str]:
    return home.run(SCRIPT, '--run', RUN_ID, '--wave', str(WAVE), reply)


def _reply(home: SittingHome, text: str) -> Path:
    path = home.scratch / 'reply.md'
    path.write_text(text)
    return path


def _answers(home: SittingHome, reply: Path, code: int = 0) -> Answers:
    proc = _read(home, reply)
    assert proc.returncode == code, _output(proc)
    return json.loads(proc.stdout)


def _fixture_reply(home: SittingHome) -> Path:
    path = home.scratch / 'fixture-reply.md'
    shutil.copyfile(SITTING_FIXTURE / 'reply.md', path)
    return path


def _keys(entries: list[dict[str, Any]]) -> list[str]:
    return [entry['key'] for entry in entries]


def _accepted(*keys: str) -> list[dict[str, Any]]:
    return [{'key': key, 'item': ITEMS[key], 'letter': RECOMMENDED[key]} for key in keys]


def test_the_fixture_reply_is_read_key_by_key(rendered: SittingHome) -> None:
    answers = _answers(rendered, _fixture_reply(rendered))

    assert answers['accepted_by_silence'] == _accepted('S1-1')
    assert answers['accepted'] == _accepted('S1-2', 'P0-1')
    assert answers['changed'] == [
        {'key': 'S3-1', 'item': 'S3:Q1', 'from': 'B', 'to': 'C', 'label': 'keep it as a re-export'},
    ]
    assert answers['additions'] == [
        {'key': 'S3-1', 'item': 'S3:Q1', 'text': 'plus keep a note in the changelog for the last importer'},
    ]
    assert answers['free_text'] == [
        {'key': None, 'item': None, 'text': 'Please also look again at how the gamma shim is tested.'},
    ]
    assert answers['problems'] == []


def test_accept_all_accepts_every_key_as_recommended(rendered: SittingHome) -> None:
    answers = _answers(rendered, _reply(rendered, 'accept all\n'))

    assert answers['accepted'] == _accepted(*KEYS)
    assert answers['accepted_by_silence'] == [] and answers['changed'] == []


def test_accept_all_except_changes_only_the_keys_it_lists(rendered: SittingHome) -> None:
    answers = _answers(rendered, _reply(rendered, 'accept all except S1-2: A\n'))

    assert answers['changed'] == [
        {'key': 'S1-2', 'item': 'S1:Q2', 'from': 'B', 'to': 'A', 'label': 'retire now'},
    ]
    assert answers['accepted'] == _accepted('P0-1', 'S1-1', 'S3-1')
    assert answers['accepted_by_silence'] == []


def test_accept_all_takes_punctuation_before_except(rendered: SittingHome) -> None:
    answers = _answers(rendered, _reply(rendered, 'accept all, except S1-2: A\n'))

    assert answers['changed'] == [
        {'key': 'S1-2', 'item': 'S1:Q2', 'from': 'B', 'to': 'A', 'label': 'retire now'},
    ]
    assert 'S1-2' not in _keys(answers['accepted_by_silence']) + _keys(answers['accepted'])
    assert answers['free_text'] == []


def test_prose_naming_a_key_mid_line_is_free_text_on_that_key(rendered: SittingHome) -> None:
    text = "On S1-2 I'd rather retire now, and S3-1 needs a word too"
    answers = _answers(rendered, _reply(rendered, f'{text}\n'))

    assert answers['free_text'] == [
        {'key': 'S1-2', 'item': 'S1:Q2', 'text': text},
        {'key': 'S3-1', 'item': 'S3:Q1', 'text': text},
    ]
    assert _keys(answers['accepted_by_silence']) == ['P0-1', 'S1-1']


def test_accept_all_leaves_out_a_key_prose_names(rendered: SittingHome) -> None:
    answers = _answers(rendered, _reply(rendered, "accept all\nOn S1-2 I'd rather retire now\n"))

    assert answers['accepted'] == _accepted('P0-1', 'S1-1', 'S3-1')
    assert answers['accepted_by_silence'] == []


def test_an_addition_naming_another_key_is_free_text_on_that_key(rendered: SittingHome) -> None:
    answers = _answers(rendered, _reply(rendered, 'S1-1: A, but S1-2 depends on this\n'))

    assert answers['free_text'] == [
        {'key': 'S1-2', 'item': 'S1:Q2', 'text': 'S1-1: A, but S1-2 depends on this'},
    ]
    assert 'S1-2' not in _keys(answers['accepted_by_silence'])


def test_a_known_key_without_a_valid_letter_is_free_text_on_that_key(rendered: SittingHome) -> None:
    answers = _answers(rendered, _reply(rendered, 'S1-1: why not let both modules read one file?\n'))

    assert answers['free_text'] == [
        {'key': 'S1-1', 'item': 'S1:Q1', 'text': 'S1-1: why not let both modules read one file?'},
    ]
    assert 'S1-1' not in _keys(answers['accepted_by_silence'])
    assert 'S1-1' not in _keys(answers['accepted']) + _keys(answers['changed'])


def test_a_heading_naming_a_stream_is_free_text_not_a_key(rendered: SittingHome) -> None:
    answers = _answers(rendered, _reply(rendered, '## S1\n'))

    assert answers['free_text'] == [{'key': None, 'item': None, 'text': '## S1'}]
    assert _keys(answers['accepted_by_silence']) == KEYS


@pytest.mark.parametrize('line', ['s1-1: b', 'S1-1: b', 's1-1 B'], ids=['both-lower', 'letter-lower', 'key-lower'])
def test_a_key_and_letter_are_read_in_either_case(rendered: SittingHome, line: str) -> None:
    answers = _answers(rendered, _reply(rendered, f'{line}\n'))

    assert [(entry['key'], entry['to']) for entry in answers['changed']] == [('S1-1', 'B')]
    assert 'S1-1' not in _keys(answers['accepted_by_silence'])
    assert answers['free_text'] == []


def test_prose_naming_a_lower_case_key_is_free_text_on_that_key(rendered: SittingHome) -> None:
    text = "On s1-2 I'd rather retire now"
    answers = _answers(rendered, _reply(rendered, f'{text}\n'))

    assert answers['free_text'] == [{'key': 'S1-2', 'item': 'S1:Q2', 'text': text}]
    assert 'S1-2' not in _keys(answers['accepted_by_silence'])


@pytest.mark.parametrize(('text', 'named'), [
    ('_S1-1_ needs thought', ['S1-1']),
    ('S1-1_ is odd', ['S1-1']),
    ('S1-1.S1-2 need thought', ['S1-1', 'S1-2']),
], ids=['underscore-emphasis', 'trailing-underscore', 'dot-joined'])
def test_a_key_flanked_by_punctuation_is_free_text_on_that_key(
    rendered: SittingHome, text: str, named: list[str],
) -> None:
    answers = _answers(rendered, _reply(rendered, f'{text}\n'))

    assert answers['free_text'] == [{'key': key, 'item': ITEMS[key], 'text': text} for key in named]
    assert not set(named) & set(_keys(answers['accepted_by_silence']))


def test_a_letter_that_opens_a_word_is_free_text_not_an_answer(rendered: SittingHome) -> None:
    text = 'S1-1: b.c. the beta consumers decide this'
    answers = _answers(rendered, _reply(rendered, f'{text}\n'))

    assert answers['changed'] == []
    assert answers['free_text'] == [{'key': 'S1-1', 'item': 'S1:Q1', 'text': text}]


SEGMENT_KEY = 'S_2-x-1'
"""A key of a stream id that holds ``_`` and ``-``, both of which a stream id may carry."""


def test_a_key_of_a_stream_id_with_an_underscore_or_hyphen_is_read(tmp_path: Path) -> None:
    home = _triaged_home(tmp_path)
    home.sitting.answer_key.parent.mkdir(parents=True, exist_ok=True)
    home.sitting.answer_key.write_text(json.dumps({
        SEGMENT_KEY: {'part': 1, 'stream': 'S_2-x', 'source_id': 'Q1', 'recommended': 'A',
                      'options': {'A': 'keep it', 'B': 'drop it'}},
    }))
    prose = f'And {SEGMENT_KEY} needs a word'

    answers = _answers(home, _reply(home, f'{SEGMENT_KEY}: B\n{prose}\n'))

    assert [(entry['key'], entry['to']) for entry in answers['changed']] == [(SEGMENT_KEY, 'B')]
    assert answers['free_text'] == [{'key': SEGMENT_KEY, 'item': 'S_2-x:Q1', 'text': prose}]


@pytest.mark.parametrize('line', ['S9-1: A', 'S1-1: E'], ids=['unknown-key', 'not-an-option'])
def test_an_unknown_key_or_letter_is_refused_naming_the_line(rendered: SittingHome, line: str) -> None:
    answers = _answers(rendered, _reply(rendered, f'S1-2: A\n{line}\n'), code=UNREADABLE)

    assert [problem['line'] for problem in answers['problems']] == [2]
    assert [problem['text'] for problem in answers['problems']] == [line]
    assert answers['changed'] == [] and answers['accepted'] == []


def test_a_wave_with_no_rendered_answer_key_cannot_run_and_names_the_path(tmp_path: Path) -> None:
    home = _triaged_home(tmp_path)

    proc = _read(home, _fixture_reply(home))

    assert proc.returncode == COULD_NOT_RUN, _output(proc)
    assert str(home.sitting.answer_key) in proc.stderr, _output(proc)


def test_the_reader_writes_nothing_in_the_home(rendered: SittingHome) -> None:
    before = rendered.env.snapshot()

    _answers(rendered, _fixture_reply(rendered))

    assert rendered.env.snapshot() == before
