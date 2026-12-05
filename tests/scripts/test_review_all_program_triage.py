"""``triage.py`` driven through its CLI over a home seeded with S1's and S3's open questions.

The draft is a scratch copy of ``fixture/sitting/triage.json``, edited per case;
the home's record is read back from the path ``state.Home.triage`` names.
"""
from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from review_all_program_cli import RUN_ID
from review_all_program_sitting_home import SittingHome, sitting_home
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT = 'triage.py'
REFUSED, COULD_NOT_RUN = 1, 2
RECORDED_ORDER = [
    ('S1:Q1', 'human', None), ('S1:Q2', 'human', None), ('S1:Q3', 'lead', None),
    ('S3:Q1', 'human', None), ('S3:Q2', 'duplicate', 'S1:Q1'),
]
COUNTS = ('3 human', '1 lead', '1 duplicate')

Rows = list[dict[str, Any]]


@pytest.fixture
def seeded(tmp_path: Path) -> SittingHome:
    return sitting_home(tmp_path)


def _triage(home: SittingHome, *args: str | Path) -> subprocess.CompletedProcess[str]:
    return home.run(SCRIPT, '--run', RUN_ID, *args)


def _draft(home: SittingHome, change: Callable[[Rows], None] = lambda rows: None) -> Path:
    """The fixture draft, after *change* edited its rows in place."""
    path = home.put_triage_draft()
    data = json.loads(path.read_text())
    change(data['rows'])
    path.write_text(json.dumps(data, indent=2))
    return path


def _row(rows: Rows, ref: str) -> dict[str, Any]:
    (row,) = [row for row in rows if f'{row["stream"]}:{row["id"]}' == ref]
    return row


def _recorded(home: SittingHome) -> list[tuple[str, str, str | None]]:
    rows = json.loads(home.home.triage.read_text())['rows']
    return [(f'{row["stream"]}:{row["id"]}', row['class'], row['twin']) for row in rows]


def _recorded_ok(home: SittingHome, draft: Path) -> subprocess.CompletedProcess[str]:
    proc = _triage(home, draft)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc


def test_the_fixture_draft_is_recorded_in_recorded_question_order(seeded: SittingHome) -> None:
    proc = _recorded_ok(seeded, _draft(seeded))

    assert _recorded(seeded) == RECORDED_ORDER
    assert str(seeded.home.triage) in proc.stdout
    for count in COUNTS:
        assert count in proc.stdout, proc.stdout


def _set(ref: str, **fields: Any) -> Callable[[Rows], None]:
    return lambda rows: _row(rows, ref).update(fields)


def _add(**row: Any) -> Callable[[Rows], None]:
    return lambda rows: rows.append(row)


def _twice(ref: str) -> Callable[[Rows], None]:
    return lambda rows: rows.append(dict(_row(rows, ref)))


REFUSALS = {
    'unrecorded ref': (_add(stream='S1', id='Q9', **{'class': 'human'}, twin=None, ruling='', reason='r'),
                       'S1:Q9', 'S1:Q9'),
    'unknown class': (_set('S1:Q2', **{'class': 'maybe'}), 'S1:Q2', "'maybe'"),
    'empty reason': (_set('S1:Q2', reason=''), 'S1:Q2', 'reason'),
    'duplicate without twin': (_set('S3:Q2', twin=None), 'S3:Q2', 'twin'),
    'twin naming nothing recorded': (_set('S3:Q2', twin='S1:Q9'), 'S3:Q2', 'S1:Q9'),
    'twin naming itself': (_set('S3:Q2', twin='S3:Q2'), 'S3:Q2', 'S3:Q2'),
    'twin naming no ruling': (_set('S3:Q2', twin='D7'), 'S3:Q2', 'D7'),
    'human row with a twin': (_set('S1:Q2', twin='S1:Q1'), 'S1:Q2', 'S1:Q1'),
    'lead row without ruling': (_set('S1:Q3', ruling=''), 'S1:Q3', 'ruling'),
    'duplicate row without ruling': (_set('S3:Q2', ruling=' '), 'S3:Q2', 'ruling'),
    'two rows for one ref': (_twice('S1:Q1'), 'S1:Q1', 'S1:Q1'),
    'needs_human question classed lead': (_set('S1:Q1', **{'class': 'lead'}, ruling='alpha owns it'),
                                          'S1:Q1', 'needs_human'),
}


@pytest.mark.parametrize('case', REFUSALS, ids=list(REFUSALS))
def test_a_refused_draft_writes_nothing_and_names_the_row(seeded: SittingHome, case: str) -> None:
    change, ref, value = REFUSALS[case]
    _recorded_ok(seeded, _draft(seeded))
    before = seeded.home.triage.read_bytes()

    proc = _triage(seeded, _draft(seeded, change))

    assert proc.returncode == REFUSED, proc.stdout + proc.stderr
    named = [line for line in proc.stderr.splitlines() if ref in line and value in line]
    assert named, proc.stderr
    assert seeded.home.triage.read_bytes() == before


def test_a_refused_first_draft_leaves_no_record(seeded: SittingHome) -> None:
    proc = _triage(seeded, _draft(seeded, _set('S1:Q2', reason='')))

    assert proc.returncode == REFUSED, proc.stdout + proc.stderr
    assert not seeded.home.triage.exists()


def test_a_twin_naming_a_recorded_ruling_is_accepted(seeded: SittingHome) -> None:
    ruled = seeded.run('record.py', 'rule', '--run', RUN_ID, '--by', 'lead', '--question', 'who owns C1?',
                       '--ruling', 'alpha owns C1', '--source', 'triage test')
    assert ruled.returncode == 0, ruled.stdout + ruled.stderr
    (ruling_id,) = [json.loads(line)['id'] for line in seeded.home.rulings.read_text().splitlines()]

    _recorded_ok(seeded, _draft(seeded, _set('S3:Q2', twin=ruling_id)))

    assert _recorded(seeded)[-1] == ('S3:Q2', 'duplicate', ruling_id)


def test_check_reports_the_counts_and_writes_nothing(seeded: SittingHome) -> None:
    draft = _draft(seeded)
    before = seeded.env.snapshot()

    proc = _triage(seeded, '--check', draft)

    assert proc.returncode == 0, proc.stdout + proc.stderr
    for count in COUNTS:
        assert count in proc.stdout, proc.stdout
    assert seeded.env.snapshot() == before


def _only(ref: str, **fields: Any) -> Callable[[Rows], None]:
    """Narrow the draft to *ref*'s row, with *fields* changed."""
    def narrowed(rows: Rows) -> None:
        rows[:] = [{**_row(rows, ref), **fields}]
    return narrowed


S1_Q3_PROMOTED = _only('S1:Q3', **{'class': 'human'}, ruling='', reason='it changes behaviour')
PROMOTED_ORDER = [(ref, 'human' if ref == 'S1:Q3' else cls, twin) for ref, cls, twin in RECORDED_ORDER]


def test_a_second_draft_replaces_only_its_rows(seeded: SittingHome) -> None:
    _recorded_ok(seeded, _draft(seeded))

    _recorded_ok(seeded, _draft(seeded, S1_Q3_PROMOTED))

    assert _recorded(seeded) == PROMOTED_ORDER


def _sitting(home: SittingHome) -> subprocess.CompletedProcess[str]:
    return home.run('program_doc.py', '--run', RUN_ID, '--sitting', '1')


def _flipped(home: SittingHome) -> None:
    """The fixture draft recorded, then S1:Q3, classed lead there, re-recorded as needs_human."""
    _recorded_ok(home, _draft(home))
    home.amend_question('S1:Q3', needs_human=True)


def test_a_question_flipped_to_needs_human_stops_the_sitting_until_retriaged(seeded: SittingHome) -> None:
    _flipped(seeded)

    stopped = _sitting(seeded)

    assert stopped.returncode == COULD_NOT_RUN, stopped.stdout + stopped.stderr
    assert str(seeded.home.triage) in stopped.stderr and 'S1:Q3' in stopped.stderr, stopped.stderr

    _recorded_ok(seeded, _draft(seeded, S1_Q3_PROMOTED))

    assert _recorded(seeded) == PROMOTED_ORDER
    resumed = _sitting(seeded)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert any(line.startswith('S1:Q3 ') for line in resumed.stdout.splitlines()), resumed.stdout


def test_a_draft_that_leaves_the_broken_row_is_refused_naming_it(seeded: SittingHome) -> None:
    _flipped(seeded)
    before = seeded.home.triage.read_bytes()

    proc = _triage(seeded, _draft(seeded, _only('S1:Q2')))

    assert proc.returncode == REFUSED, proc.stdout + proc.stderr
    named = [line for line in proc.stderr.splitlines() if 'S1:Q3' in line and 'needs_human' in line]
    assert named, proc.stderr
    assert seeded.home.triage.read_bytes() == before


def test_check_previews_the_repair_and_writes_nothing(seeded: SittingHome) -> None:
    _flipped(seeded)
    before = seeded.env.snapshot()

    proc = _triage(seeded, '--check', _draft(seeded, S1_Q3_PROMOTED))

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert seeded.env.snapshot() == before


def test_a_hand_edited_breach_stops_every_reader(seeded: SittingHome) -> None:
    _recorded_ok(seeded, _draft(seeded))
    record = json.loads(seeded.home.triage.read_text())
    _row(record['rows'], 'S1:Q1').update({'class': 'lead', 'ruling': 'alpha owns it'})
    seeded.home.triage.write_text(json.dumps(record, indent=2))

    proc = _sitting(seeded)

    assert proc.returncode == COULD_NOT_RUN, proc.stdout + proc.stderr
    assert str(seeded.home.triage) in proc.stderr and 'S1:Q1' in proc.stderr, proc.stderr


NOT_A_ROWS_OBJECT = {'not JSON': 'rows: S1:Q1 human\n', 'rows not a list': json.dumps({'rows': {}})}


@pytest.mark.parametrize('text', NOT_A_ROWS_OBJECT.values(), ids=list(NOT_A_ROWS_OBJECT))
def test_a_record_that_is_not_a_rows_object_stops_triage(seeded: SittingHome, text: str) -> None:
    seeded.home.triage.write_text(text)

    proc = _triage(seeded, '--check', _draft(seeded))

    assert proc.returncode == COULD_NOT_RUN, proc.stdout + proc.stderr
    assert str(seeded.home.triage) in proc.stderr, proc.stderr
