"""``sitting_render.py`` driven through its CLI over the seeded home, with the fixture triage, sections
and carried-over points in place.

The home's store URL is unreachable, so every render that succeeds read the home
alone. The document and answer key are read back from the paths
``state.SittingFiles`` names; anchors are computed here under GitHub's rule.
"""
from __future__ import annotations

import json
import re
import subprocess
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from review_all_program_cli import RUN_ID
from review_all_program_sitting_home import WAVE, SittingHome, sitting_home
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT = 'sitting_render.py'
REFUSED = 1
SECTIONS = ('sections/S1.json', 'sections/S3.json')
HIGHER = '[higher stakes]'
DATE_LINE = 'Written for a reader'
PLAN_HEADINGS = ('One contract for the alpha module (S1)', 'Remove the gamma shim (S3)')
PARTS = ('What this is', 'Words used throughout', 'How to answer', 'Contents', 'Quick view',
         'Part 0. Carried over', 'Part 1. The questions by plan', *PLAN_HEADINGS, 'Answer sheet')
KEYS = ('P0-1', 'S1-1', 'S1-2', 'S3-1')
TITLES = {
    'P0-1': 'Should the fixture walk run on every merge?',
    'S1-1': 'Should alpha or beta own the contract both modules use?',
    'S1-2': 'Should the alpha shim stay until the beta consumers move?',
    'S3-1': 'When should the gamma shim be deleted?',
}
HIGHER_STAKES = {'S1-1', 'S1-2', 'S3-1'}
LEAD_TRIAGED_QUESTIONS = (
    'Name the new module new_name.py or renamed.py?',
    'Does alpha or beta own seam contract C1, which gamma reads?',
)
S1_Q2_LEAD_LINE = 'The lead ruled that the shim logs a warning on each import until it is deleted.'
INTRO_COUNTS = re.compile(
    r'asks you (\d+) questions? and carries over (\d+) points? from earlier rounds\. '
    r'(\d+) of the (\d+) (?:is|are) marked higher stakes',
)
LINK = re.compile(r'\]\(#([^)]+)\)')
SHEET_LINE = re.compile(r'^(\S+): ([A-Z])    # (.+?)((?:  \[[a-z ]+\])*)$')

Data = dict[str, Any]


@pytest.fixture
def placed(tmp_path: Path) -> SittingHome:
    """The seeded home, triaged, with both fixture sections put and no carried-over points."""
    home = sitting_home(tmp_path)
    recorded = home.run('triage.py', '--run', RUN_ID, home.put_triage_draft())
    assert recorded.returncode == 0, recorded.stdout + recorded.stderr
    for name in SECTIONS:
        home.put(name)
    return home


@pytest.fixture
def seeded(placed: SittingHome) -> SittingHome:
    """The placed home with the fixture's carried-over points too."""
    placed.put('carried.json')
    return placed


def _render(home: SittingHome) -> subprocess.CompletedProcess[str]:
    return home.run(SCRIPT, '--run', RUN_ID, '--wave', str(WAVE))


def _output(proc: subprocess.CompletedProcess[str]) -> str:
    return f'rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}'


def _rendered(home: SittingHome) -> str:
    proc = _render(home)
    assert proc.returncode == 0, _output(proc)
    return home.sitting.document.read_text()


def _answer_key(home: SittingHome) -> Data:
    return json.loads(home.sitting.answer_key.read_text())


def _edit(path: Path, change: Callable[[Data], None]) -> None:
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def _headings(doc: str, level: int) -> list[str]:
    prefix = '#' * level + ' '
    return [line[len(prefix):] for line in doc.splitlines() if line.startswith(prefix)]


def _body(doc: str, key: str) -> str:
    """The lines from *key*'s question heading up to the next heading."""
    lines = doc.splitlines()
    (start,) = [i for i, line in enumerate(lines) if line.startswith(f'### {key}. ')]
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith('#')), len(lines))
    return '\n'.join(lines[start:end])


def _section(doc: str, heading: str) -> list[str]:
    """The lines under the ``## <heading>`` heading, up to the next ``## `` heading."""
    lines = doc.splitlines()
    start = lines.index(f'## {heading}')
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith('## ')), len(lines))
    return lines[start + 1:end]


def _sheet(doc: str) -> list[str]:
    lines = _section(doc, 'Answer sheet')
    fences = [i for i, line in enumerate(lines) if line.startswith('```')]
    assert len(fences) == 2, lines
    return lines[fences[0] + 1:fences[1]]


def _table_rows(lines: list[str]) -> list[list[str]]:
    rows = [line for line in lines if line.startswith('|') and not re.match(r'^\|[\s:|-]+\|$', line)]
    return [[cell.strip() for cell in row.strip('|').split('|')] for row in rows[1:]] if rows else []


def _github_anchor(heading: str) -> str:
    kept = ''.join(ch for ch in heading.lower()
                   if ch in ' -_' or unicodedata.category(ch)[0] in 'LN')
    return kept.replace(' ', '-')


def _anchors(doc: str) -> set[str]:
    seen: dict[str, int] = {}
    anchors = set()
    for line in doc.splitlines():
        match = re.match(r'^#{1,6} (.+)$', line)
        if not match:
            continue
        base = _github_anchor(match.group(1).strip())
        count = seen.get(base, 0)
        anchors.add(base if count == 0 else f'{base}-{count}')
        seen[base] = count + 1
    return anchors


def test_a_render_writes_the_document_and_the_answer_key_and_names_both(seeded: SittingHome) -> None:
    proc = _render(seeded)

    assert proc.returncode == 0, _output(proc)
    sitting = seeded.sitting
    assert sitting.document.is_file() and sitting.answer_key.is_file()
    assert str(sitting.document) in proc.stdout and str(sitting.answer_key) in proc.stdout, _output(proc)


def test_the_parts_follow_the_deliberation_order(seeded: SittingHome) -> None:
    doc = _rendered(seeded)

    (title,) = _headings(doc, 1)
    assert 'wave 1' in title and 'round 1' in title, title
    assert doc.splitlines()[0] == f'# {title}'
    assert tuple(_headings(doc, 2)) == PARTS
    questions = _headings(doc, 3)
    assert [heading.partition('. ')[0] for heading in questions] == list(KEYS)
    for heading in questions:
        key = heading.partition('. ')[0]
        assert heading.startswith(f'{key}. {TITLES[key]}'), heading


def test_the_answer_key_maps_each_key_to_its_part_source_and_option_labels(seeded: SittingHome) -> None:
    _rendered(seeded)

    key = _answer_key(seeded)

    assert tuple(sorted(key)) == KEYS
    assert key['S1-1'] == {
        'part': 1, 'stream': 'S1', 'source_id': 'Q1', 'recommended': 'A',
        'options': {'A': 'alpha owns C1', 'B': 'beta owns C1'},
    }
    assert key['S3-1']['recommended'] == 'B' and key['S3-1']['source_id'] == 'Q1'
    assert key['P0-1'] == {
        'part': 0, 'stream': None, 'source_id': 'W-1', 'recommended': 'A',
        'options': {'A': 'Run it on every merge', 'B': 'Run it nightly'},
    }


def _ints(cells: list[str]) -> list[int]:
    return [int(cell) for cell in cells]


def test_the_counts_agree_in_every_part(seeded: SittingHome) -> None:
    doc = _rendered(seeded)

    intro = INTRO_COUNTS.search(' '.join(_section(doc, 'What this is')))
    assert intro, _section(doc, 'What this is')
    asked, carried, higher, total = map(int, intro.groups())
    assert (asked, carried, higher, total) == (3, 1, len(HIGHER_STAKES), 4)
    contents = _table_rows(_section(doc, 'Contents'))
    part_0 = [row for row in contents if 'Part 0' in row[0]]
    plans = [row for row in contents if 'Part 0' not in row[0]]
    assert [_ints(row[1:]) for row in part_0] == [[carried, 0]]
    assert sum(_ints(row[1:])[0] for row in plans) == asked
    assert sum(_ints(row[1:])[1] for row in contents) == higher
    quick = [row for row in _table_rows(_section(doc, 'Quick view')) if LINK.search(row[0])]
    assert len(quick) == total
    sheet = _sheet(doc)
    assert len(sheet) == total
    assert sum(line.count(HIGHER) for line in sheet) == higher


def test_the_answer_sheet_has_one_prefilled_line_per_key_and_nothing_else(seeded: SittingHome) -> None:
    doc = _rendered(seeded)

    parsed = [SHEET_LINE.match(line) for line in _sheet(doc)]
    assert all(parsed), _sheet(doc)
    lines = {match.group(1): match for match in parsed if match}
    assert tuple(sorted(lines)) == KEYS
    recommended = {key: entry['recommended'] for key, entry in _answer_key(seeded).items()}
    for key, match in lines.items():
        assert match.group(2) == recommended[key]
        assert match.group(3) == TITLES[key]
        assert (HIGHER in match.group(4)) == (key in HIGHER_STAKES), match.group(0)


def test_lead_questions_never_appear_and_lead_lines_sit_under_their_question(seeded: SittingHome) -> None:
    doc = _rendered(seeded)

    for text in LEAD_TRIAGED_QUESTIONS:
        assert text not in doc
    assert doc.count(S1_Q2_LEAD_LINE) == 1
    assert S1_Q2_LEAD_LINE in _body(doc, 'S1-2')


def test_every_link_resolves_to_a_heading(seeded: SittingHome) -> None:
    doc = _rendered(seeded)

    links = LINK.findall(doc)
    assert links
    assert set(links) <= _anchors(doc), sorted(set(links) - _anchors(doc))


def test_terms_in_two_sections_and_streams_left_out_are_in_the_words_part(seeded: SittingHome) -> None:
    words = '\n'.join(_section(_rendered(seeded), 'Words used throughout'))

    assert '| shim |' in words
    assert '| contract |' not in words and '| re-export |' not in words
    assert 'Beta consumers' in words


def test_a_changed_premise_and_a_seat_doubt_render_under_their_question(seeded: SittingHome) -> None:
    s3_1 = _body(_rendered(seeded), 'S3-1')

    assert '**Situation changed.**' in s3_1
    assert '**A doubt worth knowing about.**' in s3_1
    assert 'The task moving the importer started this week' in s3_1


def test_a_recommendation_the_lead_changed_says_so_with_its_reason(seeded: SittingHome) -> None:
    reason = 'The beta plan now grows the new callers.'
    _edit(seeded.sitting.section('S1'), lambda data: data['questions'][0].update({
        'recommended_letter': 'B', 'recommendation_changed_by_lead': reason,
    }))

    s1_1 = _body(_rendered(seeded), 'S1-1')

    assert 'The lead changed this recommendation' in s1_1 and reason in s1_1
    assert _answer_key(seeded)['S1-1']['recommended'] == 'B'


def test_each_recommendation_is_its_own_blockquote_after_a_blank_line(seeded: SittingHome) -> None:
    lines = _rendered(seeded).splitlines()

    blocks = [i for i, line in enumerate(lines) if line.startswith('> **Recommendation: Option ')]
    assert len(blocks) == len(KEYS)
    for i in blocks:
        assert lines[i - 1] == '', lines[i - 1:i + 1]


def test_with_no_carried_points_there_is_no_part_0(placed: SittingHome) -> None:
    doc = _rendered(placed)

    assert 'Part 0. Carried over' not in _headings(doc, 2)
    assert 'P0-' not in doc
    assert not any(key.startswith('P0-') for key in _answer_key(placed))


def test_an_answered_carried_point_quotes_the_reply_and_is_prefilled_with_its_letter(seeded: SittingHome) -> None:
    answered = {'reply': 'Nightly is enough for now.', 'read_as': 'Run the walk once a night.', 'letter': 'B'}
    _edit(seeded.sitting.carried, lambda data: data['points'][0].update({'answered': answered}))

    doc = _rendered(seeded)

    p0_1 = _body(doc, 'P0-1')
    assert answered['reply'] in p0_1 and answered['read_as'] in p0_1
    (line,) = [line for line in _sheet(doc) if line.startswith('P0-1: ')]
    assert line.startswith('P0-1: B ')


def _swap_options(data: Data) -> None:
    data['questions'][0]['options'].reverse()


def test_a_section_with_a_correspondence_problem_is_refused_and_nothing_written(seeded: SittingHome) -> None:
    _edit(seeded.sitting.section('S1'), _swap_options)

    proc = _render(seeded)

    assert proc.returncode == REFUSED, _output(proc)
    assert 'questions[0].options' in proc.stdout + proc.stderr, _output(proc)
    assert not seeded.sitting.document.exists() and not seeded.sitting.answer_key.exists()


def test_a_missing_section_is_refused_and_nothing_written(seeded: SittingHome) -> None:
    missing = seeded.sitting.section('S3')
    missing.unlink()

    proc = _render(seeded)

    assert proc.returncode == REFUSED, _output(proc)
    assert str(missing) in proc.stdout + proc.stderr, _output(proc)
    assert not seeded.sitting.document.exists() and not seeded.sitting.answer_key.exists()


def test_a_round_with_every_question_ruled_and_no_carried_point_is_refused(placed: SittingHome) -> None:
    ruled = placed.run('record.py', 'rule', '--run', RUN_ID, '--by', 'lead', '--question', 'The wave 1 sitting',
                       '--ruling', 'As recommended.', '--source', 'chat', '--answers', 'S1:Q1', 'S1:Q2', 'S3:Q1')
    assert ruled.returncode == 0, _output(ruled)
    placed.sitting.carried.write_text(json.dumps({'summary': 'Nothing is left over.', 'points': []}))

    proc = _render(placed)

    assert proc.returncode == REFUSED, _output(proc)
    assert 'no question for the human and no carried-over point' in proc.stdout, _output(proc)
    assert not placed.sitting.document.exists() and not placed.sitting.answer_key.exists()


def _undated(doc: str) -> list[str]:
    return [line for line in doc.splitlines() if not line.startswith(DATE_LINE)]


def test_two_renders_of_an_unchanged_home_differ_only_in_the_date_line(seeded: SittingHome) -> None:
    first, first_key = _rendered(seeded), seeded.sitting.answer_key.read_bytes()

    second = _rendered(seeded)

    assert sum(line.startswith(DATE_LINE) for line in first.splitlines()) == 1
    assert _undated(first) == _undated(second)
    assert seeded.sitting.answer_key.read_bytes() == first_key
