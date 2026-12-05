"""The in-v2 inbox, the factory's hand-written stand-in and the portal's vendored writer output.

Every test runs over both directories: each line reads as an inbox line, B23's rejection
cases are derived by mutating copies of them, and a publisher pass reads them in order.
"""

import json
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from _git_repo import make_repo
from _in_dir import write_engagement
from _stores import EscalationQueueDir, RunsDb, TasksDb

from client_feed.contract import (
    INBOX_FILENAME,
    ContractViolation,
    DefectReported,
    FileRevealed,
    Quarantined,
    Restated,
    RevealRefused,
    RevealRequested,
    Source,
    parse_inbox_line,
    split_jsonl,
)
from client_feed.feed_io import CURSOR_FILENAME, Cursor, OutDir, read_feed_lines
from client_feed.inbox import read_inbox
from client_feed.policy import Policy
from client_feed.publisher import run_pass
from client_feed.validate import validate_out_dir

pytestmark = pytest.mark.medium

FIXTURES = Path(__file__).parent / 'fixtures'
PROJECT = 'demo-client'
T0 = datetime(2026, 10, 23, 9, 0, tzinfo=UTC)
NOW = datetime(2026, 10, 23, 10, 0, tzinfo=UTC)
LEDGER = ''.join(f'entry_{index} = {index}\n' for index in range(60))
RESTATED_LINE = 1
QUARANTINED_LINE = 2


def fixture_lines(directory: Path) -> tuple[str, ...]:
    return split_jsonl((directory / INBOX_FILENAME).read_text())


def mutated(directory: Path, index: int, mutate: Callable[[dict[str, Any]], object]) -> str:
    record = json.loads(fixture_lines(directory)[index])
    mutate(record)
    return json.dumps(record)


@pytest.fixture(
    params=[
        pytest.param(FIXTURES / 'in-v2-factory', id='factory'),
        pytest.param(FIXTURES / 'in-v2', id='portal'),
    ]
)
def in_v2(request: pytest.FixtureRequest) -> Path:
    return request.param


@pytest.fixture
def in_dir(tmp_path: Path, in_v2: Path) -> Path:
    copied = tmp_path / 'in'
    copied.mkdir()
    shutil.copyfile(in_v2 / INBOX_FILENAME, copied / INBOX_FILENAME)
    return copied


def test_every_fixture_line_is_a_valid_inbox_line(in_v2: Path) -> None:
    parsed = [parse_inbox_line(text, line_no=n) for n, text in enumerate(fixture_lines(in_v2), 1)]

    assert [type(line) for line in parsed] == [
        RevealRequested,
        DefectReported,
        DefectReported,
        RevealRequested,
    ]
    restated, quarantined = parsed[RESTATED_LINE], parsed[QUARANTINED_LINE]
    assert isinstance(restated, DefectReported) and isinstance(restated.outcome, Restated)
    assert isinstance(quarantined, DefectReported) and isinstance(quarantined.outcome, Quarantined)


@pytest.mark.parametrize(
    ('index', 'mutate', 'field'),
    [
        pytest.param(
            RESTATED_LINE, lambda r: r.update(text='raw client words'), 'text', id='raw-text'
        ),
        pytest.param(
            RESTATED_LINE, lambda r: r['outcome'].update(observed=''), 'observed', id='empty-observed'
        ),
        pytest.param(
            RESTATED_LINE,
            lambda r: r['outcome'].update(reasons=['not_restatable']),
            'reasons',
            id='restated-with-reasons',
        ),
        pytest.param(
            QUARANTINED_LINE,
            lambda r: r['outcome'].update(observed='o'),
            'observed',
            id='quarantined-with-observed',
        ),
        pytest.param(RESTATED_LINE, lambda r: r.pop('outcome'), 'outcome', id='no-outcome'),
        pytest.param(
            RESTATED_LINE, lambda r: r['outcome'].pop('kind'), 'outcome', id='outcome-without-kind'
        ),
        pytest.param(
            QUARANTINED_LINE,
            lambda r: r['outcome']['reasons'].append('made_up'),
            'reasons',
            id='unknown-reason',
        ),
        pytest.param(
            RESTATED_LINE,
            lambda r: r.update(criterion_id='C:12'),
            'criterion_id',
            id='colon-criterion-id',
        ),
    ],
)
def test_a_defect_line_off_the_contract_is_refused_naming_its_field(
    in_v2: Path, index: int, mutate: Callable[[dict[str, Any]], object], field: str
) -> None:
    with pytest.raises(ContractViolation) as caught:
        parse_inbox_line(mutated(in_v2, index, mutate), line_no=index + 1)

    assert field in caught.value.detail


def test_the_fixture_inbox_reads_as_requests_and_reports_in_order(in_dir: Path) -> None:
    read = read_inbox(in_dir, offset=0)

    assert [request.path for request in read.requests] == ['src/ledger.py', 'src/reports.py']
    assert [(report.block, report.report) for report in read.reports] == [(2, 1), (2, 2)]
    assert [line.seq for line in read.lines] == [1, 2, 3, 4]
    assert read.rejected == ()
    assert read.offset == (in_dir / INBOX_FILENAME).stat().st_size


def test_a_defect_line_carrying_raw_text_is_rejected_and_the_rest_are_read(
    in_v2: Path, in_dir: Path
) -> None:
    lines = list(fixture_lines(in_v2))
    lines[RESTATED_LINE] = mutated(in_v2, RESTATED_LINE, lambda r: r.update(text='raw client words'))
    inbox = in_dir / INBOX_FILENAME
    inbox.write_text(''.join(f'{line}\n' for line in lines))

    read = read_inbox(in_dir, offset=0)

    assert [rejected.offset for rejected in read.rejected] == [len(lines[0].encode()) + 1]
    assert [line.seq for line in read.lines] == [1, 3, 4]
    assert read.offset == inbox.stat().st_size


@pytest.fixture
def policy(tmp_path: Path, in_dir: Path) -> Policy:
    repo = make_repo(tmp_path / 'repo')
    repo.write('.gitignore', '.taskmaster/\ndata/\n')
    repo.write('src/ledger.py', LEDGER)
    repo.commit('c1', when=T0)
    TasksDb.create(repo.root)
    RunsDb.create(repo.root)
    EscalationQueueDir.create(repo.root)
    write_engagement(in_dir, project_id=PROJECT)
    out_dir = tmp_path / 'out'
    out_dir.mkdir()
    return Policy.model_validate(
        {
            'project_id': PROJECT,
            'project_root': str(repo.root),
            'out_dir': str(out_dir),
            'in_dir': str(in_dir),
            'visible_globs': ['src/**'],
            'reveal_proportion': 1.0,
        }
    )


def test_a_publisher_pass_answers_both_requests_and_counts_nothing_under_inbox(
    policy: Policy, in_dir: Path
) -> None:
    report = run_pass(policy, OutDir.open(policy.out_dir, project_id=PROJECT), now=NOW)

    assert [degradation.source for degradation in report.degraded] == [Source.FILER]
    answers = [
        (line.type, line.path)
        for line in read_feed_lines(policy.out_dir)
        if isinstance(line, FileRevealed | RevealRefused)
    ]
    assert answers == [('file_revealed', 'src/ledger.py'), ('reveal_refused', 'src/reports.py')]
    cursor = Cursor.model_validate_json((policy.out_dir / CURSOR_FILENAME).read_text())
    assert cursor.inbox_offset == (in_dir / INBOX_FILENAME).stat().st_size
    assert validate_out_dir(policy.out_dir, expected_project_id=PROJECT).ok


def test_a_pass_over_an_inbox_of_only_defect_reports_moves_the_offset_past_them(
    in_v2: Path, policy: Policy, in_dir: Path
) -> None:
    lines = fixture_lines(in_v2)
    inbox = in_dir / INBOX_FILENAME
    inbox.write_text(''.join(f'{lines[index]}\n' for index in (RESTATED_LINE, QUARANTINED_LINE)))

    report = run_pass(policy, OutDir.open(policy.out_dir, project_id=PROJECT), now=NOW)

    assert [degradation.source for degradation in report.degraded] == [Source.FILER]
    assert not any(
        isinstance(line, FileRevealed | RevealRefused) for line in read_feed_lines(policy.out_dir)
    )
    cursor = Cursor.model_validate_json((policy.out_dir / CURSOR_FILENAME).read_text())
    assert cursor.inbox_offset == inbox.stat().st_size
