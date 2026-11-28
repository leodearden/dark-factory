#!/usr/bin/env python3
"""Record the triage of a /review-all run's open questions into its home, and say which go to the human.

The one home of the triage record (``state.Home.triage``), of the rule each of
its rows obeys, and of the sitting scope every sitting script reads: a wave's
pending questions classed human, or not triaged at all, go to the human; the
rest are the lead's to rule. The record with a draft merged in is checked before
it is written, and the record is checked on every read.
"""
from __future__ import annotations

import argparse
import collections
import enum
import json
import os
import sys
import tempfile
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import home_writer
import program_facts
import questions
import run_cli
import state


class Exit(enum.IntEnum):
    RECORDED = 0
    REFUSED = 1
    COULD_NOT_RUN = run_cli.COULD_NOT_RUN


_EXIT_MEANINGS: Mapping[Exit, str] = types.MappingProxyType({
    Exit.RECORDED: 'recorded (with --check: would record)',
    Exit.REFUSED: 'refused, nothing written',
    Exit.COULD_NOT_RUN: 'could not run (usage, run home, or a triage record that is not a rows object)',
})


class TriageClass(enum.StrEnum):
    """Who rules a question: the human, the lead, or nobody, since a twin already asks or settles it."""

    HUMAN = 'human'
    LEAD = 'lead'
    DUPLICATE = 'duplicate'


Twin = state.ItemRef | str | None
"""What a duplicate row names as settling it: another recorded question, or a ruling id."""


@dataclass(frozen=True)
class TriageRow:
    ref: state.ItemRef
    class_: TriageClass
    twin: Twin
    ruling: str
    reason: str


ROW_FIELDS = ('stream', 'id', 'class', 'twin', 'ruling', 'reason')
_TEXT_FIELDS = ('stream', 'id', 'class', 'ruling', 'reason')
_RULED_BY_LEAD = frozenset({TriageClass.LEAD, TriageClass.DUPLICATE})

Recorded = Mapping[state.ItemRef, questions.RecordedQuestion]


def _ref_of(raw: Any) -> state.ItemRef | None:
    if isinstance(raw, Mapping) and isinstance(raw.get('stream'), str) and isinstance(raw.get('id'), str):
        return state.ItemRef(raw['stream'], raw['id'])
    return None


def _where(raw: Any, index: int) -> str:
    ref = _ref_of(raw)
    return f'rows[{index}]' if ref is None else str(ref)


def _shape_violations(raw: Any, where: str) -> list[str]:
    if not isinstance(raw, Mapping):
        return [f'{where} is not an object: {raw!r}']
    faults = [f'{where}: {name} is missing' for name in ROW_FIELDS if name not in raw]
    faults += [f'{where}: {name} is not a field of a triage row' for name in sorted(set(raw) - set(ROW_FIELDS))]
    if faults:
        return faults
    faults = [f'{where}: {name} is not a string: {raw[name]!r}'
              for name in _TEXT_FIELDS if not isinstance(raw[name], str)]
    if raw['twin'] is not None and not isinstance(raw['twin'], str):
        faults.append(f'{where}: twin is neither a string nor null: {raw["twin"]!r}')
    return faults


def _twin_violations(ref: state.ItemRef, twin: str, recorded: Recorded, ruling_ids: frozenset[str]) -> list[str]:
    if ':' not in twin:
        return [] if twin in ruling_ids else [f'{ref}: twin {twin!r} is no ruling id of the home']
    try:
        other = state.ItemRef.parse(twin)
    except state.StateError:
        return [f'{ref}: twin {twin!r} is neither <stream>:<question id> nor a ruling id']
    if other == ref or other not in recorded:
        return [f'{ref}: twin {twin!r} is no other question the ledger records']
    return []


def _row_violations(
    raw: Mapping[str, Any], ref: state.ItemRef, recorded: Recorded, ruling_ids: frozenset[str],
) -> list[str]:
    question = recorded.get(ref)
    if question is None:
        return [f'{ref}: the ledger records no question {ref}']
    class_, twin = raw['class'], raw['twin']
    faults = []
    if class_ not in set(TriageClass):
        faults.append(f'{ref}: class {class_!r} is not one of {", ".join(TriageClass)}')
    if not raw['reason'].strip():
        faults.append(f'{ref}: reason {raw["reason"]!r} is empty; every row says why')
    if class_ == TriageClass.DUPLICATE:
        if twin is None:
            faults.append(f'{ref}: twin None: a duplicate names the question or ruling that settles it')
        else:
            faults += _twin_violations(ref, twin, recorded, ruling_ids)
    elif twin is not None:
        faults.append(f'{ref}: twin {twin!r} on a {class_} row; only a duplicate names a twin')
    if class_ in _RULED_BY_LEAD and not raw['ruling'].strip():
        faults.append(f'{ref}: ruling {raw["ruling"]!r} is empty; every {class_} point carries the '
                      "lead's drafted ruling")
    if class_ == TriageClass.LEAD and question.needs_human:
        faults.append(f"{ref}: class lead on a needs_human question; it stays the human's unless it is a "
                      'duplicate')
    return faults


def check_rows(rows: Sequence[Any], recorded: Recorded, rulings: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every fault of *rows* against the recorded questions and rulings, each naming its row and value."""
    ruling_ids = frozenset(ruling['id'] for ruling in rulings)
    seen: collections.Counter[state.ItemRef] = collections.Counter()
    violations: list[str] = []
    for index, raw in enumerate(rows):
        where = _where(raw, index)
        shape = _shape_violations(raw, where)
        if shape:
            violations += shape
            continue
        ref = state.ItemRef(raw['stream'], raw['id'])
        seen[ref] += 1
        violations += _row_violations(raw, ref, recorded, ruling_ids)
    violations += [f'{ref}: {count} rows; a question has one triage row' for ref, count in seen.items() if count > 1]
    return violations


def _twin(text: str | None) -> Twin:
    if text is None or ':' not in text:
        return text
    return state.ItemRef.parse(text)


def _row(raw: Mapping[str, Any]) -> TriageRow:
    return TriageRow(
        ref=state.ItemRef(raw['stream'], raw['id']), class_=TriageClass(raw['class']),
        twin=_twin(raw['twin']), ruling=raw['ruling'], reason=raw['reason'],
    )


def _entry(row: TriageRow) -> dict[str, Any]:
    return {
        'stream': row.ref.stream, 'id': row.ref.question, 'class': str(row.class_),
        'twin': None if row.twin is None else str(row.twin), 'ruling': row.ruling, 'reason': row.reason,
    }


def _rows_of(data: Any) -> Sequence[Any] | None:
    if isinstance(data, Mapping) and set(data) == {'rows'} and isinstance(data['rows'], list):
        return data['rows']
    return None


def _record_rows(home: state.Home) -> Sequence[Any]:
    """The raw rows of the home's triage record, unchecked; none when absent."""
    path = home.triage
    try:
        text = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return ()
    try:
        rows = _rows_of(json.loads(text))
    except ValueError as bad:
        raise state.StateError(f'{path} is not JSON: {bad}') from None
    if rows is None:
        raise state.StateError(f'{path} is not an object whose one key is a "rows" list')
    return rows


def read(home: state.Home, recorded: Recorded, rulings: Sequence[Mapping[str, Any]]) -> Mapping[state.ItemRef, TriageRow]:
    """The home's triage record by ref; empty when absent. A record in a refused shape is a StateError."""
    rows = _record_rows(home)
    violations = check_rows(rows, recorded, rulings)
    if violations:
        raise state.StateError(f'{home.triage}: ' + '; '.join(violations))
    return types.MappingProxyType({row.ref: row for row in map(_row, rows)})


class DraftRefused(state.StateError):
    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = tuple(violations)
        super().__init__('; '.join(violations))


def merged(snapshot: home_writer.Snapshot, home: state.Home, draft: Sequence[Any]) -> Mapping[state.ItemRef, TriageRow]:
    """The home's record with *draft*'s rows replacing theirs by ref, in recorded-question order."""
    recorded = questions.recorded_questions(snapshot.ledger)
    draft_refs = {_ref_of(raw) for raw in draft} - {None}
    kept = [raw for raw in _record_rows(home) if _ref_of(raw) not in draft_refs]
    candidates = [*kept, *draft]
    violations = check_rows(candidates, recorded, snapshot.rulings)
    if violations:
        raise DraftRefused(violations)
    rows = {row.ref: row for row in map(_row, candidates)}
    return types.MappingProxyType({ref: rows[ref] for ref in recorded if ref in rows})


def _write(home: state.Home, rows: Mapping[state.ItemRef, TriageRow]) -> None:
    data = {'rows': [_entry(row) for row in rows.values()]}
    handle, temp = tempfile.mkstemp(dir=home.root, prefix=f'.{home.triage.name}.')
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as out:
            out.write(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
        os.replace(temp, home.triage)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def record(home: state.Home, draft: Sequence[Any]) -> Mapping[state.ItemRef, TriageRow]:
    """Merge *draft* into the home's record and write it, checked and written under the home's write lock."""
    with home_writer.locked(home) as snapshot:
        rows = merged(snapshot, home, draft)
        _write(home, rows)
    return rows


def wave_streams(run: run_cli.Run, wave: int) -> frozenset[str]:
    waves = state.waves(run.views)
    streams = frozenset(stream for stream, number in waves.items() if number == wave)
    if not streams:
        known = ', '.join(map(str, sorted(set(waves.values()))))
        raise state.StateError(f'wave {wave} is no wave of {run.program.run_id}; its waves are {known}')
    return streams


@dataclass(frozen=True)
class SittingScope:
    """Who is asked what in one wave's sitting.

    ``human`` holds each stream's pending questions for the human, streams in
    program order and only those with one; ``untriaged`` the refs among them no
    row classes; ``for_lead`` the pending lead and duplicate rows.
    """

    wave: int
    human: Mapping[str, tuple[questions.RecordedQuestion, ...]]
    untriaged: frozenset[state.ItemRef]
    for_lead: tuple[TriageRow, ...]

    @property
    def human_questions(self) -> tuple[questions.RecordedQuestion, ...]:
        return tuple(question for streamed in self.human.values() for question in streamed)


def sitting_scope(
    home: program_facts.HomeRead, triage_rows: Mapping[state.ItemRef, TriageRow], wave: int,
) -> SittingScope:
    """The single decision of which of *wave*'s pending questions go to the human: when unsure, they do."""
    streams = wave_streams(home.run, wave)
    human: dict[str, list[questions.RecordedQuestion]] = {
        stream: [] for stream in home.run.program.stream_ids if stream in streams
    }
    untriaged: set[state.ItemRef] = set()
    for_lead: list[TriageRow] = []
    for question in program_facts.pending_questions(home):
        if question.ref.stream not in streams:
            continue
        row = triage_rows.get(question.ref)
        if row is None:
            untriaged.add(question.ref)
        if row is None or row.class_ is TriageClass.HUMAN:
            human[question.ref.stream].append(question)
        else:
            for_lead.append(row)
    return SittingScope(
        wave=wave,
        human=types.MappingProxyType({stream: tuple(qs) for stream, qs in human.items() if qs}),
        untriaged=frozenset(untriaged), for_lead=tuple(for_lead),
    )


def read_scope(home: program_facts.HomeRead, wave: int) -> SittingScope:
    """*wave*'s sitting scope over the home's triage record."""
    recorded = questions.recorded_questions(home.run.ledger)
    return sitting_scope(home, read(home.run.home, recorded, home.rulings), wave)


def _counts(rows: Mapping[state.ItemRef, TriageRow]) -> str:
    tally = collections.Counter(row.class_ for row in rows.values())
    return ', '.join(f'{tally[class_]} {class_}' for class_ in TriageClass)


def _draft_rows(path: Path) -> Sequence[Any]:
    try:
        rows = _rows_of(json.loads(path.read_text(encoding='utf-8')))
    except ValueError as bad:
        raise DraftRefused([f'{path} is not JSON: {bad}']) from None
    if rows is None:
        raise DraftRefused([f'{path} is not an object whose one key is a "rows" list'])
    return rows


def _triage(args: argparse.Namespace) -> Exit:
    home = state.run_home(args.run)
    draft = _draft_rows(args.draft)
    if args.check:
        rows = merged(home_writer.read(home), home, draft)
        print(f'would record {home.triage}: {_counts(rows)}')
    else:
        rows = record(home, draft)
        print(f'recorded {home.triage}: {_counts(rows)}')
    return Exit.RECORDED


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='triage.py', description=(__doc__ or '').partition('\n')[0],
        epilog='exit codes: ' + '; '.join(f'{int(c)} {says}' for c, says in _EXIT_MEANINGS.items()),
    )
    parser.add_argument('--run', required=True, help='the run id whose home records the triage')
    parser.add_argument('--check', action='store_true', help='report what recording would do; write nothing')
    parser.add_argument('draft', type=Path, metavar='FILE',
                        help='a draft {"rows": [{stream, id, class, twin, ruling, reason}]}; its rows '
                             'replace the record\'s rows for the same questions')
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _triage(args)
    except DraftRefused as refused:
        for violation in refused.violations:
            print(f'refused: {violation}', file=sys.stderr)
        print('nothing written', file=sys.stderr)
        return Exit.REFUSED
    except (state.StateError, OSError) as failed:
        print(f'triage.py: cannot triage: {failed}', file=sys.stderr)
        return Exit.COULD_NOT_RUN


if __name__ == '__main__':
    raise SystemExit(main())
