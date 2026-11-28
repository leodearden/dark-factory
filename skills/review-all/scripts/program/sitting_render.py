#!/usr/bin/env python3
"""Render one sitting round's document and its answer key from the sections and carried-over points.

Home-only: it reads the run home, the triage record, each section the wave's
scope asks for and the round's carried-over points when present, and never the
store (``sitting_check.py`` runs first and scans for shorthand). It refuses,
writing nothing, on any parse or correspondence problem
(``sitting_sections.read_section``). Otherwise it writes the round's
``sitting.md`` and ``answer-key.json``, the parts in the order deliberation.md
§The sitting document fixes, every count from one ``Counts`` value.
"""
from __future__ import annotations

import argparse
import collections
import enum
import json
import os
import re
import sys
import tempfile
import types
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import program_doc
import program_facts
import run_cli
import sitting_sections
import state
import triage
from sitting_sections import Question


class Exit(enum.IntEnum):
    WRITTEN = 0
    REFUSED = 1
    COULD_NOT_RUN = run_cli.COULD_NOT_RUN


_EXIT_MEANINGS: Mapping[Exit, str] = types.MappingProxyType({
    Exit.WRITTEN: 'the document and answer key written',
    Exit.REFUSED: 'refused, nothing written (one line per problem)',
    Exit.COULD_NOT_RUN: 'could not run (usage, run home, or triage record)',
})

CARRIED_PREFIX = 'P0'
KEY_SHAPE = r'[A-Za-z0-9._-]+-\d+'
"""Every key ``document_key`` mints: a stream id is one path segment, as its section's file name is."""
CARRIED_PART, PLANS_PART = 0, 1
HIGHER_STAKES = '[higher stakes]'
RECOMMENDED = 'RECOMMENDED'
CARRIED_HEADING = 'Part 0. Carried over'
PLANS_HEADING = 'Part 1. The questions by plan'
SHEET_HEADING = 'Answer sheet'


@dataclass(frozen=True)
class Item:
    """One keyed entry of the document: a plan's question or a carried-over point."""

    key: str
    part: int
    stream: str | None
    question: Question
    labels: tuple[str, ...]
    higher_stakes: bool
    answered: sitting_sections.Answered | None = None

    @property
    def heading(self) -> str:
        mark = f'  {HIGHER_STAKES}' if self.higher_stakes else ''
        return f'{self.key}. {self.question.title}{mark}'

    @property
    def prefilled(self) -> str:
        return self.question.recommended_letter if self.answered is None else self.answered.letter

    @property
    def marks(self) -> str:
        return HIGHER_STAKES if self.higher_stakes else ''


@dataclass(frozen=True)
class Plan:
    stream: str
    section: sitting_sections.Section
    draft: str
    items: tuple[Item, ...]

    @property
    def heading(self) -> str:
        return f'{self.section.plain_title} ({self.stream})'


@dataclass(frozen=True)
class Tally:
    items: int
    higher: int

    @classmethod
    def of(cls, items: Sequence[Item]) -> Tally:
        return cls(len(items), sum(item.higher_stakes for item in items))


@dataclass(frozen=True)
class Counts:
    """Every number the document states, computed once; each part reads its numbers from here."""

    plans: Mapping[str, Tally]
    carried: Tally

    @property
    def questions(self) -> int:
        return sum(tally.items for tally in self.plans.values())

    @property
    def higher(self) -> int:
        return self.carried.higher + sum(tally.higher for tally in self.plans.values())

    @property
    def total(self) -> int:
        return self.questions + self.carried.items


@dataclass(frozen=True)
class Document:
    wave: int
    round_: int
    date: str
    plans: tuple[Plan, ...]
    carried_summary: str | None
    carried: tuple[Item, ...]
    counts: Counts
    findings: int
    human_rulings: tuple[tuple[str, int], ...]
    left_out: tuple[state.Stream, ...]
    shared_terms: tuple[sitting_sections.Term, ...]
    stream_names: Mapping[str, str]

    @property
    def items(self) -> tuple[Item, ...]:
        return (*self.carried, *self.questions)

    @property
    def questions(self) -> tuple[Item, ...]:
        return tuple(item for plan in self.plans for item in plan.items)


class Refused(Exception):
    def __init__(self, problems: Sequence[Any]) -> None:
        self.problems = tuple(problems)
        super().__init__('; '.join(map(str, problems)))


def document_key(prefix: str, n: int) -> str:
    """The key of the *n*-th item under *prefix*, a stream id or ``CARRIED_PREFIX``."""
    key = f'{prefix}-{n}'
    if not re.fullmatch(KEY_SHAPE, key):
        raise Refused([f'stream id {prefix!r} makes the key {key!r}, which is not of the shape {KEY_SHAPE}'])
    return key


def _plan_items(stream: str, section: sitting_sections.Section, scope: triage.SittingScope) -> tuple[Item, ...]:
    sources = {question.ref.question: question for question in scope.human[stream]}
    return tuple(
        Item(key=document_key(stream, n), part=PLANS_PART, stream=stream, question=question,
             labels=sources[question.id].options, higher_stakes=sources[question.id].needs_human)
        for n, question in enumerate(section.questions, start=1)
    )


def _carried_items(carried: sitting_sections.CarriedPoints | None) -> tuple[Item, ...]:
    points = () if carried is None else carried.points
    return tuple(
        Item(key=document_key(CARRIED_PREFIX, n), part=CARRIED_PART, stream=None, question=point.question,
             labels=tuple(option.name for option in point.question.options),
             higher_stakes=point.higher_stakes, answered=point.answered)
        for n, point in enumerate(points, start=1)
    )


def _shared_terms(sections: Sequence[sitting_sections.Section]) -> tuple[sitting_sections.Term, ...]:
    """Each term two or more sections define, with the first definition, in first-defined order."""
    first: dict[str, sitting_sections.Term] = {}
    defining: collections.Counter[str] = collections.Counter()
    for section in sections:
        for term in {term.term.lower(): term for term in section.terms}.values():
            first.setdefault(term.term.lower(), term)
            defining[term.term.lower()] += 1
    return tuple(term for name, term in first.items() if defining[name] > 1)


def _human_rulings(rulings: Sequence[Mapping[str, Any]]) -> tuple[tuple[str, int], ...]:
    by_date = collections.Counter(r['date'] for r in rulings if r['ruled_by'] == state.RuledBy.HUMAN)
    return tuple(sorted(by_date.items()))


def _read(home: program_facts.HomeRead, scope: triage.SittingScope, files: state.SittingFiles) -> tuple[
    dict[str, sitting_sections.Section], sitting_sections.CarriedPoints | None,
]:
    """Each scope stream's section and the carried-over points; Refused on any problem with one."""
    if CARRIED_PREFIX in home.run.program.stream_ids:
        raise Refused([f'stream id {CARRIED_PREFIX} collides with the carried-over points\' key prefix'])
    reads = {
        stream: sitting_sections.read_section(files.section(stream), stream, asked)
        for stream, asked in scope.human.items()
    }
    carried = sitting_sections.read_carried(files.carried) if files.carried.exists() else None
    problems = [problem for read in (*reads.values(), *([carried] if carried else [])) for problem in read.problems]
    if problems:
        raise Refused(problems)
    if not reads and carried is None:
        raise Refused([f'wave {scope.wave} has no question for the human and no carried-over point'])
    sections = {stream: read.value for stream, read in reads.items() if read.value is not None}
    return sections, None if carried is None else carried.value


def model(home: program_facts.HomeRead, wave: int, round_: int) -> Document:
    """The document of *wave*'s sitting round *round_*, from the home alone."""
    scope = triage.read_scope(home, wave)
    run = home.run
    sections, carried = _read(home, scope, run.home.sitting(wave, round_))
    plans = tuple(
        Plan(stream, section, program_doc.draft_path(run, stream), _plan_items(stream, section, scope))
        for stream, section in sections.items()
    )
    carried_items = _carried_items(carried)
    return Document(
        wave=wave, round_=round_, date=state.date_of(state.now_utc()), plans=plans,
        carried_summary=None if carried is None else carried.summary, carried=carried_items,
        counts=Counts(types.MappingProxyType({plan.stream: Tally.of(plan.items) for plan in plans}),
                      Tally.of(carried_items)),
        findings=sum(len(view.keys) for view in run.views.values()),
        human_rulings=_human_rulings(home.rulings),
        left_out=tuple(stream for stream in run.program.streams if stream.id not in sections),
        shared_terms=_shared_terms(list(sections.values())),
        stream_names=types.MappingProxyType({stream.id: stream.name for stream in run.program.streams}),
    )


def anchor(heading: str) -> str:
    """GitHub's anchor for *heading*: lower case, only letters, digits, spaces, hyphens and underscores
    kept, each space a hyphen."""
    kept = ''.join(ch for ch in heading.lower() if ch in ' -_' or unicodedata.category(ch)[0] in 'LN')
    return kept.replace(' ', '-')


def _link(text: str, heading: str) -> str:
    return f'[{text}](#{anchor(heading)})'


def _cell(text: str) -> str:
    """*text* as one markdown table cell: on one line, its pipes escaped."""
    return ' '.join(text.split()).replace('|', r'\|')


def _row(*cells: str) -> str:
    return '| ' + ' | '.join(map(_cell, cells)) + ' |'


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [_row(*header), _row(*('---' for _ in header)), *(_row(*row) for row in rows)]


def _plural(count: int, noun: str) -> str:
    return f'{count} {noun}' if count == 1 else f'{count} {noun}s'


def _listed(texts: Sequence[str]) -> str:
    if len(texts) < 2:
        return ''.join(texts)
    return f'{", ".join(texts[:-1])} and {texts[-1]}'


def _title(doc: Document) -> list[str]:
    return [
        f'# Sitting for wave {doc.wave}, round {doc.round_}', '',
        f'Written for a reader who has not seen the plans, on {doc.date}. Every status in it was checked '
        'that day.',
    ]


def _rulings_sentence(doc: Document) -> str:
    if not doc.human_rulings:
        return 'No ruling of yours on this program is recorded yet.'
    dated = [f'{date} ({_plural(count, "ruling")})' for date, count in doc.human_rulings]
    return f'You ruled on it on {_listed(dated)}.'


def _what_this_is(doc: Document) -> list[str]:
    counts = doc.counts
    verb = 'is' if counts.higher == 1 else 'are'
    covered = _listed([doc.stream_names[plan.stream] for plan in doc.plans])
    return [
        '## What this is', '',
        f'The review found {_plural(doc.findings, "finding")}, which this program groups into '
        f'{_plural(len(doc.stream_names), "plan")}. {_rulings_sentence(doc)} This document covers '
        f'{_plural(len(doc.plans), "plan")}: {covered}.',
        '',
        f'This round asks you {_plural(counts.questions, "question")} and carries over '
        f'{_plural(counts.carried.items, "point")} from earlier rounds. {counts.higher} of the {counts.total} '
        f'{verb} marked higher stakes.',
    ]


def _words(doc: Document) -> list[str]:
    marks = [
        (HIGHER_STAKES, "The plan's author marked the question as needing your ruling, or the lead marked a "
                        'carried-over point so. These cost most to get wrong.'),
        (RECOMMENDED, 'The option the plan recommends. Only the lead changes it, and then the question says why.'),
    ]
    lines = ['## Words used throughout', '',
             *_table(('Term', 'Meaning'), [*marks, *((t.term, t.meaning) for t in doc.shared_terms)])]
    if doc.left_out:
        lines += ['', "Other plans of this program, which this round does not ask about:", '',
                  *(f'- {stream.name} ({stream.id})' for stream in doc.left_out)]
    return lines


def _how_to_answer(doc: Document) -> list[str]:
    key = (doc.questions or doc.carried)[0].key
    keys = f'Each question has a key, the plan and its place in it, such as `{key}`.'
    if doc.carried:
        keys += f' A point carried over from an earlier round has a key starting `{CARRIED_PREFIX}-`.'
    return [
        '## How to answer', '',
        f'{keys} Options are lettered A, B and so on, in the order the plan gives them. Reply with:', '',
        '- `accept all`, to take every recommendation;',
        f'- `accept all except {key}: B`, listing a key and a letter for each change;',
        f'- an addition or a question on any key, such as `{key}: B, plus …`, which opens a discussion of '
        'that point;',
        '- a request for a separate investigation.',
        '',
        f'A question you do not list is accepted as recommended. The {_link("answer sheet", SHEET_HEADING)} '
        'is at the end.',
    ]


def _contents(doc: Document) -> list[str]:
    rows = [(_link(CARRIED_HEADING, CARRIED_HEADING), str(doc.counts.carried.items),
             str(doc.counts.carried.higher))] if doc.carried else []
    rows += [(_link(plan.heading, plan.heading), str(doc.counts.plans[plan.stream].items),
              str(doc.counts.plans[plan.stream].higher)) for plan in doc.plans]
    return ['## Contents', '', *_table(('Part', 'Questions or points', 'Higher stakes'), rows)]


def _option_name(question: Question, letter: str) -> str:
    return question.options[sitting_sections.letters(len(question.options)).index(letter)].name


def _quick_rows(items: Sequence[Item]) -> list[str]:
    return _table(('Key', 'Question', 'Recommended', 'Marks'), [
        (_link(item.key, item.heading), item.question.title,
         f'{item.question.recommended_letter}. {item.question.recommended.name}', item.marks)
        for item in items
    ])


def _quick_view(doc: Document) -> list[str]:
    lines = ['## Quick view']
    if doc.carried:
        lines += ['', f'**{_link("Carried over", CARRIED_HEADING)}**', '', *_quick_rows(doc.carried)]
    for plan in doc.plans:
        lines += ['', f'**{_link(plan.heading, plan.heading)}**', '', *_quick_rows(plan.items)]
    return lines


def _option(question: Question, letter: str, option: sitting_sections.Option) -> list[str]:
    recommended = f' {RECOMMENDED}' if letter == question.recommended_letter else ''
    return [
        '', f'**Option {letter}: {option.name}**{recommended}', '',
        f'- What it means: {option.what_it_means}',
        f'- Effect on the issue: {option.effect_on_the_issue}',
        f'- Other consequences: {" ".join(option.other_consequences)}',
        f'- Cost and risk: {option.cost_and_risk}',
    ]


def _recommendation(question: Question) -> list[str]:
    block = ['', f'> **Recommendation: Option {question.recommended_letter} ({question.recommended.name}).** '
                 f'{question.why_recommended}']
    if question.recommendation_changed_by_lead is not None:
        block += ['>', "> The lead changed this recommendation from the plan's. "
                       f'{question.recommendation_changed_by_lead}']
    return block


def _optional(label: str, text: str | None) -> list[str]:
    return [] if text is None else ['', f'**{label}.** {text}']


def _answered(item: Item) -> list[str]:
    if item.answered is None:
        return []
    return ['', f'> **Already answered.** You replied: "{item.answered.reply}" The lead read it as: '
                f'{item.answered.read_as} The answer sheet is pre-filled with {item.answered.letter}.']


def _lead_lines(question: Question) -> list[str]:
    if not question.lead_lines:
        return []
    return ['', '**Decided by the lead under this question.**', '', *(f'- {line}' for line in question.lead_lines)]


def _question(item: Item) -> list[str]:
    question = item.question
    changed = ['', '> **Situation changed.** The live system moved since this question was drafted, in a way '
                   'that affects the answer. The text describes it as it stands now.'] if question.premise_changed else []
    options = zip(sitting_sections.letters(len(question.options)), question.options, strict=True)
    return [
        '', f'### {item.heading}', *changed, *_answered(item),
        '', f'**The issue.** {question.the_issue}',
        '', f'**Why it matters.** {question.why_it_matters}',
        *(line for letter, option in options for line in _option(question, letter, option)),
        *_recommendation(question),
        '', f'**If you disagree.** {question.if_you_disagree}',
        *_optional('A doubt worth knowing about', question.seat_note),
        *_optional('Invariant candidate', question.invariant_candidate),
        *_lead_lines(question),
        '', f'**Live status.** {question.status_check}',
        '', f'To answer: `{item.key}: {item.prefilled}`',
    ]


def _part_0(doc: Document) -> list[str]:
    if not doc.carried:
        return []
    return ['## ' + CARRIED_HEADING, '', doc.carried_summary or '',
            *(line for item in doc.carried for line in _question(item))]


def _plan(plan: Plan) -> list[str]:
    summary = plan.section.summary
    return [
        f'## {plan.heading}', '',
        f'- **What it works on.** {summary.what_it_works_on}',
        f'- **The problem today.** {summary.problem_today}',
        f'- **What it will change.** {summary.what_it_will_change}',
        f'- **What you already ruled.** {summary.what_the_human_already_ruled}',
        f'- **Size and risk.** {summary.size_and_risk}',
        f'- **The draft.** `{plan.draft}`',
        '', '**Names its questions use.**', '',
        *_table(('Term', 'Meaning'), [(term.term, term.meaning) for term in plan.section.terms]),
        *(line for item in plan.items for line in _question(item)),
    ]


def _part_1(doc: Document) -> list[str]:
    lines = ['## ' + PLANS_HEADING, '', 'One part per plan: what it is about, the names it uses, then its questions.']
    for plan in doc.plans:
        lines += ['', *_plan(plan)]
    return lines


def _sheet(doc: Document) -> list[str]:
    lines = [f'{item.key}: {item.prefilled}    # {item.question.title}' + (f'  {item.marks}' if item.marks else '')
             for item in doc.items]
    return ['## ' + SHEET_HEADING, '', '```', *lines, '```']


def render(doc: Document) -> str:
    parts = [_title(doc), _what_this_is(doc), _words(doc), _how_to_answer(doc), _contents(doc),
             _quick_view(doc), _part_0(doc), _part_1(doc), _sheet(doc)]
    return '\n\n'.join('\n'.join(part) for part in parts if part) + '\n'


def answer_key(doc: Document) -> dict[str, Any]:
    """Each key's part, stream, source id, option labels and the letter its sheet line is pre-filled
    with, which is what a reply that leaves the key unlisted accepts."""
    return {
        item.key: {
            'part': item.part, 'stream': item.stream, 'source_id': item.question.id,
            'recommended': item.prefilled,
            'options': dict(zip(sitting_sections.letters(len(item.labels)), item.labels, strict=True)),
        }
        for item in doc.items
    }


def _staged(path: Path, text: str) -> Path:
    handle, staged = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.')
    with os.fdopen(handle, 'w', encoding='utf-8') as out:
        out.write(text)
    os.chmod(staged, 0o644)
    return Path(staged)


def _write(files: Mapping[Path, str]) -> None:
    """Each file of *files* replaced atomically, only once every one is staged."""
    staged: list[tuple[Path, Path]] = []
    try:
        for path, text in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            staged.append((_staged(path, text), path))
        for temp, path in staged:
            os.replace(temp, path)
    finally:
        for temp, _ in staged:
            temp.unlink(missing_ok=True)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--wave', type=int, required=True, help='the wave whose sitting is rendered')
    parser.add_argument('--round', type=int, default=1, metavar='K', help='the sitting round (default 1)')


def _render(run: run_cli.Run, args: argparse.Namespace) -> Exit:
    home = program_facts.read_home(run.program.run_id)
    try:
        doc = model(home, args.wave, args.round)
    except Refused as refused:
        for problem in refused.problems:
            print(problem)
        print('sitting_render.py: refused, nothing written', file=sys.stderr)
        return Exit.REFUSED
    files = run.home.sitting(args.wave, args.round)
    _write({files.document: render(doc), files.answer_key: json.dumps(answer_key(doc), indent=2,
                                                                       ensure_ascii=False) + '\n'})
    print(f'wrote {files.document}')
    print(f'wrote {files.answer_key}')
    return Exit.WRITTEN


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli.main(__doc__, _EXIT_MEANINGS, _render, failure='cannot render', add_arguments=_add_arguments,
                        argv=argv)


if __name__ == '__main__':
    raise SystemExit(main())
