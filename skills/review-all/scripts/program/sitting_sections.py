"""The shape of a sitting's writer-seat section and of its carried-over points: one spec, parsed at the boundary.

A writer seat writes one section per plan (``state.SittingFiles.section``); the
lead writes the round's carried-over points (``state.SittingFiles.carried``).
Both are parsed here into frozen values, and the brief's template is generated
from the same spec. Option letters are positional and never written: a section
option carries ``source_option``, the recorded option's text, instead. The one
home, too, of how a section must correspond to the questions it explains, and
of which of its fields are prose.
"""
from __future__ import annotations

import enum
import json
import string
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Generic, TypeVar

import questions

CHOICE_OPENING = 'The choice:'
LEAD_CHANGE_FIELD = 'recommendation_changed_by_lead'
"""The one question field only the lead writes: why it changed the source's recommendation."""
PLACEHOLDER = '<…>'
WHOLE_FILE = '<file>'
"""The field path of a problem with the file as a whole."""


@dataclass(frozen=True)
class Problem:
    """One fault of a sitting file, at a field path such as ``questions[1].options[0].name``."""

    file: str
    field: str
    what: str

    def __str__(self) -> str:
        return f'{self.file}: {self.field}: {self.what}'


@dataclass(frozen=True)
class Option:
    name: str
    what_it_means: str
    effect_on_the_issue: str
    other_consequences: tuple[str, ...]
    cost_and_risk: str
    source_option: str | None = None


@dataclass(frozen=True)
class Question:
    id: str
    title: str
    the_issue: str
    why_it_matters: str
    status_check: str
    premise_changed: bool
    options: tuple[Option, ...]
    recommended_letter: str
    why_recommended: str
    if_you_disagree: str
    recommendation_changed_by_lead: str | None = None
    seat_note: str | None = None
    lead_lines: tuple[str, ...] = ()
    invariant_candidate: str | None = None

    @property
    def recommended(self) -> Option:
        return self.options[letters(len(self.options)).index(self.recommended_letter)]


@dataclass(frozen=True)
class Summary:
    what_it_works_on: str
    problem_today: str
    what_it_will_change: str
    what_the_human_already_ruled: str
    size_and_risk: str


@dataclass(frozen=True)
class Term:
    term: str
    meaning: str


@dataclass(frozen=True)
class Section:
    stream: str
    plain_title: str
    summary: Summary
    terms: tuple[Term, ...]
    questions: tuple[Question, ...]


@dataclass(frozen=True)
class Answered:
    """A carried point already answered elsewhere: the reply quoted, how it was read, and its letter."""

    reply: str
    read_as: str
    letter: str


@dataclass(frozen=True)
class CarriedPoint:
    question: Question
    higher_stakes: bool
    answered: Answered | None = None


@dataclass(frozen=True)
class CarriedPoints:
    summary: str
    points: tuple[CarriedPoint, ...]


def letters(count: int) -> tuple[str, ...]:
    """The option letters of *count* options, in order: ``A``, ``B``, …"""
    if count > len(string.ascii_uppercase):
        raise ValueError(f'{count} options: a question letters at most {len(string.ascii_uppercase)}')
    return tuple(string.ascii_uppercase[:count])


class _Kind(enum.Enum):
    TEXT = 'a non-empty string'
    BOOL = 'true or false'
    TEXTS = 'a list of non-empty strings'
    RECORD = 'an object'
    RECORDS = 'a list of objects'


@dataclass(frozen=True)
class _Field:
    name: str
    kind: _Kind
    required: bool = True
    record: _Record | None = None
    prose: bool = True


@dataclass(frozen=True)
class _Record:
    fields: tuple[_Field, ...]
    build: Callable[[dict[str, Any]], Any]


def _texts(*names: str, required: bool = True) -> tuple[_Field, ...]:
    return tuple(_Field(name, _Kind.TEXT, required) for name in names)


def _codes(*names: str) -> tuple[_Field, ...]:
    """Required text fields that name something rather than explain it: ids, letters, quoted source text."""
    return tuple(_Field(name, _Kind.TEXT, prose=False) for name in names)


def _records(name: str, record: _Record) -> _Field:
    return _Field(name, _Kind.RECORDS, record=record)


def _nested(field: _Field) -> _Record:
    assert field.record is not None, f'{field.name} is a {field.kind.name} field with no record spec'
    return field.record


def _option_record(*, sourced: bool) -> _Record:
    return _Record((
        *(_codes('source_option') if sourced else ()),
        *_texts('name', 'what_it_means', 'effect_on_the_issue'),
        _Field('other_consequences', _Kind.TEXTS),
        *_texts('cost_and_risk'),
    ), lambda parsed: Option(**parsed))


def _question_fields(option: _Record) -> tuple[_Field, ...]:
    return (
        *_codes('id'),
        *_texts('title', 'the_issue', 'why_it_matters', 'status_check'),
        _Field('premise_changed', _Kind.BOOL),
        _records('options', option),
        *_codes('recommended_letter'),
        *_texts('why_recommended', 'if_you_disagree'),
        *_texts(LEAD_CHANGE_FIELD, 'seat_note', required=False),
        _Field('lead_lines', _Kind.TEXTS, required=False),
        *_texts('invariant_candidate', required=False),
    )


_QUESTION = _Record(_question_fields(_option_record(sourced=True)), lambda parsed: Question(**parsed))
_SECTION = _Record((
    *_codes('stream'),
    *_texts('plain_title'),
    _Field('summary', _Kind.RECORD, record=_Record(
        _texts(*(field.name for field in fields(Summary))), lambda parsed: Summary(**parsed),
    )),
    _records('terms', _Record(_texts('term', 'meaning'), lambda parsed: Term(**parsed))),
    _records('questions', _QUESTION),
), lambda parsed: Section(**parsed))

_POINT_ONLY = ('higher_stakes', 'answered')


def _carried_point(parsed: dict[str, Any]) -> CarriedPoint:
    question = Question(**{name: value for name, value in parsed.items() if name not in _POINT_ONLY})
    return CarriedPoint(question, parsed['higher_stakes'], parsed.get('answered'))


_CARRIED = _Record((
    *_texts('summary'),
    _records('points', _Record((
        *_question_fields(_option_record(sourced=False)),
        _Field('higher_stakes', _Kind.BOOL),
        _Field('answered', _Kind.RECORD, required=False, record=_Record(
            (*_codes('reply'), *_texts('read_as'), *_codes('letter')), lambda parsed: Answered(**parsed),
        )),
    ), _carried_point)),
), lambda parsed: CarriedPoints(**parsed))

OPTIONAL_QUESTION_FIELDS = tuple(field.name for field in _QUESTION.fields if not field.required)
"""The question fields a seat writes only when they apply, in the order the spec lists them."""


def _at(where: str, name: str) -> str:
    return f'{where}.{name}' if where else name


class _Bad:
    """A field that failed to parse; its problems are already recorded."""


_BAD = _Bad()


class _Parser:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.problems: list[Problem] = []

    def fault(self, field: str, what: str) -> _Bad:
        self.problems.append(Problem(str(self.path), field or WHOLE_FILE, what))
        return _BAD

    def expected(self, field: str, kind: _Kind, found: str) -> _Bad:
        return self.fault(field, f'expected {kind.value}, found {found}')

    def record(self, spec: _Record, value: Any, where: str) -> Any:
        if not isinstance(value, Mapping):
            return self.expected(where, _Kind.RECORD, repr(value))
        known = [field.name for field in spec.fields]
        unknown = sorted(set(value) - set(known))
        for name in unknown:
            self.fault(_at(where, name), f'unknown key; the keys are {", ".join(known)}')
        failed = bool(unknown)
        parsed: dict[str, Any] = {}
        for field in spec.fields:
            at = _at(where, field.name)
            if field.name in value:
                parsed[field.name] = self.value(field, value[field.name], at)
                failed = failed or parsed[field.name] is _BAD
            elif field.required:
                self.expected(at, field.kind, 'nothing')
                failed = True
        return _BAD if failed else spec.build(parsed)

    def text(self, value: Any, where: str) -> Any:
        if not isinstance(value, str) or not value.strip():
            return self.expected(where, _Kind.TEXT, repr(value))
        return value

    def value(self, field: _Field, value: Any, where: str) -> Any:
        if field.kind is _Kind.TEXT:
            return self.text(value, where)
        if field.kind is _Kind.BOOL:
            return value if isinstance(value, bool) else self.expected(where, field.kind, repr(value))
        if field.kind is _Kind.RECORD:
            return self.record(_nested(field), value, where)
        if not isinstance(value, list):
            return self.expected(where, field.kind, repr(value))
        if field.kind is _Kind.TEXTS:
            items = [self.text(item, f'{where}[{i}]') for i, item in enumerate(value)]
        else:
            items = [self.record(_nested(field), item, f'{where}[{i}]') for i, item in enumerate(value)]
        return _BAD if any(item is _BAD for item in items) else tuple(items)


def _letter_problems(path: Path, question: Question, where: str, answered: Answered | None) -> list[Problem]:
    known = letters(len(question.options))
    named = [('recommended_letter', question.recommended_letter)]
    if answered is not None:
        named.append(('answered.letter', answered.letter))
    return [
        Problem(str(path), f'{where}.{name}', f'expected one of {", ".join(known)}, found {letter!r}')
        for name, letter in named if letter not in known
    ]


def parse_section(data: Any, path: Path) -> tuple[list[Problem], Section | None]:
    """A writer seat's section, or every problem that keeps it from being one."""
    parser = _Parser(path)
    section = parser.record(_SECTION, data, '')
    if isinstance(section, _Bad):
        return parser.problems, None
    problems = [
        problem for i, question in enumerate(section.questions)
        for problem in _letter_problems(path, question, f'questions[{i}]', None)
    ]
    return problems, None if problems else section


def parse_carried(data: Any, path: Path) -> tuple[list[Problem], CarriedPoints | None]:
    """The round's carried-over points, or every problem that keeps them from being read."""
    parser = _Parser(path)
    carried = parser.record(_CARRIED, data, '')
    if isinstance(carried, _Bad):
        return parser.problems, None
    problems = [
        problem for i, point in enumerate(carried.points)
        for problem in _letter_problems(path, point.question, f'points[{i}]', point.answered)
    ]
    return problems, None if problems else carried


def source_recommended_index(question: questions.RecordedQuestion) -> int | None:
    """The recorded option the recommendation names: the one equal to it, else the longest one it starts
    with, when no other is as long."""
    options, recommendation = question.options, question.recommendation
    if recommendation in options:
        return options.index(recommendation)
    starting = [i for i, option in enumerate(options) if recommendation.startswith(option)]
    if not starting:
        return None
    longest = max(len(options[i]) for i in starting)
    tied = [i for i in starting if len(options[i]) == longest]
    return tied[0] if len(tied) == 1 else None


def _skeleton(spec: _Record) -> dict[str, Any]:
    """Every required field of *spec* with a placeholder value."""
    shapes: dict[_Kind, Callable[[_Field], Any]] = {
        _Kind.TEXT: lambda field: PLACEHOLDER,
        _Kind.BOOL: lambda field: False,
        _Kind.TEXTS: lambda field: [PLACEHOLDER],
        _Kind.RECORD: lambda field: _skeleton(_nested(field)),
        _Kind.RECORDS: lambda field: [_skeleton(_nested(field))],
    }
    return {field.name: shapes[field.kind](field) for field in spec.fields if field.required}


def _question_template(question: questions.RecordedQuestion) -> dict[str, Any]:
    option_skeleton = _skeleton(_option_record(sourced=True))
    recommended = source_recommended_index(question)
    return {
        **_skeleton(_QUESTION),
        'id': question.ref.question,
        'the_issue': f'{CHOICE_OPENING} {PLACEHOLDER}',
        'options': [{**option_skeleton, 'source_option': option} for option in question.options],
        'recommended_letter': PLACEHOLDER if recommended is None else letters(len(question.options))[recommended],
    }


def template(stream: str, asked: Sequence[questions.RecordedQuestion]) -> dict[str, Any]:
    """The skeleton of *stream*'s section: its question ids, source options and recommended letters filled in."""
    return {
        **_skeleton(_SECTION),
        'stream': stream,
        'questions': [_question_template(question) for question in asked],
    }


def _prose(spec: _Record, value: Mapping[str, Any], where: str) -> Iterator[tuple[str, str]]:
    for field in spec.fields:
        if field.name not in value or not field.prose:
            continue
        at, item = _at(where, field.name), value[field.name]
        if field.kind is _Kind.TEXT:
            yield at, item
        elif field.kind is _Kind.TEXTS:
            yield from ((f'{at}[{i}]', text) for i, text in enumerate(item))
        elif field.kind is _Kind.RECORD:
            yield from _prose(_nested(field), item, at)
        elif field.kind is _Kind.RECORDS:
            for i, record in enumerate(item):
                yield from _prose(_nested(field), record, f'{at}[{i}]')


def _quoted(texts: Sequence[str]) -> str:
    return ', '.join(map(repr, texts)) or 'none'


def _opening_problems(path: Path, where: str, question: Question) -> list[Problem]:
    if question.the_issue.startswith(CHOICE_OPENING):
        return []
    return [Problem(str(path), f'{where}.the_issue',
                    f'expected it to open {CHOICE_OPENING!r}, found {question.the_issue[:60]!r}')]


def _recommendation_problem(
    path: Path, where: str, question: Question, source: questions.RecordedQuestion,
) -> list[Problem]:
    if question.recommendation_changed_by_lead is not None:
        return []
    index = source_recommended_index(source)
    field = f'{where}.recommended_letter'
    only_lead = f'only the lead changes it, under {LEAD_CHANGE_FIELD}'
    if index is None:
        return [Problem(str(path), field, f"the source's recommendation {source.recommendation!r} is no "
                                          f'option and starts no single option; {only_lead}')]
    expected = letters(len(source.options))[index]
    if question.recommended_letter == expected:
        return []
    return [Problem(str(path), field, f"expected {expected}, the source's recommendation "
                                      f'{source.recommendation!r}, found {question.recommended_letter}; {only_lead}')]


def _question_problems(
    path: Path, where: str, question: Question, source: questions.RecordedQuestion,
) -> list[Problem]:
    written = tuple(option.source_option or '' for option in question.options)
    if written != source.options:
        return [Problem(str(path), f'{where}.options',
                        f'expected the source options {_quoted(source.options)} in that order, '
                        f'found {_quoted(written)}')]
    return _recommendation_problem(path, where, question, source)


def correspondence_problems(
    path: Path, stream: str, section: Section, asked: Sequence[questions.RecordedQuestion],
) -> list[Problem]:
    """Every way *section* fails to explain exactly the questions *asked* of the human for *stream*.

    The ids are the asked ids in order; each option quotes its source option in
    order; the recommended letter is the source's unless the lead changed it;
    and every issue opens with ``The choice:``.
    """
    problems: list[Problem] = []
    if section.stream != stream:
        problems.append(Problem(str(path), 'stream', f'expected {stream}, found {section.stream}'))
    expected = tuple(question.ref.question for question in asked)
    found = tuple(question.id for question in section.questions)
    if found != expected:
        problems.append(Problem(str(path), 'questions',
                                f'expected the ids {", ".join(expected)} the triage gives the human, '
                                f'found {", ".join(found) or "none"}'))
    sources = {question.ref.question: question for question in asked}
    for i, question in enumerate(section.questions):
        where = f'questions[{i}]'
        if question.id in sources:
            problems += _question_problems(path, where, question, sources[question.id])
        problems += _opening_problems(path, where, question)
    return problems


def carried_problems(path: Path, carried: CarriedPoints) -> list[Problem]:
    """Every carried-over point whose issue does not open with ``The choice:``; points answer to no triage."""
    return [
        problem for i, point in enumerate(carried.points)
        for problem in _opening_problems(path, f'points[{i}]', point.question)
    ]


_Value = TypeVar('_Value')


@dataclass(frozen=True)
class Read(Generic[_Value]):
    """A sitting file read at the boundary.

    ``value`` is set once the file's shape holds, even when ``problems`` then
    lists a correspondence fault; ``prose`` is each prose field as (field path,
    text). Ids, letters, ``source_option`` and an answered point's quoted reply
    are not prose.
    """

    problems: tuple[Problem, ...]
    value: _Value | None = None
    prose: tuple[tuple[str, str], ...] = ()


def _json(path: Path) -> tuple[Problem | None, Any]:
    try:
        return None, json.loads(path.read_text(encoding='utf-8'))
    except ValueError as bad:
        return Problem(str(path), WHOLE_FILE, f'not JSON: {bad}'), None


def read_section(path: Path, stream: str, asked: Sequence[questions.RecordedQuestion]) -> Read[Section]:
    """*stream*'s section at *path*, parsed and checked against the questions *asked* of the human."""
    if not path.exists():
        ids = ', '.join(question.ref.question for question in asked)
        return Read((Problem(str(path), WHOLE_FILE, f'missing; the triage gives the human {stream} {ids}'),))
    unreadable, data = _json(path)
    if unreadable is not None:
        return Read((unreadable,))
    problems, section = parse_section(data, path)
    if section is None:
        return Read(tuple(problems))
    return Read(tuple(correspondence_problems(path, stream, section, asked)), section,
                tuple(_prose(_SECTION, data, '')))


def read_carried(path: Path) -> Read[CarriedPoints]:
    """The round's carried-over points at *path*, parsed and checked; they answer to no triage."""
    unreadable, data = _json(path)
    if unreadable is not None:
        return Read((unreadable,))
    problems, carried = parse_carried(data, path)
    if carried is None:
        return Read(tuple(problems))
    return Read(tuple(carried_problems(path, carried)), carried, tuple(_prose(_CARRIED, data, '')))
