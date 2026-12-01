#!/usr/bin/env python3
"""Read the human's reply to one sitting round against its answer key, line by line.

Read-only. Each reply line is classified once: a fence or a blank line is
ignored; ``accept all``, optionally ``except <key>: <letter>, …``, accepts every
key the reply does not otherwise name; ``<key>[:] <letter>`` answers one key,
its ``#`` comment dropped, or with an addition after a ``,`` or ``.`` and a
space; any other line is free text. A line is free text on every known key it
names other than the one it answers, matched as the answer key spells it between
any two non-alphanumerics, and a key so named is neither accepted by silence nor
by ``accept all``. An answered key is a full document key of
``sitting_render.KEY_SHAPE``, and keys and letters are read in either case, so
nothing the human wrote is dropped. Prints one JSON object. Every key entry carries its ``item``
(``<stream>:<source id>``, null for a carried-over point), the form
``record.py rule --answers`` takes.
"""
from __future__ import annotations

import argparse
import enum
import json
import re
import sys
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_cli
import sitting_render
import state


class Exit(enum.IntEnum):
    READ = 0
    UNREADABLE = 1
    COULD_NOT_RUN = run_cli.COULD_NOT_RUN


_EXIT_MEANINGS: Mapping[Exit, str] = types.MappingProxyType({
    Exit.READ: 'the reply read',
    Exit.UNREADABLE: 'the reply names an unknown key or a letter that is no option of its key; nothing is '
                     'classified',
    Exit.COULD_NOT_RUN: 'could not run (usage, run home, answer key, or reply file)',
})

_KEY = rf'(?P<key>{sitting_render.KEY_SHAPE})'
_LETTER = r'(?::\s*|\s+)(?P<letter>[A-Za-z])'
FENCE = re.compile(r'^(```|~~~)')
ACCEPT_ALL = re.compile(r'^accept all(?:[,.;:]?\s+except\s+(?P<tail>.+))?$', re.IGNORECASE)
EXCEPTION = re.compile(rf'^{_KEY}{_LETTER}$')
KEY_LETTER = re.compile(rf'^{_KEY}{_LETTER}(?P<rest>\s*(?:#.*|[,.](?:\s.*)?)?)$')
CLASSES = ('accepted_by_silence', 'accepted', 'changed', 'additions', 'free_text')
"""The output's lists, in order; ``problems`` follows them."""


@dataclass(frozen=True)
class KeyEntry:
    """One document key as the answer key records it."""

    key: str
    stream: str | None
    source_id: str
    recommended: str
    options: Mapping[str, str]

    @property
    def item(self) -> str | None:
        return None if self.stream is None else str(state.ItemRef(self.stream, self.source_id))

    def entry(self, **fields: Any) -> dict[str, Any]:
        return {'key': self.key, 'item': self.item, **fields}


def _entry(key: str, raw: Any, path: Path) -> KeyEntry:
    fields = ('part', 'stream', 'source_id', 'recommended', 'options')
    shaped = (
        isinstance(raw, Mapping) and set(raw) == set(fields)
        and (raw['stream'] is None or isinstance(raw['stream'], str)) and isinstance(raw['source_id'], str)
        and isinstance(raw['options'], Mapping) and raw['recommended'] in raw['options']
    )
    if not shaped:
        raise state.StateError(f'{path}: {key} is no answer-key entry {{{", ".join(fields)}}}: {raw!r}')
    return KeyEntry(key, raw['stream'], raw['source_id'], raw['recommended'],
                    types.MappingProxyType(dict(raw['options'])))


def read_answer_key(path: Path) -> Mapping[str, KeyEntry]:
    """The rendered round's answer key, in document order, keyed by each key casefolded."""
    if not path.exists():
        raise state.StateError(f'{path} does not exist: render the round with sitting_render.py first')
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except ValueError as bad:
        raise state.StateError(f'{path} is not JSON: {bad}') from None
    if not isinstance(data, Mapping):
        raise state.StateError(f'{path} is not an object of document keys')
    keys: dict[str, KeyEntry] = {}
    for key, raw in data.items():
        if (twin := keys.get(key.casefold())) is not None:
            raise state.StateError(f'{path}: keys {twin.key} and {key} differ only in case')
        keys[key.casefold()] = _entry(key, raw, path)
    return types.MappingProxyType(keys)


@dataclass(frozen=True)
class Answer:
    entry: KeyEntry
    letter: str
    addition: str | None


@dataclass(frozen=True)
class FreeText:
    entries: tuple[KeyEntry, ...]
    text: str


@dataclass(frozen=True)
class Problem:
    line: int
    text: str
    what: str


def mention_pattern(keys: Mapping[str, KeyEntry]) -> re.Pattern[str]:
    """Any of *keys* as written, in either case, not inside a longer alphanumeric run; longest first."""
    spelled = sorted((re.escape(entry.key) for entry in keys.values()), key=len, reverse=True)
    return re.compile(rf'(?<![A-Za-z0-9])(?:{"|".join(spelled) or "(?!)"})(?![A-Za-z0-9])', re.IGNORECASE)


@dataclass
class _Reading:
    """What the reply's lines say so far, collected in line order."""

    keys: Mapping[str, KeyEntry]
    answers: dict[str, Answer]
    free_text: list[FreeText]
    problems: list[Problem]
    mentions: re.Pattern[str]
    accept_all: bool = False

    def entry(self, written: str) -> KeyEntry | None:
        return self.keys.get(written.casefold())

    def answer(self, number: int, text: str, written: str, letter: str, addition: str | None) -> None:
        entry, letter = self.entry(written), letter.upper()
        if entry is None:
            self.problems.append(Problem(number, text, f'{written} is no key of this sitting'))
        elif letter not in entry.options:
            self.problems.append(Problem(number, text, f'{letter} is no option of {entry.key}: '
                                                       f'{", ".join(entry.options)}'))
        elif entry.key in self.answers:
            self.problems.append(Problem(number, text, f'{entry.key} is answered twice'))
        else:
            self.answers[entry.key] = Answer(entry, letter, addition)

    def accept_all_except(self, number: int, text: str, tail: str | None) -> None:
        self.accept_all = True
        for part in [] if tail is None else tail.split(','):
            exception = EXCEPTION.match(part.strip())
            if exception is None:
                self.problems.append(Problem(number, text, f'{part.strip()!r} is not <key>: <letter>'))
            else:
                self.answer(number, text, exception['key'], exception['letter'], None)

    def line(self, number: int, raw: str) -> None:
        text = raw.strip()
        if not text or FENCE.match(text):
            return
        if accept := ACCEPT_ALL.match(text):
            self.accept_all_except(number, text, accept['tail'])
        elif answered := KEY_LETTER.match(text):
            addition = answered['rest'].strip()
            said = addition[1:].strip() if addition[:1] in (',', '.') else ''
            self.answer(number, text, answered['key'], answered['letter'], said or None)
            if others := self.named_in(text, besides=answered['key']):
                self.free_text.append(FreeText(others, text))
        else:
            self.free_text.append(FreeText(self.named_in(text), text))

    def named_in(self, text: str, besides: str | None = None) -> tuple[KeyEntry, ...]:
        """The known keys *text* names, in order of first mention, the key written *besides* left out."""
        left_out = None if besides is None else self.entry(besides)
        named = (self.entry(mention[0]) for mention in self.mentions.finditer(text))
        found = {entry.key: entry for entry in named if entry is not None and entry is not left_out}
        return tuple(found.values())


def _accepted(entry: KeyEntry, letter: str) -> dict[str, Any]:
    return entry.entry(letter=letter)


def _classified(reading: _Reading) -> dict[str, Any]:
    named = {*reading.answers, *(entry.key for text in reading.free_text for entry in text.entries)}
    answers = list(reading.answers.values())
    unnamed = [entry for entry in reading.keys.values() if entry.key not in named]
    return {
        'accepted_by_silence': [] if reading.accept_all else [_accepted(e, e.recommended) for e in unnamed],
        'accepted': [
            *(_accepted(a.entry, a.letter) for a in answers if a.letter == a.entry.recommended),
            *(_accepted(e, e.recommended) for e in unnamed if reading.accept_all),
        ],
        'changed': [
            a.entry.entry(**{'from': a.entry.recommended, 'to': a.letter, 'label': a.entry.options[a.letter]})
            for a in answers if a.letter != a.entry.recommended
        ],
        'additions': [a.entry.entry(text=a.addition) for a in answers if a.addition is not None],
        'free_text': [
            row for t in reading.free_text
            for row in ([e.entry(text=t.text) for e in t.entries] or [{'key': None, 'item': None, 'text': t.text}])
        ],
    }


def read_reply(keys: Mapping[str, KeyEntry], reply: str) -> dict[str, Any]:
    """The reply classified against *keys*; every list empty but ``problems`` when any line is refused."""
    reading = _Reading(keys, {}, [], [], mention_pattern(keys))
    for number, raw in enumerate(reply.splitlines(), start=1):
        reading.line(number, raw)
    problems = [{'line': p.line, 'text': p.text, 'what': p.what} for p in reading.problems]
    classified = {name: [] for name in CLASSES} if problems else _classified(reading)
    return {**classified, 'problems': problems}


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--wave', type=int, required=True, help='the wave whose sitting the reply answers')
    parser.add_argument('--round', type=int, default=1, metavar='K', help='the sitting round (default 1)')
    parser.add_argument('reply', type=Path, metavar='REPLY', help="a file holding the human's reply")


def _read(run: run_cli.Run, args: argparse.Namespace) -> Exit:
    keys = read_answer_key(run.home.sitting(args.wave, args.round).answer_key)
    answers = read_reply(keys, args.reply.read_text(encoding='utf-8'))
    print(json.dumps(answers, indent=2, ensure_ascii=False))
    return Exit.UNREADABLE if answers['problems'] else Exit.READ


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli.main(__doc__, _EXIT_MEANINGS, _read, failure='cannot read', add_arguments=_add_arguments,
                        argv=argv)


if __name__ == '__main__':
    raise SystemExit(main())
