#!/usr/bin/env python3
"""Check one sitting round's sections and carried-over points before the render.

Read-only. Each writer seat's section must explain exactly the questions the
triage gives the human for its stream (``sitting_sections.correspondence_problems``),
and no prose field may carry the shorthand ``shorthand.py`` derives from the
program, its rulings and the store's task labels. Prints ``OK <file>`` for each
file that passes and ``<file>: <field>: <what>`` for each problem.
"""
from __future__ import annotations

import argparse
import enum
import sys
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import program_facts
import run_cli
import shorthand
import sitting_sections
import state
import triage
from sitting_sections import Problem


class Exit(enum.IntEnum):
    PASSED = 0
    PROBLEMS = 1
    COULD_NOT_RUN = run_cli.COULD_NOT_RUN


_EXIT_MEANINGS: Mapping[Exit, str] = types.MappingProxyType({
    Exit.PASSED: 'every file checked passes',
    Exit.PROBLEMS: 'problems, one line each',
    Exit.COULD_NOT_RUN: 'could not run (usage, run home, triage record, or store)',
})


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--wave', type=int, required=True, help='the wave whose sitting is checked')
    parser.add_argument('--round', type=int, default=1, metavar='K', help='the sitting round (default 1)')
    parser.add_argument('streams', nargs='*', metavar='STREAM',
                        help="check only these streams' sections; by default every section of the round, "
                             'any stray one, and the carried-over points')


def _unexplained(hit: shorthand.Hit) -> str:
    parenthesised = ' (the id may follow in parentheses)' if hit.allowed_in_parentheses else ''
    return (f'{hit.family} {hit.token!r} unexplained: say in words what it is{parenthesised}, or put it in a '
            'code span if it is the code name being decided')


def _problems(path: Path, read: sitting_sections.Read[Any], scan: shorthand.Shorthand) -> list[Problem]:
    """*read*'s problems, then each shorthand token in its prose."""
    return [
        *read.problems,
        *(Problem(str(path), field, _unexplained(hit)) for field, text in read.prose for hit in scan.hits(text)),
    ]


def _stray_problems(path: Path, stream: str, wave: int) -> list[Problem]:
    return [Problem(str(path), sitting_sections.WHOLE_FILE,
                    f'{stream} has no question for the human in wave {wave}; only a stream the triage asks '
                    'the human about has a section')]


def _named(home: program_facts.HomeRead, scope: triage.SittingScope, names: Sequence[str]) -> tuple[str, ...]:
    streams = tuple(home.run.program.stream(name).id for name in names)
    for stream in streams:
        if stream not in scope.human:
            raise state.StateError(f'{stream} has no question for the human in wave {scope.wave}')
    return streams


def _checked(
    home: program_facts.HomeRead, scope: triage.SittingScope, args: argparse.Namespace,
    scan: shorthand.Shorthand,
) -> dict[Path, list[Problem]]:
    """Each file checked, with its problems: the named streams' sections, or the whole round."""
    files = home.run.home.sitting(scope.wave, args.round)
    streams = _named(home, scope, args.streams) if args.streams else tuple(scope.human)
    sections = {stream: files.section(stream) for stream in streams}
    checked = {
        path: _problems(path, sitting_sections.read_section(path, stream, scope.human[stream]), scan)
        for stream, path in sections.items()
    }
    if args.streams:
        return checked
    checked |= {
        path: _stray_problems(path, stream, scope.wave)
        for stream, path in files.sections_present().items() if stream not in scope.human
    }
    if files.carried.exists():
        checked[files.carried] = _problems(files.carried, sitting_sections.read_carried(files.carried), scan)
    return checked


def _check(run: run_cli.Run, args: argparse.Namespace) -> Exit:
    home = program_facts.read_home(run.program.run_id)
    scope = triage.read_scope(home, args.wave)
    store = program_facts.read_store(state.open_reader(home.run.program), home)
    print(f'store read {store.measured_at}')
    checked = _checked(home, scope, args, shorthand.Shorthand.of(home, store))
    for path, problems in checked.items():
        for line in problems or [f'OK {path}']:
            print(line)
    count = sum(map(len, checked.values()))
    print(f'wave {scope.wave} round {args.round}: {len(checked)} file(s) checked, {count} problem(s)')
    return Exit.PROBLEMS if count else Exit.PASSED


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli.main(__doc__, _EXIT_MEANINGS, _check, failure='cannot check', add_arguments=_add_arguments,
                        argv=argv)


if __name__ == '__main__':
    raise SystemExit(main())
