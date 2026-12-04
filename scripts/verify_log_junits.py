"""Read the durable verify archive's per-test rows into typed runs, each tied to the tree it verified.

The archive is ``data/verify-logs/<task>/`` in the main checkout, and its
per-test rows come from two sources: the junit reports of the legs this host
ran, and the timings tables remote runners shipped back for theirs (rows at or
above the runner's cut floor, plus every row with no duration of its own).
:class:`ArchiveName` is the one public grammar for the artefact names read
here; :func:`read_runs` streams both sources into :class:`JunitRun` values
holding the rows at or above a duration floor.

A row's outcome is classified by ``shared.junit_cases``, the one rule the
host that ran a leg shares; a censored or timed-out row is kept whatever the
floor and must never be read as a duration.  Each run's tree is decided once,
here at the boundary, so no caller re-derives it: the ``tip_sha`` of the
attempt's first dispatch sidecar stamped at or after the junit, else that
dispatch's ``base_sha``, else the caller's HEAD, recorded as a typed
:class:`TreeSource`.

A junit or table that cannot be read, or whose name ends as one but is
outside the grammar, is a counted :class:`Skip`, not an exception, so
``runs`` plus ``skipped`` account for every one the archive holds.

Stdlib plus ``shared``.
"""

from __future__ import annotations

import gzip
import json
import re
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from shared.junit_cases import CaseTimingTable, JunitCase, retained

__all__ = [
    'ArchiveName',
    'ArtefactKind',
    'JunitCorpus',
    'JunitRun',
    'Skip',
    'TreeRef',
    'TreeSource',
    'read_runs',
]

class ArtefactKind(StrEnum):
    """The archived verify artefacts this module names."""

    JUNIT = 'junit'
    SUMMARY = 'summary'
    DISPATCH = 'dispatch'
    TIMINGS = 'timings'


_SUFFIX = {
    ArtefactKind.JUNIT: '.xml.gz',
    ArtefactKind.SUMMARY: '.json',
    ArtefactKind.DISPATCH: '.json',
    ArtefactKind.TIMINGS: '.json',
}
_SEGMENTED = frozenset({ArtefactKind.JUNIT, ArtefactKind.TIMINGS})
_NEVER_REMOTE = frozenset({ArtefactKind.JUNIT, ArtefactKind.DISPATCH})
_ALWAYS_REMOTE = frozenset({ArtefactKind.TIMINGS})
_KIND_AND_STAMP = (
    r'\.(?P<kind>junit|summary|dispatch|timings)-'
    r'(?P<stamp>\d{8}T\d{6})(?:_(?P<micros>\d{1,6}))?Z'
    r'(?P<suffix>\.xml\.gz|\.json)$'
)
_NAME = re.compile(
    r'^attempt-(?P<attempt>\d+)'
    r'(?:\.remote-(?P<runner>[^.]+))?'
    r'(?:\.(?P<infix>[^.]+))?(?:\.(?P<segment>[^.]+))?' + _KIND_AND_STAMP
)
_ENDS_AS_AN_ARTEFACT = re.compile(_KIND_AND_STAMP)


@dataclass(frozen=True)
class ArchiveName:
    """One archived artefact's name: ``attempt-N[.remote-<runner>][.<infix>][.<segment>].<kind>-<stamp><suffix>``.

    A first qualifier spelled ``remote-<runner>`` is the remote-runner
    marker: the artefact came back from that runner rather than from a leg
    this host ran.  A timings table always carries it; a junit or a dispatch
    sidecar never does; a summary may.  ``infix`` is the module prefix as
    ``verify._make_infix`` sanitises it; ``segment`` names one segment of a
    segmented leg, follows an infix, and qualifies only a junit or a timings
    table.  ``stamp`` is UTC, in either the microsecond or the older
    whole-second spelling.  The producers are
    ``orchestrator/src/orchestrator/verify.py::_archive_junit_report``,
    ``orchestrator/src/orchestrator/verify.py::_archive_attempt_summary``,
    ``orchestrator/src/orchestrator/task_verify_dispatch.py::_write_sidecar`` and
    ``orchestrator/src/orchestrator/verify_runner.py::RemoteRunner._archive_case_timings``;
    the grammar reads what they write today and is not a promise about
    names they wrote before.
    """

    kind: ArtefactKind
    attempt: int
    runner: str | None
    infix: str | None
    segment: str | None
    stamp: datetime

    @classmethod
    def parse(cls, filename: str) -> ArchiveName | None:
        """The parsed *filename*, or None when it is not an artefact this grammar names."""
        match = _NAME.match(filename)
        if match is None:
            return None
        kind = ArtefactKind(match['kind'])
        runner = match['runner']
        if match['suffix'] != _SUFFIX[kind]:
            return None
        if kind not in _SEGMENTED and match['segment'] is not None:
            return None
        if kind is ArtefactKind.DISPATCH and match['infix'] is not None:
            return None
        if (kind in _ALWAYS_REMOTE and runner is None) or (kind in _NEVER_REMOTE and runner is not None):
            return None
        stamp = datetime.strptime(match['stamp'], '%Y%m%dT%H%M%S').replace(
            microsecond=int((match['micros'] or '0').ljust(6, '0')), tzinfo=UTC
        )
        return cls(kind, int(match['attempt']), runner, match['infix'], match['segment'], stamp)


class TreeSource(StrEnum):
    """Where a run's tree sha came from."""

    TIP = 'tip'
    BASE = 'base'
    HEAD_FALLBACK = 'head_fallback'


@dataclass(frozen=True)
class TreeRef:
    """The commit a run's code is read at, and how it was chosen."""

    sha: str
    source: TreeSource


@dataclass(frozen=True)
class JunitRun:
    """One leg's archived per-test rows, a junit report or a remote timings table, at or above the floor.

    ``runner`` is the remote runner that ran the leg, or None when this host
    ran it and archived its junit itself.  ``retained_floor_secs`` is the
    duration below which the source holds no rows: 0 for a full junit, the
    runner's cut floor for a timings table.
    """

    task_id: str
    attempt: int
    infix: str | None
    segment: str | None
    stamp: datetime
    path: Path
    tree: TreeRef
    cases: tuple[JunitCase, ...]
    rows_below_floor: int
    runner: str | None = None
    retained_floor_secs: float = 0.0


@dataclass(frozen=True)
class Skip:
    """An archived junit or timings table that could not be read, and why."""

    path: Path
    reason: str


@dataclass(frozen=True)
class JunitCorpus:
    """Every archived junit and timings table, read or skipped."""

    runs: tuple[JunitRun, ...]
    skipped: tuple[Skip, ...]


@dataclass(frozen=True)
class _Artefact:
    path: Path
    name: ArchiveName


def read_runs(
    archive_root: Path,
    *,
    min_seconds: float,
    commit_exists: Callable[[str], bool],
    head_sha: str,
) -> JunitCorpus:
    """Stream every junit and timings table under *archive_root*'s task directories into runs, keeping rows of at least *min_seconds*.

    *commit_exists* answers whether a sha is a commit the caller can read
    code at; *head_sha* is the tree used when no dispatched commit is.
    """
    runs: list[JunitRun] = []
    skipped: list[Skip] = []
    for task_dir in sorted(path for path in archive_root.iterdir() if path.is_dir()):
        artefacts, misnamed = _artefacts(task_dir)
        skipped.extend(misnamed)
        dispatches = sorted(
            (a for a in artefacts if a.name.kind is ArtefactKind.DISPATCH), key=lambda a: a.name.stamp
        )
        for source in sorted((a for a in artefacts if a.name.kind in _ROW_READERS), key=lambda a: a.path.name):
            tree = _tree_for(source.name, dispatches, commit_exists, head_sha)
            reader = _ROW_READERS[source.name.kind]
            try:
                rows = reader.read(source.path, min_seconds)
            except reader.unreadable as exc:
                skipped.append(Skip(source.path, f'{type(exc).__name__}: {exc}'))
                continue
            runs.append(
                JunitRun(
                    task_id=task_dir.name,
                    attempt=source.name.attempt,
                    infix=source.name.infix,
                    segment=source.name.segment,
                    stamp=source.name.stamp,
                    path=source.path,
                    tree=tree,
                    cases=rows.cases,
                    rows_below_floor=rows.below_floor,
                    runner=source.name.runner,
                    retained_floor_secs=rows.retained_floor_secs,
                )
            )
    return JunitCorpus(tuple(runs), tuple(skipped))


def _artefacts(task_dir: Path) -> tuple[list[_Artefact], list[Skip]]:
    """*task_dir*'s named artefacts, and a Skip for each file that ends as a junit or timings table but is outside the grammar."""
    artefacts: list[_Artefact] = []
    misnamed: list[Skip] = []
    for path in task_dir.iterdir():
        if not path.is_file():
            continue
        name = ArchiveName.parse(path.name)
        if name is not None:
            artefacts.append(_Artefact(path, name))
        elif _names_a_row_source(path.name):
            misnamed.append(Skip(path, 'its name is outside the archive grammar'))
    return artefacts, misnamed


def _names_a_row_source(filename: str) -> bool:
    ending = _ENDS_AS_AN_ARTEFACT.search(filename)
    return ending is not None and ArtefactKind(ending['kind']) in _ROW_READERS


def _tree_for(
    artefact: ArchiveName,
    dispatches: Iterable[_Artefact],
    commit_exists: Callable[[str], bool],
    head_sha: str,
) -> TreeRef:
    dispatch = next(
        (d for d in dispatches if d.name.attempt == artefact.attempt and d.name.stamp >= artefact.stamp),
        None,
    )
    shas = {} if dispatch is None else _dispatched_shas(dispatch.path)
    for source, key in ((TreeSource.TIP, 'tip_sha'), (TreeSource.BASE, 'base_sha')):
        sha = shas.get(key)
        if sha and commit_exists(sha):
            return TreeRef(sha, source)
    return TreeRef(head_sha, TreeSource.HEAD_FALLBACK)


def _dispatched_shas(path: Path) -> dict[str, str]:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {key: value for key, value in payload.items() if isinstance(value, str)}


@dataclass(frozen=True)
class _Rows:
    """One source's rows at or above the read floor, how many it held below, and the floor below which it held none."""

    cases: tuple[JunitCase, ...]
    below_floor: int
    retained_floor_secs: float


def _junit_rows(path: Path, min_seconds: float) -> _Rows:
    with gzip.open(path, 'rb') as report:
        table = CaseTimingTable.project(report, floor_secs=min_seconds)
    return _Rows(table.cases, table.rows_below_floor, retained_floor_secs=0.0)


def _timings_rows(path: Path, min_seconds: float) -> _Rows:
    shipped = CaseTimingTable.from_wire(json.loads(path.read_text(encoding='utf-8')))
    kept = tuple(case for case in shipped.cases if retained(case, min_seconds))
    return _Rows(kept, shipped.rows_below_floor + len(shipped.cases) - len(kept), shipped.floor_secs)


@dataclass(frozen=True)
class _RowReader:
    """How one kind of row source is read, and the exceptions that make one of them an unreadable Skip rather than an error."""

    read: Callable[[Path, float], _Rows]
    unreadable: tuple[type[Exception], ...]


_ROW_READERS: Mapping[ArtefactKind, _RowReader] = {
    ArtefactKind.JUNIT: _RowReader(_junit_rows, (OSError, EOFError, zlib.error, ET.ParseError)),
    # json.JSONDecodeError is a ValueError; CaseTimingTable.from_wire refuses a malformed table with TypeError or ValueError.
    ArtefactKind.TIMINGS: _RowReader(_timings_rows, (OSError, ValueError, TypeError)),
}
