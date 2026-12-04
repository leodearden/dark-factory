"""A verify leg's junit reports on this host, and the per-test timings table of each that crosses to the dispatcher.

A verify names each junit report its test legs wrote as a :class:`JunitReportRef`
(``VerifyResult.junit_reports``, off the wire: its paths are this host's).
Before a runner reaps its worktree, :func:`case_timings_of` cuts each report at
``shared.testing_ceiling_anchors.evidence_floor_secs`` into a
:class:`LegCaseTimings`, which travels as the wire field
``VerifyResult.case_timings`` for the dispatcher to archive beside its own
junits.

Imports ``shared`` only, never ``orchestrator.verify``, so verify imports it
without a cycle.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from shared.junit_cases import CaseTimingTable
from shared.testing_ceiling_anchors import CeilingAnchor, evidence_floor_secs, registered_anchors

__all__ = ['JunitReportRef', 'LegCaseTimings', 'case_timings_from_wire', 'case_timings_of']

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JunitReportRef:
    """A junit report a test leg wrote on this host, the module it verified, and its segment of a segmented leg."""

    path: Path
    module_prefix: str | None
    segment_label: str | None


@dataclass(frozen=True)
class LegCaseTimings:
    """One test leg's per-test timings table, under the module and segment that ran it."""

    module_prefix: str | None
    segment_label: str | None
    table: CaseTimingTable

    def to_wire(self) -> dict[str, object]:
        """Plain JSON values, shaped as ``dataclasses.asdict`` shapes them."""
        return {
            'module_prefix': self.module_prefix,
            'segment_label': self.segment_label,
            'table': self.table.to_wire(),
        }

    @classmethod
    def from_wire(cls, raw: object) -> LegCaseTimings:
        """The timings :meth:`to_wire` shaped as *raw*; TypeError or ValueError naming the field it refuses."""
        if not isinstance(raw, Mapping):
            raise TypeError(f'leg timings = {raw!r}: expected a mapping')
        return cls(
            module_prefix=_optional_str(raw, 'module_prefix'),
            segment_label=_optional_str(raw, 'segment_label'),
            table=CaseTimingTable.from_wire(_present(raw, 'table')),
        )


def case_timings_of(
    reports: Iterable[JunitReportRef],
    *,
    read_anchors: Callable[[], Iterable[CeilingAnchor]] = registered_anchors,
) -> tuple[LegCaseTimings, ...] | None:
    """Each of *reports* cut at the evidence floor of the anchors *read_anchors* returns, in order.

    None when there is no report, when no report could be read, or when the
    floor could not be computed. A missing report is normal (nothing injected
    ``--junitxml``, or the leg died before writing it) and is skipped quietly;
    any other failure, a report's or the floor's, warns, because
    observability may not fail a verify.
    """
    reports = tuple(reports)
    if not reports:
        return None
    try:
        floor = evidence_floor_secs(read_anchors())
    except Exception:  # observability may not fail a verify
        logger.warning('case_timings_of: could not compute the evidence floor, so no timings ship', exc_info=True)
        return None
    timings = [
        LegCaseTimings(report.module_prefix, report.segment_label, table)
        for report in reports
        if (table := _projected(report.path, floor)) is not None
    ]
    return tuple(timings) or None


def case_timings_from_wire(raw: object) -> tuple[LegCaseTimings, ...] | None:
    """The timings *raw* encodes; None, with one warning, when it is malformed.

    Never raises: a raise out of ``verify_runner.result_from_dict`` becomes a
    ``RunnerUnavailable`` and costs a whole local re-verify, which a bad
    timings payload is not worth (``flake_ledger.flake_suppression_from_wire``'s rule).
    """
    try:
        if not isinstance(raw, list):
            raise TypeError(f'expected a list of leg timings, got {raw!r}')
        return tuple(LegCaseTimings.from_wire(leg) for leg in raw)
    except (TypeError, ValueError) as exc:
        logger.warning('leg_timings: dropped malformed case_timings from the wire: %s: %s', type(exc).__name__, exc)
        return None


def _projected(path: Path, floor_secs: float) -> CaseTimingTable | None:
    try:
        with path.open('rb') as report:
            return CaseTimingTable.project(report, floor_secs=floor_secs)
    except FileNotFoundError:
        return None
    except Exception:  # observability may not fail a verify
        logger.warning('case_timings_of: could not read the junit report %s', path, exc_info=True)
        return None


def _present(raw: Mapping[str, object], key: str) -> object:
    if key not in raw:
        raise ValueError(f'leg timings.{key} is missing')
    return raw[key]


def _optional_str(raw: Mapping[str, object], key: str) -> str | None:
    value = _present(raw, key)
    if value is not None and not isinstance(value, str):
        raise TypeError(f'leg timings.{key} = {value!r}: expected a string or null')
    return value
