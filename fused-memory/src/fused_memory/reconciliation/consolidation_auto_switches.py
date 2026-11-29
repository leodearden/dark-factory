"""K4's switches table: what a cycle may do with the adjudicator (``plans/consolidation-adjudicator-prd.md``).

:func:`resolve_switches` maps a project's staging, the ``enabled`` leaf and
this cycle's calibration step to the cycle's :class:`AutoMode` and, when the
cycle adjudicates nothing, the reason it is skipped; :meth:`Switches.unavailable`
is the row of a staged cycle that cannot reach that step. K4's outage rule,
:func:`adjudicator_unreachable`, is pure over Stage 1 cycle stats, and
:func:`read_previous_stage1_stats` reads the persisted ones. Imports no
executor code.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from fused_memory.models.reconciliation import StageId
from fused_memory.reconciliation.consolidation_adjudicator_calibration import (
    CalibrationFinding,
    CalibrationResult,
    CalibrationState,
)
from fused_memory.reconciliation.recon_pool_map import CYCLE_SUMMARY_KIND

if TYPE_CHECKING:
    from fused_memory.reconciliation.recon_ledger import ReconLedgerRecord, ReconLedgerStore

__all__ = [
    'OUTAGE_CYCLES',
    'AutoMode',
    'Switches',
    'UnavailableReason',
    'adjudicator_unreachable',
    'read_previous_stage1_stats',
    'resolve_switches',
    'tried_without_verdict',
]

logger = logging.getLogger(__name__)

#: Stage 1 cycles in a row, the current one counted, that tried the adjudicator
#: and got no verdict before it is reported unreachable (K4 "Outage").
OUTAGE_CYCLES = 3

#: Two of the stats ``consolidation_auto_executor.py::auto_consolidation_initial_stats`` reports.
_ADJUDICATIONS = 'auto_consolidation_adjudications'
_FAILURES = 'auto_consolidation_adjudicator_failures'


class AutoMode(StrEnum):
    """K6's ``auto_consolidation_mode``."""

    unstaged = 'unstaged'
    uncalibrated = 'uncalibrated'
    dry_run = 'dry_run'
    live = 'live'


class UnavailableReason(StrEnum):
    """``auto_consolidation_skipped_unavailable``: the input a staged cycle went without."""

    ledger = 'ledger'
    task_tree = 'task_tree'
    canonical_slugs = 'canonical_slugs'
    adjudicator_settings = 'adjudicator_settings'
    adjudicator_calibrating = 'adjudicator_calibrating'
    adjudicator_uncalibrated = 'adjudicator_uncalibrated'
    adjudicator_calibration_failed = 'adjudicator_calibration_failed'
    adjudicator_eval_set_invalid = 'adjudicator_eval_set_invalid'


_ADJUDICATING = frozenset({AutoMode.dry_run, AutoMode.live})


@dataclass(frozen=True)
class Switches:
    mode: AutoMode
    #: Why a staged cycle adjudicates nothing; None when it does, or when unstaged.
    skip: UnavailableReason | None

    @classmethod
    def unavailable(cls, skip: UnavailableReason) -> Switches:
        """A staged cycle without *skip*, an input its calibration step needs: it cannot adjudicate."""
        return cls(mode=AutoMode.uncalibrated, skip=skip)

    @property
    def adjudicates(self) -> bool:
        return self.mode in _ADJUDICATING


def resolve_switches(
    *, staged: bool, enabled: bool, calibration: CalibrationResult | None,
) -> Switches:
    """One row of the table. A staged project must bring its cycle's calibration step.

    A failed identity and an invalid eval set are named even on the cycle
    their run ended; any other run that ended this cycle skips it.
    """
    if not staged:
        return Switches(mode=AutoMode.unstaged, skip=None)
    if calibration is None:
        raise ValueError('a staged project needs its cycle\'s calibration result')
    skip = _unavailable(calibration)
    if skip is not None:
        return Switches(mode=AutoMode.uncalibrated, skip=skip)
    return Switches(mode=AutoMode.live if enabled else AutoMode.dry_run, skip=None)


def _unavailable(calibration: CalibrationResult) -> UnavailableReason | None:
    if calibration.finding is CalibrationFinding.adjudicator_eval_set_invalid:
        return UnavailableReason.adjudicator_eval_set_invalid
    record = calibration.record
    if (
        record is not None
        and record.state is CalibrationState.FAIL
        and record.scored_under_current_rules
    ):
        return UnavailableReason.adjudicator_calibration_failed
    if calibration.ran:
        return UnavailableReason.adjudicator_calibrating
    if not calibration.may_adjudicate:
        return UnavailableReason.adjudicator_uncalibrated
    return None


def tried_without_verdict(stats: Mapping[str, Any]) -> bool:
    """Did this cycle call the adjudicator and get no verdict? Calibration calls are not counted.

    A summary written before these stats existed tried nothing.
    """
    adjudications, failures = _count(stats, _ADJUDICATIONS), _count(stats, _FAILURES)
    return adjudications == 0 and failures >= 1


def adjudicator_unreachable(cycles: Sequence[Mapping[str, Any]]) -> bool:
    """K4 "Outage": exactly :data:`OUTAGE_CYCLES` cycles' stats, each of which tried without a verdict."""
    return len(cycles) == OUTAGE_CYCLES and all(tried_without_verdict(c) for c in cycles)


def _count(stats: Mapping[str, Any], key: str) -> int:
    value = stats.get(key, 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


async def read_previous_stage1_stats(
    ledger: ReconLedgerStore, project_id: str, count: int,
) -> list[dict[str, Any]]:
    """The stats of the project's newest *count* persisted Stage 1 cycle summaries, oldest first.

    Stage 2 writes summaries too; they carry no auto-consolidation stats and
    are skipped. An undecodable payload reads as empty stats, and is logged.
    """
    if count <= 0:
        return []
    rows = [
        row for row in await ledger.list_by_kind(project_id, CYCLE_SUMMARY_KIND, 'active')
        if row.flag_type == StageId.memory_consolidator.value
    ]
    return [_summary_stats(row) for row in rows[-count:]]


def _summary_stats(row: ReconLedgerRecord) -> dict[str, Any]:
    try:
        payload = json.loads(row.payload_json)
    except ValueError:
        payload = None
    stats = payload.get('stats') if isinstance(payload, dict) else None
    if isinstance(stats, dict):
        return stats
    logger.warning(
        'consolidation_auto_switches: Stage 1 summary %s/%s carries no stats object; read as none',
        row.project_id,
        row.run_id,
    )
    return {}
