"""K4's switches table: what a cycle may do with the adjudicator (``plans/consolidation-adjudicator-prd.md``).

:func:`resolve_switches` maps a project's staging, the ``enabled`` leaf and
this cycle's calibration step to the cycle's :class:`AutoMode` and, when the
cycle adjudicates nothing, the reason it is skipped. Pure; imports no
executor code.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from fused_memory.reconciliation.consolidation_adjudicator_calibration import (
    CalibrationFinding,
    CalibrationResult,
    CalibrationState,
)

__all__ = ['AutoMode', 'Switches', 'UnavailableReason', 'resolve_switches']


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
