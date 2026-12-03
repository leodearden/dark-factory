#!/usr/bin/env python3
"""The weekly allowance-reserve report and the --state predicate, read-only over each project's runs.db.

The contract is plans/allowance-reserve-by-account-prd.md §6.6-6.7. The script runs under the
system interpreter with the standard library only, so it keeps its own copies of the producers'
event names, the store path and the default calendar; scripts/tests/test_allowance_reserve_report.py
pins every copy to its owner.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import time
from enum import StrEnum
from pathlib import Path
from typing import Final


class AccountEvent(StrEnum):
    CONFIG = 'reserve_config'
    WAIT_STARTED = 'reserve_wait_started'
    WAIT_ENDED = 'reserve_wait_ended'
    SERVED = 'reserve_served'
    SCHEDULE_DRIFT = 'reserve_schedule_drift'
    ACCOUNT_UNAVAILABLE = 'reserve_account_unavailable'


CAP_HIT: Final = 'cap_hit'


class OrchestratorEvent(StrEnum):
    DISPATCH_HOLD = 'dispatch_reserve_hold'
    SLOT_WAIT = 'reserve_slot_wait'


RUNS_DB_RELPATH: Final = Path('data/orchestrator/runs.db')
PROXY_LOG_RELPATH: Final = Path('.cli-proxy-api/auths/logs/main.log')
WEEKLY_LIMIT_ESTIMATE_USD: Final = 2190
ALLOWANCE_WEIGHTS: Final = {'claude-fable-5-1': 2}
NOT_RECORDED: Final = ('reconciliation', 'the nightly census', 'evals')
WEEKDAYS: Final = ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')


def project_store(root: Path) -> Path:
    return Path(root) / RUNS_DB_RELPATH


@dataclass(frozen=True)
class Calendar:
    account: str
    reset_weekday: int
    reset_time: time
    release_hours: int

    def weekly_reset_text(self) -> str:
        return f'{WEEKDAYS[self.reset_weekday]} {self.reset_time:%H:%M}'


DEFAULT_CALENDAR: Final = Calendar(account='max-h', reset_weekday=0, reset_time=time(21, 0), release_hours=36)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    return 0


if __name__ == '__main__':
    sys.exit(main())
