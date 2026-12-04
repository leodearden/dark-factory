"""The in-memory register of task attempts and their states.

The one place that knows whether a holder is working, sealed or ended, as
plans/start-on-queued-work-prd.md section 5.2 defines them; the lock table
reads it through ``AttemptView``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class AttemptState(StrEnum):
    WORKING = 'working'
    SEALED = 'sealed'
    ENDED = 'ended'


class AttemptOrigin(StrEnum):
    CLAIM = 'claim'
    RECOVERED_REQUEST = 'recovered_request'
    HAND_CARRY = 'hand_carry'

    @property
    def initial_state(self) -> AttemptState:
        if self is AttemptOrigin.CLAIM:
            return AttemptState.WORKING
        return AttemptState.SEALED


@dataclass(frozen=True, order=True)
class AttemptId:
    serial: int
    task_id: str


class AttemptView(Protocol):
    def current(self, task_id: str) -> AttemptId | None: ...

    def state(self, attempt: AttemptId) -> AttemptState: ...


class AttemptRegister:
    def __init__(self) -> None:
        self._moment = 0
        self._states: dict[AttemptId, AttemptState] = {}
        self._current: dict[str, AttemptId] = {}
        self._sealed_before: set[AttemptId] = set()
        self._last_resubmission: dict[AttemptId, int] = {}
        self._changed = asyncio.Event()

    @property
    def moment(self) -> int:
        return self._moment

    def create(self, task_id: str, origin: AttemptOrigin) -> AttemptId:
        live = self._current.get(task_id)
        if live is not None:
            raise ValueError(f'task {task_id!r} already has a live attempt {live!r}')
        attempt = AttemptId(serial=self._bump(), task_id=task_id)
        self._states[attempt] = origin.initial_state
        self._current[task_id] = attempt
        if origin.initial_state is AttemptState.SEALED:
            self._sealed_before.add(attempt)
        return attempt

    def current(self, task_id: str) -> AttemptId | None:
        return self._current.get(task_id)

    def state(self, attempt: AttemptId) -> AttemptState:
        try:
            return self._states[attempt]
        except KeyError:
            raise KeyError(f'attempt {attempt!r} was never issued by this register') from None

    def seal(self, attempt: AttemptId) -> None:
        self._transition(attempt, AttemptState.SEALED)

    def work(self, attempt: AttemptId) -> None:
        self._transition(attempt, AttemptState.WORKING)

    def end(self, attempt: AttemptId) -> None:
        self._transition(attempt, AttemptState.ENDED)

    def resubmitted_since(self, attempt: AttemptId, moment: int) -> bool:
        self.state(attempt)
        return self._last_resubmission.get(attempt, -1) > moment

    async def wait_for_change(self, after: int) -> int:
        while self._moment <= after:
            changed = self._changed
            await changed.wait()
        return self._moment

    def _transition(self, attempt: AttemptId, target: AttemptState) -> None:
        state = self.state(attempt)
        if state is AttemptState.ENDED:
            raise ValueError(f'attempt {attempt!r} is {state.value}; it cannot become {target.value}')
        if state is target:
            return
        moment = self._bump()
        self._states[attempt] = target
        if target is AttemptState.SEALED:
            if attempt in self._sealed_before:
                self._last_resubmission[attempt] = moment
            self._sealed_before.add(attempt)
        elif target is AttemptState.ENDED:
            del self._current[attempt.task_id]

    def _bump(self) -> int:
        self._moment += 1
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()
        return self._moment
