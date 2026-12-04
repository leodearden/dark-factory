"""The attempt register of plans/start-on-queued-work-prd.md section 5.2.

Driven only through the module's public API: attempt identity, the three
states and their transitions, the logical moment, the resubmission record and
the change notification the settle awaits.
"""

from __future__ import annotations

import asyncio

import pytest

from orchestrator.attempt_register import (
    AttemptId,
    AttemptOrigin,
    AttemptRegister,
    AttemptState,
)


def _sealed_claim(register: AttemptRegister, task_id: str) -> AttemptId:
    attempt = register.create(task_id, AttemptOrigin.CLAIM)
    register.seal(attempt)
    return attempt


class TestCreate:
    def test_a_claim_starts_working_and_names_its_task(self):
        register = AttemptRegister()
        attempt = register.create('T', AttemptOrigin.CLAIM)
        assert attempt.task_id == 'T'
        assert register.state(attempt) is AttemptState.WORKING

    @pytest.mark.parametrize('origin', [AttemptOrigin.RECOVERED_REQUEST, AttemptOrigin.HAND_CARRY])
    def test_a_request_origin_starts_sealed(self, origin):
        register = AttemptRegister()
        attempt = register.create('T', origin)
        assert register.state(attempt) is AttemptState.SEALED

    def test_a_second_live_attempt_for_one_task_is_refused_naming_both(self):
        register = AttemptRegister()
        live = register.create('T', AttemptOrigin.CLAIM)
        with pytest.raises(ValueError, match='T') as raised:
            register.create('T', AttemptOrigin.HAND_CARRY)
        assert str(live.serial) in str(raised.value)
        assert register.current('T') == live


class TestCurrent:
    def test_current_is_the_live_attempt(self):
        register = AttemptRegister()
        attempt = register.create('T', AttemptOrigin.CLAIM)
        assert register.current('T') == attempt

    def test_a_task_never_claimed_has_no_current_attempt(self):
        assert AttemptRegister().current('T') is None

    def test_an_ended_attempt_is_not_current(self):
        register = AttemptRegister()
        register.end(register.create('T', AttemptOrigin.CLAIM))
        assert register.current('T') is None


class TestIdentity:
    def test_a_reopened_task_gets_a_new_later_attempt_and_the_old_one_stays_ended(self):
        register = AttemptRegister()
        first = register.create('T', AttemptOrigin.CLAIM)
        register.end(first)
        second = register.create('T', AttemptOrigin.CLAIM)
        assert second != first
        assert second > first
        assert register.state(first) is AttemptState.ENDED
        assert register.state(second) is AttemptState.WORKING
        assert register.current('T') == second

    def test_attempts_of_different_tasks_sort_by_claim_order(self):
        register = AttemptRegister()
        earlier = register.create('Z', AttemptOrigin.CLAIM)
        later = register.create('A', AttemptOrigin.CLAIM)
        assert earlier < later


class TestTransitions:
    def test_seal_then_work_then_end(self):
        register = AttemptRegister()
        attempt = register.create('T', AttemptOrigin.CLAIM)
        register.seal(attempt)
        assert register.state(attempt) is AttemptState.SEALED
        register.work(attempt)
        assert register.state(attempt) is AttemptState.WORKING
        register.end(attempt)
        assert register.state(attempt) is AttemptState.ENDED

    def test_a_sealed_attempt_can_end(self):
        register = AttemptRegister()
        attempt = _sealed_claim(register, 'T')
        register.end(attempt)
        assert register.state(attempt) is AttemptState.ENDED

    def test_sealing_a_sealed_attempt_records_nothing(self):
        register = AttemptRegister()
        attempt = _sealed_claim(register, 'T')
        before = register.moment
        register.seal(attempt)
        assert register.moment == before
        assert register.state(attempt) is AttemptState.SEALED
        assert register.resubmitted_since(attempt, 0) is False

    @pytest.mark.parametrize('transition', ['seal', 'work', 'end'])
    def test_an_ended_attempt_takes_no_transition(self, transition):
        register = AttemptRegister()
        attempt = register.create('T', AttemptOrigin.CLAIM)
        register.end(attempt)
        with pytest.raises(ValueError, match='ended') as raised:
            getattr(register, transition)(attempt)
        assert 'T' in str(raised.value)
        assert register.state(attempt) is AttemptState.ENDED

    def test_an_attempt_this_register_never_issued_is_unknown(self):
        register = AttemptRegister()
        stranger = AttemptRegister().create('T', AttemptOrigin.CLAIM)
        foreign = AttemptId(serial=stranger.serial + 100, task_id='T')
        with pytest.raises((KeyError, ValueError), match='T'):
            register.state(foreign)


class TestMoment:
    def test_the_moment_increases_on_every_create_and_state_change(self):
        register = AttemptRegister()
        seen = [register.moment]
        attempt = register.create('T', AttemptOrigin.CLAIM)
        seen.append(register.moment)
        register.seal(attempt)
        seen.append(register.moment)
        register.work(attempt)
        seen.append(register.moment)
        register.end(attempt)
        seen.append(register.moment)
        assert seen == sorted(set(seen))

    def test_an_attempt_issued_later_compares_greater(self):
        register = AttemptRegister()
        first = register.create('A', AttemptOrigin.CLAIM)
        register.seal(first)
        second = register.create('B', AttemptOrigin.RECOVERED_REQUEST)
        assert first < second


class TestResubmittedSince:
    def test_an_attempt_sealed_once_was_not_resubmitted(self):
        register = AttemptRegister()
        before = register.moment
        attempt = _sealed_claim(register, 'T')
        assert register.resubmitted_since(attempt, before) is False
        assert register.resubmitted_since(attempt, register.moment) is False

    def test_seal_work_seal_is_a_resubmission_after_the_first_seal(self):
        register = AttemptRegister()
        attempt = _sealed_claim(register, 'T')
        register.work(attempt)
        before_second_seal = register.moment
        register.seal(attempt)
        after_second_seal = register.moment
        assert register.resubmitted_since(attempt, before_second_seal) is True
        assert register.resubmitted_since(attempt, after_second_seal) is False

    def test_an_attempt_that_started_sealed_is_resubmitted_by_work_then_seal(self):
        register = AttemptRegister()
        attempt = register.create('T', AttemptOrigin.RECOVERED_REQUEST)
        built_at = register.moment
        assert register.resubmitted_since(attempt, built_at) is False
        register.work(attempt)
        register.seal(attempt)
        assert register.resubmitted_since(attempt, built_at) is True
        assert register.resubmitted_since(attempt, register.moment) is False


@pytest.mark.asyncio
class TestWaitForChange:
    async def test_returns_at_once_when_a_change_already_happened(self):
        register = AttemptRegister()
        before = register.moment
        register.create('T', AttemptOrigin.CLAIM)
        assert await register.wait_for_change(after=before) > before

    async def test_a_waiter_wakes_on_the_next_transition(self):
        register = AttemptRegister()
        attempt = register.create('T', AttemptOrigin.CLAIM)
        now = register.moment
        waiter = asyncio.ensure_future(register.wait_for_change(after=now))
        await asyncio.sleep(0)
        assert not waiter.done()
        register.seal(attempt)
        assert await waiter == register.moment
        assert register.moment > now
