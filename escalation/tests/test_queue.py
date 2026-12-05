"""Tests for EscalationQueue — focusing on dismiss_all_pending()."""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _scan_race_helpers import (
    deleting_read_text,
    pruning_read_text,
    relocating_read_text,
    unreadable_read_text,
)

from escalation.amendments import (
    MAX_AMENDMENT_DETAIL_CHARS,
    MAX_AMENDMENT_LINE_CHARS,
    MAX_AMENDMENT_OPTIONS,
    MAX_AMENDMENTS,
    amendment_room,
)
from escalation.classify import (
    default_resolution_class_for_resolver,
    effective_benign,
    resolver_tier,
)
from escalation.models import RESOLUTION_CLASS_REQUIRED_CODE, Escalation
from escalation.queue import (
    _MAX_LATE_RESOLUTION_CHARS,
    _MAX_LATE_RESOLUTIONS,
    _MAX_ROOT_CAUSE_VARIANTS,
    AmendmentOutcome,
    EscalationQueue,
    ResolutionClassRequired,
    ResolveOutcome,
    iter_all_escalation_paths,
)

pytestmark = pytest.mark.medium

#: "argument not supplied", distinct from an explicitly-passed ``None``.
#: Needed wherever a helper's default must not collide with a MEANINGFUL
#: ``None`` value — e.g. seeding a record whose ``citation_sha`` is genuinely
#: absent, which ``citation_sha=None`` would otherwise read as "use the
#: default sha" (amendment pass, task 4499).
_UNSET: Any = object()


#: The info-L0 disposition classes (plans/info-l0-disposition-router-prd.md D14).
_INFO_L0_DISPOSITION_CLASSES = ('addressed', 'observation-consumed', 'converted', 'status-info')


def _make_escalation(esc_id: str, task_id: str = '1', status: str = 'pending', level: int = 0) -> Escalation:
    esc = Escalation(
        id=esc_id,
        task_id=task_id,
        agent_role='orchestrator',
        severity='blocking',
        category='task_failure',
        summary='Something failed',
        level=level,
    )
    esc.status = status
    return esc


def _submit_escalation(queue: EscalationQueue, esc: Escalation) -> None:
    """Write an escalation directly, bypassing the callback."""
    queue.submit(esc)


def _aged_escalation(
    esc_id: str,
    *,
    age_secs: float,
    task_id: str = '1',
    level: int = 0,
    severity: str = 'blocking',
) -> Escalation:
    """An escalation explicitly stamped *age_secs* in the past.

    Every age-aware test pins its own timestamps and passes its own explicit
    threshold, so no assertion here depends on the production default value of
    ``orphan_l0_timeout_secs`` (task 3172).
    """
    esc = _make_escalation(esc_id, task_id=task_id, level=level)
    esc.severity = severity
    esc.timestamp = (datetime.now(UTC) - timedelta(seconds=age_secs)).isoformat()
    return esc


_PENDING_SECS_RE = re.compile(r'\[pending_secs=(\d+)\b')


def _pending_secs(resolution: str) -> int | None:
    """Parse the pending-age token out of a dismissal resolution, or None."""
    m = _PENDING_SECS_RE.search(resolution)
    return int(m.group(1)) if m else None


class TestDismissAllPending:
    """EscalationQueue.dismiss_all_pending() bulk-dismisses pending escalations."""

    def test_empty_queue_returns_zero(self, tmp_path: Path):
        """Empty queue: no-op, returns 0."""
        queue = EscalationQueue(tmp_path / 'queue')
        count = queue.dismiss_all_pending('Stale from prior run')
        assert count == 0

    def test_single_pending_dismissed(self, tmp_path: Path):
        """Single pending escalation is dismissed and count returned is 1."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')
        queue.submit(esc)

        count = queue.dismiss_all_pending('Stale from prior run')

        assert count == 1
        updated = queue.get('esc-1-1')
        assert updated is not None
        assert updated.status == 'dismissed'
        # Prefix, not equality: the pending age is always recorded (task 3172).
        assert updated.resolution is not None
        assert updated.resolution.startswith('Stale from prior run')

    def test_multiple_pending_all_dismissed(self, tmp_path: Path):
        """Multiple pending escalations are all dismissed; count matches."""
        queue = EscalationQueue(tmp_path / 'queue')
        for i in range(3):
            queue.submit(_make_escalation(f'esc-{i}-1', task_id=str(i)))

        count = queue.dismiss_all_pending('Orchestrator restarted')

        assert count == 3
        for i in range(3):
            esc = queue.get(f'esc-{i}-1')
            assert esc is not None
            assert esc.status == 'dismissed'

    def test_resolved_escalation_not_touched(self, tmp_path: Path):
        """Already-resolved escalations are not re-dismissed."""
        queue = EscalationQueue(tmp_path / 'queue')

        pending = _make_escalation('esc-1-1')
        queue.submit(pending)

        already_resolved = _make_escalation('esc-2-1')
        queue.submit(already_resolved)
        queue.resolve('esc-2-1', 'Fixed manually', dismiss=False)

        count = queue.dismiss_all_pending('Stale from prior run')

        assert count == 1  # only the pending one

        resolved_esc = queue.get('esc-2-1')
        assert resolved_esc is not None
        assert resolved_esc.status == 'resolved'
        assert resolved_esc.resolution == 'Fixed manually'

    def test_dismissed_escalation_not_touched(self, tmp_path: Path):
        """Already-dismissed escalations are not re-dismissed."""
        queue = EscalationQueue(tmp_path / 'queue')

        pending = _make_escalation('esc-1-1')
        queue.submit(pending)

        already_dismissed = _make_escalation('esc-2-1')
        queue.submit(already_dismissed)
        queue.resolve('esc-2-1', 'User dismissed earlier', dismiss=True)

        count = queue.dismiss_all_pending('Stale from prior run')

        assert count == 1  # only the pending one

        dismissed_esc = queue.get('esc-2-1')
        assert dismissed_esc is not None
        assert dismissed_esc.status == 'dismissed'
        assert dismissed_esc.resolution == 'User dismissed earlier'  # unchanged

    def test_resolution_message_preserved(self, tmp_path: Path):
        """Resolution message is preserved on dismissed escalations.

        The caller's message is now a PREFIX rather than the whole string:
        per-record pending age is always recorded alongside it (task 3172
        ASK A), so a swept record carries how long it had been waiting.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1'))

        msg = 'Auto-dismissed: orchestrator restarted, stale from prior run'
        queue.dismiss_all_pending(msg)

        esc = queue.get('esc-1-1')
        assert esc is not None
        assert esc.resolution is not None
        assert esc.resolution.startswith(msg)
        assert _pending_secs(esc.resolution) is not None

    def test_mixed_statuses_only_pending_dismissed(self, tmp_path: Path):
        """With a mix of pending/resolved/dismissed, only pending ones are dismissed."""
        queue = EscalationQueue(tmp_path / 'queue')

        queue.submit(_make_escalation('esc-1-1'))  # pending
        queue.submit(_make_escalation('esc-2-1'))  # pending

        queue.submit(_make_escalation('esc-3-1'))
        queue.resolve('esc-3-1', 'resolved already', dismiss=False)

        queue.submit(_make_escalation('esc-4-1'))
        queue.resolve('esc-4-1', 'dismissed already', dismiss=True)

        count = queue.dismiss_all_pending('Stale from prior run')

        assert count == 2  # esc-1-1 and esc-2-1

        assert queue.get('esc-1-1').status == 'dismissed'  # type: ignore[union-attr]
        assert queue.get('esc-2-1').status == 'dismissed'  # type: ignore[union-attr]
        assert queue.get('esc-3-1').status == 'resolved'  # type: ignore[union-attr]
        assert queue.get('esc-4-1').status == 'dismissed'  # type: ignore[union-attr]
        assert queue.get('esc-4-1').resolution == 'dismissed already'  # type: ignore[union-attr]


class TestDismissAllPendingAgeAware:
    """dismiss_all_pending() records pending age and stamps long strands distinctly.

    The origin incident (task 3172): a restart swept esc-5189-7, pending 20h58m
    with a workflow parked on it, using the same fixed resolution string and the
    same 'benign' class as esc-5685-1, pending ~90s.  The two records were
    indistinguishable afterwards, so a 20h strand read as ordinary restart
    noise.  These tests pin that they are now distinguishable.
    """

    STRAND_AGE_SECS = 75480.0  # 20h58m — esc-5189-7
    FRESH_AGE_SECS = 90.0  # ~90s — esc-5685-1
    THRESHOLD_SECS = 600.0

    def _seed(self, tmp_path: Path) -> EscalationQueue:
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(
            _aged_escalation(
                'esc-5189-7', age_secs=self.STRAND_AGE_SECS, task_id='5189', severity='blocking'
            )
        )
        queue.submit(
            _aged_escalation('esc-5685-1', age_secs=self.FRESH_AGE_SECS, task_id='5685')
        )
        queue.submit(_aged_escalation('esc-9-1', age_secs=self.STRAND_AGE_SECS, task_id='9', level=1))
        return queue

    def test_returns_plain_int_count_of_dismissed_l0s(self, tmp_path: Path):
        """Return type stays a plain int — the L1 is not counted."""
        queue = self._seed(tmp_path)

        count = queue.dismiss_all_pending('Stale from prior run', strand_age_secs=self.THRESHOLD_SECS)

        assert type(count) is int
        assert count == 2

    def test_level_1_escalation_untouched(self, tmp_path: Path):
        """A 20h-old L1 is still preserved across the age-aware sweep."""
        queue = self._seed(tmp_path)

        queue.dismiss_all_pending('Stale from prior run', strand_age_secs=self.THRESHOLD_SECS)

        l1 = queue.get('esc-9-1')
        assert l1 is not None
        assert l1.status == 'pending'
        assert l1.resolution_class is None

    def test_strand_and_fresh_record_get_distinguishable_classes(self, tmp_path: Path):
        """THE user-observable signal: the 20h strand and the 90s artifact differ."""
        queue = self._seed(tmp_path)

        queue.dismiss_all_pending('Stale from prior run', strand_age_secs=self.THRESHOLD_SECS)

        strand = queue.get('esc-5189-7')
        fresh = queue.get('esc-5685-1')
        assert strand is not None and fresh is not None
        assert strand.resolution_class == 'stale-strand'
        assert fresh.resolution_class == 'benign'
        assert strand.resolution_class != fresh.resolution_class

    def test_effective_benign_reads_both_stamps_verbatim(self, tmp_path: Path):
        """The dashboard classifier reads each stamp as stamped, not inferred."""
        queue = self._seed(tmp_path)

        queue.dismiss_all_pending('Stale from prior run', strand_age_secs=self.THRESHOLD_SECS)

        strand = queue.get('esc-5189-7')
        fresh = queue.get('esc-5685-1')
        assert strand is not None and fresh is not None
        assert effective_benign(strand) == ('stale-strand', 'stamped')
        assert effective_benign(fresh) == ('benign', 'stamped')

    def test_both_resolutions_keep_caller_message_and_record_pending_age(self, tmp_path: Path):
        """Every dismissed L0 keeps the caller's message and gains its own age."""
        queue = self._seed(tmp_path)
        msg = 'Auto-dismissed: orchestrator restarted — stale from prior run'

        queue.dismiss_all_pending(msg, strand_age_secs=self.THRESHOLD_SECS)

        strand = queue.get('esc-5189-7')
        fresh = queue.get('esc-5685-1')
        assert strand is not None and fresh is not None
        assert strand.resolution is not None and fresh.resolution is not None
        assert strand.resolution.startswith(msg)
        assert fresh.resolution.startswith(msg)
        assert abs(_pending_secs(strand.resolution) - self.STRAND_AGE_SECS) < 5  # type: ignore[operator]
        assert abs(_pending_secs(fresh.resolution) - self.FRESH_AGE_SECS) < 5  # type: ignore[operator]

    def test_resolution_records_severity_alongside_age(self, tmp_path: Path):
        """The durable blocked-ness signal travels with the swept record."""
        queue = self._seed(tmp_path)

        queue.dismiss_all_pending('Stale from prior run', strand_age_secs=self.THRESHOLD_SECS)

        strand = queue.get('esc-5189-7')
        assert strand is not None
        assert strand.resolution is not None
        assert 'severity=blocking' in strand.resolution


class TestDismissAllPendingKeep:
    """``keep`` spares the L0s its predicate selects from the startup sweep.

    The info-L0 router routes info notes before the amnesty and leaves some of
    them pending (a curator hold, or one it could not route); the sweep that
    follows must not dismiss those unread (plans/info-l0-disposition-router-prd.md
    boundary #16).
    """

    THRESHOLD_SECS = 600.0

    def _seed(self, tmp_path: Path) -> EscalationQueue:
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_aged_escalation('esc-1-1', age_secs=90.0, task_id='1', severity='info'))
        queue.submit(_aged_escalation('esc-2-1', age_secs=75480.0, task_id='2', severity='info'))
        queue.submit(_aged_escalation('esc-3-1', age_secs=75480.0, task_id='3'))
        queue.submit(_aged_escalation('esc-4-1', age_secs=90.0, task_id='4'))
        queue.submit(_aged_escalation('esc-5-1', age_secs=75480.0, task_id='5', level=1))
        return queue

    @staticmethod
    def _is_info(esc: Escalation) -> bool:
        return esc.severity == 'info'

    def test_kept_records_stay_pending_and_are_not_counted(self, tmp_path: Path):
        queue = self._seed(tmp_path)

        count = queue.dismiss_all_pending(
            'Stale from prior run', strand_age_secs=self.THRESHOLD_SECS, keep=self._is_info,
        )

        assert count == 2
        for kept_id in ('esc-1-1', 'esc-2-1'):
            kept = queue.get(kept_id)
            assert kept is not None
            assert (kept.status, kept.resolution, kept.resolution_class) == ('pending', None, None)

    def test_records_not_kept_are_swept_with_age_suffix_and_strand_stamp(self, tmp_path: Path):
        queue = self._seed(tmp_path)

        queue.dismiss_all_pending(
            'Stale from prior run', strand_age_secs=self.THRESHOLD_SECS, keep=self._is_info,
        )

        strand, fresh = queue.get('esc-3-1'), queue.get('esc-4-1')
        assert strand is not None and fresh is not None
        assert (strand.status, strand.resolution_class) == ('dismissed', 'stale-strand')
        assert (fresh.status, fresh.resolution_class) == ('dismissed', 'benign')
        assert _pending_secs(fresh.resolution or '') is not None

    def test_keep_none_sweeps_every_pending_l0_as_before(self, tmp_path: Path):
        queue = self._seed(tmp_path)

        count = queue.dismiss_all_pending('Stale from prior run', keep=None)

        assert count == 4
        for esc_id in ('esc-1-1', 'esc-2-1', 'esc-3-1', 'esc-4-1'):
            swept = queue.get(esc_id)
            assert swept is not None
            assert swept.status == 'dismissed'

    @pytest.mark.parametrize('keep', [None, lambda esc: True])
    def test_level_1_is_preserved_either_way(self, tmp_path: Path, keep):
        queue = self._seed(tmp_path)

        queue.dismiss_all_pending('Stale from prior run', keep=keep)

        level_1 = queue.get('esc-5-1')
        assert level_1 is not None
        assert level_1.status == 'pending'


def _peer_resolves(
    peer: EscalationQueue, esc_id: str, peer_wrote: list[Escalation],
) -> Callable[[Escalation], bool]:
    """A ``keep`` predicate through which *peer* resolves *esc_id* first, keeping nothing.

    The record as the peer left it on disk is appended to *peer_wrote*.
    """

    def keep(esc: Escalation) -> bool:
        if esc.id == esc_id:
            peer.resolve(esc_id, 'Fixed by a peer process', resolved_by='steward')
            written = peer.get(esc_id)
            assert written is not None
            peer_wrote.append(written)
        return False

    return keep


class TestDismissAllPendingCountsOnlyAppliedDismissals:
    """A record a concurrent writer resolves between get_pending() and resolve() is not counted.

    ``keep`` is the injection point: it runs on each snapshot record before that
    record's resolve(), so a real peer queue resolving there lands in the window.
    """

    def test_record_resolved_by_a_peer_mid_sweep_is_not_counted(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'queue')
        peer = EscalationQueue(tmp_path / 'queue')
        for task_id in ('1', '2', '3'):
            queue.submit(_make_escalation(f'esc-{task_id}-1', task_id=task_id))

        peer_wrote: list[Escalation] = []

        count = queue.dismiss_all_pending(
            'Stale from prior run', keep=_peer_resolves(peer, 'esc-2-1', peer_wrote),
        )

        assert count == 2, f'only the two records this sweep dismissed count: {count}'
        assert [(e.status, e.resolved_by, e.resolution) for e in peer_wrote] == [
            ('resolved', 'steward', 'Fixed by a peer process'),
        ], peer_wrote
        assert queue.get('esc-2-1') == peer_wrote[0], (
            'the late sweep resolve left the peer-resolved record untouched'
        )
        for esc_id in ('esc-1-1', 'esc-3-1'):
            swept = queue.get(esc_id)
            assert swept is not None
            assert (swept.status, swept.resolved_by) == ('dismissed', 'auto-dismissed'), (
                f'{esc_id} was dismissed by this sweep: {swept}'
            )

    def test_peer_resolved_strand_is_not_tallied_as_a_stale_strand(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ):
        queue = EscalationQueue(tmp_path / 'queue')
        peer = EscalationQueue(tmp_path / 'queue')
        queue.submit(_aged_escalation('esc-1-1', age_secs=75480.0, task_id='1'))
        queue.submit(_aged_escalation('esc-2-1', age_secs=75480.0, task_id='2'))
        queue.submit(_aged_escalation('esc-3-1', age_secs=90.0, task_id='3'))

        peer_wrote: list[Escalation] = []

        with caplog.at_level(logging.INFO, logger='escalation.queue'):
            count = queue.dismiss_all_pending(
                'Stale from prior run',
                strand_age_secs=600.0,
                keep=_peer_resolves(peer, 'esc-2-1', peer_wrote),
            )

        assert count == 2, f'only the two records this sweep dismissed count: {count}'
        assert [(e.resolved_by, e.resolution_class) for e in peer_wrote] == [
            ('steward', default_resolution_class_for_resolver('steward')),
        ], peer_wrote
        assert queue.get('esc-2-1') == peer_wrote[0], (
            'the late sweep resolve neither re-stamped nor otherwise touched the peer-resolved strand'
        )
        sweep_lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith('Dismissed ')]
        assert len(sweep_lines) == 1, f'one sweep INFO line expected: {sweep_lines}'
        assert 'Dismissed 2 stale L0 escalation(s)' in sweep_lines[0], sweep_lines
        assert '(1 stale-strand)' in sweep_lines[0], sweep_lines


class TestAmendmentRoom:
    """``amendment_room`` is zero exactly when the next amend would shed the oldest."""

    @staticmethod
    def _room(queue: EscalationQueue) -> int:
        record = queue.get('esc-1-1')
        assert record is not None
        return amendment_room(record)

    def test_room_counts_down_to_the_amend_that_sheds(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1', task_id='1', level=1))

        rooms = []
        for i in range(MAX_AMENDMENTS):
            rooms.append(self._room(queue))
            assert queue.amend('esc-1-1', summary=f'pass {i}', agent_role='test')['dropped'] == 0

        assert rooms == list(range(MAX_AMENDMENTS, 0, -1))
        assert self._room(queue) == 0
        assert queue.amend('esc-1-1', summary='one more', agent_role='test')['dropped'] == 1
        assert self._room(queue) == 0


class TestDismissAllPendingAgeAwareDegrades:
    """The age-aware sweep degrades honestly — loudly, and never into a false strand.

    Clearing stale L0s at startup must still happen even when a record's
    timestamp cannot be aged; what must NOT happen is a malformed record being
    silently promoted to 'stale-strand' by a floor sentinel, or dropped in
    silence (task 3172).
    """

    THRESHOLD_SECS = 600.0

    def test_unparseable_timestamp_is_still_dismissed(self, tmp_path: Path):
        """A garbage timestamp does not stop the record from being swept."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-7-1', task_id='7')
        esc.timestamp = 'not-a-timestamp'
        queue.submit(esc)

        count = queue.dismiss_all_pending('Stale from prior run', strand_age_secs=self.THRESHOLD_SECS)

        assert count == 1
        swept = queue.get('esc-7-1')
        assert swept is not None
        assert swept.status == 'dismissed'

    def test_unparseable_timestamp_is_never_stamped_stale_strand(self, tmp_path: Path):
        """A malformed record must not read as maximally stale.

        The parse fallback sorts an unparseable record as NEWEST, so a corrupt
        timestamp can never be mislabelled a 20h strand.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-7-1', task_id='7')
        esc.timestamp = 'not-a-timestamp'
        queue.submit(esc)

        queue.dismiss_all_pending('Stale from prior run', strand_age_secs=self.THRESHOLD_SECS)

        swept = queue.get('esc-7-1')
        assert swept is not None
        assert swept.resolution_class != 'stale-strand'
        assert swept.resolution_class == 'benign'

    def test_unparseable_timestamp_carries_no_age_token(self, tmp_path: Path):
        """No age is claimed for a record whose age is unknowable."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-7-1', task_id='7')
        esc.timestamp = 'not-a-timestamp'
        queue.submit(esc)

        msg = 'Stale from prior run'
        queue.dismiss_all_pending(msg, strand_age_secs=self.THRESHOLD_SECS)

        swept = queue.get('esc-7-1')
        assert swept is not None
        assert swept.resolution is not None
        assert swept.resolution.startswith(msg)
        assert _pending_secs(swept.resolution) is None

    def test_unparseable_timestamp_logs_a_warning(self, tmp_path: Path, caplog):
        """The skip is LOUD — a warning names the offending escalation."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-7-1', task_id='7')
        esc.timestamp = 'not-a-timestamp'
        queue.submit(esc)

        with caplog.at_level(logging.WARNING):
            queue.dismiss_all_pending('Stale from prior run', strand_age_secs=self.THRESHOLD_SECS)

        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert any('esc-7-1' in m for m in warnings), warnings

    def test_naive_timestamp_is_treated_as_utc(self, tmp_path: Path):
        """A tz-naive stamp is read as UTC, not misread as ancient.

        The record is deliberately RECENT: if a naive stamp were mishandled it
        would age out to something enormous and be mis-stamped a strand.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-8-1', task_id='8')
        esc.timestamp = (datetime.now(UTC) - timedelta(seconds=90)).replace(tzinfo=None).isoformat()
        queue.submit(esc)

        count = queue.dismiss_all_pending('Stale from prior run', strand_age_secs=self.THRESHOLD_SECS)

        assert count == 1
        swept = queue.get('esc-8-1')
        assert swept is not None
        assert swept.status == 'dismissed'
        assert swept.resolution_class == 'benign'
        assert swept.resolution_class != 'stale-strand'
        assert abs(_pending_secs(swept.resolution) - 90) < 5  # type: ignore[operator]

    def test_omitted_threshold_preserves_pre_3172_classification(self, tmp_path: Path):
        """Opt-in default: without strand_age_secs a 20h L0 is still 'benign'.

        A caller that has not been considered cannot be silently reclassified.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_aged_escalation('esc-5189-7', age_secs=75480.0, task_id='5189'))

        count = queue.dismiss_all_pending('Stale from prior run')

        assert count == 1
        swept = queue.get('esc-5189-7')
        assert swept is not None
        assert swept.resolution_class == 'benign'
        assert effective_benign(swept) == ('benign', 'stamped')

    def test_resolve_failure_does_not_abort_the_age_aware_sweep(self, tmp_path: Path):
        """One raising record cannot cost the others their dismissal or the count."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_aged_escalation('esc-1-1', age_secs=75480.0, task_id='1'))
        queue.submit(_aged_escalation('esc-2-1', age_secs=75480.0, task_id='2'))
        queue.submit(_aged_escalation('esc-3-1', age_secs=90.0, task_id='3'))

        original_resolve = queue.resolve

        def patched_resolve(esc_id: str, resolution: str, dismiss: bool = False, **kwargs):
            if esc_id == 'esc-2-1':
                raise OSError('disk full')
            return original_resolve(esc_id, resolution, dismiss=dismiss, **kwargs)

        with patch.object(queue, 'resolve', side_effect=patched_resolve):
            count = queue.dismiss_all_pending(
                'Stale from prior run', strand_age_secs=self.THRESHOLD_SECS
            )

        assert count == 2
        assert queue.get('esc-1-1').resolution_class == 'stale-strand'  # type: ignore[union-attr]
        assert queue.get('esc-3-1').resolution_class == 'benign'  # type: ignore[union-attr]
        assert queue.get('esc-2-1').status == 'pending'  # type: ignore[union-attr]


class TestDismissAllPendingResilience:
    """EscalationQueue.dismiss_all_pending() is resilient to per-item resolve() failures."""

    def test_resolve_failure_does_not_abort_loop(self, tmp_path: Path):
        """If resolve() raises on one item, the remaining items are still dismissed."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1', task_id='1'))
        queue.submit(_make_escalation('esc-2-1', task_id='2'))
        queue.submit(_make_escalation('esc-3-1', task_id='3'))

        # Patch resolve() so it raises OSError for esc-2-1, succeeds for others
        original_resolve = queue.resolve

        def patched_resolve(esc_id: str, resolution: str, dismiss: bool = False, **kwargs):
            if esc_id == 'esc-2-1':
                raise OSError('disk full')
            return original_resolve(esc_id, resolution, dismiss=dismiss, **kwargs)

        with patch.object(queue, 'resolve', side_effect=patched_resolve):
            count = queue.dismiss_all_pending('Stale from prior run')

        # Only 2 of 3 succeeded (esc-2-1 failed)
        assert count == 2

    def test_resolve_failure_count_reflects_successes_only(self, tmp_path: Path):
        """Returned count only reflects successfully dismissed escalations."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1', task_id='1'))
        queue.submit(_make_escalation('esc-2-1', task_id='2'))

        original_resolve = queue.resolve

        def patched_resolve(esc_id: str, resolution: str, dismiss: bool = False, **kwargs):
            if esc_id == 'esc-1-1':
                raise OSError('permission denied')
            return original_resolve(esc_id, resolution, dismiss=dismiss, **kwargs)

        with patch.object(queue, 'resolve', side_effect=patched_resolve):
            count = queue.dismiss_all_pending('Stale from prior run')

        assert count == 1  # only esc-2-1 succeeded

    def test_resolve_failure_does_not_propagate(self, tmp_path: Path):
        """An OSError from resolve() does not propagate to the caller."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1', task_id='1'))

        def always_fail(esc_id: str, resolution: str, dismiss: bool = False):
            raise OSError('disk full')

        with patch.object(queue, 'resolve', side_effect=always_fail):
            # Must not raise
            count = queue.dismiss_all_pending('Stale from prior run')

        assert count == 0


class TestDismissAllPendingPreservesL1:
    """EscalationQueue.dismiss_all_pending() must NOT dismiss level-1 escalations."""

    def test_dismiss_all_pending_skips_level_1_escalations(self, tmp_path: Path):
        """L0 escalation is dismissed; L1 escalation remains pending — count is 1."""
        queue = EscalationQueue(tmp_path / 'queue')
        l0 = _make_escalation('esc-l0-1', task_id='1', level=0)
        l1 = _make_escalation('esc-l1-1', task_id='2', level=1)
        queue.submit(l0)
        queue.submit(l1)

        count = queue.dismiss_all_pending('Auto-dismissed: orchestrator restarted')

        assert count == 1

        updated_l0 = queue.get('esc-l0-1')
        assert updated_l0 is not None
        assert updated_l0.status == 'dismissed'

        updated_l1 = queue.get('esc-l1-1')
        assert updated_l1 is not None
        assert updated_l1.status == 'pending'
        assert updated_l1.resolved_at is None
        assert updated_l1.resolved_by is None

    def test_dismiss_all_pending_only_l1_returns_zero(self, tmp_path: Path):
        """Queue with only an L1 escalation: dismiss_all_pending returns 0, L1 stays pending."""
        queue = EscalationQueue(tmp_path / 'queue')
        l1 = _make_escalation('esc-l1-1', task_id='1', level=1)
        queue.submit(l1)

        count = queue.dismiss_all_pending('Auto-dismissed: orchestrator restarted')

        assert count == 0

        updated_l1 = queue.get('esc-l1-1')
        assert updated_l1 is not None
        assert updated_l1.status == 'pending'

    def test_dismiss_all_pending_idempotent_with_l1(self, tmp_path: Path):
        """Calling dismiss_all_pending twice is safe: second call returns 0, L1 is unmodified."""
        queue = EscalationQueue(tmp_path / 'queue')
        l0 = _make_escalation('esc-l0-1', task_id='1', level=0)
        l1 = _make_escalation('esc-l1-1', task_id='2', level=1)
        queue.submit(l0)
        queue.submit(l1)

        first = queue.dismiss_all_pending('Auto-dismissed: orchestrator restarted')
        assert first == 1

        # Second call — no pending L0s remain; L1 is untouched.
        second = queue.dismiss_all_pending('Auto-dismissed: orchestrator restarted')
        assert second == 0

        # L1 status/resolved_at/resolved_by are unchanged across both calls.
        updated_l1 = queue.get('esc-l1-1')
        assert updated_l1 is not None
        assert updated_l1.status == 'pending'
        assert updated_l1.resolved_at is None
        assert updated_l1.resolved_by is None


class TestGetArchiveFallback:
    """EscalationQueue.get() falls back to the archive when the root path is missing."""

    def test_get_returns_archived_escalation_after_resolve(self, tmp_path: Path):
        """After resolve(), queue.get(id) returns the escalation from the archive."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'Archive fallback works')

        # File has been moved to archive — root path no longer exists
        assert not (queue.queue_dir / 'esc-1-1.json').exists()

        # get() must still return the escalation
        result = queue.get('esc-1-1')
        assert result is not None
        assert result.status == 'resolved'
        assert result.resolution == 'Archive fallback works'


class TestGetWithDuplicateArchiveCandidates:
    """get() must warn and pick the newest when multiple archive files share one id."""

    def test_get_with_duplicate_archive_files_logs_warning_and_returns_newest(
        self, tmp_path: Path, caplog,
    ):
        """When two archive files exist for the same id, get() warns (at logger \
`escalation.queue`, mentioning the id) and returns the newest.

        The exact contents of the warning message (paths, phrasing) are an
        implementation detail and intentionally NOT pinned by this test.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Manually create two archive files for the same id under different dated subdirs.
        # Neither file exists in queue_dir root (simulating a duplicate-archive state).
        older_dir = queue.queue_dir / 'archive' / '2025-01-01'
        newer_dir = queue.queue_dir / 'archive' / '2025-06-15'
        older_dir.mkdir(parents=True, exist_ok=True)
        newer_dir.mkdir(parents=True, exist_ok=True)

        older_esc = _make_escalation('esc-1-1', status='resolved')
        older_esc.resolution = 'older'
        (older_dir / 'esc-1-1.json').write_text(older_esc.to_json())

        newer_esc = _make_escalation('esc-1-1', status='resolved')
        newer_esc.resolution = 'newer'
        (newer_dir / 'esc-1-1.json').write_text(newer_esc.to_json())

        # Confirm setup: no root file, two archive files
        assert not (queue.queue_dir / 'esc-1-1.json').exists()
        archive_files = list((queue.queue_dir / 'archive').rglob('esc-1-1.json'))
        assert len(archive_files) == 2

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            result = queue.get('esc-1-1')

        # (a) Must return the newest (2025-06-15), not arbitrary candidates[0]
        assert result is not None
        assert result.resolution == 'newer', (
            f"Expected resolution='newer' (from 2025-06-15 dir), got {result.resolution!r}"
        )

        # (b) A WARNING must be emitted at logger 'escalation.queue' mentioning the id.
        # The exact message format (including whether full paths are embedded) is
        # not part of the test contract — it is an implementation detail of the
        # warn-and-pick-newest path.
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'escalation.queue'
        ]
        assert warning_records, (
            f"Expected a WARNING at logger 'escalation.queue'; got records: {caplog.records}"
        )
        assert any('esc-1-1' in r.message for r in warning_records), (
            f'Expected a WARNING mentioning esc-1-1; got: {[r.message for r in warning_records]}'
        )


class TestGetByTaskFindsRecordsWhoseStemDoesNotEncodeTaskId:
    """get_by_task must find a record whose FILENAME does not encode its task_id.

    ``make_id``'s argument is an id-namespace key, not a task_id, so a record's
    stem need not start with ``esc-{task_id}-``.  The production sites that
    diverge, and the design history, live in
    ``escalation/queue.py::EscalationQueue.make_id``.

    THE BOUNDARY THIS TEST DRAWS: it forbids scoping ``get_by_task``'s glob to
    ``f'esc-{task_id}-*.json'``, in whole or for some class of task id (ruling
    esc-3999-2).  ``get_by_task`` must glob the unscoped ``esc-*.json`` and
    filter on the STORED ``task_id`` field.

    GREEN on arrival — it characterises existing correct behaviour — so its
    honest RED is a MUTATION check: swap both globs to the scoped form and every
    case must go red.
    """

    DIVERGENT_SPECIMENS = [
        pytest.param('esc-curator-1', 'task-curator', id='synthetic-anchor-task-id'),
        pytest.param('esc-ticket-janitor-1', '2859', id='real-numeric-task-id'),
    ]

    def _esc(self, esc_id: str, task_id: str) -> Escalation:
        return Escalation(
            id=esc_id,
            task_id=task_id,
            agent_role='curator',
            severity='info',
            category='cleanup_needed',
            summary='curator surfaced a ticket',
        )

    @pytest.mark.parametrize(('divergent_id', 'task_id'), DIVERGENT_SPECIMENS)
    def test_pending_divergent_stem_is_found_by_stored_task_id(
        self, tmp_path: Path, divergent_id: str, task_id: str,
    ):
        """Both stem families for one task_id come back from get_by_task."""
        queue = EscalationQueue(tmp_path / 'queue')
        matching_id = f'esc-{task_id}-1'
        queue.submit(self._esc(divergent_id, task_id))
        queue.submit(self._esc(matching_id, task_id))

        results = queue.get_by_task(task_id)

        assert {e.id for e in results} == {divergent_id, matching_id}, (
            'get_by_task filters on the STORED task_id field, not on the '
            f'filename: got {sorted(e.id for e in results)}'
        )

    @pytest.mark.parametrize(('divergent_id', 'task_id'), DIVERGENT_SPECIMENS)
    def test_archived_divergent_stem_is_still_found(
        self, tmp_path: Path, divergent_id: str, task_id: str,
    ):
        """The archive tier must not lose the divergent record either."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(self._esc(divergent_id, task_id))
        queue.submit(self._esc(f'esc-{task_id}-1', task_id))
        queue.resolve(divergent_id, 'handled')

        assert not (queue.queue_dir / f'{divergent_id}.json').exists()

        results = queue.get_by_task(task_id)

        assert divergent_id in {e.id for e in results}, (
            'an ARCHIVED divergent-stem record must still be found by its stored '
            f'task_id: got {sorted(e.id for e in results)}'
        )


class TestGetByTaskAcrossArchive:
    """get_by_task() two-tier scan: hot path skips archive; broad path includes it."""

    def _setup_mixed_queue(self, tmp_path: Path):
        """Return (queue, esc_a_resolved, esc_b_pending) for task '42'."""
        queue = EscalationQueue(tmp_path / 'queue')
        # Escalation A: submitted and resolved (will be archived)
        queue.submit(_make_escalation('esc-42-1', task_id='42'))
        queue.resolve('esc-42-1', 'Fixed it')
        # Escalation B: submitted, stays pending
        queue.submit(_make_escalation('esc-42-2', task_id='42'))
        return queue

    def test_get_by_task_no_filter_includes_archived(self, tmp_path: Path):
        """get_by_task(task_id) with no status filter returns pending AND archived."""
        queue = self._setup_mixed_queue(tmp_path)

        results = queue.get_by_task('42')

        ids = {e.id for e in results}
        assert 'esc-42-1' in ids  # archived / resolved
        assert 'esc-42-2' in ids  # still pending

    def test_get_by_task_status_pending_excludes_archive(self, tmp_path: Path):
        """get_by_task(task_id, status='pending') only returns files in queue root."""
        queue = self._setup_mixed_queue(tmp_path)

        results = queue.get_by_task('42', status='pending')

        ids = {e.id for e in results}
        assert 'esc-42-2' in ids   # pending — in root
        assert 'esc-42-1' not in ids  # resolved / archived

    def test_get_pending_excludes_archive(self, tmp_path: Path):
        """get_pending() does not scan the archive directory."""
        queue = self._setup_mixed_queue(tmp_path)

        results = queue.get_pending()

        ids = {e.id for e in results}
        assert 'esc-42-2' in ids   # pending — in root
        assert 'esc-42-1' not in ids  # resolved / archived


class TestResolveArchives:
    """EscalationQueue.resolve() moves the file into archive/YYYY-MM-DD/ after resolution.

    The implementation uses a two-step approach:
      1. Atomically write the resolved JSON to queue_dir/{id}.json (tmp+rename).
      2. Best-effort os.replace() into archive/YYYY-MM-DD/{id}.json.
    If step 2 fails, the resolved file stays in queue_dir — still readable by
    get() — so the resolution is never lost.  This is intentionally more robust
    than writing directly to the archive dir: a failed archive write would leave
    the file in queue_dir as *pending* rather than as *resolved*.
    """

    def test_resolve_moves_file_to_dated_archive_subdir(self, tmp_path: Path):
        """After resolve(), the esc-*.json is in archive/<date>/ not the queue root."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'All good')

        # (a) File no longer in queue root
        assert not (queue.queue_dir / 'esc-1-1.json').exists()

        # (b) File is in the archive under the correct date
        # Derive expected directory from the resolved_at that was written to disk
        archived_files = list((queue.queue_dir / 'archive').rglob('esc-1-1.json'))
        assert len(archived_files) == 1
        archived_path = archived_files[0]

        # (c) The archived JSON parses back correctly
        data = json.loads(archived_path.read_text())
        assert data['status'] == 'resolved'
        assert data['resolution'] == 'All good'

        # (d) The parent directory name matches the date in resolved_at
        resolved_at = data['resolved_at']
        expected_date = resolved_at[:10]  # YYYY-MM-DD prefix
        assert archived_path.parent.name == expected_date

    def test_resolve_archive_failure_leaves_file_in_queue_root(
        self, tmp_path: Path, caplog,
    ):
        """When the archive move (os.replace) fails, resolve() still succeeds.

        Contract (the except OSError arm at queue.py:~180):
        - resolve() returns the resolved Escalation.
        - The file stays in queue_dir (readable by get()).
        - A WARNING is emitted naming the escalation.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1'))

        with patch('os.replace', side_effect=OSError('cross-device link')), caplog.at_level(logging.WARNING, logger='escalation.queue'):
            result = queue.resolve('esc-1-1', 'Force archive failure')

        # resolve() must return the updated escalation despite the OSError
        assert result is not None
        assert result.status == 'resolved'
        assert result.resolution == 'Force archive failure'

        # File must remain readable from queue root (archive move failed → stayed)
        from_queue = queue.get('esc-1-1')
        assert from_queue is not None
        assert from_queue.status == 'resolved'

        # A warning naming the escalation ID must have been logged
        warning_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any('esc-1-1' in msg for msg in warning_messages), (
            f'Expected a warning mentioning esc-1-1; got: {warning_messages}'
        )


class TestSubmitResolved:
    """EscalationQueue.submit_resolved() — atomic single-write, single-callback resolution.

    Writes the escalation directly in resolved state (no transient pending file),
    fires only _resolve_callback (not _notify_callback), and archives the file.

    All five tests FAIL until submit_resolved is added to EscalationQueue (step-4).
    """

    def test_submit_resolved_writes_file_with_resolved_status(self, tmp_path: Path):
        """(a) After submit_resolved, queue.get(id) returns status='resolved'."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        queue.submit_resolved(esc, 'auto: terminal', resolved_by='escalation-mcp-pre-submit-check')

        result = queue.get(esc.id)
        assert result is not None, f"Escalation {esc.id} not found after submit_resolved"
        assert result.status == 'resolved', f"Expected 'resolved', got: {result.status}"

    def test_submit_resolved_returns_escalation_with_resolved_fields(self, tmp_path: Path):
        """(b) submit_resolved returns the Escalation with all resolved fields populated."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        result = queue.submit_resolved(
            esc, 'auto: terminal', resolved_by='escalation-mcp-pre-submit-check'
        )

        assert result.status == 'resolved', f"Expected status='resolved', got: {result.status}"
        assert result.resolution == 'auto: terminal', (
            f"Expected resolution='auto: terminal', got: {result.resolution}"
        )
        assert result.resolved_by == 'escalation-mcp-pre-submit-check', (
            f"Expected resolved_by='escalation-mcp-pre-submit-check', got: {result.resolved_by}"
        )
        assert result.resolved_at is not None, "Expected resolved_at to be set (ISO 8601 string)"
        # Sanity-check ISO 8601 prefix: YYYY-MM-DD
        assert result.resolved_at[:4].isdigit() and result.resolved_at[4] == '-', (
            f"resolved_at does not look like ISO 8601: {result.resolved_at!r}"
        )

    def test_submit_resolved_fires_resolve_callback(self, tmp_path: Path):
        """(c) submit_resolved fires _resolve_callback exactly once with the escalation."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        fired: list[str] = []
        queue.set_resolve_callback(lambda e: fired.append(e.id))

        queue.submit_resolved(esc, 'auto: terminal', resolved_by='escalation-mcp-pre-submit-check')

        assert fired == [esc.id], (
            f"Expected resolve callback fired once with {esc.id!r}, got: {fired}"
        )

    def test_submit_resolved_does_not_fire_notify_callback(self, tmp_path: Path):
        """(d) submit_resolved must NOT fire _notify_callback (single-callback contract)."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        notified: list[str] = []
        queue.set_notify_callback(lambda e: notified.append(e.id))

        queue.submit_resolved(esc, 'auto: terminal', resolved_by='escalation-mcp-pre-submit-check')

        assert notified == [], (
            f"Expected notify callback NOT fired, but got: {notified}"
        )

    def test_submit_resolved_archives_file(self, tmp_path: Path):
        """(e) After submit_resolved, file is moved to archive/YYYY-MM-DD/, not in queue root."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        queue.submit_resolved(esc, 'auto: terminal', resolved_by='escalation-mcp-pre-submit-check')

        # File must not be in queue root
        assert not (queue.queue_dir / f'{esc.id}.json').exists(), (
            f"Expected {esc.id}.json to be moved to archive, but still in queue root"
        )

        # File must be in the archive under a dated subdir
        archived_files = list((queue.queue_dir / 'archive').rglob(f'{esc.id}.json'))
        assert len(archived_files) == 1, (
            f"Expected exactly 1 archive file for {esc.id}, got: {archived_files}"
        )
        # Parent dir name must match the date prefix of resolved_at
        archived_path = archived_files[0]
        assert esc.resolved_at is not None
        expected_date = esc.resolved_at[:10]  # YYYY-MM-DD
        assert archived_path.parent.name == expected_date, (
            f"Expected archive dir '{expected_date}', got '{archived_path.parent.name}'"
        )

    def test_submit_resolved_archive_failure_keeps_file_in_queue_dir(
        self, tmp_path: Path, caplog,
    ):
        """When the archive os.replace fails, submit_resolved still succeeds.

        Contract (mirrors TestResolveArchives.test_resolve_archive_failure_*):
        - submit_resolved() returns the resolved Escalation.
        - The file stays in queue_dir root (readable by get()).
        - A WARNING is emitted naming the escalation ID.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        with patch('os.replace', side_effect=OSError('cross-device link')), \
             caplog.at_level(logging.WARNING, logger='escalation.queue'):
            result = queue.submit_resolved(esc, 'auto: terminal', resolved_by='test')

        # submit_resolved must return the updated escalation despite the OSError
        assert result is not None
        assert result.status == 'resolved'
        assert result.resolution == 'auto: terminal'

        # File must remain readable from queue root (archive move failed → stayed)
        from_queue = queue.get('esc-1-1')
        assert from_queue is not None
        assert from_queue.status == 'resolved'

        # A warning naming the escalation ID must have been logged
        warning_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any('esc-1-1' in msg for msg in warning_messages), (
            f'Expected a warning mentioning esc-1-1; got: {warning_messages}'
        )

    def test_submit_resolved_explicit_resolution_class_round_trips(self, tmp_path: Path):
        """submit_resolved(..., resolution_class='benign') stamps and round-trips."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        queue.submit_resolved(
            esc, 'auto: terminal',
            resolved_by='escalation-mcp-pre-submit-check',
            resolution_class='benign',
        )

        result = queue.get('esc-1-1')
        assert result is not None
        assert result.resolution_class == 'benign', (
            f"Expected resolution_class='benign', got: {result.resolution_class!r}"
        )

    @pytest.mark.parametrize('cls', _INFO_L0_DISPOSITION_CLASSES)
    def test_submit_resolved_accepts_info_l0_disposition_class(self, tmp_path: Path, cls: str):
        """submit_resolved(..., resolution_class=<info-L0 disposition class>) stamps and
        round-trips (plans/info-l0-disposition-router-prd.md D14)."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        queue.submit_resolved(esc, 'text', resolved_by='info-l0-router', resolution_class=cls)

        result = queue.get('esc-1-1')
        assert result is not None
        assert result.resolution_class == cls

    def test_submit_resolved_defaults_resolution_class_per_resolved_by(self, tmp_path: Path):
        """submit_resolved(..., resolved_by=<reaper-sweep resolver>, no explicit class)
        stamps 'benign' via the same default_resolution_class_for_resolver helper
        resolve() uses — one classification site for both terminal-write paths."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        queue.submit_resolved(esc, 'auto: terminal', resolved_by='auto-dismissed')

        result = queue.get('esc-1-1')
        assert result is not None
        assert result.resolution_class == 'benign', (
            f"Expected resolution_class='benign', got: {result.resolution_class!r}"
        )

    def test_submit_resolved_leaves_resolution_class_none_when_unstamped(self, tmp_path: Path):
        """submit_resolved(..., resolved_by=<non-reaper-sweep>, no explicit class)
        leaves resolution_class None (falls to the read-time effective_benign proxy)."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        queue.submit_resolved(
            esc, 'auto: terminal', resolved_by='escalation-mcp-pre-submit-check'
        )

        result = queue.get('esc-1-1')
        assert result is not None
        assert result.resolution_class is None

    def test_submit_resolved_rejects_invalid_resolution_class(self, tmp_path: Path):
        """submit_resolved(..., resolution_class='meh') raises ValueError naming the
        legal values and leaves *escalation* completely unmutated (INV-1) — the
        record is never written to the queue at all."""
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        with pytest.raises(ValueError, match='benign'):
            queue.submit_resolved(esc, 'auto: terminal', resolution_class='meh')

        assert esc.status == 'pending', (
            f"Expected the passed-in escalation to remain unmutated on rejection; "
            f"got status={esc.status!r}"
        )
        assert esc.resolution_class is None
        assert queue.get('esc-1-1') is None, (
            'Expected nothing persisted to the queue on rejection'
        )

    def test_submit_resolved_resolve_callback_exception_does_not_propagate(
        self, tmp_path: Path, caplog,
    ):
        """A raising _resolve_callback is swallowed; submit_resolved still returns normally.

        Contract (mirrors analogous coverage in resolve() tests): the except-warn
        guard at queue.py guarantees that a misbehaving callback cannot abort the
        resolution — the caller gets the resolved Escalation back regardless.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1')

        def _bad_callback(e: Escalation) -> None:
            raise RuntimeError('callback boom')

        queue.set_resolve_callback(_bad_callback)

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            result = queue.submit_resolved(esc, 'auto: terminal')

        # Must return normally despite the callback raising
        assert result is not None
        assert result.status == 'resolved'

        # A warning must have been logged
        warning_messages = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert any('esc-1-1' in msg for msg in warning_messages), (
            f'Expected a warning about callback failure; got: {warning_messages}'
        )


class TestResolveIdempotent:
    """EscalationQueue.resolve() is idempotent: a second call returns the first resolution unchanged."""

    def test_resolve_twice_returns_same_escalation_without_orphan(self, tmp_path: Path):
        """Second resolve() call must be a no-op: same resolution, same archive file.

        Failure mode in current main: the second call re-reads from archive, writes a
        fresh queue_dir copy, and archives it again — creating an orphan archive file
        and overwriting resolution/resolved_at.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1'))

        # First resolve
        first_result = queue.resolve('esc-1-1', 'Fixed once')
        assert first_result is not None
        assert first_result.status == 'resolved'

        # Exactly one archive file after first resolve
        archive_files_after_first = list((queue.queue_dir / 'archive').rglob('esc-1-1.json'))
        assert len(archive_files_after_first) == 1, (
            f'Expected 1 archive file after first resolve, got {archive_files_after_first}'
        )
        first_archive_path = archive_files_after_first[0]
        first_resolved_at = first_result.resolved_at

        # Second resolve — must be a no-op
        second_result = queue.resolve('esc-1-1', 'Fixed again')

        # (a) Return value is non-None with status='resolved'
        assert second_result is not None
        assert second_result.status == 'resolved'

        # (b) Resolution and resolved_at are from the FIRST call, not overwritten
        assert second_result.resolution == 'Fixed once', (
            f"Expected resolution='Fixed once' (first call), got {second_result.resolution!r}"
        )
        assert second_result.resolved_at == first_resolved_at, (
            f'Expected resolved_at to be unchanged; '
            f'first={first_resolved_at!r}, second={second_result.resolved_at!r}'
        )

        # (c) Still exactly one archive file, same path as before (no orphan)
        archive_files_after_second = list((queue.queue_dir / 'archive').rglob('esc-1-1.json'))
        assert len(archive_files_after_second) == 1, (
            f'Expected 1 archive file after second resolve (no orphan), '
            f'got {[str(p) for p in archive_files_after_second]}'
        )
        assert archive_files_after_second[0] == first_archive_path, (
            f'Archive file path changed: first={first_archive_path}, '
            f'second={archive_files_after_second[0]}'
        )


class TestGetByTaskDedupAcrossArchive:
    """get_by_task() must deduplicate when the same escalation id appears in both
    the queue root and the archive (crash-mid-resolve / backup-restore scenario)."""

    def test_get_by_task_dedups_when_id_in_both_queue_and_archive(self, tmp_path: Path):
        """get_by_task() returns exactly one item when id exists in both locations.

        Failure mode in current main: two-tier scan concatenates without dedup,
        so the caller receives two Escalation instances for the same id.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Submit and resolve esc-42-1 — moves into archive
        queue.submit(_make_escalation('esc-42-1', task_id='42'))
        queue.resolve('esc-42-1', 'original_resolution')

        # Sanity: file should now be in archive, not in queue root
        assert not (queue.queue_dir / 'esc-42-1.json').exists()
        archive_files = list((queue.queue_dir / 'archive').rglob('esc-42-1.json'))
        assert len(archive_files) == 1

        # Simulate crash-mid-resolve / backup-restore: copy the archived file
        # back into the queue root with a modified resolution to test dedup precedence.
        archived_esc = _make_escalation('esc-42-1', task_id='42', status='resolved')
        archived_esc.resolution = 'from_queue_root'
        (queue.queue_dir / 'esc-42-1.json').write_text(archived_esc.to_json())

        # Confirm the "maybe-in-two-places" state
        assert (queue.queue_dir / 'esc-42-1.json').exists()
        assert len(list((queue.queue_dir / 'archive').rglob('esc-42-1.json'))) == 1

        # get_by_task must return exactly one item (deduped)
        results = queue.get_by_task('42')
        ids = [e.id for e in results]
        assert ids.count('esc-42-1') == 1, (
            f'Expected exactly one esc-42-1 in results, got {len(ids)} entries: {ids}'
        )

        # queue_dir copy must win (iteration order: root first, archive second)
        returned_esc = next(e for e in results if e.id == 'esc-42-1')
        assert returned_esc.resolution == 'from_queue_root', (
            f"Expected queue_dir copy to win (resolution='from_queue_root'), "
            f"got {returned_esc.resolution!r}"
        )

    def test_get_by_task_status_filter_returns_archive_copy_when_queue_dir_has_stale_pending(
        self, tmp_path: Path,
    ):
        """Bug repro: queue_dir has stale pending copy, archive has resolved copy.

        When get_by_task('42', status='resolved') is called, it must return the
        archive's resolved copy, not skip it because the pending copy was seen first.

        Failure mode in current main: dedup runs before filter — the pending
        queue_dir copy adds the id to 'seen', then the resolved archive copy is
        skipped as a duplicate, returning [].
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Simulated crash-mid-resolve: pending copy stuck in queue_dir
        pending_copy = _make_escalation('esc-42-1', task_id='42', status='pending')
        (queue.queue_dir / 'esc-42-1.json').write_text(pending_copy.to_json())

        # Resolved copy in archive (what the caller wants to see)
        archive_dir = queue.queue_dir / 'archive' / '2025-06-15'
        archive_dir.mkdir(parents=True, exist_ok=True)
        resolved_copy = _make_escalation('esc-42-1', task_id='42', status='resolved')
        resolved_copy.resolution = 'archive_copy'
        (archive_dir / 'esc-42-1.json').write_text(resolved_copy.to_json())

        results = queue.get_by_task('42', status='resolved')

        assert len(results) == 1, (
            f'Expected exactly 1 resolved result but got {len(results)}: '
            f'{[e.resolution for e in results]}'
        )
        assert results[0].status == 'resolved'
        assert results[0].resolution == 'archive_copy'

    def test_get_by_task_status_filter_prefers_queue_dir_when_both_copies_match(
        self, tmp_path: Path,
    ):
        """Invariant: queue_dir copy wins when both copies pass the status filter.

        Both queue_dir and archive hold a resolved esc-42-1. After the fix
        (filter-before-dedup), the first copy that passes the filter wins.
        Because queue_dir is iterated first, the queue_dir copy must win.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Both copies are resolved — queue_dir copy must win by iteration order
        queue_dir_copy = _make_escalation('esc-42-1', task_id='42', status='resolved')
        queue_dir_copy.resolution = 'queue_dir_wins'
        (queue.queue_dir / 'esc-42-1.json').write_text(queue_dir_copy.to_json())

        archive_dir = queue.queue_dir / 'archive' / '2025-06-15'
        archive_dir.mkdir(parents=True, exist_ok=True)
        archive_copy = _make_escalation('esc-42-1', task_id='42', status='resolved')
        archive_copy.resolution = 'archive_loses'
        (archive_dir / 'esc-42-1.json').write_text(archive_copy.to_json())

        results = queue.get_by_task('42', status='resolved')

        assert len(results) == 1, (
            f'Expected exactly 1 result (deduped) but got {len(results)}: '
            f'{[e.resolution for e in results]}'
        )
        assert results[0].resolution == 'queue_dir_wins', (
            f"Expected queue_dir copy to win, got {results[0].resolution!r}"
        )


    def test_get_by_task_warns_when_id_in_both_queue_and_archive_regardless_of_filter(
        self, tmp_path: Path, caplog,
    ):
        """Pre-scan WARNING is emitted even when a filter is applied that selects
        only the archive copy (status='resolved').

        The pre-scan fires before the filter loop, so the operator sees the
        cross-tier duplicate regardless of which copy (if any) passes the filter.

        Failure mode on current main: no pre-scan exists; the per-call dedup
        WARNING only fires when the queue_dir copy passes the filter.
        With status='resolved', the pending queue_dir copy is excluded, so
        the per-call warning never fires and the cross-tier duplicate is invisible.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Stale pending copy stuck in queue_dir root
        pending_copy = _make_escalation('esc-42-1', task_id='42', status='pending')
        (queue.queue_dir / 'esc-42-1.json').write_text(pending_copy.to_json())

        # Resolved copy in archive (what the caller wants)
        archive_dir = queue.queue_dir / 'archive' / '2025-06-15'
        archive_dir.mkdir(parents=True, exist_ok=True)
        resolved_copy = _make_escalation('esc-42-1', task_id='42', status='resolved')
        resolved_copy.resolution = 'archive_copy'
        (archive_dir / 'esc-42-1.json').write_text(resolved_copy.to_json())

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            results = queue.get_by_task('42', status='resolved')

        # (a) Exactly one result — the archive's resolved copy
        assert len(results) == 1, (
            f'Expected exactly 1 resolved result, got {len(results)}: '
            f'{[e.resolution for e in results]}'
        )
        assert results[0].status == 'resolved'
        assert results[0].resolution == 'archive_copy'

        # (b) A WARNING mentioning the id must have been logged (pre-scan)
        warning_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        assert any('esc-42-1' in r.message for r in warning_records), (
            f"Expected a WARNING mentioning 'esc-42-1'; "
            f"got: {[r.message for r in warning_records]}"
        )

    def test_get_by_task_warns_on_cross_tier_duplicate_even_when_filter_excludes_both(
        self, tmp_path: Path, caplog,
    ):
        """Pre-scan WARNING fires even when the status filter excludes BOTH copies.

        Core contract: the pre-scan is independent of the filter loop.
        With status='dismissed', neither the pending queue_dir copy nor the
        resolved archive copy passes the filter, so no per-call dedup warning
        can fire (no entry ever hits the ``seen`` check). The pre-scan must
        therefore be the source of any id-mentioning WARNING in this scenario.

        Failure mode on current main: no pre-scan exists — results == [] with
        no WARNING, making the cross-tier duplicate invisible to the operator.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Stale pending copy stuck in queue_dir root
        pending_copy = _make_escalation('esc-42-1', task_id='42', status='pending')
        (queue.queue_dir / 'esc-42-1.json').write_text(pending_copy.to_json())

        # Resolved copy in archive
        archive_dir = queue.queue_dir / 'archive' / '2025-06-15'
        archive_dir.mkdir(parents=True, exist_ok=True)
        resolved_copy = _make_escalation('esc-42-1', task_id='42', status='resolved')
        resolved_copy.resolution = 'archive_copy'
        (archive_dir / 'esc-42-1.json').write_text(resolved_copy.to_json())

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            results = queue.get_by_task('42', status='dismissed')

        # (a) No copy passes the filter
        assert results == [], f'Expected [] (filter excludes both copies), got {results}'

        # (b) A WARNING mentioning the id must have been logged (pre-scan, not per-call dedup)
        warning_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        assert any('esc-42-1' in r.message for r in warning_records), (
            f"Expected a WARNING mentioning 'esc-42-1' from pre-scan; "
            f"got: {[r.message for r in warning_records]}"
        )


    def test_get_by_task_does_not_warn_on_archive_only_multi_date_duplicates(
        self, tmp_path: Path, caplog,
    ):
        """Pre-scan must NOT warn when the same id appears in two different archive
        date subdirs but has NO queue_dir root copy.

        Scenario: `esc-42-1` exists under `archive/2025-06-15/` and
        `archive/2025-06-16/` — both archive-tier, neither in queue_dir.
        This mirrors `get()`'s own handling of multi-archive-date candidates
        (queue.py:102-117): it treats the situation as a legitimate (if unusual)
        archive artefact and selects the newest date, not as a cross-tier error.

        Expected fail mode on current main: the pre-scan's `len(paths) >= 2` check
        sees two paths for `esc-42-1` and emits a misleading cross-tier WARNING
        ("exists in both queue_dir and archive") even though both paths are
        archive-only — the invariant comment ("any id with len(paths) >= 2
        necessarily spans both tiers") is false.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Two archive-dated copies of the same id — no queue_dir copy
        archive_dir_old = queue.queue_dir / 'archive' / '2025-06-15'
        archive_dir_old.mkdir(parents=True, exist_ok=True)
        esc_old = _make_escalation('esc-42-1', task_id='42', status='resolved')
        esc_old.resolution = 'older_copy'
        (archive_dir_old / 'esc-42-1.json').write_text(esc_old.to_json())

        archive_dir_new = queue.queue_dir / 'archive' / '2025-06-16'
        archive_dir_new.mkdir(parents=True, exist_ok=True)
        esc_new = _make_escalation('esc-42-1', task_id='42', status='resolved')
        esc_new.resolution = 'newer_copy'
        (archive_dir_new / 'esc-42-1.json').write_text(esc_new.to_json())

        # Confirm no queue_dir root copy exists
        assert not (queue.queue_dir / 'esc-42-1.json').exists()

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            results = queue.get_by_task('42')

        # (a) Exactly one result — archive-only duplicates must still be deduped
        ids = [e.id for e in results]
        assert ids.count('esc-42-1') == 1, (
            f'Expected exactly one esc-42-1 in results, got {ids}'
        )

        # (b) No WARNING mentioning esc-42-1 — both paths are archive-tier,
        #     so this is NOT a cross-tier duplicate; no reconciliation warning
        #     is needed (the situation is handled by get()'s date-sorting logic).
        warning_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        assert not any('esc-42-1' in r.message for r in warning_records), (
            'Expected NO WARNING mentioning esc-42-1 for archive-only multi-date '
            f'duplicates, but got: {[r.message for r in warning_records]}'
        )


    def test_get_by_task_does_not_warn_without_cross_tier_duplicate(
        self, tmp_path: Path, caplog,
    ):
        """Pre-scan must stay silent when no id spans both queue_dir root and archive.

        Setup: queue_dir root has one pending `esc-42-1`; archive has an unrelated
        resolved `esc-99-1` (different id, different task). No id appears in both
        tiers, so the pre-scan must emit zero WARNINGs.

        This closes the "silently-passes-if-pre-scan-warns-unconditionally" gap:
        a future regression that makes the pre-scan warn on any id with len>=1,
        or that re-introduces the len>=2 check without tier discrimination, would
        be caught here because esc-42-1 appears in only one tier and esc-99-1
        appears in only one (different) tier — neither is cross-tier.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # One pending copy of esc-42-1 in queue_dir root only
        pending_copy = _make_escalation('esc-42-1', task_id='42', status='pending')
        (queue.queue_dir / 'esc-42-1.json').write_text(pending_copy.to_json())

        # Unrelated resolved esc-99-1 in archive only
        archive_dir = queue.queue_dir / 'archive' / '2025-06-15'
        archive_dir.mkdir(parents=True, exist_ok=True)
        unrelated = _make_escalation('esc-99-1', task_id='99', status='resolved')
        (archive_dir / 'esc-99-1.json').write_text(unrelated.to_json())

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            results = queue.get_by_task('42')

        # (a) Exactly one result — the pending esc-42-1 (archive is scanned because
        #     no status filter, but esc-99-1 belongs to task '99', not '42')
        ids = [e.id for e in results]
        assert ids == ['esc-42-1'], (
            f'Expected exactly [esc-42-1], got {ids}'
        )

        # (b) No WARNING emitted — no id spans both tiers
        warning_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        assert warning_records == [], (
            'Expected NO WARNINGs when no id is cross-tier, '
            f'but got: {[r.message for r in warning_records]}'
        )


    def test_get_by_task_per_call_dedup_logs_at_debug_not_warning(
        self, tmp_path: Path, caplog,
    ):
        """Per-call dedup message is logged at DEBUG, NOT WARNING.

        Locks in amend b89a8fae80's WARNING→DEBUG demotion of the per-call dedup
        log path.  A regression restoring it to WARNING would be caught here.

        Setup: both queue_dir root AND archive/2025-06-15/ hold a resolved
        esc-42-1 (cross-tier duplicate).  With status='resolved', both copies
        pass the status filter, so the second one (archive copy) hits the `seen`
        dedup branch and the per-call debug message fires.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Cross-tier: resolved copy in queue_dir root (wins by iteration order)
        queue_dir_copy = _make_escalation('esc-42-1', task_id='42', status='resolved')
        queue_dir_copy.resolution = 'queue_dir_copy'
        (queue.queue_dir / 'esc-42-1.json').write_text(queue_dir_copy.to_json())

        # Resolved copy in archive (will be deduped; triggers per-call debug log)
        archive_dir = queue.queue_dir / 'archive' / '2025-06-15'
        archive_dir.mkdir(parents=True, exist_ok=True)
        archive_copy = _make_escalation('esc-42-1', task_id='42', status='resolved')
        archive_copy.resolution = 'archive_copy'
        (archive_dir / 'esc-42-1.json').write_text(archive_copy.to_json())

        with caplog.at_level(logging.DEBUG, logger='escalation.queue'):
            results = queue.get_by_task('42', status='resolved')

        # (a) Exactly one result — dedup still works; queue_dir copy wins
        assert len(results) == 1, (
            f'Expected exactly 1 result (deduped), got {len(results)}'
        )
        assert results[0].resolution == 'queue_dir_copy', (
            f"Expected queue_dir copy to win, got {results[0].resolution!r}"
        )

        # (b) At least one DEBUG record mentions 'Duplicate escalation id' and esc-42-1
        debug_dedup_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue'
            and r.levelno == logging.DEBUG
            and 'Duplicate escalation id' in r.message
            and 'esc-42-1' in r.message
        ]
        assert debug_dedup_records, (
            "Expected at least one DEBUG record with 'Duplicate escalation id' "
            f"mentioning esc-42-1, but got none. All records: "
            f"{[(r.levelno, r.message) for r in caplog.records if r.name == 'escalation.queue']}"
        )

        # (c) No per-call dedup message at WARNING level
        #     ('Duplicate escalation id' is the unique substring for the per-call path,
        #     distinct from the pre-scan's "exists in both queue_dir and archive" wording)
        warning_dedup_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue'
            and r.levelno == logging.WARNING
            and 'Duplicate escalation id' in r.message
        ]
        assert warning_dedup_records == [], (
            "Per-call dedup must log at DEBUG, not WARNING. "
            f"Found WARNING records: {[r.message for r in warning_dedup_records]}"
        )


    def test_get_by_task_warns_on_three_path_cross_tier_duplicate(
        self, tmp_path: Path, caplog,
    ):
        """Pre-scan must warn when the same id has one queue_dir root copy AND two
        archive-dated copies (3-path cross-tier case).

        This is the intersection of the two regressions this PR addresses:
        - The cross-tier detection must still fire (real reconciliation signal).
        - The legitimate multi-date-dir aspect of the archive copies must NOT
          suppress the warning — only archive-only duplicates are benign.

        Exactly one WARNING is expected (the pre-scan loop body runs once per id
        regardless of how many archive copies exist), and the log message must
        mention all three on-disk paths so an operator can trace the situation.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # One copy in queue_dir root (root tier)
        root_copy = _make_escalation('esc-42-1', task_id='42', status='pending')
        (queue.queue_dir / 'esc-42-1.json').write_text(root_copy.to_json())

        # Two archive-dated copies of the same id (archive tier)
        archive_dir_old = queue.queue_dir / 'archive' / '2025-06-15'
        archive_dir_old.mkdir(parents=True, exist_ok=True)
        arc_old = _make_escalation('esc-42-1', task_id='42', status='resolved')
        arc_old.resolution = 'older_archive'
        (archive_dir_old / 'esc-42-1.json').write_text(arc_old.to_json())

        archive_dir_new = queue.queue_dir / 'archive' / '2025-06-16'
        archive_dir_new.mkdir(parents=True, exist_ok=True)
        arc_new = _make_escalation('esc-42-1', task_id='42', status='resolved')
        arc_new.resolution = 'newer_archive'
        (archive_dir_new / 'esc-42-1.json').write_text(arc_new.to_json())

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            queue.get_by_task('42')

        # Exactly one WARNING for esc-42-1 (the pre-scan loop body runs once per id)
        warning_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue'
            and r.levelno == logging.WARNING
            and 'esc-42-1' in r.message
        ]
        assert len(warning_records) == 1, (
            f'Expected exactly 1 WARNING for esc-42-1 cross-tier duplicate, '
            f'got {len(warning_records)}: {[r.message for r in warning_records]}'
        )

        # The warning message must reference all three paths so an operator can
        # trace which files need reconciliation
        msg = warning_records[0].message
        root_path = str(queue.queue_dir / 'esc-42-1.json')
        arc_old_path = str(archive_dir_old / 'esc-42-1.json')
        arc_new_path = str(archive_dir_new / 'esc-42-1.json')
        for expected_path in (root_path, arc_old_path, arc_new_path):
            assert expected_path in msg, (
                f'Expected path {expected_path!r} in WARNING message, but got: {msg!r}'
            )


    def test_get_by_task_pending_silent_on_cross_tier_duplicate(
        self, tmp_path: Path, caplog,
    ):
        """Pre-scan stays silent when status='pending' and a cross-tier duplicate exists.

        Characterizes the documented limitation at queue.py:148-150: when status ==
        'pending' the archive is skipped entirely, so a cross-tier duplicate is
        invisible to the pre-scan in that mode.

        Complements the sibling tests in this class:
        - does_not_warn_on_archive_only_multi_date_duplicates: archive-only is benign
        - does_not_warn_without_cross_tier_duplicate: no cross-tier → silent
        - warns_on_three_path_cross_tier_duplicate: real cross-tier → WARNING

        Regression prevented: a future refactor that extends `paths` with archive
        entries regardless of `status == 'pending'` would start warning here and this
        test would catch it.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Pending copy in queue_dir root
        pending_copy = _make_escalation('esc-42-1', task_id='42', status='pending')
        (queue.queue_dir / 'esc-42-1.json').write_text(pending_copy.to_json())

        # Resolved copy in archive with a sentinel marker to prove it is never surfaced
        archive_dir = queue.queue_dir / 'archive' / '2025-06-15'
        archive_dir.mkdir(parents=True, exist_ok=True)
        resolved_copy = _make_escalation('esc-42-1', task_id='42', status='resolved')
        resolved_copy.resolution = 'archive_copy'
        (archive_dir / 'esc-42-1.json').write_text(resolved_copy.to_json())

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            results = queue.get_by_task('42', status='pending')

        # (a) Exactly one result — the pending queue_dir root copy
        assert len(results) == 1, (
            f'Expected exactly 1 result (pending queue_dir copy), got {len(results)}'
        )

        # (b) The returned copy is the queue_dir pending one, NOT the archive copy.
        # Positive identity check: the pending copy has resolution=None (the dataclass
        # default).  If the archive copy leaked instead, resolution would be
        # 'archive_copy', making this assertion fail distinctly.
        assert results[0].id == 'esc-42-1'
        assert results[0].status == 'pending'
        assert results[0].resolution is None, (
            'Pending copy must have resolution=None; '
            f'got {results[0].resolution!r} — archive copy may have leaked'
        )

        # (c) No WARNING from the pre-scan — archive was never scanned, so the
        #     cross-tier duplicate was invisible to the pre-scan
        warning_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        assert not any('esc-42-1' in r.message for r in warning_records), (
            'Pre-scan must stay silent when status="pending" skips the archive; '
            f'offending WARNING records: {[r.message for r in warning_records]}'
        )


class TestGetByTaskAgentRoleFilter:
    """get_by_task(agent_role=...) restricts results to escalations filed by that
    exact agent_role (Task 2120).

    This closes an escalation-aliasing phantom-done vector in DeterministicRunner:
    without this filter, ANY escalation sharing a task_id — e.g. one filed by an
    unrelated starvation-watchdog — aliases as the runner's own dedup/quiescence/
    resolution-proof signal.
    """

    def _make_esc(
        self, esc_id: str, task_id: str, agent_role: str,
        status: str = 'pending', level: int = 0,
    ) -> Escalation:
        esc = Escalation(
            id=esc_id,
            task_id=task_id,
            agent_role=agent_role,
            severity='blocking',
            category='infra_issue',
            summary='Agent role filter test',
            level=level,
        )
        esc.status = status
        return esc

    def test_pending_tier_filters_by_matching_agent_role(self, tmp_path: Path):
        """(1a) Two pending escalations, same task, different roles — agent_role
        returns only the matching one."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(self._make_esc('esc-42-1', '42', 'orchestrator-deterministic'))
        queue.submit(self._make_esc('esc-42-2', '42', 'orchestrator-starvation-watchdog'))

        results = queue.get_by_task('42', status='pending', agent_role='orchestrator-deterministic')

        assert {e.id for e in results} == {'esc-42-1'}

    def test_pending_tier_no_match_returns_empty(self, tmp_path: Path):
        """(1b) A role with no matching escalations returns []."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(self._make_esc('esc-42-1', '42', 'orchestrator-starvation-watchdog'))

        results = queue.get_by_task('42', status='pending', agent_role='orchestrator-deterministic')

        assert results == []

    def test_archive_tier_filters_by_matching_agent_role(self, tmp_path: Path):
        """(2) Resolved (archived) escalations of role X and role Y — agent_role=X
        returns X and excludes Y."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(self._make_esc('esc-42-1', '42', 'orchestrator-deterministic'))
        queue.resolve('esc-42-1', 'fixed x')
        queue.submit(self._make_esc('esc-42-2', '42', 'orchestrator-starvation-watchdog'))
        queue.resolve('esc-42-2', 'fixed y')

        results = queue.get_by_task('42', agent_role='orchestrator-deterministic')

        assert {e.id for e in results} == {'esc-42-1'}

    def test_none_agent_role_is_no_filter(self, tmp_path: Path):
        """(3) agent_role=None (default, and passed explicitly) returns all roles —
        full backward compatibility for the ~40 existing callers."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(self._make_esc('esc-42-1', '42', 'orchestrator-deterministic'))
        queue.submit(self._make_esc('esc-42-2', '42', 'orchestrator-starvation-watchdog'))

        default_results = queue.get_by_task('42')
        explicit_none_results = queue.get_by_task('42', agent_role=None)

        assert {e.id for e in default_results} == {'esc-42-1', 'esc-42-2'}
        assert {e.id for e in explicit_none_results} == {'esc-42-1', 'esc-42-2'}

    def test_agent_role_combines_conjunctively_with_status_and_level(self, tmp_path: Path):
        """(4) agent_role applies conjunctively with status='pending' and level=2 —
        only the escalation matching all three filters is returned."""
        queue = EscalationQueue(tmp_path / 'queue')
        # Matching role, wrong level -> excluded by level filter.
        queue.submit(self._make_esc('esc-42-1', '42', 'orchestrator-deterministic', level=0))
        # Matching role and level, but resolved -> excluded by status='pending'.
        queue.submit(self._make_esc('esc-42-2', '42', 'orchestrator-deterministic', level=2))
        queue.resolve('esc-42-2', 'done', resolution_class='actionable')
        # Wrong role, matching level+status -> excluded by agent_role filter.
        queue.submit(self._make_esc('esc-42-3', '42', 'orchestrator-starvation-watchdog', level=2))
        # Matches all three filters.
        queue.submit(self._make_esc('esc-42-4', '42', 'orchestrator-deterministic', level=2))

        results = queue.get_by_task(
            '42', status='pending', level=2, agent_role='orchestrator-deterministic',
        )

        assert {e.id for e in results} == {'esc-42-4'}

    def test_matching_role_dedups_id_across_root_and_archive(self, tmp_path: Path):
        """(5a) Same id in both root and archive, both copies matching role —
        dedups to one (queue_dir copy wins, per existing precedence)."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(self._make_esc('esc-42-1', '42', 'orchestrator-deterministic'))
        queue.resolve('esc-42-1', 'original')

        # Simulate crash-mid-resolve: a copy also lands back in queue_dir root.
        root_copy = self._make_esc('esc-42-1', '42', 'orchestrator-deterministic', status='resolved')
        root_copy.resolution = 'from_queue_root'
        (queue.queue_dir / 'esc-42-1.json').write_text(root_copy.to_json())

        results = queue.get_by_task('42', agent_role='orchestrator-deterministic')

        ids = [e.id for e in results]
        assert ids.count('esc-42-1') == 1
        assert results[0].resolution == 'from_queue_root'

    def test_non_matching_role_never_shadows_matching_copy(self, tmp_path: Path):
        """(5b) A non-matching-role copy in one tier must never shadow — via the
        seen-dedup bookkeeping — a matching-role copy of the SAME id in the other
        tier. Regression target: if the agent_role filter ran AFTER `seen.add`,
        the wrong-role root copy (visited first) would mark the id 'seen' and
        hide the matching archive copy, returning [] instead of one match.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        wrong_role = self._make_esc(
            'esc-42-1', '42', 'orchestrator-starvation-watchdog', status='resolved',
        )
        right_role = self._make_esc(
            'esc-42-1', '42', 'orchestrator-deterministic', status='resolved',
        )
        (queue.queue_dir / 'esc-42-1.json').write_text(wrong_role.to_json())
        archive_dir = queue.queue_dir / 'archive' / '2025-06-15'
        archive_dir.mkdir(parents=True, exist_ok=True)
        (archive_dir / 'esc-42-1.json').write_text(right_role.to_json())

        results = queue.get_by_task('42', agent_role='orchestrator-deterministic')

        assert {e.id for e in results} == {'esc-42-1'}
        assert results[0].agent_role == 'orchestrator-deterministic'


class TestGetPendingParseFailure:
    """get_pending() must emit a WARNING when a queue file cannot be parsed."""

    def test_get_pending_logs_warning_for_corrupt_file(self, tmp_path: Path, caplog):
        """Corrupt JSON file in queue_dir: get_pending() returns [] and logs a WARNING.

        Failure mode on current main: the except branch is silent — the corrupt
        file is silently dropped without any operator-visible log message.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Write a syntactically broken JSON file directly into queue_dir
        (queue.queue_dir / 'esc-1-1.json').write_text('not valid json')

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            results = queue.get_pending()

        # (a) Parse failure drops the entry — return value is empty
        assert results == [], f'Expected [] for corrupt file, got {results}'

        # (b) A WARNING must be emitted at logger 'escalation.queue'
        warning_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        assert warning_records, (
            f"Expected a WARNING at logger 'escalation.queue'; got records: {caplog.records}"
        )
        assert any('Failed to parse' in r.message for r in warning_records), (
            f"Expected a WARNING containing 'Failed to parse'; "
            f"got: {[r.message for r in warning_records]}"
        )


class TestScanSurvivesRecordArchivedMidScan:
    """An unlocked glob-then-read scan must survive a record relocated by a
    concurrent archive sweep between the directory listing and the read.

    The glob snapshots the queue root; the reads happen afterwards, one file
    at a time, holding no lock.  A concurrent ``resolve()`` or startup sweep
    can ``os.replace`` any of those files into ``archive/<date>/`` in that
    window, so the read raises ``FileNotFoundError`` — an ``OSError``, which
    none of the scan sites' ``except (json.JSONDecodeError, KeyError,
    TypeError)`` tuples cover.  The blast radius is the WHOLE listing, and it
    crosses tasks: every root file is read before the ``task_id`` filter runs,
    so archiving an unrelated task's record kills a caller's query.
    """

    def test_get_by_task_survives_unrelated_record_archived_mid_scan(
        self, tmp_path: Path, caplog,
    ):
        """A task-4176 query must survive the archival of a task-3517 record.

        RED on main: ``FileNotFoundError: [Errno 2] No such file or directory:
        '.../queue/esc-3517-5.json'`` escapes ``get_by_task`` entirely.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-4176-1', task_id='4176'))
        queue.submit(_make_escalation('esc-3517-5', task_id='3517'))

        doomed = queue.queue_dir / 'esc-3517-5.json'
        archive_dir = queue.queue_dir / 'archive' / '2026-09-04'
        flaky = relocating_read_text(doomed, archive_dir)

        with (
            caplog.at_level(logging.DEBUG, logger='escalation.queue'),
            patch.object(Path, 'read_text', flaky),
        ):
            results = queue.get_by_task('4176', status='pending')

        # (a) The unrelated archival must not void the caller's listing.
        assert [e.id for e in results] == ['esc-4176-1'], (
            f'Expected only the surviving task-4176 record, got '
            f'{[e.id for e in results]}'
        )

        # (b) Loud enough to audit: the vanished path is named at DEBUG.
        debug_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno == logging.DEBUG
        ]
        assert any(str(doomed) in r.getMessage() for r in debug_records), (
            f'Expected a DEBUG naming {doomed}; got: '
            f'{[r.getMessage() for r in debug_records]}'
        )

        # (c) ...but NOT loud enough to cry wolf.  A record archived mid-scan
        # is expected concurrency, not corruption — and for status='pending'
        # it would have been filtered out anyway, an archived record being by
        # definition no longer pending.
        loud = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        assert not loud, (
            f'Expected no WARNING-or-above for a benign mid-scan archival; '
            f'got: {[(r.levelname, r.getMessage()) for r in loud]}'
        )


    def test_get_by_task_keeps_an_unreadable_file_loud_and_distinguishable(
        self, tmp_path: Path, caplog,
    ):
        """A present-but-unreadable file must not void the listing OR go quiet.

        This is the guard against the fix degrading into a silent fail-soft.
        A ``PermissionError`` (or EIO, or fd exhaustion) means the file IS
        there and something is genuinely wrong — operator-actionable, unlike
        the benign archived-mid-scan case, and it must reach the channel
        operators actually watch.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-4176-1', task_id='4176'))
        queue.submit(_make_escalation('esc-4176-2', task_id='4176'))

        doomed = queue.queue_dir / 'esc-4176-2.json'
        flaky = unreadable_read_text(doomed)

        with (
            caplog.at_level(logging.DEBUG, logger='escalation.queue'),
            patch.object(Path, 'read_text', flaky),
        ):
            results = queue.get_by_task('4176', status='pending')

        # (a) One unreadable file must not void the whole listing either.
        assert [e.id for e in results] == ['esc-4176-1'], (
            f'Expected the readable record to survive, got '
            f'{[e.id for e in results]}'
        )

        loud = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        # (b) A permissions/EIO fault is operator-actionable: stay loud.
        assert any(str(doomed) in r.getMessage() for r in loud), (
            f'Expected a WARNING-or-above naming {doomed}; got: '
            f'{[(r.levelname, r.getMessage()) for r in loud]}'
        )
        # (c) ...on the right channel.  An I/O fault is not a parse fault, and
        # conflating them sends an operator hunting for corrupt JSON.
        assert not any('Failed to parse' in r.getMessage() for r in loud), (
            f"An I/O fault must not be reported as a parse failure; got: "
            f'{[r.getMessage() for r in loud]}'
        )


    def test_get_pending_survives_a_record_archived_mid_scan(
        self, tmp_path: Path,
    ):
        """get_pending() carries the identical gap and is pinned independently.

        This scan also backs ``dismiss_all_pending``, so the startup L0 sweep
        inherits the fix.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-4176-1', task_id='4176'))
        queue.submit(_make_escalation('esc-3517-5', task_id='3517'))

        doomed = queue.queue_dir / 'esc-3517-5.json'
        archive_dir = queue.queue_dir / 'archive' / '2026-09-04'
        flaky = relocating_read_text(doomed, archive_dir)

        with patch.object(Path, 'read_text', flaky):
            results = queue.get_pending()

        assert [e.id for e in results] == ['esc-4176-1'], (
            f'Expected only the surviving record, got {[e.id for e in results]}'
        )

    def test_find_terminal_by_citation_survives_a_record_archived_mid_scan(
        self, tmp_path: Path,
    ):
        """The targeted ``esc-{task_id}-*.json`` glob has the same shape.

        Both records are terminal and both match the glob, so both are read —
        and the one the caller is NOT looking for is the one relocated, again
        pinning that the blast radius is the whole listing rather than the
        record that moved.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        citation = 'b' * 40
        category = 'provenance_unattributed'

        # Written directly rather than submit+resolve()'d: resolve() archives
        # the record, and this test needs BOTH terminal records sitting in the
        # queue root where the concurrent sweep would find them.
        for esc_id, sha in (('esc-4176-1', citation), ('esc-4176-2', 'c' * 40)):
            esc = _make_escalation(esc_id, task_id='4176', status='resolved', level=1)
            esc.category = category
            esc.citation_sha = sha
            esc.resolved_at = datetime.now(UTC).isoformat()
            (queue.queue_dir / f'{esc_id}.json').write_text(esc.to_json())

        doomed = queue.queue_dir / 'esc-4176-2.json'
        archive_dir = queue.queue_dir / 'archive' / '2026-09-04'
        flaky = relocating_read_text(doomed, archive_dir)

        with patch.object(Path, 'read_text', flaky):
            found = queue.find_terminal_by_citation('4176', category, citation)

        assert found is not None, (
            'the surviving terminal record must still be found when an '
            'unrelated sibling is archived mid-scan'
        )
        assert found.id == 'esc-4176-1', f'wrong record returned: {found.id!r}'


class TestGetRetriesRelocationBetweenLocateAndRead:
    """Task 5118, workstream A: ``get()`` must retry, not raise or return
    ``None``, when the archive sweep relocates the record between
    ``_locate_path`` and ``read_text``.

    Unlike the glob-then-read scans above (``get_by_task``, ``get_pending``,
    ``find_terminal_by_citation``), ``get()`` is ``_locate_path``-then-read:
    its blast radius is the single record the caller asked about, and the
    correct repair is re-locate-and-retry rather than "skip and continue" —
    the record MOVED, it did not vanish.
    """

    def test_get_recovers_a_record_relocated_between_locate_and_read(
        self, tmp_path: Path, caplog,
    ):
        """RED on main: ``FileNotFoundError`` escapes ``get()`` entirely
        once ``_locate_path`` has already returned the (about to be stale)
        root path.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1', task_id='1'))

        doomed = queue.queue_dir / 'esc-1-1.json'
        archive_dir = queue.queue_dir / 'archive' / '2026-09-04'
        flaky = relocating_read_text(doomed, archive_dir)

        with (
            caplog.at_level(logging.DEBUG, logger='escalation.queue'),
            patch.object(Path, 'read_text', flaky),
        ):
            result = queue.get('esc-1-1')

        # (a) The record is recovered, not lost — the retry's fresh
        # _locate_path call finds it at its new archive location.
        assert result is not None, 'expected the relocated record to be recovered'
        assert result.id == 'esc-1-1'

        # (b) Loud enough to audit: the retry is named at DEBUG.
        debug_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno == logging.DEBUG
        ]
        assert any('esc-1-1' in r.getMessage() for r in debug_records), (
            f'Expected a DEBUG mentioning esc-1-1; got: '
            f'{[r.getMessage() for r in debug_records]}'
        )

        # (c) ...but not loud enough to cry wolf — a mid-read relocation is
        # expected concurrency, not corruption.
        loud = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        assert not loud, (
            f'Expected no WARNING-or-above for a benign relocation; got: '
            f'{[(r.levelname, r.getMessage()) for r in loud]}'
        )

    def test_get_returns_none_for_a_record_genuinely_deleted_mid_read(
        self, tmp_path: Path,
    ):
        """A record deleted (not relocated) mid-read must still resolve to
        ``None`` after the retry — no raise, no infinite loop.

        Distinguishes real relocation (recoverable via re-locate) from real
        deletion (genuinely gone): the interposition here unlinks the file
        outright instead of moving it into the archive tree, so the retry's
        fresh ``_locate_path`` call finds nothing anywhere and must fall back
        to ``None`` cleanly.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1', task_id='1'))

        doomed = queue.queue_dir / 'esc-1-1.json'

        with patch.object(Path, 'read_text', deleting_read_text(doomed)):
            result = queue.get('esc-1-1')

        assert result is None

    def test_get_propagates_a_present_but_unreadable_record(
        self, tmp_path: Path,
    ):
        """A present-but-unreadable record must still raise — boundary pin
        against the fix over-catching.

        GREEN on main already (the un-fixed ``get()`` never caught
        ``OSError`` either). Proves the retry loop's handler catches
        ``FileNotFoundError`` only, never bare ``OSError``: a genuine
        EACCES/EIO fault must not be degraded into the treatment a routine
        archival gets (silently retried and then swallowed to ``None``).
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1', task_id='1'))

        doomed = queue.queue_dir / 'esc-1-1.json'
        flaky = unreadable_read_text(doomed)

        with (
            patch.object(Path, 'read_text', flaky),
            pytest.raises(PermissionError),
        ):
            queue.get('esc-1-1')

    def test_get_returns_none_for_a_genuinely_nonexistent_id(self, tmp_path: Path):
        """An id that never existed still resolves to ``None`` (no retry
        machinery regression on the ordinary not-found path)."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1', task_id='1'))

        assert queue.get('esc-1-999') is None


class TestGetByTaskRecoversRecordRelocatedMidScan:
    """Task 5118, workstream B (follow-up to task 5111's amendment 8):
    ``get_by_task`` must recover — not silently drop — a record relocated
    root -> archive inside the scan window, for an archive-including scan.

    ``get_by_task`` globs the archive tier BEFORE the root read loop, so a
    record moved out of the root during that loop is in neither the
    archive-tier snapshot (taken too early) nor the root copy (gone by read
    time).  Before this fix that produced a silently SHORT listing; the fix
    re-locates the id and retries the read once.
    """

    def test_get_by_task_recovers_relocated_record_into_a_complete_listing(
        self, tmp_path: Path, caplog,
    ):
        """RED on main: the relocated record is silently missing from
        ``results`` instead of being recovered via re-glob.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-4176-1', task_id='4176'))
        queue.submit(_make_escalation('esc-4176-2', task_id='4176', status='resolved'))

        doomed = queue.queue_dir / 'esc-4176-2.json'
        archive_dir = queue.queue_dir / 'archive' / '2026-09-04'
        flaky = relocating_read_text(doomed, archive_dir)

        with (
            caplog.at_level(logging.DEBUG, logger='escalation.queue'),
            patch.object(Path, 'read_text', flaky),
        ):
            results = queue.get_by_task('4176', status=None)

        # (a) The listing is complete — the relocated record is recovered,
        # not silently dropped.
        assert {e.id for e in results} == {'esc-4176-1', 'esc-4176-2'}, (
            f'Expected both records via re-glob recovery, got '
            f'{[e.id for e in results]}'
        )

        # (b) The recovery ITSELF is named at DEBUG for auditability — not
        # just the (also-DEBUG) 'vanished mid-scan' line read_escalation_for_scan
        # already logs before the recovery even runs, which also mentions the
        # path and would satisfy a substring-only check on its own. Assert on
        # the recovery line's distinguishing wording so weakening or removing
        # it (while the earlier 'vanished' line stays) still fails this test.
        debug_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno == logging.DEBUG
        ]
        assert any(
            'recovered' in r.getMessage() and 'esc-4176-2' in r.getMessage()
            for r in debug_records
        ), (
            f'Expected a DEBUG naming the recovery of esc-4176-2; got: '
            f'{[r.getMessage() for r in debug_records]}'
        )

    def test_get_by_task_pending_scan_does_not_recover_a_relocated_record(
        self, tmp_path: Path,
    ):
        """A ``status='pending'`` scan does not attempt recovery: the archive
        is skipped there by design, and a record relocated out of the root
        is by definition no longer pending — it would be filtered out on
        status even if recovered, so recovering it would only add archive
        I/O to the fast path for no behavioural difference.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-4176-1', task_id='4176'))
        queue.submit(_make_escalation('esc-4176-2', task_id='4176'))

        doomed = queue.queue_dir / 'esc-4176-2.json'
        archive_dir = queue.queue_dir / 'archive' / '2026-09-04'
        flaky = relocating_read_text(doomed, archive_dir)

        with patch.object(Path, 'read_text', flaky):
            results = queue.get_by_task('4176', status='pending')

        assert [e.id for e in results] == ['esc-4176-1'], (
            f'Expected only the surviving pending record, got '
            f'{[e.id for e in results]}'
        )

    def test_get_by_task_drops_a_record_genuinely_deleted_mid_scan(
        self, tmp_path: Path,
    ):
        """The ``relocated is None`` branch: a record DELETED (not
        relocated) mid-scan on an archive-including scan cannot be
        recovered — the fresh ``_locate_path`` re-probe finds it nowhere —
        so the listing must come back one short WITHOUT raising, exactly
        like the pre-recovery behaviour for a genuine deletion.

        Distinguishes recoverable relocation from real deletion the same
        way ``TestGetRetriesRelocationBetweenLocateAndRead``'s deletion test
        does for ``get()``: the interposition unlinks the file outright
        instead of moving it into the archive tree.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-4176-1', task_id='4176'))
        queue.submit(_make_escalation('esc-4176-2', task_id='4176', status='resolved'))

        doomed = queue.queue_dir / 'esc-4176-2.json'

        with patch.object(Path, 'read_text', deleting_read_text(doomed)):
            results = queue.get_by_task('4176', status=None)

        assert [e.id for e in results] == ['esc-4176-1'], (
            f'Expected only the surviving record after a genuine mid-scan '
            f'deletion (no recovery possible, no raise), got '
            f'{[e.id for e in results]}'
        )

    def test_get_by_task_recovery_reread_failure_logs_reglob_context(
        self, tmp_path: Path, caplog,
    ):
        """The recovery's OWN re-read can itself fail differently from the
        first vanish — e.g. an EACCES fault at the newly-located archive
        path.  That failure must be logged through the recovery's distinct
        ``'queue.get_by_task (re-glob after vanish)'`` context, not silently
        conflated with the ordinary scan's WARNING wording, and the record
        must still be dropped (not raise) exactly like any other unreadable
        file.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-4176-1', task_id='4176'))
        queue.submit(_make_escalation('esc-4176-2', task_id='4176', status='resolved'))

        doomed = queue.queue_dir / 'esc-4176-2.json'
        archive_dir = queue.queue_dir / 'archive' / '2026-09-04'
        relocated_path = archive_dir / 'esc-4176-2.json'
        original_read_text = Path.read_text

        def flaky(self: Path, *args: Any, **kwargs: Any) -> str:
            if self == doomed and doomed.exists():
                archive_dir.mkdir(parents=True, exist_ok=True)
                os.replace(str(doomed), str(relocated_path))
            if self == relocated_path:
                raise PermissionError(13, 'Permission denied', str(relocated_path))
            return original_read_text(self, *args, **kwargs)

        with (
            caplog.at_level(logging.WARNING, logger='escalation.queue'),
            patch.object(Path, 'read_text', flaky),
        ):
            results = queue.get_by_task('4176', status=None)

        assert [e.id for e in results] == ['esc-4176-1'], (
            f'Expected the recovery to give up (not raise) after its own '
            f're-read also fails, got {[e.id for e in results]}'
        )
        warnings = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno == logging.WARNING
        ]
        assert any('re-glob after vanish' in r.getMessage() for r in warnings), (
            f'Expected a WARNING naming the re-glob-after-vanish context; got: '
            f'{[r.getMessage() for r in warnings]}'
        )


class TestGetByTaskLeavesAnArchiveTierVanishUnrecovered:
    """The other side of the mid-scan recovery gate in
    ``queue.py::EscalationQueue.get_by_task``: only a ROOT-tier vanish is
    re-located.
    """

    def test_an_archive_copy_pruned_mid_scan_costs_no_extra_archive_walk(
        self, tmp_path: Path,
    ):
        """An archive copy rmtree'd mid-scan, as ``archive.prune_archive``
        does, is dropped without raising, and the scan walks the archive no
        more often than the same scan run undisturbed.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-4176-1', task_id='4176'))
        queue.submit(_make_escalation('esc-4176-2', task_id='4176'))
        queue.resolve('esc-4176-2', 'resolved before the scan')
        (archive_copy,) = (queue.queue_dir / 'archive').rglob('esc-4176-2.json')

        with patch.object(Path, 'rglob', autospec=True, side_effect=Path.rglob) as undisturbed:
            queue.get_by_task('4176', status=None)
        with (
            patch.object(Path, 'read_text', pruning_read_text(archive_copy)),
            patch.object(Path, 'rglob', autospec=True, side_effect=Path.rglob) as disturbed,
        ):
            results = queue.get_by_task('4176', status=None)

        assert [e.id for e in results] == ['esc-4176-1'], (
            f'Expected only the surviving record after the archive copy was '
            f'pruned mid-scan (no raise), got {[e.id for e in results]}'
        )
        assert not archive_copy.parent.exists(), (
            f'Expected the interposition to have pruned {archive_copy.parent}; '
            f'without that the walk count below is vacuous'
        )
        assert undisturbed.call_count > 0, (
            'Expected the spy to observe the undisturbed scan walking the archive; '
            'without that the walk count below is vacuous'
        )
        assert disturbed.call_count == undisturbed.call_count, (
            f'Expected no extra archive walk for an archive-tier vanish; undisturbed '
            f'walks {undisturbed.call_args_list}, disturbed walks {disturbed.call_args_list}'
        )


class TestMakeIdCounter:
    """make_id() is backed by a single durable per-task_id counter file —
    NOT a directory/archive scan (PRD task-status-authority-prd.md contract
    C9 / finding 10.4).  These tests encode PRD boundary test D1: strictly
    increasing, no collision, and no directory-rescan dependence *in steady
    state* (task 3238 added a one-shot bounded reconciliation that fires only
    when the counter is absent or unparseable; the sibling gate statement is
    escalation/tests/test_status_authority_gate.py::TestD1MakeIdCounter).
    """

    def test_make_id_is_durable_across_restart(self, tmp_path: Path):
        """The counter persists across process restart (fresh EscalationQueue instance).

        No submits at all — make_id() alone must persist its issued sequence
        to disk so a fresh instance continues from where the prior instance
        left off.

        RED on main: the in-memory _seq resets to 0 on a fresh instance and
        the queue/archive dirs are empty, so instance2.make_id('cnt') would
        return 'esc-cnt-1' instead of 'esc-cnt-4'.
        """
        queue_dir = tmp_path / 'queue'

        instance1 = EscalationQueue(queue_dir)
        assert instance1.make_id('cnt') == 'esc-cnt-1'
        assert instance1.make_id('cnt') == 'esc-cnt-2'
        assert instance1.make_id('cnt') == 'esc-cnt-3'

        # Simulate restart: fresh instance, no in-memory state carried over.
        instance2 = EscalationQueue(queue_dir)
        assert instance2.make_id('cnt') == 'esc-cnt-4'

    def test_make_id_counter_authoritative_over_archive(self, tmp_path: Path):
        """The counter — not archive contents — determines the next sequence.

        Mint+submit+resolve esc-cnt-1 and esc-cnt-2 (both archived). Mint two
        more WITHOUT submitting (counter advances to 4, but nothing is
        written to disk for them). Restart. make_id('cnt') must return
        'esc-cnt-5' (continuing the durable counter), not re-derive from the
        archive max.

        RED on main: the archive scan sees max=2 (only esc-cnt-1/2 were ever
        submitted) -> returns 'esc-cnt-3', colliding with an id already
        issued (in-memory, pre-restart) but never submitted.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)

        id1 = queue.make_id('cnt')
        assert id1 == 'esc-cnt-1'
        queue.submit(_make_escalation(id1, task_id='cnt'))
        queue.resolve(id1, 'fixed first')

        id2 = queue.make_id('cnt')
        assert id2 == 'esc-cnt-2'
        queue.submit(_make_escalation(id2, task_id='cnt'))
        queue.resolve(id2, 'fixed second')

        # Mint two more WITHOUT submitting — counter advances to 4.
        assert queue.make_id('cnt') == 'esc-cnt-3'
        assert queue.make_id('cnt') == 'esc-cnt-4'

        # Simulate restart: fresh instance, no in-memory state carried over.
        queue2 = EscalationQueue(queue_dir)
        id5 = queue2.make_id('cnt')
        assert id5 == 'esc-cnt-5', (
            f'Expected esc-cnt-5 (durable counter continues past the '
            f'minted-but-unsubmitted esc-cnt-3/4) but got {id5!r}'
        )

        queue2.submit(_make_escalation(id5, task_id='cnt'))
        all_ids = {e.id for e in queue2.get_by_task('cnt')}
        assert all_ids == {'esc-cnt-1', 'esc-cnt-2', 'esc-cnt-5'}, (
            f'Expected exactly the three submitted ids with no duplicates, got {all_ids}'
        )

    def test_make_id_does_not_scan_archive(self, tmp_path: Path):
        """make_id() never touches the archive WHILE THE COUNTER IS INTACT.

        Seeds an archive file directly (bypassing the queue) so that if
        make_id() still consulted the archive it would see it, AND a counter
        file, so the fixture expresses the real steady state (counter
        present + archive present) rather than a lost counter. Spies on
        _iter_archive_paths and asserts it is never invoked; the minted ids
        are counter-derived and archive-independent.

        RED on main: make_id() calls _scan_archive_max_seq() ->
        _iter_archive_paths() on the cache miss (the first call for this
        task_id), so call_count would be >= 1, not 0.

        For the LOST-counter path — where a bounded one-shot archive scan IS
        performed, exactly once, to avoid re-minting ids that get() resolves
        to archived records — see
        ``test_make_id_recovery_scan_is_one_shot_then_steady_state_is_scan_free``.
        """
        queue_dir = tmp_path / 'queue'
        archive_dir = queue_dir / 'archive' / '2025-06-10'
        archive_dir.mkdir(parents=True, exist_ok=True)
        seeded = _make_escalation('esc-cnt-5', task_id='cnt', status='resolved')
        (archive_dir / 'esc-cnt-5.json').write_text(seeded.to_json())
        (queue_dir / 'esc-cnt.seq').write_text('5')

        queue = EscalationQueue(queue_dir)
        with patch.object(
            queue, '_iter_archive_paths', wraps=queue._iter_archive_paths,
        ) as spy:
            first_id = queue.make_id('cnt')
            second_id = queue.make_id('cnt')

        assert spy.call_count == 0, (
            f'make_id() must not scan the archive while the counter is intact; '
            f'_iter_archive_paths called {spy.call_count}x'
        )
        assert (first_id, second_id) == ('esc-cnt-6', 'esc-cnt-7'), (
            f'Expected counter-derived (archive-independent) ids; got '
            f'{first_id!r}, {second_id!r}'
        )

    def test_make_id_corrupt_counter_with_no_disk_evidence_starts_at_one(
        self, tmp_path: Path, caplog,
    ):
        """A corrupt counter with NOTHING to recover from reconciles to 0, minting 1.

        This pins the nothing-to-recover sub-case of the corrupt-counter
        path: an unparseable counter is reconciled from the one-shot bounded
        root+archive scan (``test_make_id_corrupt_counter_reconciles_instead_of_colliding``
        covers the case where that scan finds records), and for a genuinely
        fresh task_id — empty queue root, no archive at all — the scan yields
        0, so the mint is legitimately 'esc-cnt-1'.

        The ERROR is still unconditional here, unlike the absent-counter
        branch: an unparseable counter is unrecoverable data loss an operator
        must see even when it happens to be self-healing, whereas an absent
        counter is the ordinary first-mint state of every new task_id.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)
        (queue_dir / 'esc-cnt.seq').write_text('not-an-int')

        with caplog.at_level(logging.ERROR, logger='escalation.queue'):
            result = queue.make_id('cnt')

        assert result == 'esc-cnt-1', (
            'with no root or archive records to recover from, reconciliation '
            f'yields 0 and the mint is 1; got {result!r}'
        )

        error_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.ERROR
        ]
        assert error_records, (
            f"Expected an ERROR at logger 'escalation.queue'; got records: {caplog.records}"
        )
        assert any('could not parse counter file' in r.message for r in error_records), (
            f"Expected an ERROR containing 'could not parse counter file'; "
            f"got: {[r.message for r in error_records]}"
        )

    def test_make_id_os_error_on_read_propagates_and_preserves_counter(self, tmp_path: Path):
        """A transient OSError reading an EXISTING counter file must propagate.

        Unlike a ValueError (unparseable contents, genuinely reset to 0), an
        OSError here means the file IS present but momentarily unreadable
        (transient I/O error, EINTR, fd exhaustion, permission flap). Treating
        that as 0 would mint a colliding id AND durably overwrite the
        still-valid on-disk counter with '1', turning a recoverable blip into
        permanent corruption. The mint must instead fail loudly, leaving the
        durable counter untouched for a retry.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)
        assert queue.make_id('cnt') == 'esc-cnt-1'

        counter_path = queue_dir / 'esc-cnt.seq'
        original_read_text = Path.read_text

        def flaky_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
            if self == counter_path:
                raise OSError('simulated transient I/O error')
            return original_read_text(self, *args, **kwargs)

        with patch.object(Path, 'read_text', flaky_read_text), pytest.raises(OSError):
            queue.make_id('cnt')

        # The counter must be untouched by the failed attempt — no collision,
        # no silent reset — and a subsequent mint continues normally.
        assert counter_path.read_text().strip() == '1'
        assert queue.make_id('cnt') == 'esc-cnt-2'

    def test_make_id_missing_counter_with_existing_escalations_logs_error(
        self, tmp_path: Path, caplog,
    ):
        """An absent counter file is logged as an ERROR when the queue root
        already holds escalations for the task_id, and the counter is
        reconciled past them.

        A lost counter (aggressive cleanup, fresh checkout, disk restore,
        accidental rm of the non-.json sidecar) is indistinguishable from a
        legitimately-new task_id on its own, and silently re-minting from 1
        would collide with ids already issued — here, literally with the
        esc-cnt-1 already sitting in the queue root. The mint reconciles
        from a one-shot bounded root+archive scan (max observed + 1) and
        stays loudly observable.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)
        queue.submit(_make_escalation('esc-cnt-1', task_id='cnt'))
        assert not (queue_dir / 'esc-cnt.seq').exists()

        with caplog.at_level(logging.ERROR, logger='escalation.queue'):
            result = queue.make_id('cnt')

        assert result == 'esc-cnt-2', (
            'the lost counter must be reconciled past the esc-cnt-1 already in '
            f'the queue root, not restarted from 0; got {result!r}'
        )
        assert queue.get('esc-cnt-2') is None, (
            'the minted id must not resolve to a pre-existing record'
        )

        error_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.ERROR
        ]
        assert error_records, (
            f"Expected an ERROR at logger 'escalation.queue'; got records: {caplog.records}"
        )
        assert any(
            'counter file' in r.message
            and 'absent' in r.message
            and 'highest observed sequence 1' in r.message
            for r in error_records
        ), (
            'Expected an ERROR about the absent counter file naming the recovered '
            f'maximum (1); got: {[r.message for r in error_records]}'
        )

    def test_make_id_missing_counter_no_existing_escalations_silent(
        self, tmp_path: Path, caplog,
    ):
        """An absent counter file for a genuinely-new task_id logs nothing.

        Complements the previous test: the ERROR is conditional on
        reconciliation actually recovering something — pre-existing root OR
        archive evidence — not fired on every absent counter (which would
        make the common brand-new-task_id path noisy).
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)

        with caplog.at_level(logging.ERROR, logger='escalation.queue'):
            result = queue.make_id('fresh')

        assert result == 'esc-fresh-1'
        error_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.ERROR
        ]
        assert not error_records, f'Expected no ERROR logs; got: {[r.message for r in error_records]}'

    def test_make_id_task_id_with_hyphen_uses_correct_counter_file(self, tmp_path: Path):
        """A task_id containing a hyphen does not confuse the seq separator.

        The retired archive-scan derivation parsed the trailing integer after
        the last hyphen in an esc-<task_id>-<seq> stem, so a task_id
        embedding its own hyphen (e.g. '1-2') was a latent correctness risk.
        The counter design sidesteps this entirely — the counter file is
        keyed by the full task_id string, never parsed back out of a
        filename — so this pins the improved, hyphen-safe behavior.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)

        assert queue.make_id('1-2') == 'esc-1-2-1'
        assert queue.make_id('1-2') == 'esc-1-2-2'
        assert (queue_dir / 'esc-1-2.seq').exists()

        # Simulate restart: fresh instance, no in-memory state carried over.
        queue2 = EscalationQueue(queue_dir)
        assert queue2.make_id('1-2') == 'esc-1-2-3'

    def test_make_id_lost_counter_does_not_mint_id_resolving_to_archived_record(
        self, tmp_path: Path, caplog,
    ):
        """A LOST counter must not mint an id that get() resolves to an old record.

        This is the headline acceptance criterion (task 3238): every
        escalation for a task_id may have been resolved and archived, leaving
        the queue root empty and (after an aggressive cleanup / fresh
        checkout / disk restore) no counter file either.  The root-only
        ``_root_has_existing_escalations`` probe cannot see that evidence, so
        the mint restarted from 1 — and because ``get()`` falls back to the
        archive, each re-minted id resolved to a DIFFERENT, older,
        already-resolved record, corrupting escalation identity and audit
        provenance.

        The fix reconciles the counter from a one-shot bounded root+archive
        scan on the repair path, so the next id is strictly greater than
        every sequence observed on disk.

        RED before the fix: make_id() returns 'esc-cnt-1' on the very first
        call and ``queue.get('esc-cnt-1')`` resolves the archived record via
        _locate_path's archive fallback; nothing is logged at all (the
        archive-only case is invisible to the root-only probe).
        """
        queue_dir = tmp_path / 'queue'
        archive_dir = queue_dir / 'archive' / '2026-01-02'
        archive_dir.mkdir(parents=True, exist_ok=True)
        for seq in (1, 2, 3):
            seeded = _make_escalation(f'esc-cnt-{seq}', task_id='cnt', status='resolved')
            (archive_dir / f'{seeded.id}.json').write_text(seeded.to_json())

        # The lost-counter fixture: no root records, no counter file.
        assert not list(queue_dir.glob('esc-cnt-*.json'))
        assert not (queue_dir / 'esc-cnt.seq').exists()

        queue = EscalationQueue(queue_dir)
        with caplog.at_level(logging.ERROR, logger='escalation.queue'):
            minted = [queue.make_id('cnt') for _ in range(3)]

        assert minted == ['esc-cnt-4', 'esc-cnt-5', 'esc-cnt-6'], (
            f'Expected the counter to be reconciled past the archived max (3); '
            f'got {minted}'
        )

        for minted_id in minted:
            assert queue.get(minted_id) is None, (
                f'{minted_id} resolves to a pre-existing record — a freshly '
                f'minted id must never collide with an archived escalation'
            )

        error_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.ERROR
        ]
        assert error_records, (
            f"Expected an ERROR at logger 'escalation.queue'; got records: {caplog.records}"
        )
        assert any(
            'highest observed sequence 3' in r.message and 'reconcil' in r.message.lower()
            for r in error_records
        ), (
            'Expected an ERROR naming the recovered maximum (3) and the '
            f'reconciliation; got: {[r.message for r in error_records]}'
        )

    def test_make_id_recovery_max_is_numeric_not_lexicographic(
        self, tmp_path: Path,
    ):
        """Recovery takes the NUMERIC maximum, not the lexicographic one.

        Every other recovery fixture uses single-digit sequences, where
        ``max(int(...))`` and ``max(str)`` agree — so a regression from an
        integer comparison to a raw-stem-suffix string comparison would pass
        all of them. It would NOT be benign: for a task_id that accumulated
        ten escalations, '9' > '10' lexicographically, so recovery would come
        back as 9 and mint 'esc-cnt-10' — an id the seeded archive already
        holds, which is exactly the collision task 3238 exists to prevent.
        The multi-digit case is also the realistic one: a task_id whose
        counter was lost has usually issued more than nine escalations.
        """
        queue_dir = tmp_path / 'queue'
        archive_dir = queue_dir / 'archive' / '2026-01-02'
        archive_dir.mkdir(parents=True, exist_ok=True)
        for seq in (9, 10):
            seeded = _make_escalation(f'esc-cnt-{seq}', task_id='cnt', status='resolved')
            (archive_dir / f'{seeded.id}.json').write_text(seeded.to_json())

        assert not (queue_dir / 'esc-cnt.seq').exists()

        queue = EscalationQueue(queue_dir)
        # Fixture guard: the record a lexicographic max would collide with is
        # genuinely resolvable, so the assertion below is not vacuous.
        assert queue.get('esc-cnt-10') is not None

        minted = queue.make_id('cnt')
        assert minted == 'esc-cnt-11', (
            f"Expected the numeric max (10) + 1; got {minted!r} — 'esc-cnt-10' "
            f'means recovery compared stem suffixes as strings and recovered 9'
        )
        assert queue.get(minted) is None, (
            f'{minted} resolves to a pre-existing archived record'
        )

    def test_make_id_recovery_is_prefix_anchored_for_hyphenated_task_ids(
        self, tmp_path: Path,
    ):
        """Recovery anchors on the KNOWN task_id, never parsing it out of a filename.

        The retired archive-scan derivation parsed the trailing integer after
        the last hyphen of an esc-<task_id>-<seq> stem — a latent correctness
        bug for hyphenated task_ids (see
        ``test_make_id_task_id_with_hyphen_uses_correct_counter_file``).
        Reintroducing that parse on the repair path would resurrect it:
        recovering task '1-2' would match esc-1-2-3-9.json (a DIFFERENT
        task_id, '1-2-3') and mint 'esc-1-2-10'.

        Recovery instead strips the literal 'esc-{task_id}-' prefix and
        requires the remainder to parse as an int, so the glob's over-match
        is harmless.

        RED before the fix: returns 'esc-1-2-1' (no recovery at all).
        """
        queue_dir = tmp_path / 'queue'
        archive_dir = queue_dir / 'archive' / '2026-01-02'
        archive_dir.mkdir(parents=True, exist_ok=True)

        # Genuine evidence for task '1-2': seq 4.
        real = _make_escalation('esc-1-2-4', task_id='1-2', status='resolved')
        (archive_dir / f'{real.id}.json').write_text(real.to_json())
        # Decoy: task '1-2-3' seq 9 — matches the glob, must NOT parse as a seq for '1-2'.
        decoy_archive = _make_escalation('esc-1-2-3-9', task_id='1-2-3', status='resolved')
        (archive_dir / f'{decoy_archive.id}.json').write_text(decoy_archive.to_json())
        # Decoy in the root: task '1-2x' seq 7 — excluded by the glob prefix itself.
        decoy_root = _make_escalation('esc-1-2x-7', task_id='1-2x')
        (queue_dir / f'{decoy_root.id}.json').write_text(decoy_root.to_json())

        assert not (queue_dir / 'esc-1-2.seq').exists()

        queue = EscalationQueue(queue_dir)
        first = queue.make_id('1-2')
        assert first == 'esc-1-2-5', (
            f"Expected esc-1-2-5 (max+1 over prefix-anchored matches only); got "
            f"{first!r} — 'esc-1-2-10' means the '1-2-3' decoy contaminated "
            f"recovery, 'esc-1-2-1' means no recovery happened"
        )

        # The reconciled counter is durable, so a restart continues from it.
        assert (queue_dir / 'esc-1-2.seq').exists()
        queue2 = EscalationQueue(queue_dir)
        assert queue2.make_id('1-2') == 'esc-1-2-6'

    def test_make_id_corrupt_counter_reconciles_instead_of_colliding(
        self, tmp_path: Path, caplog,
    ):
        """An UNPARSEABLE counter reconciles from disk rather than restarting at 1.

        Same acceptance criterion as the lost-counter case, applied to the
        corrupt-counter path: resetting to 0 mints 'esc-cnt-1', which
        ``get()`` resolves to the live root record. Recovery spans BOTH
        halves of the namespace (root esc-cnt-1 + archived esc-cnt-2), so
        the next id is 3.

        RED after step-2: the ``except ValueError`` branch still hard-sets
        current = 0, so make_id returns 'esc-cnt-1' and the counter is
        repaired to 1, not 3.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)
        queue.submit(_make_escalation('esc-cnt-1', task_id='cnt'))

        archive_dir = queue_dir / 'archive' / '2026-01-02'
        archive_dir.mkdir(parents=True, exist_ok=True)
        archived = _make_escalation('esc-cnt-2', task_id='cnt', status='resolved')
        (archive_dir / f'{archived.id}.json').write_text(archived.to_json())

        (queue_dir / 'esc-cnt.seq').write_text('not-an-int')

        with caplog.at_level(logging.ERROR, logger='escalation.queue'):
            result = queue.make_id('cnt')

        assert result == 'esc-cnt-3', (
            f'Expected max observed across root (1) and archive (2), +1; got {result!r}'
        )
        assert queue.get('esc-cnt-3') is None, (
            'the minted id must resolve to no pre-existing record, root or archive'
        )

        error_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.ERROR
        ]
        assert error_records, (
            f"Expected an ERROR at logger 'escalation.queue'; got records: {caplog.records}"
        )
        assert any(
            'could not parse counter file' in r.message
            and 'highest observed sequence 2' in r.message
            for r in error_records
        ), (
            "Expected an ERROR retaining 'could not parse counter file' and naming "
            f'the recovered maximum (2); got: {[r.message for r in error_records]}'
        )

        # The corrupt contents were durably repaired, so a restart continues
        # from the reconciled value with no further archive scan.
        assert (queue_dir / 'esc-cnt.seq').read_text().strip() == '3'
        queue2 = EscalationQueue(queue_dir)
        with patch.object(
            queue2, '_iter_archive_paths', wraps=queue2._iter_archive_paths,
        ) as spy:
            assert queue2.make_id('cnt') == 'esc-cnt-4'
        assert spy.call_count == 0, (
            f'The repaired counter must make the next mint scan-free; '
            f'_iter_archive_paths called {spy.call_count}x'
        )

    def test_make_id_recovery_scan_is_one_shot_then_steady_state_is_scan_free(
        self, tmp_path: Path,
    ):
        """The repair scan fires at most once per task_id per counter lifetime.

        PRD C9's substance — the counter, not a directory scan, is the sole
        source of the next sequence — is preserved: the reconciliation scan
        runs only when the counter is absent-or-unparseable, and its result
        is immediately made durable, so every subsequent mint is scan-free.

        RED before the fix: the first-call count is 0, not 1 (no recovery
        scan exists).
        """
        queue_dir = tmp_path / 'queue'
        archive_dir = queue_dir / 'archive' / '2026-01-02'
        archive_dir.mkdir(parents=True, exist_ok=True)
        for seq in (1, 2, 3):
            seeded = _make_escalation(f'esc-cnt-{seq}', task_id='cnt', status='resolved')
            (archive_dir / f'{seeded.id}.json').write_text(seeded.to_json())

        queue = EscalationQueue(queue_dir)
        with patch.object(
            queue, '_iter_archive_paths', wraps=queue._iter_archive_paths,
        ) as spy:
            assert queue.make_id('cnt') == 'esc-cnt-4'
            assert spy.call_count == 1, (
                f'The lost-counter repair must scan the archive exactly once; '
                f'_iter_archive_paths called {spy.call_count}x'
            )

            for _ in range(3):
                queue.make_id('cnt')
            assert spy.call_count == 1, (
                f'Steady state must be scan-free once the counter is durable; '
                f'_iter_archive_paths called {spy.call_count}x in total'
            )


class TestIterAllEscalationPaths:
    """iter_all_escalation_paths(escalations_dir) yields all esc-*.json paths,
    scanning queue root first then archive subtree, deduplicating by stem with
    queue root taking precedence over archive on id collisions.
    """

    def test_missing_dir_returns_empty(self, tmp_path: Path):
        """(a) Non-existent escalations_dir -> empty iterator, no raise."""
        result = list(iter_all_escalation_paths(tmp_path / 'does_not_exist'))
        assert result == []

    def test_empty_dir_returns_empty(self, tmp_path: Path):
        """(b) Empty escalations_dir (exists, no files) -> empty iterator."""
        esc_dir = tmp_path / 'escalations'
        esc_dir.mkdir()
        result = list(iter_all_escalation_paths(esc_dir))
        assert result == []

    def test_root_only_yields_matching_files(self, tmp_path: Path):
        """(c) Root-only: two esc-*.json in root, non-matching file not yielded."""
        esc_dir = tmp_path / 'escalations'
        esc_dir.mkdir()

        esc1 = _make_escalation('esc-1-1', task_id='1')
        esc2 = _make_escalation('esc-2-1', task_id='2')
        (esc_dir / 'esc-1-1.json').write_text(esc1.to_json())
        (esc_dir / 'esc-2-1.json').write_text(esc2.to_json())
        (esc_dir / 'other.json').write_text('{"not": "an escalation"}')

        result = list(iter_all_escalation_paths(esc_dir))
        stems = {p.stem for p in result}
        assert stems == {'esc-1-1', 'esc-2-1'}, (
            f'Expected only esc-1-1 and esc-2-1, got: {stems}'
        )
        assert all(p.parent == esc_dir for p in result), (
            'Root-only files should have parent == esc_dir'
        )

    def test_archive_only_yields_archived_files(self, tmp_path: Path):
        """(d) archive-only: files under archive/YYYY-MM-DD/ are yielded."""
        esc_dir = tmp_path / 'escalations'
        esc_dir.mkdir()

        arc1_dir = esc_dir / 'archive' / '2026-04-20'
        arc2_dir = esc_dir / 'archive' / '2026-04-21'
        arc1_dir.mkdir(parents=True)
        arc2_dir.mkdir(parents=True)

        esc1 = _make_escalation('esc-1-1', task_id='1')
        esc2 = _make_escalation('esc-2-1', task_id='2')
        (arc1_dir / 'esc-1-1.json').write_text(esc1.to_json())
        (arc2_dir / 'esc-2-1.json').write_text(esc2.to_json())

        result = list(iter_all_escalation_paths(esc_dir))
        stems = {p.stem for p in result}
        assert stems == {'esc-1-1', 'esc-2-1'}, (
            f'Expected esc-1-1 and esc-2-1 from archive, got: {stems}'
        )

    def test_dedup_root_wins_over_archive(self, tmp_path: Path):
        """(e) Same esc id in root and archive: root path is yielded (root wins)."""
        esc_dir = tmp_path / 'escalations'
        esc_dir.mkdir()

        arc_dir = esc_dir / 'archive' / '2026-04-20'
        arc_dir.mkdir(parents=True)

        esc = _make_escalation('esc-42-1', task_id='42')
        (esc_dir / 'esc-42-1.json').write_text(esc.to_json())
        (arc_dir / 'esc-42-1.json').write_text(esc.to_json())

        result = list(iter_all_escalation_paths(esc_dir))
        stems = [p.stem for p in result]
        assert stems.count('esc-42-1') == 1, (
            f'Expected exactly one esc-42-1 in results, got {stems}'
        )
        # The yielded path must be the root copy (its parent is esc_dir)
        yielded = next(p for p in result if p.stem == 'esc-42-1')
        assert yielded.parent == esc_dir, (
            f'Root copy must win; expected parent={esc_dir}, got {yielded.parent}'
        )

    def test_archive_only_multidate_dedup(self, tmp_path: Path):
        """(f) Same stem in two archive dated subdirs (no root copy): yielded exactly once."""
        esc_dir = tmp_path / 'escalations'
        esc_dir.mkdir()

        arc1_dir = esc_dir / 'archive' / '2026-04-20'
        arc2_dir = esc_dir / 'archive' / '2026-04-21'
        arc1_dir.mkdir(parents=True)
        arc2_dir.mkdir(parents=True)

        esc = _make_escalation('esc-42-1', task_id='42')
        (arc1_dir / 'esc-42-1.json').write_text(esc.to_json())
        (arc2_dir / 'esc-42-1.json').write_text(esc.to_json())

        # Confirm no root copy
        assert not (esc_dir / 'esc-42-1.json').exists()

        result = list(iter_all_escalation_paths(esc_dir))
        stems = [p.stem for p in result]
        assert stems.count('esc-42-1') == 1, (
            f'Archive-only multi-date duplicate must be yielded exactly once, got: {stems}'
        )


class TestPatchResolutionMetadata:
    """EscalationQueue.patch_resolution_metadata() — archive-aware in-place metadata patch.

    Core contract: patching an archived escalation rewrites the archive copy in place;
    it NEVER creates a file in the queue root (no resurrection).
    """

    def test_patch_archived_no_resurrection_and_returns_updated_with_preserved_fields(
        self, tmp_path: Path,
    ):
        """Regression test: patching resolved_by on an archived escalation must rewrite
        the archive copy and MUST NOT create a file in the queue root.

        Failure mode (the bug): _rewrite() delegates to _atomic_write() which always
        writes to queue_dir/{id}.json (the ROOT), resurrecting the file out of the archive.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1'))

        # Resolve: file moves to archive/YYYY-MM-DD/esc-1-1.json
        queue.resolve('esc-1-1', 'Original resolution')

        # Confirm the escalation is in archive, root is empty
        assert not (queue.queue_dir / 'esc-1-1.json').exists(), (
            'Pre-condition: file must not be in queue root after resolve()'
        )
        archive_files_before = list((queue.queue_dir / 'archive').rglob('esc-1-1.json'))
        assert len(archive_files_before) == 1, (
            f'Pre-condition: expected exactly 1 archive file; got {archive_files_before}'
        )

        # Capture pre-patch fields for "unchanged" assertions
        pre_patch = queue.get('esc-1-1')
        assert pre_patch is not None
        pre_resolved_at = pre_patch.resolved_at
        pre_level = pre_patch.level
        pre_task_id = pre_patch.task_id
        pre_status = pre_patch.status

        # --- Action ---
        result = queue.patch_resolution_metadata('esc-1-1', resolved_by='steward', resolution_turns=5)

        # (a) NO FILE RESURRECTION — root stays clean
        assert not (queue.queue_dir / 'esc-1-1.json').exists(), (
            'RESURRECTION BUG: patch_resolution_metadata wrote to queue root; '
            'the archive copy should have been rewritten in place instead'
        )

        # (b) Exactly one archive file; patched fields present
        archive_files_after = list((queue.queue_dir / 'archive').rglob('esc-1-1.json'))
        assert len(archive_files_after) == 1, (
            f'Expected exactly 1 archive file after patch; got {archive_files_after}'
        )
        archived_data = json.loads(archive_files_after[0].read_text())
        assert archived_data['resolved_by'] == 'steward', (
            f"Expected resolved_by='steward' in archive; got {archived_data.get('resolved_by')!r}"
        )
        assert archived_data['resolution_turns'] == 5, (
            f"Expected resolution_turns=5 in archive; got {archived_data.get('resolution_turns')!r}"
        )

        # (c) Preserved fields unchanged
        assert archived_data['status'] == 'resolved', (
            f"Status must remain 'resolved'; got {archived_data['status']!r}"
        )
        assert archived_data['resolution'] == 'Original resolution', (
            f"Resolution must be preserved; got {archived_data.get('resolution')!r}"
        )
        assert archived_data['resolved_at'] == pre_resolved_at, (
            f'resolved_at must be unchanged; pre={pre_resolved_at!r}, '
            f'post={archived_data.get("resolved_at")!r}'
        )
        assert archived_data['level'] == pre_level
        assert archived_data['task_id'] == pre_task_id
        assert archived_data['status'] == pre_status

        # (d) Return value is the updated Escalation
        assert result is not None, 'patch_resolution_metadata must return the updated Escalation'
        assert result.resolved_by == 'steward', (
            f"result.resolved_by must be 'steward'; got {result.resolved_by!r}"
        )
        assert result.resolution_turns == 5, (
            f'result.resolution_turns must be 5; got {result.resolution_turns!r}'
        )
        assert result.status == 'resolved', (
            f"result.status must be 'resolved'; got {result.status!r}"
        )


    def test_patch_pending_returns_none_no_mutation(self, tmp_path: Path):
        """(a) Patching a pending escalation returns None and leaves the file unchanged."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1'))

        before = (queue.queue_dir / 'esc-1-1.json').read_text()

        result = queue.patch_resolution_metadata('esc-1-1', resolved_by='steward', resolution_turns=5)

        # Must return None for pending escalations
        assert result is None, (
            f'Expected None for pending escalation; got {result!r}'
        )

        # File must be byte-for-byte unchanged
        after = (queue.queue_dir / 'esc-1-1.json').read_text()
        assert after == before, (
            'File must be unchanged when patching a pending escalation'
        )

        # In-file resolved_by must still be None
        data = json.loads(after)
        assert data['resolved_by'] is None, (
            f"resolved_by should still be None; got {data['resolved_by']!r}"
        )

    def test_patch_nonexistent_returns_none_no_files_created(self, tmp_path: Path):
        """(b) Patching a non-existent id returns None and creates no files."""
        queue = EscalationQueue(tmp_path / 'queue')

        result = queue.patch_resolution_metadata('esc-does-not-exist', resolved_by='steward')

        assert result is None, (
            f'Expected None for non-existent escalation; got {result!r}'
        )
        assert list(queue.queue_dir.glob('*.json')) == [], (
            'No JSON files should be created for a non-existent id'
        )
        assert not (queue.queue_dir / 'archive').exists(), (
            'Archive dir must not be created for a non-existent id'
        )

    def test_patch_multi_date_archive_picks_newest_and_root_stays_clean(
        self, tmp_path: Path,
    ):
        """Multi-date archive: patch picks the newest copy and root stays clean.

        This drives extraction of the newest-by-date selection into a shared helper
        (_locate_path) used by both get() and patch_resolution_metadata().
        A naive candidates[0] pick would non-deterministically select either copy;
        this test asserts the newest copy is always patched.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Manually create two archive files for the same id under different dated subdirs
        older_dir = queue.queue_dir / 'archive' / '2025-01-01'
        newer_dir = queue.queue_dir / 'archive' / '2025-06-15'
        older_dir.mkdir(parents=True, exist_ok=True)
        newer_dir.mkdir(parents=True, exist_ok=True)

        older_esc = _make_escalation('esc-42-1', status='resolved')
        older_esc.resolution = 'older_copy'
        older_text_before = older_esc.to_json()
        (older_dir / 'esc-42-1.json').write_text(older_text_before)

        newer_esc = _make_escalation('esc-42-1', status='resolved')
        newer_esc.resolution = 'newer_copy'
        (newer_dir / 'esc-42-1.json').write_text(newer_esc.to_json())

        # Confirm no root file
        assert not (queue.queue_dir / 'esc-42-1.json').exists()

        # --- Action ---
        result = queue.patch_resolution_metadata('esc-42-1', resolved_by='steward', resolution_turns=3)

        # (a) Root stays clean
        assert not (queue.queue_dir / 'esc-42-1.json').exists(), (
            'Root must stay clean after patching an archive-resident escalation'
        )

        # (b) Newer copy is patched
        newer_data = json.loads((newer_dir / 'esc-42-1.json').read_text())
        assert newer_data['resolved_by'] == 'steward', (
            f"Expected newest copy to have resolved_by='steward'; got {newer_data.get('resolved_by')!r}"
        )
        assert newer_data['resolution_turns'] == 3, (
            f"Expected newest copy to have resolution_turns=3; got {newer_data.get('resolution_turns')!r}"
        )
        assert newer_data['resolution'] == 'newer_copy', (
            f"Payload must be preserved: expected resolution='newer_copy'; got {newer_data.get('resolution')!r}"
        )

        # (c) Older copy is byte-for-byte unchanged
        older_text_after = (older_dir / 'esc-42-1.json').read_text()
        assert older_text_after == older_text_before, (
            'Older archive copy must be byte-for-byte unchanged'
        )

        # (d) Return value reflects the patch
        assert result is not None
        assert result.resolved_by == 'steward', (
            f"result.resolved_by must be 'steward'; got {result.resolved_by!r}"
        )

    def test_patch_archive_atomicity_tmp_cleanup_on_rename_failure(
        self, tmp_path: Path,
    ):
        """When os.rename raises (e.g. disk full), the tmp file is cleaned up
        and the exception propagates.

        Key assertion: NO .tmp files remain in archive_dir OR queue root after failure.
        This catches the failure mode where the tmp file gets created in the queue root
        (wrong dir) and then orphaned when rename fails.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1'))
        queue.resolve('esc-1-1', 'archived')

        # Locate the archive dated subdir
        archive_files = list((queue.queue_dir / 'archive').rglob('esc-1-1.json'))
        assert len(archive_files) == 1, 'Pre-condition: escalation must be archived'
        archive_dir = archive_files[0].parent
        original_content = archive_files[0].read_text()

        # Patch os.rename to fail
        with patch('escalation.queue.os.rename', side_effect=OSError('disk full')), pytest.raises(OSError, match='disk full'):
            queue.patch_resolution_metadata('esc-1-1', resolved_by='steward')

        # (a) No .tmp files orphaned in archive_dir
        tmp_files_in_archive = list(archive_dir.glob('esc-1-1*.tmp'))
        assert tmp_files_in_archive == [], (
            f'Orphaned .tmp files in archive_dir: {tmp_files_in_archive}; '
            'tmp file must be created in path.parent and cleaned up on failure'
        )

        # (b) No .tmp files orphaned in queue root — key regression check
        # (if tmp was created in queue root instead of archive_dir, it would be orphaned here)
        tmp_files_in_root = list(queue.queue_dir.glob('esc-1-1*.tmp'))
        assert tmp_files_in_root == [], (
            f'Orphaned .tmp files in queue root: {tmp_files_in_root}; '
            'tmp file must NOT be created in queue root for archive-resident targets'
        )

        # (c) Original archive file content is unchanged (rename never happened)
        assert archive_files[0].read_text() == original_content, (
            'Original archive file must be unchanged after rename failure'
        )

    def test_patch_resolved_in_root_rewrites_root_in_place_no_archive_orphan(
        self, tmp_path: Path,
    ):
        """(c) When a resolved escalation is in queue root (archive move failed),
        patch rewrites the root file in place and creates NO archive file.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        # Write a resolved escalation directly to root (simulating crash-mid-archive)
        resolved_esc = _make_escalation('esc-1-1', status='resolved')
        resolved_esc.resolution = 'stuck in root'
        (queue.queue_dir / 'esc-1-1.json').write_text(resolved_esc.to_json())

        result = queue.patch_resolution_metadata('esc-1-1', resolved_by='steward')

        # (i) File stays in root with updated field
        assert (queue.queue_dir / 'esc-1-1.json').exists(), (
            'Root file must still exist after patching'
        )
        data = json.loads((queue.queue_dir / 'esc-1-1.json').read_text())
        assert data['resolved_by'] == 'steward', (
            f"resolved_by must be 'steward' in root file; got {data.get('resolved_by')!r}"
        )

        # (ii) No archive file created (no orphan move)
        assert not (queue.queue_dir / 'archive').exists(), (
            'No archive dir should be created when root file is patched in place'
        )

        assert result is not None
        assert result.resolved_by == 'steward'


class TestAttachDedupeChild:
    """EscalationQueue.attach_dedupe_child() — mutate a pending parent in place."""

    def _make_infra_esc(self, esc_id: str, task_id: str = '1') -> Escalation:
        from escalation.models import Escalation
        return Escalation(
            id=esc_id,
            task_id=task_id,
            agent_role='implementer',
            severity='blocking',
            category='infra_issue',
            summary='fused-memory connection timeout on port 8002',
        )

    def test_attach_first_child_returns_updated_escalation(self, tmp_path: Path):
        """(a) submit parent, attach one child: returns updated Escalation;
        parent on disk has dedupe_count==1 and dedupe_children==['esc-2-1']."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(self._make_infra_esc('esc-1-1'))

        result = queue.attach_dedupe_child('esc-1-1', 'esc-2-1')

        assert result is not None
        assert result.dedupe_count == 1
        assert result.dedupe_children == ['esc-2-1']

        # Verify the file on disk reflects the mutation
        from_disk = queue.get('esc-1-1')
        assert from_disk is not None
        assert from_disk.dedupe_count == 1
        assert from_disk.dedupe_children == ['esc-2-1']

    def test_attach_second_child_accumulates(self, tmp_path: Path):
        """(b) Two attach calls accumulate: dedupe_count==2, dedupe_children has both."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(self._make_infra_esc('esc-1-1'))

        queue.attach_dedupe_child('esc-1-1', 'esc-2-1')
        result = queue.attach_dedupe_child('esc-1-1', 'esc-3-1')

        assert result is not None
        assert result.dedupe_count == 2
        assert result.dedupe_children == ['esc-2-1', 'esc-3-1']

        from_disk = queue.get('esc-1-1')
        assert from_disk is not None
        assert from_disk.dedupe_count == 2
        assert from_disk.dedupe_children == ['esc-2-1', 'esc-3-1']

    def test_attach_to_nonexistent_parent_returns_none(self, tmp_path: Path):
        """(c) Attaching to a non-existent parent returns None and writes no new files."""
        queue = EscalationQueue(tmp_path / 'esc')

        result = queue.attach_dedupe_child('does-not-exist', 'esc-9-1')

        assert result is None
        # No new JSON files should exist in queue_dir
        files = list(queue.queue_dir.glob('*.json'))
        assert files == [], f'Expected no files, found: {files}'

    def test_attach_to_resolved_parent_returns_none(self, tmp_path: Path):
        """(d) Attaching to a resolved parent (in archive) returns None — no mutation."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(self._make_infra_esc('esc-1-1'))
        queue.resolve('esc-1-1', 'fixed already')

        # Parent is now in archive, not in queue root
        assert not (queue.queue_dir / 'esc-1-1.json').exists()

        result = queue.attach_dedupe_child('esc-1-1', 'esc-2-1')

        assert result is None

    # --- Severity-promotion quadrant tests ---

    def test_attach_info_into_info_parent_keeps_info(self, tmp_path: Path):
        """(e) info child into info parent: parent.severity stays 'info'."""
        queue = EscalationQueue(tmp_path / 'esc')
        parent = self._make_infra_esc('esc-1-1')
        parent.severity = 'info'
        queue.submit(parent)

        result = queue.attach_dedupe_child('esc-1-1', 'esc-2-1', child_severity='info')

        assert result is not None
        assert result.severity == 'info'
        assert queue.get('esc-1-1').severity == 'info'  # type: ignore[union-attr]

    def test_attach_blocker_into_info_parent_promotes_to_blocker(self, tmp_path: Path):
        """(f) blocking child into info parent: parent.severity promoted to 'blocking'."""
        queue = EscalationQueue(tmp_path / 'esc')
        parent = self._make_infra_esc('esc-1-1')
        parent.severity = 'info'
        queue.submit(parent)

        result = queue.attach_dedupe_child('esc-1-1', 'esc-2-1', child_severity='blocking')

        assert result is not None
        assert result.severity == 'blocking'
        # Verify promotion is persisted to disk
        assert queue.get('esc-1-1').severity == 'blocking'  # type: ignore[union-attr]

    def test_attach_info_into_blocker_parent_keeps_blocker(self, tmp_path: Path):
        """(g) info child into blocking parent: parent.severity stays 'blocking'."""
        queue = EscalationQueue(tmp_path / 'esc')
        parent = self._make_infra_esc('esc-1-1')
        parent.severity = 'blocking'
        queue.submit(parent)

        result = queue.attach_dedupe_child('esc-1-1', 'esc-2-1', child_severity='info')

        assert result is not None
        assert result.severity == 'blocking'
        assert queue.get('esc-1-1').severity == 'blocking'  # type: ignore[union-attr]

    def test_attach_blocker_into_blocker_parent_keeps_blocker(self, tmp_path: Path):
        """(h) blocking child into blocking parent: parent.severity stays 'blocking'."""
        queue = EscalationQueue(tmp_path / 'esc')
        parent = self._make_infra_esc('esc-1-1')
        parent.severity = 'blocking'
        queue.submit(parent)

        result = queue.attach_dedupe_child('esc-1-1', 'esc-2-1', child_severity='blocking')

        assert result is not None
        assert result.severity == 'blocking'
        assert queue.get('esc-1-1').severity == 'blocking'  # type: ignore[union-attr]


class TestAttachDedupeChildGrowthBound:
    """dedupe_children is BOUNDED, and the bound is loud.

    Why a bound is needed: ``DedupeConfig.for_gate_backlog()`` sets
    ``infra_dedupe_window_secs=float('inf')`` by design (a 300h-old gate MUST
    still fold), so nothing ever ages a gate-backlog parent out — it gains one
    child id per Stage-1 cycle for as long as a human has not decided, and that
    whole record is read and parsed by ``get_pending()`` on every subsequent
    dedupe scan.

    Retention is HEAD-PRESERVING (first ``_MAX_DEDUPE_CHILDREN_HEAD`` + most
    recent), not the pure oldest-shed used for ``amendments``: this list has no
    external anchor for the fold's ORIGIN, so shedding purely oldest-first would
    erase where the parent came from and leave only-recent ids — the least useful
    provenance possible on a record whose whole problem is that it is old.

    Every expected value below is DERIVED from the module constants, never
    transcribed as a literal: a hand-copied literal encodes the constant's VALUE
    instead of its NAME and silently drifts when the cap is retuned (test_server's
    ``_COMPACT_KEYS`` comment records that this drift already happened once here).
    """

    #: How far past the cap these tests push.  Small on purpose — the shed is
    #: per-attach in steady state, so K attaches past the cap shed exactly K.
    K = 5

    #: How far OVER the cap a record is seeded straight onto disk (bypassing
    #: attach_dedupe_child) in the bulk-shed case.  Must be > 1: that is the
    #: whole point — it forces `shed > 1`, the multi-element `del` slice that
    #: the steady-state cases can never reach.
    OVER_CAP_SEED = 30

    def _make_infra_esc(self, esc_id: str, task_id: str = '1', severity: str = 'blocking') -> Escalation:
        return Escalation(
            id=esc_id,
            task_id=task_id,
            agent_role='implementer',
            severity=severity,
            category='infra_issue',
            summary='fused-memory connection timeout on port 8002',
        )

    def _attach_n(self, queue: EscalationQueue, parent_id: str, n: int) -> list[str]:
        """Attach *n* children with predictable ids; returns the attach ORDER."""
        order = [f'esc-child-{i}' for i in range(n)]
        for child_id in order:
            queue.attach_dedupe_child(parent_id, child_id)
        return order

    def test_at_the_cap_nothing_is_shed(self, tmp_path: Path):
        """(a) Exactly at the cap: every id is still present, in order, nothing counted.

        Named for what it ASSERTS (``_MAX_DEDUPE_CHILDREN`` attaches — the
        boundary itself), not for the strictly-below case it does not exercise:
        the cap fires on ``>``, so the last non-shedding attach IS the one at
        the cap, and that is the edge worth pinning.
        """
        from escalation.queue import _MAX_DEDUPE_CHILDREN

        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(self._make_infra_esc('esc-1-1'))

        order = self._attach_n(queue, 'esc-1-1', _MAX_DEDUPE_CHILDREN)

        from_disk = queue.get('esc-1-1')
        assert from_disk is not None
        assert len(from_disk.dedupe_children) == _MAX_DEDUPE_CHILDREN
        assert from_disk.dedupe_children == order, 'At the cap nothing may be shed or reordered'
        assert from_disk.dedupe_children_truncated == 0

    def test_past_the_cap_sheds_the_oldest_non_head_ids_and_counts_them(self, tmp_path: Path):
        """(b) Past the cap: the list is bounded, the HEAD and the TAIL both survive,
        and exactly the oldest NON-head ids are shed and counted."""
        from escalation.queue import _MAX_DEDUPE_CHILDREN, _MAX_DEDUPE_CHILDREN_HEAD

        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(self._make_infra_esc('esc-1-1'))

        order = self._attach_n(queue, 'esc-1-1', _MAX_DEDUPE_CHILDREN + self.K)

        from_disk = queue.get('esc-1-1')
        assert from_disk is not None
        kept = from_disk.dedupe_children

        assert len(kept) == _MAX_DEDUPE_CHILDREN, (
            f'dedupe_children must be BOUNDED at _MAX_DEDUPE_CHILDREN='
            f'{_MAX_DEDUPE_CHILDREN}, got {len(kept)}'
        )
        assert from_disk.dedupe_children_truncated == self.K

        # Head retention — the ids that ESTABLISHED the fold survive.
        assert kept[:_MAX_DEDUPE_CHILDREN_HEAD] == order[:_MAX_DEDUPE_CHILDREN_HEAD], (
            'The first _MAX_DEDUPE_CHILDREN_HEAD ids must be retained: on a '
            "weeks-old parent they are the only record of the fold's origin"
        )
        # Tail retention — current activity survives.
        tail_len = _MAX_DEDUPE_CHILDREN - _MAX_DEDUPE_CHILDREN_HEAD
        assert kept[_MAX_DEDUPE_CHILDREN_HEAD:] == order[-tail_len:], (
            'The most recent ids must be retained'
        )

        # Exactly the oldest NON-head ids were shed.
        shed = order[_MAX_DEDUPE_CHILDREN_HEAD:_MAX_DEDUPE_CHILDREN_HEAD + self.K]
        assert set(shed).isdisjoint(kept), f'Expected {shed} to have been shed, found some kept'

        # The true-provenance-total identity: the loss is assertable FROM THE
        # RECORD, never log-only (INV-8).
        assert len(kept) + from_disk.dedupe_children_truncated == _MAX_DEDUPE_CHILDREN + self.K

    def test_an_over_cap_record_seeded_on_disk_sheds_the_whole_excess_in_one_fold(
        self, tmp_path: Path,
    ):
        """(b2) A record that arrives ALREADY over the cap sheds the entire
        excess on its first fold — `shed > 1`, the multi-element `del` slice.

        The steady-state cases above can only ever produce ``shed == 1``,
        because they grow the list one attach at a time.  That branch is NOT
        the only reachable one: ``attach_dedupe_child`` is not the sole writer
        of ``dedupe_children``.  `fused-memory/scripts/backfill_recon_escalations.py`
        assigns ``canonical.dedupe_children = list(collapse.child_ids)``
        wholesale and persists it with ``queue.submit()``, which writes the
        record verbatim and enforces no cap — so an arbitrarily long list can
        legitimately exist on disk, and the FIRST subsequent fold must shed
        ``len - cap + 1`` ids in one `del`, crediting every one of them to
        ``dedupe_children_truncated``.

        Seeded through ``submit`` rather than ``_rewrite`` precisely because
        ``submit`` is the production path that creates this shape.
        """
        from escalation.queue import _MAX_DEDUPE_CHILDREN, _MAX_DEDUPE_CHILDREN_HEAD

        queue = EscalationQueue(tmp_path / 'esc')
        seeded_total = _MAX_DEDUPE_CHILDREN + self.OVER_CAP_SEED
        seeded = [f'esc-seed-{i}' for i in range(seeded_total)]

        esc = self._make_infra_esc('esc-1-1')
        esc.dedupe_children = list(seeded)
        esc.dedupe_count = seeded_total
        queue.submit(esc)

        # Precondition: submit really does persist an over-cap list untouched.
        pre = queue.get('esc-1-1')
        assert pre is not None
        assert len(pre.dedupe_children) == seeded_total, (
            'submit must write dedupe_children verbatim — if it ever starts '
            'capping, this test is no longer exercising the bulk-shed path'
        )
        assert pre.dedupe_children_truncated == 0

        queue.attach_dedupe_child('esc-1-1', 'esc-late-1')

        from_disk = queue.get('esc-1-1')
        assert from_disk is not None
        kept = from_disk.dedupe_children

        # One fold, many ids shed: the excess plus the id just appended.
        expected_shed = self.OVER_CAP_SEED + 1
        assert expected_shed > 1, 'OVER_CAP_SEED must force the multi-element del slice'
        assert len(kept) == _MAX_DEDUPE_CHILDREN
        assert from_disk.dedupe_children_truncated == expected_shed, (
            f'A single fold on an over-cap record must credit ALL {expected_shed} '
            f'dropped ids, got {from_disk.dedupe_children_truncated}'
        )

        # Head retention survives a bulk shed exactly as it does a single one.
        assert kept[:_MAX_DEDUPE_CHILDREN_HEAD] == seeded[:_MAX_DEDUPE_CHILDREN_HEAD]

        # Tail: the most recent ids, ending with the id just attached.
        tail_len = _MAX_DEDUPE_CHILDREN - _MAX_DEDUPE_CHILDREN_HEAD
        expected_tail = (seeded + ['esc-late-1'])[-tail_len:]
        assert kept[_MAX_DEDUPE_CHILDREN_HEAD:] == expected_tail
        assert kept[-1] == 'esc-late-1', 'the id just folded in must survive'

        # Exactly the oldest NON-head ids were shed — contiguously, in one slice.
        shed = seeded[_MAX_DEDUPE_CHILDREN_HEAD:_MAX_DEDUPE_CHILDREN_HEAD + expected_shed]
        assert len(shed) == expected_shed
        assert set(shed).isdisjoint(kept)

        # The true-provenance-total identity holds across a bulk shed too.
        assert len(kept) + from_disk.dedupe_children_truncated == seeded_total + 1
        # And the recurrence signal is untouched by a bulk shed.
        assert from_disk.dedupe_count == seeded_total + 1

    def test_the_cap_never_touches_dedupe_count_or_severity(self, tmp_path: Path):
        """(c) The cap bounds PROVENANCE only.

        dedupe_count is the load-bearing recurrence signal (task 3522) — a
        recon-watcher drain sorts the longest-rotting gates by it and
        sweep._pick_richer ranks on it — so it must keep climbing past the cap.
        Severity promotion is likewise unaffected, and is never demoted.
        """
        from escalation.queue import _MAX_DEDUPE_CHILDREN

        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(self._make_infra_esc('esc-1-1', severity='info'))

        total = _MAX_DEDUPE_CHILDREN + self.K
        self._attach_n(queue, 'esc-1-1', total)

        from_disk = queue.get('esc-1-1')
        assert from_disk is not None
        assert from_disk.dedupe_count == total, (
            f'dedupe_count is the recurrence SIGNAL and is never capped: expected '
            f'{total}, got {from_disk.dedupe_count}'
        )
        assert from_disk.severity == 'info', 'info children must not promote an info parent'

        # A promotion AFTER the cap is crossed still takes effect.
        promoted = queue.attach_dedupe_child('esc-1-1', 'esc-late-1', child_severity='blocking')
        assert promoted is not None
        assert promoted.severity == 'blocking', (
            'max_severity promotion must still work once the list is at the cap'
        )
        assert promoted.dedupe_count == total + 1

    def test_shedding_logs_a_warning_naming_the_running_total(self, tmp_path: Path, caplog):
        """(d) The loss is LOUD: a WARNING names the parent and the running total.

        no-silent-fail-soft — a bound that drops ids quietly is exactly the
        silent degradation this repo forbids.
        """
        from escalation.queue import _MAX_DEDUPE_CHILDREN

        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(self._make_infra_esc('esc-1-1'))

        # Fill to the cap OUTSIDE the caplog window, so only shed warnings land.
        self._attach_n(queue, 'esc-1-1', _MAX_DEDUPE_CHILDREN)

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            queue.attach_dedupe_child('esc-1-1', 'esc-over-1')

        shed_records = [
            r for r in caplog.records
            if r.name == 'escalation.queue'
            and r.levelno >= logging.WARNING
            and 'esc-1-1' in r.getMessage()
            and 'truncated=1' in r.getMessage()
        ]
        assert shed_records, (
            'Expected a WARNING from escalation.queue naming the parent id and the '
            f'running dedupe_children_truncated total, got: '
            f'{[r.getMessage() for r in caplog.records]}'
        )


class TestFindPendingL2ByRootCause:
    """EscalationQueue.find_pending_l2_by_root_cause() locates a pending L2 by root_cause string."""

    def _make_l2(self, queue: EscalationQueue, task_id: str, root_cause: str) -> Escalation:
        """Submit a pending L2 escalation with the given root_cause."""
        esc = Escalation(
            id=queue.make_id(task_id),
            task_id=task_id,
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='L2 cluster test',
            level=2,
            root_cause=root_cause,
        )
        queue.submit(esc)
        return esc

    def test_returns_id_of_matching_pending_l2(self, tmp_path: Path):
        """(a) Returns the id of a pending L2 whose root_cause matches."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue, 'task-1', 'Bad merge strategy')

        result = queue.find_pending_l2_by_root_cause('Bad merge strategy')

        assert result == l2.id

    def test_returns_none_when_no_l2_has_root_cause(self, tmp_path: Path):
        """(b) Returns None when no L2 has the given root_cause."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l2(queue, 'task-1', 'Some other root cause')

        result = queue.find_pending_l2_by_root_cause('Bad merge strategy')

        assert result is None

    def test_returns_none_when_only_l0_l1_has_root_cause(self, tmp_path: Path):
        """(c) Returns None when only an L0 or L1 has the root_cause (level filter)."""
        queue = EscalationQueue(tmp_path / 'esc')
        # L0 with matching root_cause
        l0 = Escalation(
            id=queue.make_id('task-1'),
            task_id='task-1',
            agent_role='implementer',
            severity='blocking',
            category='design_concern',
            summary='L0 test',
            level=0,
            root_cause='Bad merge strategy',
        )
        queue.submit(l0)
        # L1 with matching root_cause
        l1 = Escalation(
            id=queue.make_id('task-2'),
            task_id='task-2',
            agent_role='steward',
            severity='blocking',
            category='design_concern',
            summary='L1 test',
            level=1,
            root_cause='Bad merge strategy',
        )
        queue.submit(l1)

        result = queue.find_pending_l2_by_root_cause('Bad merge strategy')

        assert result is None, f'Expected None (level filter), got {result!r}'

    def test_returns_none_when_matching_l2_is_already_resolved(self, tmp_path: Path):
        """(d) Returns None when the matching L2 is already resolved (status filter)."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue, 'task-1', 'Bad merge strategy')
        queue.resolve(l2.id, 'Fixed', resolution_class='actionable')

        result = queue.find_pending_l2_by_root_cause('Bad merge strategy')

        assert result is None

    def test_returns_oldest_when_multiple_pending_l2s_share_root_cause(self, tmp_path: Path):
        """(e) Returns the OLDEST (by timestamp) when multiple pending L2s share root_cause."""
        import time
        queue = EscalationQueue(tmp_path / 'esc')
        older = self._make_l2(queue, 'task-1', 'Bad merge strategy')
        time.sleep(0.01)  # ensure distinct timestamps
        newer = self._make_l2(queue, 'task-2', 'Bad merge strategy')

        result = queue.find_pending_l2_by_root_cause('Bad merge strategy')

        assert result == older.id, (
            f'Expected oldest id={older.id!r}, got {result!r} (newer={newer.id!r})'
        )

    def test_returns_none_for_empty_root_cause(self, tmp_path: Path):
        """(f) Returns None for an empty root_cause (never match)."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l2(queue, 'task-1', '')  # L2 with empty root_cause

        result = queue.find_pending_l2_by_root_cause('')

        assert result is None

    def test_returns_none_for_whitespace_only_root_cause(self, tmp_path: Path):
        """(f cont.) Returns None for whitespace-only root_cause (never match)."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l2(queue, 'task-1', 'Bad merge strategy')

        result = queue.find_pending_l2_by_root_cause('   ')

        assert result is None

    def test_match_is_whitespace_trim_tolerant(self, tmp_path: Path):
        """(g) Trailing/leading whitespace in the query is stripped — 'Bad merge' matches 'Bad merge '."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue, 'task-1', 'Bad merge strategy')

        result = queue.find_pending_l2_by_root_cause('Bad merge strategy  ')

        assert result == l2.id, (
            f'Expected match despite trailing whitespace; got {result!r}'
        )

    def test_l2_corrupt_timestamp_still_considered_with_warning(
        self, tmp_path: Path, caplog,
    ):
        """(h) Corrupt timestamp on a matching L2 → still returned AND a WARNING is emitted.

        Bug in current code: silent datetime.min substitution produces no log output.
        The entry is still considered (datetime.min sorts oldest, is included), but
        operators can't see the data-quality issue.

        Fix: parse_timestamp_or_warn emits a WARNING mentioning the context string.
        RED assertion: zero warnings → assertion (b) fails.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = Escalation(
            id=queue.make_id('task-99'),
            task_id='task-99',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='L2 cluster corrupt-ts test',
            level=2,
            root_cause='Bad merge strategy',
        )
        l2.timestamp = 'not-a-timestamp'
        queue.submit(l2)

        with caplog.at_level(logging.WARNING, logger='shared.timestamps'):
            result = queue.find_pending_l2_by_root_cause('Bad merge strategy')

        # (a) Entry still CONSIDERED — datetime.min sorts oldest, included in results
        assert result == l2.id, (
            f'Expected corrupt-ts L2 to still be returned; got result={result!r}'
        )

        # (b) A WARNING must be emitted mentioning the context tag
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and 'queue.find_pending_l2_by_root_cause' in r.message
        ]
        assert warning_records, (
            f"Expected >=1 WARNING mentioning 'queue.find_pending_l2_by_root_cause'; "
            f"got caplog.records: {[(r.levelname, r.message) for r in caplog.records]}"
        )

    # ------------------------------------------------------------------
    # Canonical-form matching (task 3998).  The match used to be stripped
    # EXACT-string equality, so an L2 filed as 'Watcher lease stolen.' and a
    # re-promote spelled 'watcher  lease STOLEN' minted two L2s for one cause.
    # ------------------------------------------------------------------

    def test_root_cause_match_is_canonicalised(self, tmp_path: Path):
        """THE PIN: case, whitespace runs and trailing punctuation all fold.

        PRD boundary row B4.  This is the capability the task delivers: the
        stored key and the query differ in case, in internal whitespace and in a
        trailing '.', and the lookup must still route the re-promote to the
        existing L2 instead of minting a near-duplicate.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue, 'task-1', 'Watcher lease stolen.')

        result = queue.find_pending_l2_by_root_cause('watcher  lease STOLEN')

        assert result == l2.id, (
            f'Expected the canonically-equal query to find {l2.id!r}; got {result!r}'
        )

    def test_punctuation_is_a_separator_at_the_match_site(self, tmp_path: Path):
        """A delimiter-dense key folds onto its space-separated spelling."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue, 'task-1', 'starvation:2370:persistent-lock-contention')

        result = queue.find_pending_l2_by_root_cause(
            'Starvation 2370 persistent lock contention'
        )

        assert result == l2.id, f'Expected {l2.id!r}; got {result!r}'

    def test_canonically_distinct_keys_still_miss(self, tmp_path: Path):
        """The CONSERVATIVE direction — the regression guard against deletion semantics.

        Under DELETION semantics (``a.b`` -> ``ab``) these two keys collapse into
        one and two distinct incidents are silently absorbed into a single L2.
        69% of live root_cause keys carry a digit adjacent to a separator, so
        this is the common shape, not a corner case.  An under-fold leaves a
        noisy but safe duplicate; an over-fold is silent.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l2(queue, 'task-1', 'risk:3184')

        assert queue.find_pending_l2_by_root_cause('risk:318:4') is None

        queue2 = EscalationQueue(tmp_path / 'esc2')
        self._make_l2(queue2, 'task-2', 'curator-failure:account-cap-2026-08-05')

        assert queue2.find_pending_l2_by_root_cause(
            'curator-failure:account-cap-2026-0-805'
        ) is None

    @pytest.mark.parametrize('query', ['::', '--', '  :  ', '!!!'])
    def test_query_with_empty_canonical_form_never_matches(
        self, tmp_path: Path, query: str,
    ):
        """The falsy-key guard now applies to the CANONICAL form, not `.strip()`.

        `'::'` survives `.strip()` but carries no identity at all, so it must not
        be used as a lookup key against a real L2.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l2(queue, 'task-1', 'Bad merge strategy')

        assert queue.find_pending_l2_by_root_cause(query) is None

    @pytest.mark.parametrize('query', ['::', '--', 'Bad merge strategy', ''])
    def test_stored_key_with_empty_canonical_form_is_never_matched(
        self, tmp_path: Path, query: str,
    ):
        """The guard is symmetric: a stored all-punctuation key matches nothing.

        Such an L2 is unfoldable by construction, which is why the server refuses
        to mint one in the first place (see promote_to_l2's mint validation).
        """
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l2(queue, 'task-1', '::')

        assert queue.find_pending_l2_by_root_cause(query) is None

    def test_oldest_wins_across_canonically_equal_spellings(self, tmp_path: Path):
        """Oldest-wins still holds when the matches are canonical, not exact.

        Two pending L2s carrying textually-DIFFERENT but canonically-EQUAL keys
        must resolve to the older one, exactly as two exact-key twins do — the
        tie-break is unchanged by canonicalisation.
        """
        import time

        queue = EscalationQueue(tmp_path / 'esc')
        older = self._make_l2(queue, 'task-1', 'Watcher lease stolen.')
        time.sleep(0.01)  # ensure distinct timestamps
        newer = self._make_l2(queue, 'task-2', 'watcher  lease STOLEN')

        result = queue.find_pending_l2_by_root_cause('WATCHER-LEASE-STOLEN')

        assert result == older.id, (
            f'Expected oldest id={older.id!r}, got {result!r} (newer={newer.id!r})'
        )

    def test_l0_l1_with_canonically_matching_root_cause_still_excluded(
        self, tmp_path: Path,
    ):
        """The level==2 filter is unchanged — canonicalisation must not widen it."""
        queue = EscalationQueue(tmp_path / 'esc')
        for level, role in ((0, 'implementer'), (1, 'steward')):
            esc = Escalation(
                id=queue.make_id(f'task-{level}'),
                task_id=f'task-{level}',
                agent_role=role,
                severity='blocking',
                category='design_concern',
                summary=f'L{level} test',
                level=level,
                root_cause='Watcher lease stolen.',
            )
            queue.submit(esc)

        result = queue.find_pending_l2_by_root_cause('watcher  lease STOLEN')

        assert result is None, f'Expected None (level filter), got {result!r}'

    def test_corrupt_timestamp_warning_fires_on_a_canonical_match(
        self, tmp_path: Path, caplog,
    ):
        """The malformed-timestamp WARNING path survives the switch to canonical matching.

        The parse happens only for entries that MATCHED, so a match found
        canonically rather than exactly must still reach it — otherwise the
        data-quality signal would silently vanish for exactly the folds this task
        adds.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = Escalation(
            id=queue.make_id('task-99'),
            task_id='task-99',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='L2 cluster corrupt-ts canonical test',
            level=2,
            root_cause='Watcher lease stolen.',
        )
        l2.timestamp = 'not-a-timestamp'
        queue.submit(l2)

        with caplog.at_level(logging.WARNING, logger='shared.timestamps'):
            result = queue.find_pending_l2_by_root_cause('watcher  lease STOLEN')

        assert result == l2.id, (
            f'Expected corrupt-ts L2 to still be returned; got result={result!r}'
        )
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING
            and 'queue.find_pending_l2_by_root_cause' in r.message
        ]
        assert warning_records, (
            f"Expected >=1 WARNING mentioning 'queue.find_pending_l2_by_root_cause'; "
            f"got caplog.records: {[(r.levelname, r.message) for r in caplog.records]}"
        )


class TestAddMembersToL2:
    """EscalationQueue.add_members_to_l2() appends member ids to a pending L2."""

    def _make_l2(self, queue: EscalationQueue, task_id: str = 'task-1') -> Escalation:
        """Submit a pending L2 escalation with an initial member."""
        esc = Escalation(
            id=queue.make_id(task_id),
            task_id=task_id,
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='L2 cluster',
            level=2,
            root_cause='Bad merge strategy',
            members=['esc-l1-0'],
        )
        queue.submit(esc)
        return esc

    def test_returns_updated_escalation(self, tmp_path: Path):
        """(a) Returns the updated Escalation object."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)

        result = queue.add_members_to_l2(l2.id, ['esc-l1-1'])

        assert result is not None, 'Expected updated Escalation, got None'
        assert isinstance(result, Escalation)

    def test_appends_new_members(self, tmp_path: Path):
        """(b) Appends new member ids, preserving order — no duplicates (set-union)."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)  # already has 'esc-l1-0'

        result = queue.add_members_to_l2(l2.id, ['esc-l1-1', 'esc-l1-2'])

        assert result is not None
        assert 'esc-l1-0' in result.members  # original preserved
        assert 'esc-l1-1' in result.members  # new member added
        assert 'esc-l1-2' in result.members  # new member added
        assert len(result.members) == 3, f'Expected 3 members, got {result.members}'

    def test_set_union_semantics_no_duplicates(self, tmp_path: Path):
        """(b cont.) Adding an already-existing member id does NOT duplicate it."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)  # already has 'esc-l1-0'

        result = queue.add_members_to_l2(l2.id, ['esc-l1-0', 'esc-l1-1'])

        assert result is not None
        assert result.members.count('esc-l1-0') == 1, 'Duplicate members must not be added'
        assert 'esc-l1-1' in result.members
        assert len(result.members) == 2

    def test_leaves_other_fields_untouched(self, tmp_path: Path):
        """(c) root_cause, options, summary, detail, timestamp are not modified."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = Escalation(
            id=queue.make_id('task-1'),
            task_id='task-1',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='Original summary',
            level=2,
            root_cause='Bad merge strategy',
            options=['A: fix', 'B: rollback'],
            detail='Original evidence',
            members=['esc-l1-0'],
        )
        queue.submit(esc)
        original_ts = esc.timestamp

        result = queue.add_members_to_l2(esc.id, ['esc-l1-1'])

        assert result is not None
        assert result.root_cause == 'Bad merge strategy'
        assert result.options == ['A: fix', 'B: rollback']
        assert result.summary == 'Original summary'
        assert result.detail == 'Original evidence'
        assert result.timestamp == original_ts

    def test_returns_none_when_l2_not_found_in_queue_root(self, tmp_path: Path):
        """(d) Returns None when the L2 is archived or unknown (refuses archived L2s)."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)
        queue.resolve(l2.id, 'Fixed', resolution_class='actionable')  # moves to archive

        result = queue.add_members_to_l2(l2.id, ['esc-l1-1'])

        assert result is None, f'Expected None for archived L2, got {result!r}'

    def test_returns_none_for_unknown_id(self, tmp_path: Path):
        """(d cont.) Returns None for a completely unknown id."""
        queue = EscalationQueue(tmp_path / 'esc')

        result = queue.add_members_to_l2('esc-does-not-exist', ['esc-l1-1'])

        assert result is None, f'Expected None for unknown id, got {result!r}'

    def test_empty_new_member_ids_is_noop(self, tmp_path: Path):
        """(e) add_members_to_l2 with empty new_member_ids returns escalation unchanged."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)  # has 'esc-l1-0'

        result = queue.add_members_to_l2(l2.id, [])

        assert result is not None
        assert result.members == ['esc-l1-0'], f'Expected unchanged members, got {result.members}'

    def test_write_is_durable_reload_shows_appended_members(self, tmp_path: Path):
        """(f) Reload via queue.get(l2_id) shows the appended members."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)

        queue.add_members_to_l2(l2.id, ['esc-l1-1', 'esc-l1-2'])

        reloaded = queue.get(l2.id)
        assert reloaded is not None
        assert 'esc-l1-0' in reloaded.members
        assert 'esc-l1-1' in reloaded.members
        assert 'esc-l1-2' in reloaded.members
        assert len(reloaded.members) == 3

    def test_internal_duplicates_in_new_member_ids_are_deduplicated(self, tmp_path: Path):
        """Suggestion-3: new_member_ids=['a','a','b'] adds 'a' exactly once.

        Set-union is only against *existing* members; if new_member_ids itself
        contains duplicates they must be collapsed before the union so each id
        appears at most once in the resulting members list.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)  # already has 'esc-l1-0'

        result = queue.add_members_to_l2(l2.id, ['esc-l1-1', 'esc-l1-1', 'esc-l1-2'])

        assert result is not None
        assert result.members.count('esc-l1-1') == 1, (
            f"'esc-l1-1' must appear exactly once, got {result.members}"
        )
        assert 'esc-l1-2' in result.members
        assert result.members.count('esc-l1-0') == 1  # original untouched
        assert len(result.members) == 3, (
            f'Expected 3 unique members (esc-l1-0, esc-l1-1, esc-l1-2), got {result.members}'
        )

    # -- C2: incoming framing is PRESERVED, not discarded (task 3997) --------

    def _framed_l2(self, queue: EscalationQueue) -> Escalation:
        """A pending L2 carrying its OWN original framing, so it is assertable."""
        esc = Escalation(
            id=queue.make_id('task-1'),
            task_id='task-1',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='ORIGINAL one-line hypothesis',
            detail='ORIGINAL evidence text',
            root_cause='Bad merge strategy',
            options=['A: fix', 'B: rollback'],
            level=2,
            members=['esc-l1-0'],
        )
        queue.submit(esc)
        return esc

    def _on_disk(self, queue: EscalationQueue, esc_id: str) -> Escalation:
        return Escalation.from_json((queue.queue_dir / f'{esc_id}.json').read_text())

    def test_add_members_preserves_incoming_framing(self, tmp_path: Path):
        """A fold's incoming framing is APPENDED to `amendments`, never discarded.

        C2.  Repeated promotes of the same cluster used to drop every incoming
        root_cause/evidence/options/summary on the floor (measured: 336,875
        characters lost).  They are now preserved alongside — never instead of —
        the record's own original framing.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._framed_l2(queue)
        original_ts = l2.timestamp

        result = queue.add_members_to_l2(
            l2.id, ['esc-l1-1'],
            root_cause='canonical root cause v2',
            evidence='NEW evidence text authored by this promote',
            options=['C: third way'],
            summary='new one-line hypothesis',
            agent_role='escalation-watcher-auto',
        )

        assert result is not None
        # (a) the incoming framing landed, verbatim.
        assert len(result.amendments) == 1, (
            f'Expected exactly one amendment, got {result.amendments!r}'
        )
        amendment = result.amendments[0]
        assert amendment['root_cause'] == 'canonical root cause v2'
        assert amendment['summary'] == 'new one-line hypothesis'
        assert amendment['options'] == ['C: third way']
        assert amendment['detail'] == 'NEW evidence text authored by this promote', (
            "the incoming `evidence` argument is stored under `detail` — the same "
            f'field the create path writes it to; got {amendment!r}'
        )
        assert amendment['agent_role'] == 'escalation-watcher-auto'

        # (b) the queue stamped the clock itself — a real, parseable ISO instant.
        from datetime import datetime
        assert amendment['timestamp'], f'amendment carries no timestamp: {amendment!r}'
        datetime.fromisoformat(amendment['timestamp'])

        # (c) APPEND, NOT OVERWRITE: the record's own framing is immutable.
        assert result.root_cause == 'Bad merge strategy'
        assert result.detail == 'ORIGINAL evidence text'
        assert result.options == ['A: fix', 'B: rollback']
        assert result.summary == 'ORIGINAL one-line hypothesis'
        assert result.timestamp == original_ts

        # (d) DURABILITY: it is on disk, not just on the returned object.
        reloaded = self._on_disk(queue, l2.id)
        assert reloaded.amendments == result.amendments, (
            f'amendment did not survive to disk: {reloaded.amendments!r}'
        )
        assert reloaded.root_cause == 'Bad merge strategy'

    def test_add_members_records_amendment_with_no_new_members(self, tmp_path: Path):
        """A framing-only fold (ZERO new members) still preserves the framing.

        This is the repeated-promote-of-the-same-cluster case where the measured
        336,875 characters were lost: `if not new_member_ids and severity_floor
        is None: return esc` treated it as a no-op and discarded the framing.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._framed_l2(queue)
        assert l2.updated_at is None

        result = queue.add_members_to_l2(
            l2.id, [],
            root_cause='same cluster, third pass',
            evidence='third-pass evidence',
            summary='third-pass hypothesis',
            agent_role='escalation-watcher-auto',
        )

        assert result is not None
        assert len(result.amendments) == 1, (
            f'A framing-only fold must NOT be treated as a no-op: {result.amendments!r}'
        )
        assert result.amendments[0]['detail'] == 'third-pass evidence'
        # New framing IS a substantive content change: it is exactly the
        # re-assess trigger the watcher's stamp-then-skip protocol keys off
        # (updated_at > triaged_at), so it must bump rather than sit silent.
        assert result.updated_at is not None, (
            'A framing-only fold must stamp updated_at — otherwise a record that '
            'silently gained new framing is skipped forever'
        )
        assert result.members == ['esc-l1-0'], (
            f'members must be untouched by a framing-only fold, got {result.members}'
        )
        assert self._on_disk(queue, l2.id).amendments == result.amendments

    def test_add_members_without_framing_records_no_amendment(self, tmp_path: Path):
        """The existing two-positional-arg call form appends nothing (back-compat).

        No framing means no amendment: a bare member append must not manufacture
        an empty row that burns cap budget and reads as a reframing that never
        happened.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._framed_l2(queue)

        result = queue.add_members_to_l2(l2.id, ['esc-l1-1'])

        assert result is not None
        assert result.members == ['esc-l1-0', 'esc-l1-1']
        assert result.amendments == [], (
            f'A framing-free call must record no amendment, got {result.amendments!r}'
        )
        assert self._on_disk(queue, l2.id).amendments == []

    def test_repeated_identical_framing_records_one_amendment(self, tmp_path: Path):
        """Framing identical to the LAST amendment is a true no-op — not re-recorded.

        A rotation re-promoting the same cluster with UNCHANGED text has
        contributed nothing.  Re-recording it would manufacture a spurious
        updated_at bump (re-triggering the watcher's re-assess on a no-op — the
        contract task 3976 pinned) and burn cap budget, so MAX_AMENDMENTS worth
        of identical rows would push genuinely-distinct earlier framings out via
        the drop-oldest policy.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._framed_l2(queue)
        framing = {
            'root_cause': 'canonical root cause v2',
            'evidence': 'evidence text',
            'summary': 'hypothesis',
            'options': ['C: third way'],
            'agent_role': 'escalation-watcher-auto',
        }

        first = queue.add_members_to_l2(l2.id, [], **framing)
        assert first is not None and len(first.amendments) == 1
        bumped_at = first.updated_at
        assert bumped_at is not None

        again = queue.add_members_to_l2(l2.id, [], **framing)

        assert again is not None
        assert len(again.amendments) == 1, (
            f'identical framing must not be re-recorded, got {again.amendments!r}'
        )
        assert again.updated_at == bumped_at, (
            'a framing-identical re-promote is a true no-op and must not bump '
            f'updated_at, got {bumped_at!r} -> {again.updated_at!r}'
        )

        # But a genuine reframing is new relative to what the record currently
        # says, so it IS recorded.
        changed = queue.add_members_to_l2(
            l2.id, [], **{**framing, 'summary': 'a genuinely different hypothesis'},
        )
        assert changed is not None
        assert len(changed.amendments) == 2, (
            f'a changed framing must be recorded, got {changed.amendments!r}'
        )

        # A -> B -> A: returning to an EARLIER position is new relative to what
        # the record currently says, so it is recorded too.  This is the whole
        # justification for comparing against the LAST position rather than the
        # whole list — without this call, an "optimisation" that deduped against
        # every past amendment would pass this suite untouched.
        returned = queue.add_members_to_l2(l2.id, [], **framing)
        assert returned is not None
        assert len(returned.amendments) == 3, (
            f'a return to an earlier framing must be recorded, got '
            f'{returned.amendments!r}'
        )
        first_view, last_view = (
            {k: a[k] for k in ('root_cause', 'summary', 'detail', 'options')}
            for a in (returned.amendments[0], returned.amendments[-1])
        )
        assert last_view == first_view, (
            f'the re-submitted framing must round-trip verbatim (timestamp aside): '
            f'{first_view!r} -> {last_view!r}'
        )
        assert returned.amendments[-1]['timestamp'] != returned.amendments[0]['timestamp'], (
            'each amendment is stamped at ITS OWN write time; two entries sharing '
            'a timestamp would mean the queue reused the first stamp'
        )

    def test_repromote_identical_to_the_records_own_framing_is_a_no_op(
        self, tmp_path: Path,
    ):
        """The FIRST re-promote is compared against the record's OWN framing.

        An L2's first re-promote is the one most likely to carry text
        byte-identical to the create — the watcher recomputes the same cluster
        and re-sends the same framing.  Treating "no amendments yet" as
        "nothing to compare against" recorded a verbatim copy of the record's
        own root_cause/detail/options/summary: one spurious `updated_at` bump
        per L2, which re-triggers the watcher's stamp-then-skip re-assess
        protocol (the contract task 3976 pinned) on a genuine no-op, plus one
        cap slot burned on text already durably on the record.

        The record's own framing IS the implicit `amendments[-1]`.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._framed_l2(queue)
        assert l2.updated_at is None

        result = queue.add_members_to_l2(
            l2.id,
            ['esc-l1-0'],  # already a member: nothing new to append either
            # Byte-identical to what _framed_l2 created the record with.
            root_cause='Bad merge strategy',
            evidence='ORIGINAL evidence text',
            options=['A: fix', 'B: rollback'],
            summary='ORIGINAL one-line hypothesis',
            agent_role='escalation-watcher-auto',
        )

        assert result is not None
        assert result.amendments == [], (
            'framing identical to the record\'s OWN framing contributes nothing '
            f'and must not be recorded, got {result.amendments!r}'
        )
        assert result.updated_at is None, (
            'a no-op must not bump updated_at — that bump re-triggers the '
            f'watcher re-assess protocol on nothing, got {result.updated_at!r}'
        )
        # DURABILITY: not merely absent from the returned object.
        on_disk = self._on_disk(queue, l2.id)
        assert on_disk.amendments == []
        assert on_disk.updated_at is None

    def test_repromote_differing_only_in_root_cause_whitespace_is_a_no_op(
        self, tmp_path: Path,
    ):
        """The dedup KEY is compared stripped, mirroring how the fold was routed.

        `find_pending_l2_by_root_cause` matches on `root_cause.strip()`, and the
        create path stores the stripped value — so a fold whose key differs only
        in surrounding whitespace found THIS L2 by that very key.  Recording it
        as new framing would contradict the lookup that routed it here.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._framed_l2(queue)

        result = queue.add_members_to_l2(
            l2.id, [],
            root_cause='  Bad merge strategy\n',
            evidence='ORIGINAL evidence text',
            options=['A: fix', 'B: rollback'],
            summary='ORIGINAL one-line hypothesis',
        )

        assert result is not None
        assert result.amendments == [], (
            f'whitespace on the dedup key is not a reframing, got {result.amendments!r}'
        )
        assert result.updated_at is None

    def test_amendment_fields_are_elided_to_their_named_caps(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ):
        """Each entry is BYTE-bounded, marked, and the loss is counted.

        The entry cap alone bounds nothing: an amendment's `detail` is the
        promote's unbounded free-text `evidence` argument — the same field the
        compact projection exists to keep off the wire — so a hot-folding L2
        could sit "inside `MAX_AMENDMENTS`" while growing by hundreds of KB,
        and every reader of a FULL record pays that (`get_escalation`,
        `get_pending_escalations(compact=False)`, every sweep's JSON parse).

        Bounds are derived from the constants' NAMES, never their values.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._framed_l2(queue)
        over = 50  # comfortably past every cap, whatever they are retuned to

        with caplog.at_level(logging.WARNING, logger='escalation.amendments'):
            result = queue.add_members_to_l2(
                l2.id, [],
                root_cause='R' * (MAX_AMENDMENT_LINE_CHARS + over),
                summary='S' * (MAX_AMENDMENT_LINE_CHARS + over),
                evidence='D' * (MAX_AMENDMENT_DETAIL_CHARS + over),
                options=(
                    ['O' * (MAX_AMENDMENT_LINE_CHARS + over)]
                    * (MAX_AMENDMENT_OPTIONS + 2)
                ),
                agent_role='escalation-watcher-auto',
            )

        assert result is not None
        assert len(result.amendments) == 1
        amendment = result.amendments[0]

        # (a) the KEPT text of each field is capped — the marker is allowed to
        # push the stored string past the cap, but the payload is not.
        assert amendment['root_cause'].count('R') == MAX_AMENDMENT_LINE_CHARS
        assert amendment['summary'].count('S') == MAX_AMENDMENT_LINE_CHARS
        assert amendment['detail'].count('D') == MAX_AMENDMENT_DETAIL_CHARS
        # (b) the options LIST is capped in length, and each option in width.
        assert len(amendment['options']) == MAX_AMENDMENT_OPTIONS, (
            f'the options list must be length-capped, got '
            f'{len(amendment["options"])}'
        )
        assert all(
            o.count('O') == MAX_AMENDMENT_LINE_CHARS for o in amendment['options']
        )
        # (c) the elision is MARKED IN-BAND, so a reader can tell the head of a
        # framing from the whole of one without cross-referencing anything.
        assert amendment['detail'].endswith(' ...]'), (
            f'elision must be marked in-band, got tail {amendment["detail"][-80:]!r}'
        )
        assert str(over) in amendment['detail'], (
            f'the marker must name what it dropped: {amendment["detail"][-120:]!r}'
        )
        # (d) the loss is DURABLY COUNTED on the record (INV-8) — the byte-side
        # counterpart of amendments_truncated.
        shed_options = 2 * (MAX_AMENDMENT_LINE_CHARS + over)
        expected = over * (3 + MAX_AMENDMENT_OPTIONS) + shed_options
        assert result.amendments_chars_elided == expected, (
            f'expected {expected} elided chars, got {result.amendments_chars_elided}'
        )
        assert self._on_disk(queue, l2.id).amendments_chars_elided == expected
        assert any(
            'elided' in r.getMessage()
            for r in caplog.records
            if r.name == 'escalation.amendments'
        ), 'elision must also be loud in the log'

        # (e) elision does not defeat repeat detection: the SAME oversized
        # framing re-submitted is still a no-op, because both sides are elided
        # by the same builder.
        bumped_at = result.updated_at
        again = queue.add_members_to_l2(
            l2.id, [],
            root_cause='R' * (MAX_AMENDMENT_LINE_CHARS + over),
            summary='S' * (MAX_AMENDMENT_LINE_CHARS + over),
            evidence='D' * (MAX_AMENDMENT_DETAIL_CHARS + over),
            options=(
                ['O' * (MAX_AMENDMENT_LINE_CHARS + over)]
                * (MAX_AMENDMENT_OPTIONS + 2)
            ),
        )
        assert again is not None
        assert len(again.amendments) == 1, (
            f'elided framing must still compare equal, got {again.amendments!r}'
        )
        assert again.updated_at == bumped_at

    def test_amendment_list_size_envelope_is_bounded(self, tmp_path: Path):
        """The whole list's SIZE — not just its length — is bounded by the caps.

        The property the caps exist for, asserted end-to-end: feed folds far
        larger than any cap, fill past `MAX_AMENDMENTS`, and the stored framing
        still fits an envelope computed FROM the constants.  Without per-field
        elision this is ~5 MB of durable record.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._framed_l2(queue)
        huge = 50_000

        for i in range(MAX_AMENDMENTS + 3):
            queue.add_members_to_l2(
                l2.id, [],
                root_cause=f'{i}' + 'R' * huge,
                summary=f'{i}' + 'S' * huge,
                evidence=f'{i}' + 'D' * huge,
                options=[f'{i}' + 'O' * huge] * 10,
                agent_role='escalation-watcher-auto',
            )

        record = self._on_disk(queue, l2.id)
        assert len(record.amendments) == MAX_AMENDMENTS
        stored = sum(
            len(a['root_cause']) + len(a['summary']) + len(a['detail'])
            + sum(len(o) for o in a['options'])
            for a in record.amendments
        )
        # Per-entry payload, derived from the constants; the marker allowance
        # covers the in-band elision notes (one per elided field).
        marker_allowance = 120
        fields_per_entry = 3 + MAX_AMENDMENT_OPTIONS
        envelope = MAX_AMENDMENTS * (
            2 * MAX_AMENDMENT_LINE_CHARS
            + MAX_AMENDMENT_DETAIL_CHARS
            + MAX_AMENDMENT_OPTIONS * MAX_AMENDMENT_LINE_CHARS
            + fields_per_entry * marker_allowance
        )
        assert stored <= envelope, (
            f'amendments must stay inside the {envelope}-char envelope the caps '
            f'imply, got {stored}'
        )
        # And the byte loss is counted, not silent.
        assert record.amendments_chars_elided > 0

    def test_add_members_reports_its_amendment_outcome(self, tmp_path: Path):
        """The WRITER reports what it did, on every return path.

        `promote_to_l2` needs two facts per fold — did this call record framing,
        and did it shed any — to report `amendment_recorded` and to trigger the
        truncation storm escape.  Re-deriving them in the server from a pre-read
        plus a "did the count grow" heuristic cost a second full record parse per
        fold and raced: this queue is built for cross-process mutators, so a
        concurrent fold between the pre-read and the call made the flag wrong in
        either direction.  Computed inside `escalation_id_lock`, it is exact.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._framed_l2(queue)

        def fresh() -> AmendmentOutcome:
            # Deliberately seeded with WRONG values on every key, so "filled on
            # every return path" is actually tested rather than assumed.
            return {
                'recorded': True, 'dropped': 9, 'variant_added': True, 'variants': 99,
            }

        def amendment_facts(outcome: AmendmentOutcome) -> dict[str, object]:
            """Just the amendment half — the variant half has its own suite."""
            return {'recorded': outcome['recorded'], 'dropped': outcome['dropped']}

        # (a) NOT FOUND — EVERY key filled, not left missing, so the caller can
        # read any of them without guarding.
        missing = fresh()
        assert queue.add_members_to_l2(
            'esc-does-not-exist', ['esc-l1-9'], outcome=missing,
        ) is None
        assert missing == {
            'recorded': False, 'dropped': 0, 'variant_added': False, 'variants': 0,
        }

        # (b) NO-OP early return (no members, no floor, no framing).
        noop = fresh()
        queue.add_members_to_l2(l2.id, [], outcome=noop)
        assert noop == {
            'recorded': False, 'dropped': 0, 'variant_added': False, 'variants': 0,
        }

        # (c) a bare member append records nothing — and carries no spelling, so
        # it seeds no variant either.
        bare = fresh()
        queue.add_members_to_l2(l2.id, ['esc-l1-1'], outcome=bare)
        assert bare == {
            'recorded': False, 'dropped': 0, 'variant_added': False, 'variants': 0,
        }

        # (d) framing recorded, nothing shed.  One definition of the framing
        # text, used by both this call and the repeat below, so (e) is a true
        # byte-identical re-promote by construction.
        def fold(outcome: AmendmentOutcome) -> None:
            queue.add_members_to_l2(
                l2.id, [], outcome=outcome,
                root_cause='canonical root cause v2',
                evidence='first evidence',
                summary='first hypothesis',
            )

        recorded = fresh()
        fold(recorded)
        assert amendment_facts(recorded) == {'recorded': True, 'dropped': 0}

        # (e) a framing-identical repeat is suppressed — and says so.
        repeat = fresh()
        fold(repeat)
        assert amendment_facts(repeat) == {'recorded': False, 'dropped': 0}, (
            'a suppressed repeat must not report a write'
        )

        # (f) at the cap, an append SHEDS — and the count is this call's own,
        # not a difference inferred from a racy pre-read.
        for i in range(MAX_AMENDMENTS):
            queue.add_members_to_l2(
                l2.id, [], root_cause=f'fill {i}', evidence=f'fill evidence {i}',
            )
        truncating = fresh()
        queue.add_members_to_l2(
            l2.id, [], outcome=truncating,
            root_cause='one past the cap', evidence='overflow evidence',
        )
        assert amendment_facts(truncating) == {'recorded': True, 'dropped': 1}, (
            f'a truncating append must report both facts, got {truncating}'
        )
        capped = queue.get(l2.id)
        assert capped is not None and len(capped.amendments) == MAX_AMENDMENTS

    def test_amendment_list_is_capped_and_truncation_is_loud(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture,
    ):
        """Amendment growth is bounded, sheds the OLDEST, and counts what it shed.

        INV-7: the cap has a NAME (`MAX_AMENDMENTS`), a direction (drop oldest)
        and an owner (this method, at write time).  The loop bound is derived
        FROM the constant, never hardcoded — a literal here would encode the
        constant's VALUE instead of its NAME and go stale the moment it is
        retuned (sibling task 3998 raises the fold rate by design).

        Shedding the OLDEST is safe precisely because the ORIGINAL framing is
        never in this list at all: it lives permanently in the record's own
        immutable root_cause/detail/options/summary, so the oldest amendment is
        the least-informative entry and a rotation triaging NOW needs the most
        recent framing.
        """
        overflow = 3
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._framed_l2(queue)

        with caplog.at_level(logging.WARNING, logger='escalation.amendments'):
            for i in range(MAX_AMENDMENTS + overflow):
                result = queue.add_members_to_l2(
                    l2.id, [],
                    root_cause=f'root cause pass {i}',
                    evidence=f'evidence pass {i}',
                    agent_role='escalation-watcher-auto',
                )

        assert result is not None
        # (a) growth is BOUNDED.
        assert len(result.amendments) == MAX_AMENDMENTS, (
            f'Expected the list capped at {MAX_AMENDMENTS}, '
            f'got {len(result.amendments)}'
        )
        # (b) the RETAINED entries are the most RECENT ones — identified by
        # index-derived content, not by position alone.
        retained = {a['root_cause'] for a in result.amendments}
        assert retained == {
            f'root cause pass {i}'
            for i in range(overflow, MAX_AMENDMENTS + overflow)
        }, f'Expected the newest {MAX_AMENDMENTS} passes to survive, got {sorted(retained)}'
        assert result.amendments[-1]['detail'] == (
            f'evidence pass {MAX_AMENDMENTS + overflow - 1}'
        ), 'the most recent framing must be the LAST entry'
        # (c) the loss is DURABLY COUNTED on the record — assertable without
        # scraping logs (INV-8).
        assert result.amendments_truncated == overflow, (
            f'Expected {overflow} shed entries counted, got {result.amendments_truncated}'
        )

        # (d) and it is LOUD.
        warning_records = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name == 'escalation.amendments'
        ]
        assert warning_records, (
            f"Expected a WARNING at logger 'escalation.amendments'; got records: {caplog.records}"
        )
        assert any(l2.id in r.getMessage() for r in warning_records), (
            f'Expected a truncation WARNING naming {l2.id}; '
            f'got {[r.getMessage() for r in warning_records]}'
        )

        # The cap is enforced on DISK too, not just on the returned object —
        # the trim rides the same single _rewrite as the append.
        reloaded = self._on_disk(queue, l2.id)
        assert len(reloaded.amendments) == MAX_AMENDMENTS
        assert reloaded.amendments_truncated == overflow
        assert {a['root_cause'] for a in reloaded.amendments} == retained


class TestStampTriage:
    """EscalationQueue.stamp_triage() stamps a triage-ack annotation on a pending record.

    This is an ANNOTATION, not a resolution: it must work on a pending L2 that
    the {0,1}-level-capped watcher connection is still forbidden to resolve.
    """

    def _make_pending(self, queue: EscalationQueue, task_id: str = 'task-1', level: int = 2) -> Escalation:
        esc = Escalation(
            id=queue.make_id(task_id),
            task_id=task_id,
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='pending L2 for triage stamp test',
            level=level,
        )
        queue.submit(esc)
        return esc

    def test_stamps_pending_record(self, tmp_path: Path):
        """(a) Stamping a pending record sets triaged_at/triaged_by/triage_note, keeps status/level."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        result = queue.stamp_triage(
            esc.id, triaged_by='orchestrator-escalation-watcher-auto',
            triage_note='task-604 status==done | probe: get_task 604 -> status=done',
        )

        assert result is not None
        assert result.triaged_at is not None, 'Expected triaged_at to be stamped'
        assert result.triaged_by == 'orchestrator-escalation-watcher-auto'
        assert result.triage_note == 'task-604 status==done | probe: get_task 604 -> status=done'
        assert result.status == 'pending', 'stamp_triage must not change status'
        assert result.level == 2, 'stamp_triage must not change level'

    def test_stamp_does_not_archive(self, tmp_path: Path):
        """(a cont.) The file stays in the queue root (not moved to archive)."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        queue.stamp_triage(esc.id, triaged_by='watcher', triage_note='note')

        path = queue.queue_dir / f'{esc.id}.json'
        assert path.exists(), 'Expected the record to remain in the queue root after stamping'

    def test_stamp_is_durable_reload_shows_triage(self, tmp_path: Path):
        """(a cont.) Reload via queue.get(id) shows the stamped triage fields."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        queue.stamp_triage(esc.id, triaged_by='watcher', triage_note='predicate P | probe: cmd -> out')

        reloaded = queue.get(esc.id)
        assert reloaded is not None
        assert reloaded.triaged_by == 'watcher'
        assert reloaded.triage_note == 'predicate P | probe: cmd -> out'
        assert reloaded.triaged_at is not None

    def test_returns_none_for_unknown_id(self, tmp_path: Path):
        """(b) Returns None for a completely unknown id."""
        queue = EscalationQueue(tmp_path / 'esc')

        result = queue.stamp_triage('esc-does-not-exist', triaged_by='watcher', triage_note='note')

        assert result is None, f'Expected None for unknown id, got {result!r}'

    def test_returns_none_for_archived_resolved_record(self, tmp_path: Path):
        """(c) Returns None for a resolved+archived record; never resurrects it into the queue root."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)
        queue.resolve(esc.id, 'Fixed', resolution_class='actionable')  # moves to archive

        result = queue.stamp_triage(esc.id, triaged_by='watcher', triage_note='note')

        assert result is None, f'Expected None for archived record, got {result!r}'
        path = queue.queue_dir / f'{esc.id}.json'
        assert not path.exists(), 'stamp_triage must not resurrect the archived record into the queue root'

        archived = queue.get(esc.id)  # falls back to archive
        assert archived is not None
        assert archived.triaged_at is None, 'Archived record must not gain a triage stamp'

    def test_re_stamp_with_none_triaged_by_preserves_existing_value(self, tmp_path: Path):
        """A re-stamp with triaged_by=None leaves the existing triaged_by
        untouched, while triaged_at still advances — a bare re-stamp (no new
        attribution supplied) is a harmless freshness bump, never a wipe."""
        import time

        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        first = queue.stamp_triage(
            esc.id, triaged_by='watcher', triage_note='predicate P | probe: cmd -> out',
        )
        assert first is not None
        assert first.triaged_at is not None
        first_triaged_at = first.triaged_at

        time.sleep(0.01)  # ensure distinct timestamps
        second = queue.stamp_triage(esc.id, triaged_by=None, triage_note='predicate P | probe: cmd -> out')

        assert second is not None
        assert second.triaged_by == 'watcher', (
            f'Expected triaged_by to be preserved when re-stamped with None, got {second.triaged_by!r}'
        )
        assert second.triaged_at is not None
        assert second.triaged_at > first_triaged_at, 'Expected triaged_at to advance even on a bare re-stamp'

    def test_re_stamp_with_empty_triage_note_preserves_existing_note(self, tmp_path: Path):
        """triage_note mirrors the triaged_by preserve-on-absent pattern: a
        re-stamp with the default '' (omitted) leaves the existing note
        untouched, so a bare freshness-bump re-stamp can never silently wipe
        a previously-recorded predicate/probe."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        queue.stamp_triage(esc.id, triaged_by='watcher', triage_note='predicate P | probe: cmd -> out')

        result = queue.stamp_triage(esc.id, triaged_by='watcher')  # triage_note omitted -> default ''

        assert result is not None
        assert result.triage_note == 'predicate P | probe: cmd -> out', (
            f'Expected the prior note to be preserved on an empty re-stamp, got {result.triage_note!r}'
        )

    def test_re_stamp_with_new_triage_note_overwrites(self, tmp_path: Path):
        """A non-empty triage_note DOES overwrite the prior note — this is the
        normal re-assessment path (stamp-then-skip: re-derive and re-stamp
        once staleness/change is detected)."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        queue.stamp_triage(esc.id, triaged_by='watcher', triage_note='stale predicate | probe: old cmd -> old out')

        result = queue.stamp_triage(
            esc.id, triaged_by='watcher', triage_note='fresh predicate | probe: new cmd -> new out',
        )

        assert result is not None
        assert result.triage_note == 'fresh predicate | probe: new cmd -> new out', (
            f'Expected a non-empty re-stamp to overwrite the prior note, got {result.triage_note!r}'
        )


class TestUpdatedAtStamp:
    """updated_at is a last-substantive-change marker: bumped by add_members_to_l2's real
    append path, left untouched by its no-op path, never touched by stamp_triage
    (an annotation must not masquerade as a content change), and bumped by
    attach_dedupe_child (a fold IS a content change — recurrence count up, possible
    severity promotion)."""

    def _make_l2(self, queue: EscalationQueue, task_id: str = 'task-1') -> Escalation:
        esc = Escalation(
            id=queue.make_id(task_id),
            task_id=task_id,
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='L2 cluster for updated_at test',
            level=2,
            root_cause='Bad merge strategy',
            members=['esc-l1-0'],
        )
        queue.submit(esc)
        return esc

    def test_add_members_to_l2_sets_updated_at_on_real_append(self, tmp_path: Path):
        """(a) A genuinely-new member append stamps updated_at."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)
        assert l2.updated_at is None

        result = queue.add_members_to_l2(l2.id, ['esc-l1-1'])

        assert result is not None
        assert result.updated_at is not None, 'Expected updated_at to be stamped on real append'

    def test_add_members_to_l2_no_op_append_does_not_set_updated_at(self, tmp_path: Path):
        """(b) Appending only already-present member ids is a no-op — updated_at stays None."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)  # already has 'esc-l1-0'

        result = queue.add_members_to_l2(l2.id, ['esc-l1-0'])

        assert result is not None
        assert result.updated_at is None, (
            f'Expected updated_at to stay None on no-op append, got {result.updated_at!r}'
        )

    def test_stamp_triage_does_not_set_updated_at(self, tmp_path: Path):
        """(c) stamp_triage is an annotation — it must not bump updated_at."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)

        result = queue.stamp_triage(l2.id, triaged_by='watcher', triage_note='note')

        assert result is not None
        assert result.updated_at is None, (
            f'Expected updated_at to stay None after stamp_triage, got {result.updated_at!r}'
        )

    def _make_pending_parent(self, queue: EscalationQueue, task_id: str = 'task-1') -> Escalation:
        """Seed a PENDING dedupe parent.

        attach_dedupe_child loads from the queue ROOT only and returns None for
        archived parents, so this record must stay pending — hence a plain
        submit and no resolve.  Seeded at ``info`` so the fold below also
        exercises the max_severity promotion that makes the staleness bump
        load-bearing.
        """
        esc = Escalation(
            id=queue.make_id(task_id),
            task_id=task_id,
            agent_role='implementer',
            severity='info',
            category='infra_issue',
            summary='fused-memory connection timeout on port 8002',
        )
        queue.submit(esc)
        return esc

    def test_attach_dedupe_child_sets_updated_at_on_a_triaged_parent(self, tmp_path: Path):
        """(d) A dedupe fold IS a substantive change, so it must bump updated_at.

        The contract this defends: a triaged pending parent that then folds in
        duplicates gains recurrence count (``dedupe_count``) and can be promoted
        info->blocking by ``max_severity``, yet used to read ``updated_at is
        None``.  An L1/L2 rotation applying the "updated_at is not None and is
        newer than triaged_at" re-verify rule (the triage quad in models.py;
        skills/escalation-watcher/SKILL.md) would therefore trust the now-stale
        triage note and skip re-assessing a record that has materially changed.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        parent = self._make_pending_parent(queue)
        assert parent.updated_at is None
        assert parent.triaged_at is None

        stamped = queue.stamp_triage(
            parent.id,
            triaged_by='escalation-watcher-auto',
            triage_note='verified predicate + probe',
        )
        assert stamped is not None

        # Re-pin the existing stamp_triage contract as THIS test's precondition:
        # an annotation stamps triaged_at and leaves updated_at alone, so the
        # bump asserted below can only have come from the fold.
        after_triage = queue.get(parent.id)
        assert after_triage is not None
        assert after_triage.triaged_at is not None
        assert after_triage.updated_at is None, (
            'Precondition: stamp_triage must not bump updated_at, got '
            f'{after_triage.updated_at!r}'
        )

        result = queue.attach_dedupe_child(parent.id, 'esc-2-1', child_severity='blocking')

        assert result is not None
        assert result.updated_at is not None, (
            'Expected attach_dedupe_child to stamp updated_at: a fold raises '
            'dedupe_count and can promote severity, so a parent reading '
            'updated_at=None after folding makes an L1/L2 rotation trust a '
            'stale triage note and skip re-assessing it'
        )
        assert result.triaged_at is not None
        assert result.updated_at > result.triaged_at, (
            "The watcher's stamp-then-skip protocol keys off STRICTLY newer, so "
            f'updated_at ({result.updated_at!r}) must exceed triaged_at '
            f'({result.triaged_at!r})'
        )

        # The same two properties must hold on the PERSISTED record, not only on
        # the returned object.
        from_disk = queue.get(parent.id)
        assert from_disk is not None
        assert from_disk.updated_at is not None, (
            'Expected the bump to be durable, not only on the returned object'
        )
        assert from_disk.triaged_at is not None
        assert from_disk.updated_at > from_disk.triaged_at


class TestDeclarePin:
    """EscalationQueue.declare_pin() stamps the declared-dependency marker (task 4377).

    ``stamp_triage``'s structural twin — an annotation writer on a PENDING
    record — but with a different consequence: the marker changes what a
    resolver may do to the record (``escalation/server.py::resolve_issue``
    refuses every non-``park`` action on a marked record), so a silent no-op
    stamp would leave the declarer believing a record is protected when it is
    not.
    """

    DECLARER = 'task-3546-second-deviation-notice'
    REASON = 'mu-gate validation specimen — the evidence base'

    def _make_pending(
        self, queue: EscalationQueue, task_id: str = 'task-3371', level: int = 1,
    ) -> Escalation:
        esc = Escalation(
            id=queue.make_id(task_id),
            task_id=task_id,
            agent_role='steward',
            severity='blocking',
            category='risk_identified',
            summary='pending record for the declared-pin marker',
            level=level,
        )
        queue.submit(esc)
        return esc

    # --- (a) stamps a pending record and persists to disk ---

    def test_stamps_pending_record_and_returns_it(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        result = queue.declare_pin(esc.id, declared_by=[self.DECLARER], reason=self.REASON)

        assert result is not None
        assert result.pin_declared_by == [self.DECLARER]
        assert result.pin_declared_reason == self.REASON

    def test_stamp_is_persisted_to_disk(self, tmp_path: Path):
        """It went through _rewrite, not just an in-memory mutation."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        queue.declare_pin(esc.id, declared_by=[self.DECLARER], reason=self.REASON)

        reread = queue.get(esc.id)
        assert reread is not None
        assert reread.pin_declared_by == [self.DECLARER]
        assert reread.pin_declared_reason == self.REASON

    def test_stamp_does_not_archive(self, tmp_path: Path):
        """The file stays in the queue root — a declaration is not a resolution."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        queue.declare_pin(esc.id, declared_by=[self.DECLARER])

        assert (queue.queue_dir / f'{esc.id}.json').exists()

    # --- (b)/(c) append semantics ---

    def test_second_distinct_declarer_appends_in_declaration_order(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        queue.declare_pin(esc.id, declared_by=['first-gate'])
        result = queue.declare_pin(esc.id, declared_by=['second-gate'])

        assert result is not None
        assert result.pin_declared_by == ['first-gate', 'second-gate']

    def test_redeclaring_an_existing_declarer_is_idempotent(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)
        queue.declare_pin(esc.id, declared_by=[self.DECLARER])

        result = queue.declare_pin(esc.id, declared_by=[self.DECLARER])

        assert result is None, (
            'a wholly-redundant re-declaration adds nothing and must not report success'
        )
        reread = queue.get(esc.id)
        assert reread is not None
        assert reread.pin_declared_by == [self.DECLARER], 'no duplicate entry'

    def test_partially_redundant_declaration_appends_only_the_new_entry(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)
        queue.declare_pin(esc.id, declared_by=['first-gate'])

        result = queue.declare_pin(esc.id, declared_by=['first-gate', 'second-gate'])

        assert result is not None
        assert result.pin_declared_by == ['first-gate', 'second-gate']

    def test_duplicates_within_one_call_are_collapsed(self, tmp_path: Path):
        """The shared normalisation (declared_pins.normalise_declarers) de-dups
        within the incoming list too, not just against what is already there —
        so the write side and the read-side predicate agree on what the field
        holds."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        result = queue.declare_pin(
            esc.id, declared_by=['gate-a', '  gate-a  ', 'gate-b', 'gate-a'],
        )

        assert result is not None
        assert result.pin_declared_by == ['gate-a', 'gate-b']

    # --- (d) asymmetric reason overwrite ---

    def test_reason_is_overwritten_only_when_non_empty(self, tmp_path: Path):
        """The asymmetric-overwrite contract stamp_triage establishes for triage_note."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)
        queue.declare_pin(esc.id, declared_by=['first-gate'], reason=self.REASON)

        result = queue.declare_pin(esc.id, declared_by=['second-gate'], reason='')

        assert result is not None
        assert result.pin_declared_reason == self.REASON, (
            'an empty reason must not silently wipe a previously-recorded one'
        )

    def test_a_non_empty_reason_replaces_the_previous_one(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)
        queue.declare_pin(esc.id, declared_by=['first-gate'], reason='old reason')

        result = queue.declare_pin(esc.id, declared_by=['second-gate'], reason='new reason')

        assert result is not None
        assert result.pin_declared_reason == 'new reason'

    # --- (e) blank normalisation; a no-op stamp must not report success ---

    def test_blank_entries_are_dropped_from_declared_by(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)

        result = queue.declare_pin(esc.id, declared_by=['', '  real-gate  ', '\t'])

        assert result is not None
        assert result.pin_declared_by == ['real-gate']

    def test_empty_declared_by_returns_none_and_writes_nothing(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)
        path = queue.queue_dir / f'{esc.id}.json'
        before = path.read_bytes()

        result = queue.declare_pin(esc.id, declared_by=[])

        assert result is None, 'loud over silent: a no-op stamp must not report success'
        assert path.read_bytes() == before, 'the record must be byte-identical on disk'

    def test_all_blank_declared_by_returns_none_and_writes_nothing(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)
        path = queue.queue_dir / f'{esc.id}.json'
        before = path.read_bytes()

        result = queue.declare_pin(esc.id, declared_by=['', '   ', '\t\n'], reason='r')

        assert result is None
        assert path.read_bytes() == before

    # --- (f)/(g) unknown and archived ids ---

    def test_unknown_id_returns_none(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')

        assert queue.declare_pin('esc-does-not-exist', declared_by=[self.DECLARER]) is None

    def test_resolved_record_returns_none_and_is_not_resurrected(self, tmp_path: Path):
        """Root-only load: the Defect-2 class of bug stamp_triage's contract prevents.

        ``self.get()`` falls back to the archive, and ``_rewrite`` always targets
        the queue root — so loading via ``get()`` here would write an archived
        record back into the pending pile.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)
        queue.resolve(esc.id, 'done')
        assert not (queue.queue_dir / f'{esc.id}.json').exists(), 'precondition: archived'

        result = queue.declare_pin(esc.id, declared_by=[self.DECLARER])

        assert result is None
        assert not (queue.queue_dir / f'{esc.id}.json').exists(), (
            'declare_pin must not resurrect an archived record into the queue root'
        )

    def test_dismissed_record_returns_none(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue)
        queue.resolve(esc.id, 'not a real problem', dismiss=True)

        assert queue.declare_pin(esc.id, declared_by=[self.DECLARER]) is None

    # --- (h) neighbouring fields are untouched ---

    def test_does_not_bump_updated_at_or_touch_status_level_triage(self, tmp_path: Path):
        """add_members_to_l2 stays the sole updated_at writer (see the design decision)."""
        queue = EscalationQueue(tmp_path / 'esc')
        esc = self._make_pending(queue, level=2)
        queue.stamp_triage(esc.id, triaged_by='watcher', triage_note='note')
        triaged_at_before = queue.get(esc.id).triaged_at  # type: ignore[union-attr]

        result = queue.declare_pin(esc.id, declared_by=[self.DECLARER], reason=self.REASON)

        assert result is not None
        assert result.updated_at is None, (
            f'declare_pin must not bump updated_at, got {result.updated_at!r}'
        )
        assert result.status == 'pending'
        assert result.level == 2
        assert result.triaged_at == triaged_at_before
        assert result.triaged_by == 'watcher'


class TestResolveCascade:
    """EscalationQueue.resolve() cascades resolution to member L1s when L2 has members."""

    def _make_l1(self, queue: EscalationQueue, esc_id: str, task_id: str = 'task-1') -> Escalation:
        """Submit a pending L1 escalation."""
        esc = Escalation(
            id=esc_id,
            task_id=task_id,
            agent_role='steward',
            severity='blocking',
            category='design_concern',
            summary='L1 test escalation',
            level=1,
        )
        queue.submit(esc)
        return esc

    def _make_l2_with_members(
        self,
        queue: EscalationQueue,
        l2_id: str,
        member_ids: list[str],
    ) -> Escalation:
        """Submit a pending L2 escalation referencing the given member ids."""
        esc = Escalation(
            id=l2_id,
            task_id='task-cluster',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='L2 cluster',
            level=2,
            root_cause='Bad merge strategy',
            members=list(member_ids),
        )
        queue.submit(esc)
        return esc

    def test_resolve_l2_cascades_resolution_to_members(self, tmp_path: Path):
        """(a) resolve(l2_id) with members=[m1,m2] cascades — m1 and m2 are resolved."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l1(queue, 'esc-l1-1', 'task-1')
        self._make_l1(queue, 'esc-l1-2', 'task-2')
        l2 = self._make_l2_with_members(queue, 'esc-l2-1', ['esc-l1-1', 'esc-l1-2'])

        queue.resolve(l2.id, 'Resolved the root cause', resolution_class='actionable')

        r1 = queue.get('esc-l1-1')
        r2 = queue.get('esc-l1-2')
        assert r1 is not None
        assert r2 is not None
        assert r1.status == 'resolved', f'Expected m1 resolved, got {r1.status!r}'
        assert r2.status == 'resolved', f'Expected m2 resolved, got {r2.status!r}'
        assert r1.resolution == 'Resolved the root cause'
        assert r2.resolution == 'Resolved the root cause'

    def test_members_carry_cascade_resolved_by(self, tmp_path: Path):
        """(b) members carry resolved_by='l2-cascade:{l2_id}' for audit."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l1(queue, 'esc-l1-1')
        l2 = self._make_l2_with_members(queue, 'esc-l2-1', ['esc-l1-1'])

        queue.resolve(l2.id, 'Fixed upstream', resolution_class='actionable')

        m = queue.get('esc-l1-1')
        assert m is not None
        expected_by = f'l2-cascade:{l2.id}'
        assert m.resolved_by == expected_by, (
            f"Expected resolved_by={expected_by!r}, got {m.resolved_by!r}"
        )

    def test_dismiss_path_cascades_dismiss_to_members(self, tmp_path: Path):
        """(c) resolve(l2_id, dismiss=True) cascades dismiss to members (status='dismissed')."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l1(queue, 'esc-l1-1')
        self._make_l1(queue, 'esc-l1-2')
        l2 = self._make_l2_with_members(queue, 'esc-l2-1', ['esc-l1-1', 'esc-l1-2'])

        queue.resolve(l2.id, 'Dismissed: not actionable', dismiss=True, resolution_class='benign')

        m1 = queue.get('esc-l1-1')
        m2 = queue.get('esc-l1-2')
        assert m1 is not None
        assert m2 is not None
        assert m1.status == 'dismissed', f'Expected m1 dismissed, got {m1.status!r}'
        assert m2.status == 'dismissed', f'Expected m2 dismissed, got {m2.status!r}'

    def test_cascade_is_idempotent_member_already_resolved(self, tmp_path: Path):
        """(d) Member already resolved keeps its prior resolved_by/resolution (idempotency)."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l1(queue, 'esc-l1-1')
        queue.resolve('esc-l1-1', 'Pre-resolved separately', resolved_by='steward')
        l2 = self._make_l2_with_members(queue, 'esc-l2-1', ['esc-l1-1'])

        # Cascade should hit the idempotency guard in resolve() for m1
        queue.resolve(l2.id, 'L2 resolution', resolution_class='actionable')

        m1_reloaded = queue.get('esc-l1-1')
        assert m1_reloaded is not None
        assert m1_reloaded.status == 'resolved'
        assert m1_reloaded.resolution == 'Pre-resolved separately', (
            'Prior resolution must be preserved (idempotency)'
        )
        assert m1_reloaded.resolved_by == 'steward', (
            'Prior resolved_by must be preserved (idempotency)'
        )

    def test_cascade_to_nonexistent_member_is_best_effort(self, tmp_path: Path):
        """(e) Cascade to a non-existent member id is best-effort — no raise."""
        queue = EscalationQueue(tmp_path / 'esc')
        # Only seed one of two referenced members
        self._make_l1(queue, 'esc-l1-1')
        l2 = self._make_l2_with_members(queue, 'esc-l2-1', ['esc-l1-1', 'esc-nonexistent'])

        # Must not raise
        result = queue.resolve(l2.id, 'Fixed', resolution_class='actionable')

        assert result is not None
        assert result.status == 'resolved'
        # The existing member should still be resolved
        m1 = queue.get('esc-l1-1')
        assert m1 is not None
        assert m1.status == 'resolved'

    def test_l2_with_empty_members_resolves_normally_no_cascade(self, tmp_path: Path):
        """(f) L2 with empty members resolves normally (no cascade, no error)."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2_with_members(queue, 'esc-l2-1', [])

        result = queue.resolve(l2.id, 'Fixed; no members', resolution_class='actionable')

        assert result is not None
        assert result.status == 'resolved'
        assert result.resolution == 'Fixed; no members'


class TestResolveWarnsOnDeclaredPin:
    """resolve() WARNS when it closes a record carrying a declared pin (task 4377).

    This is the NAMED RESIDUAL for the ~20 orchestrator-internal
    ``queue.resolve()`` callers the server-side gate deliberately does not cover
    (harness self-clearing sentinels, workflow.py / steward.py L0 teardown,
    dismiss_all_pending).  An audit line, NOT a veto: refusal lives at the
    ``escalation/server.py::resolve_issue`` chokepoint, because resolve()
    archives an L2 head BEFORE cascading and most in-repo callers wrap it in a
    best-effort try/except.
    """

    DECLARER = 'task-3546-second-deviation-notice'
    REASON = 'mu-gate validation specimen — the evidence base'

    def _declared_pending(
        self, queue: EscalationQueue, esc_id: str, task_id: str = 'task-3371', level: int = 1,
    ) -> Escalation:
        esc = Escalation(
            id=esc_id,
            task_id=task_id,
            agent_role='steward',
            severity='blocking',
            category='risk_identified',
            summary='a load-bearing pending record',
            level=level,
        )
        queue.submit(esc)
        queue.declare_pin(esc_id, declared_by=[self.DECLARER], reason=self.REASON)
        return esc

    @staticmethod
    def _pin_warnings(caplog) -> list[str]:
        return [
            r.getMessage()
            for r in caplog.records
            if r.levelno >= logging.WARNING and 'DECLARED PIN' in r.getMessage()
        ]

    # --- (a) the warning names the id, every declarer, and the reason ---

    @pytest.mark.parametrize('dismiss', [False, True])
    def test_warns_naming_id_declarers_and_reason(self, tmp_path: Path, caplog, dismiss: bool):
        queue = EscalationQueue(tmp_path / 'esc')
        self._declared_pending(queue, 'esc-pin-1')

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            queue.resolve('esc-pin-1', 'closing it', dismiss=dismiss)

        warnings = self._pin_warnings(caplog)
        assert len(warnings) == 1, f'Expected exactly one declared-pin warning, got {warnings}'
        assert 'esc-pin-1' in warnings[0]
        assert self.DECLARER in warnings[0]
        assert self.REASON in warnings[0]

    def test_warning_names_every_declarer(self, tmp_path: Path, caplog):
        queue = EscalationQueue(tmp_path / 'esc')
        self._declared_pending(queue, 'esc-pin-1')
        queue.declare_pin('esc-pin-1', declared_by=['esc-3914-1'])

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            queue.resolve('esc-pin-1', 'closing it')

        (warning,) = self._pin_warnings(caplog)
        assert self.DECLARER in warning
        assert 'esc-3914-1' in warning

    # --- (b) it still CLOSES — an audit line, not a veto ---

    @pytest.mark.parametrize(
        ('dismiss', 'expected_status'), [(False, 'resolved'), (True, 'dismissed')],
    )
    def test_record_is_still_closed_and_archived(
        self, tmp_path: Path, dismiss: bool, expected_status: str,
    ):
        queue = EscalationQueue(tmp_path / 'esc')
        self._declared_pending(queue, 'esc-pin-1')

        result = queue.resolve('esc-pin-1', 'closing it', dismiss=dismiss)

        assert result is not None
        assert result.status == expected_status
        assert not (queue.queue_dir / 'esc-pin-1.json').exists(), 'expected it to be archived'

    def test_declaration_survives_into_the_archive(self, tmp_path: Path):
        """The archived JSON still carries pin_declared_by — the audit trail persists."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._declared_pending(queue, 'esc-pin-1')

        queue.resolve('esc-pin-1', 'closing it')

        (archived,) = list((queue.queue_dir / 'archive').rglob('esc-pin-1.json'))
        payload = json.loads(archived.read_text())
        assert payload['pin_declared_by'] == [self.DECLARER]
        assert payload['pin_declared_reason'] == self.REASON

    # --- (c) cascade members are covered by the same line, via self-recursion ---

    def test_cascade_member_pin_is_warned_about(self, tmp_path: Path, caplog):
        """The path that actually spent the specimen: a marked MEMBER of an L2."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._declared_pending(queue, 'esc-member-pin', level=1)
        l2 = Escalation(
            id='esc-l2-head',
            task_id='task-cluster',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='L2 cluster head, itself unmarked',
            level=2,
            members=['esc-member-pin'],
        )
        queue.submit(l2)

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            queue.resolve('esc-l2-head', 'bulk close', dismiss=True, resolution_class='benign')

        (warning,) = self._pin_warnings(caplog)
        assert 'esc-member-pin' in warning, (
            'the cascade must warn about the MEMBER that carried the marker'
        )
        assert self.DECLARER in warning

    # --- (d) ordinary closes stay silent ---

    def test_unmarked_record_emits_no_declared_pin_warning(self, tmp_path: Path, caplog):
        queue = EscalationQueue(tmp_path / 'esc')
        esc = Escalation(
            id='esc-plain-1',
            task_id='task-1',
            agent_role='steward',
            severity='blocking',
            category='design_concern',
            summary='an ordinary record',
            level=1,
        )
        queue.submit(esc)

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            queue.resolve('esc-plain-1', 'closing it')

        assert self._pin_warnings(caplog) == []


class TestResolveResolutionClassExplicit:
    """EscalationQueue.resolve() accepts an explicit resolution_class, validated before any write."""

    def test_actionable_round_trips_to_queue_get_and_archive(self, tmp_path: Path):
        """(a) resolve(..., resolution_class='actionable') -> queue.get() and the archived JSON both carry it."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'text', resolution_class='actionable')

        updated = queue.get('esc-1-1')
        assert updated is not None
        assert updated.resolution_class == 'actionable'

        archived_files = list((queue.queue_dir / 'archive').rglob('esc-1-1.json'))
        assert len(archived_files) == 1
        data = json.loads(archived_files[0].read_text())
        assert data['resolution_class'] == 'actionable', (
            f"Expected archived JSON resolution_class='actionable'; got {data.get('resolution_class')!r}"
        )

    def test_dismiss_with_benign_round_trips(self, tmp_path: Path):
        """(b) resolve(..., dismiss=True, resolution_class='benign') round-trips 'benign'."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'text', dismiss=True, resolution_class='benign')

        updated = queue.get('esc-1-1')
        assert updated is not None
        assert updated.status == 'dismissed'
        assert updated.resolution_class == 'benign'

    def test_invalid_class_raises_value_error_naming_legal_values_nothing_persisted(self, tmp_path: Path):
        """(c) resolve(..., resolution_class='meh') raises ValueError naming benign/actionable; record unchanged."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        with pytest.raises(ValueError) as exc_info:
            queue.resolve('esc-1-1', 'text', resolution_class='meh')

        msg = str(exc_info.value)
        assert 'benign' in msg, f"ValueError must name 'benign'; got: {msg!r}"
        assert 'actionable' in msg, f"ValueError must name 'actionable'; got: {msg!r}"

        record = queue.get('esc-1-1')
        assert record is not None
        assert record.status == 'pending', f"Record must stay pending (nothing persisted); got {record.status!r}"
        assert record.resolution_class is None, (
            f"Record must remain unstamped (nothing persisted); got {record.resolution_class!r}"
        )

    def test_resolve_accepts_moot_terminal_subject_class(self, tmp_path: Path):
        """(d) resolve(..., dismiss=True, resolved_by='harness-escalation-revalidation-sweep',
        resolution_class='moot-terminal-subject') does NOT raise, persists the distinct
        stamp (overriding the reaper-sweep 'benign' default), and effective_benign reads
        it as ('moot-terminal-subject', 'stamped') — i.e. neither benign nor actionable.
        This is the evidence-preserving stamp the task-2724 revalidation sweep needs."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        # (a) does not raise on the new class
        result = queue.resolve(
            'esc-1-1', 'auto: subject task terminal',
            dismiss=True,
            resolved_by='harness-escalation-revalidation-sweep',
            resolution_class='moot-terminal-subject',
        )

        # (b) explicit class wins over the reaper-sweep 'benign' default and is persisted
        assert result is not None
        assert result.status == 'dismissed'
        assert result.resolution_class == 'moot-terminal-subject', (
            f"Expected explicit 'moot-terminal-subject' to override the reaper-sweep "
            f"'benign' default; got {result.resolution_class!r}"
        )
        updated = queue.get('esc-1-1')
        assert updated is not None
        assert updated.resolution_class == 'moot-terminal-subject'

        # (c) reads as its own distinct stamped class — not benign, not actionable
        cls, provenance = effective_benign(updated)
        assert (cls, provenance) == ('moot-terminal-subject', 'stamped')
        assert cls not in ('benign', 'actionable')

    @pytest.mark.parametrize('cls', _INFO_L0_DISPOSITION_CLASSES)
    def test_resolve_accepts_info_l0_disposition_class(self, tmp_path: Path, cls: str):
        """resolve(..., resolution_class=<info-L0 disposition class>) persists the stamp,
        and effective_benign reads it back verbatim as a stamped class
        (plans/info-l0-disposition-router-prd.md D14)."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'text', resolved_by='info-l0-router', resolution_class=cls)

        record = queue.get('esc-1-1')
        assert record is not None
        assert record.resolution_class == cls
        assert effective_benign(record) == (cls, 'stamped')


class TestResolveResolutionClassDefaults:
    """EscalationQueue.resolve() defaults resolution_class per resolved_by when the caller passes none."""

    def test_auto_dismissed_defaults_benign(self, tmp_path: Path):
        """(a) resolved_by='auto-dismissed' stamps resolution_class='benign'."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'text', resolved_by='auto-dismissed')

        updated = queue.get('esc-1-1')
        assert updated is not None
        assert updated.resolution_class == 'benign'

    def test_harness_orphan_reaper_defaults_benign(self, tmp_path: Path):
        """(a) resolved_by='harness-orphan-reaper' stamps resolution_class='benign'."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'text', resolved_by='harness-orphan-reaper')

        updated = queue.get('esc-1-1')
        assert updated is not None
        assert updated.resolution_class == 'benign'

    def test_orchestrator_starvation_watchdog_defaults_benign(self, tmp_path: Path):
        """(a) resolved_by='orchestrator-starvation-watchdog' stamps resolution_class='benign'."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'text', resolved_by='orchestrator-starvation-watchdog')

        updated = queue.get('esc-1-1')
        assert updated is not None
        assert updated.resolution_class == 'benign'

    def test_interactive_leaves_none(self, tmp_path: Path):
        """(b) resolved_by='interactive' (human tier) leaves resolution_class None — no auto-benign for humans."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'text', resolved_by='interactive')

        updated = queue.get('esc-1-1')
        assert updated is not None
        assert updated.resolution_class is None

    def test_no_resolved_by_leaves_none(self, tmp_path: Path):
        """(b) resolve() with no resolved_by at all leaves resolution_class None."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'text')

        updated = queue.get('esc-1-1')
        assert updated is not None
        assert updated.resolution_class is None

    def test_dismiss_all_pending_stamps_benign(self, tmp_path: Path):
        """(c) dismiss_all_pending('aged out') archives each dismissed L0 with resolution_class='benign' (boundary row 5)."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))
        queue.submit(_make_escalation('esc-2-1', task_id='2'))

        count = queue.dismiss_all_pending('aged out')

        assert count == 2
        for esc_id in ('esc-1-1', 'esc-2-1'):
            updated = queue.get(esc_id)
            assert updated is not None
            assert updated.status == 'dismissed'
            assert updated.resolution_class == 'benign', (
                f"Expected {esc_id} resolution_class='benign' after age-out dismiss; got {updated.resolution_class!r}"
            )


class TestResolveCascadeResolutionClass:
    """EscalationQueue.resolve() cascade forwards the L2's stamped resolution_class to members."""

    def _make_l1(self, queue: EscalationQueue, esc_id: str, task_id: str = 'task-1') -> Escalation:
        """Submit a pending L1 escalation."""
        esc = Escalation(
            id=esc_id,
            task_id=task_id,
            agent_role='steward',
            severity='blocking',
            category='design_concern',
            summary='L1 test escalation',
            level=1,
        )
        queue.submit(esc)
        return esc

    def _make_l2_with_members(
        self,
        queue: EscalationQueue,
        l2_id: str,
        member_ids: list[str],
    ) -> Escalation:
        """Submit a pending L2 escalation referencing the given member ids."""
        esc = Escalation(
            id=l2_id,
            task_id='task-cluster',
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='L2 cluster',
            level=2,
            root_cause='Bad merge strategy',
            members=list(member_ids),
        )
        queue.submit(esc)
        return esc

    def test_members_inherit_explicit_benign_stamp(self, tmp_path: Path):
        """(boundary row 2) resolve(L2, resolution_class='benign') -> both members archive resolution_class='benign'."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l1(queue, 'esc-1-2', 'task-2')
        self._make_l1(queue, 'esc-1-3', 'task-3')
        l2 = self._make_l2_with_members(queue, 'esc-1-1', ['esc-1-2', 'esc-1-3'])

        queue.resolve(l2.id, 'Resolved the root cause', resolution_class='benign')

        for member_id in ('esc-1-2', 'esc-1-3'):
            member = queue.get(member_id)
            assert member is not None
            assert member.status == 'resolved', f'Expected {member_id} resolved, got {member.status!r}'
            assert member.resolution_class == 'benign', (
                f"Expected {member_id} resolution_class='benign'; got {member.resolution_class!r}"
            )

    def test_members_inherit_benign_stamp_on_dismiss_path(self, tmp_path: Path):
        """resolve(L2, dismiss=True, resolution_class='benign') -> members dismissed AND stamped benign."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l1(queue, 'esc-1-2', 'task-2')
        self._make_l1(queue, 'esc-1-3', 'task-3')
        l2 = self._make_l2_with_members(queue, 'esc-1-1', ['esc-1-2', 'esc-1-3'])

        queue.resolve(l2.id, 'Dismissed: not actionable', dismiss=True, resolution_class='benign')

        for member_id in ('esc-1-2', 'esc-1-3'):
            member = queue.get(member_id)
            assert member is not None
            assert member.status == 'dismissed', f'Expected {member_id} dismissed, got {member.status!r}'
            assert member.resolution_class == 'benign', (
                f"Expected {member_id} resolution_class='benign'; got {member.resolution_class!r}"
            )

    def test_members_inherit_defaulted_benign_stamp(self, tmp_path: Path):
        """Parent resolved with resolved_by='auto-dismissed' (no explicit class):
        reaper-sweep-tier default stamps the parent 'benign', and that DEFAULTED
        (not explicit) stamp still propagates to both members via the cascade."""
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l1(queue, 'esc-1-2', 'task-2')
        self._make_l1(queue, 'esc-1-3', 'task-3')
        l2 = self._make_l2_with_members(queue, 'esc-1-1', ['esc-1-2', 'esc-1-3'])

        queue.resolve(l2.id, 'aged out', resolved_by='auto-dismissed')

        parent = queue.get(l2.id)
        assert parent is not None
        assert parent.resolution_class == 'benign', (
            f"Expected parent resolution_class='benign' (reaper-sweep default); "
            f"got {parent.resolution_class!r}"
        )

        for member_id in ('esc-1-2', 'esc-1-3'):
            member = queue.get(member_id)
            assert member is not None
            assert member.resolution_class == 'benign', (
                f"Expected {member_id} resolution_class='benign' (inherited "
                f"defaulted stamp); got {member.resolution_class!r}"
            )

    def test_an_unclassified_parent_close_is_refused_and_cascades_nothing(self, tmp_path: Path):
        """resolve(L2, resolved_by='interactive', no explicit class) is refused, so no member closes.

        A level-2 close must carry a class (plans/instruments-honesty-prd.md decision 8).
        """
        queue = EscalationQueue(tmp_path / 'esc')
        self._make_l1(queue, 'esc-1-2', 'task-2')
        self._make_l1(queue, 'esc-1-3', 'task-3')
        l2 = self._make_l2_with_members(queue, 'esc-1-1', ['esc-1-2', 'esc-1-3'])

        with pytest.raises(ResolutionClassRequired):
            queue.resolve(l2.id, 'Resolved by a human', resolved_by='interactive')

        for esc_id in (l2.id, 'esc-1-2', 'esc-1-3'):
            record = queue.get(esc_id)
            assert record is not None
            assert record.status == 'pending', f'{esc_id} must stay pending; got {record.status!r}'


# ---------------------------------------------------------------------------
# Step-1: Unit tests for the escalation_id_lock exported helper
# ---------------------------------------------------------------------------

class TestEscalationIdLock:
    """Unit tests for the escalation_id_lock(queue_dir, escalation_id) context manager."""

    def test_importable_from_escalation_queue(self):
        """(a) escalation_id_lock is importable from escalation.queue at module level."""
        from escalation.queue import escalation_id_lock  # noqa: F401

    def test_entering_context_creates_sidecar_file(self, tmp_path: Path):
        """(b) Entering the context creates the sidecar .lock file at the expected path."""
        from escalation.queue import escalation_id_lock

        queue_dir = tmp_path / 'queue'
        queue_dir.mkdir()
        lock_path = queue_dir / 'esc-1-1.json.lock'

        assert not lock_path.exists(), 'Sidecar must not exist before context entry'
        with escalation_id_lock(queue_dir, 'esc-1-1'):
            assert lock_path.exists(), 'Sidecar must exist while context is held'
        # File persists after release (stable inode — never deleted)
        assert lock_path.exists(), 'Sidecar must persist after context exit (stable inode)'

    def test_held_lock_blocks_second_acquire_nonblocking(self, tmp_path: Path):
        """(c) While the context is held, a non-blocking flock on the same path raises BlockingIOError."""
        from escalation.queue import escalation_id_lock

        queue_dir = tmp_path / 'queue'
        queue_dir.mkdir()
        lock_path = queue_dir / 'esc-1-1.json.lock'

        with escalation_id_lock(queue_dir, 'esc-1-1'):
            # Open a second fd on the same sidecar file
            fd2 = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd2)

        # After context exits the lock is released — non-blocking acquire succeeds
        fd3 = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            # Must NOT raise — lock has been released
            fcntl.flock(fd3, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd3, fcntl.LOCK_UN)
        finally:
            os.close(fd3)

    def test_lock_file_invisible_to_esc_json_glob(self, tmp_path: Path):
        """(d) The .lock sidecar does NOT appear in Path.glob('esc-*.json')."""
        from escalation.queue import escalation_id_lock

        queue_dir = tmp_path / 'queue'
        queue_dir.mkdir()

        with escalation_id_lock(queue_dir, 'esc-1-1'):
            pass

        matched = list(queue_dir.glob('esc-*.json'))
        lock_path = queue_dir / 'esc-1-1.json.lock'
        assert lock_path not in matched, (
            f'Lock sidecar must not match esc-*.json glob; matched={matched}'
        )


# ---------------------------------------------------------------------------
# Step-3: Two-OS-process data-loss test for add_members_to_l2 (RED)
# ---------------------------------------------------------------------------

_CHILD_SCRIPT = Path(__file__).parent / '_concurrent_queue_child.py'
#: A SECOND child-runner, for `note_suppressed_refile`'s cross-process
#: increment.  It would naturally be a fifth op on `_CHILD_SCRIPT` above; that
#: file was outside the editable scope of task 4499, so the op lives in its own
#: file.  Folding it back in is a clean follow-up (see the script's docstring).
_SUPPRESSED_REFILE_CHILD = Path(__file__).parent / '_suppressed_refile_child.py'


class TestAddMembersToL2Concurrency:
    """Two-OS-process test: concurrent add_members_to_l2 must not lose any members."""

    @pytest.mark.timeout(30)
    def test_concurrent_appends_preserve_all_members(self, tmp_path: Path):
        """N=50 appends from two concurrent processes must produce exactly 100 distinct members.

        Without the sidecar lock, each process reads the same pre-mutation snapshot,
        appends one element, and rewrites — the second write clobbers the first's addition.
        With the lock, appends serialize per-id and the union is complete.
        """
        # Set up the queue and seed the L2 escalation
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)
        l2 = Escalation(
            id=queue.make_id('task-1'),
            task_id='task-1',
            agent_role='escalation-watcher-auto',
            severity='info',
            category='design_concern',
            summary='Concurrent member test',
            level=2,
            root_cause='Test root cause',
            members=[],
        )
        queue.submit(l2)
        l2_id = l2.id

        # Build env with worktree src on PYTHONPATH so child imports in-tree escalation
        env = os.environ.copy()
        src_path = str(Path(__file__).parent.parent / 'src')
        existing_pythonpath = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = f'{src_path}:{existing_pythonpath}' if existing_pythonpath else src_path

        count = 50
        child_args = [sys.executable, str(_CHILD_SCRIPT), str(queue_dir)]

        # Start both child processes concurrently
        proc_a = subprocess.Popen(
            child_args + ['add_members', l2_id, 'a', str(count)],
            env=env,
        )
        proc_b = subprocess.Popen(
            child_args + ['add_members', l2_id, 'b', str(count)],
            env=env,
        )

        # Wait for both to complete; kill any orphaned child on timeout/exception
        rc_a = rc_b = None
        try:
            rc_a = proc_a.wait(timeout=25)
            rc_b = proc_b.wait(timeout=25)
        finally:
            for proc in (proc_a, proc_b):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        assert rc_a == 0, f'Child process A exited with rc={rc_a}'
        assert rc_b == 0, f'Child process B exited with rc={rc_b}'

        # Read the final state and assert all 100 members are present
        result = queue.get(l2_id)
        assert result is not None, 'L2 escalation disappeared after concurrent appends'
        members_set = set(result.members)
        expected = {f'a-{i}' for i in range(count)} | {f'b-{i}' for i in range(count)}
        missing = expected - members_set
        assert not missing, (
            f'Lost {len(missing)} member(s) to concurrent RMW clobber: '
            f'{sorted(missing)[:10]}...'
        )
        assert len(result.members) == count * 2, (
            f'Expected {count * 2} total members, got {len(result.members)}'
        )


# ---------------------------------------------------------------------------
# Step-5: Two-OS-process data-loss test for attach_dedupe_child (RED)
# ---------------------------------------------------------------------------

class TestAttachDedupeChildConcurrency:
    """Two-OS-process test: concurrent attach_dedupe_child must not lose any children."""

    @pytest.mark.timeout(30)
    def test_concurrent_attaches_preserve_all_children(self, tmp_path: Path):
        """N=50 attaches from two concurrent processes must produce exactly 100 children and dedupe_count==100.

        Without the sidecar lock, each process reads the same pre-mutation snapshot,
        appends one child and increments count by 1, then rewrites — the second write
        clobbers the first, losing children and reverting the count.
        """
        # Seed a pending parent escalation
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)
        parent = Escalation(
            id=queue.make_id('task-1'),
            task_id='task-1',
            agent_role='orchestrator',
            severity='info',
            category='design_concern',
            summary='Concurrent dedupe test',
            level=0,
        )
        queue.submit(parent)
        parent_id = parent.id

        # Build env with worktree src on PYTHONPATH
        env = os.environ.copy()
        src_path = str(Path(__file__).parent.parent / 'src')
        existing_pythonpath = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = f'{src_path}:{existing_pythonpath}' if existing_pythonpath else src_path

        count = 50
        child_args = [sys.executable, str(_CHILD_SCRIPT), str(queue_dir)]

        # Start both child processes concurrently
        proc_a = subprocess.Popen(
            child_args + ['attach', parent_id, 'a', str(count)],
            env=env,
        )
        proc_b = subprocess.Popen(
            child_args + ['attach', parent_id, 'b', str(count)],
            env=env,
        )

        # Wait for both to complete; kill any orphaned child on timeout/exception
        rc_a = rc_b = None
        try:
            rc_a = proc_a.wait(timeout=25)
            rc_b = proc_b.wait(timeout=25)
        finally:
            for proc in (proc_a, proc_b):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        assert rc_a == 0, f'Child process A exited with rc={rc_a}'
        assert rc_b == 0, f'Child process B exited with rc={rc_b}'

        # Read the final state and assert all 100 children are present
        result = queue.get(parent_id)
        assert result is not None, 'Parent escalation disappeared after concurrent attaches'
        children_set = set(result.dedupe_children)
        expected = {f'a-{i}' for i in range(count)} | {f'b-{i}' for i in range(count)}
        missing = expected - children_set
        assert not missing, (
            f'Lost {len(missing)} child(ren) to concurrent RMW clobber: '
            f'{sorted(missing)[:10]}...'
        )
        assert result.dedupe_count == count * 2, (
            f'Expected dedupe_count={count * 2}, got {result.dedupe_count}'
        )


class TestMakeIdCounterConcurrency:
    """Two-OS-process test: concurrent make_id() for the SAME task_id must not collide.

    The durable per-task_id counter (queue.py make_id()) must serialize its
    read-modify-write across OS processes via the existing escalation_id_lock
    sidecar primitive keyed on 'esc-{task_id}.seq'. Submit's own per-escalation-id
    lock does NOT provide this guarantee — it only serializes writes to the SAME
    id, not the shared counter read-increment-write that mints DIFFERENT ids.
    """

    @pytest.mark.timeout(30)
    def test_concurrent_make_id_no_collision(self, tmp_path: Path):
        """N=50 make_id()+submit() from two concurrent processes yields 100 distinct, contiguous ids.

        Without a lock guarding the counter RMW, both processes can read the
        same counter value and mint the same id; the second submit for a
        duplicate id clobbers the first's file, so fewer than 100 distinct
        files remain on disk (and/or sequence numbers repeat).
        """
        queue_dir = tmp_path / 'queue'
        EscalationQueue(queue_dir)  # ensure queue_dir exists before spawning children
        task_id = 'cx'

        # Build env with worktree src on PYTHONPATH so child imports in-tree escalation
        env = os.environ.copy()
        src_path = str(Path(__file__).parent.parent / 'src')
        existing_pythonpath = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = f'{src_path}:{existing_pythonpath}' if existing_pythonpath else src_path

        count = 50
        child_args = [sys.executable, str(_CHILD_SCRIPT), str(queue_dir)]

        # Start both child processes concurrently, minting+submitting against the SAME task_id.
        proc_a = subprocess.Popen(
            child_args + ['make_id_submit', task_id, 'unused', str(count)],
            env=env,
        )
        proc_b = subprocess.Popen(
            child_args + ['make_id_submit', task_id, 'unused', str(count)],
            env=env,
        )

        # Wait for both to complete; kill any orphaned child on timeout/exception
        rc_a = rc_b = None
        try:
            rc_a = proc_a.wait(timeout=25)
            rc_b = proc_b.wait(timeout=25)
        finally:
            for proc in (proc_a, proc_b):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        assert rc_a == 0, f'Child process A exited with rc={rc_a}'
        assert rc_b == 0, f'Child process B exited with rc={rc_b}'

        # Read the final state and assert 100 distinct, contiguous sequence numbers.
        files = list(queue_dir.glob(f'esc-{task_id}-*.json'))
        seqs = sorted(int(p.stem.rsplit('-', 1)[1]) for p in files)
        assert len(files) == 100, (
            f'Expected 100 distinct escalation files, got {len(files)}: seqs={seqs}'
        )
        assert len(set(seqs)) == 100, (
            f'Expected 100 distinct sequence numbers (no collision), got {len(set(seqs))}: {seqs}'
        )
        assert seqs == list(range(1, 101)), (
            f'Expected contiguous sequence 1..100 with no reuse, got {seqs}'
        )


# ---------------------------------------------------------------------------
# Concurrent resolve: exactly-one-archive-copy invariant
# ---------------------------------------------------------------------------

class TestConcurrentResolveExactlyOneArchive:
    """Two-OS-process test: two concurrent resolve() calls for the same id produce exactly one archive copy."""

    @pytest.mark.timeout(30)
    def test_concurrent_resolves_produce_exactly_one_archive(self, tmp_path: Path):
        """Two concurrent resolve() calls for the same pending escalation must leave exactly one archive file.

        Without the sidecar lock the idempotency check (status != 'pending') can race:
        both processes read 'pending', mutate, write, and archive — producing two archive
        copies.  With the lock the second resolve() serializes after the first, sees
        status != 'pending', and returns early without archiving again.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)
        esc = Escalation(
            id=queue.make_id('task-5'),
            task_id='task-5',
            agent_role='orchestrator',
            severity='blocking',
            category='task_failure',
            summary='Concurrent resolve test',
            level=0,
        )
        queue.submit(esc)
        esc_id = esc.id

        env = os.environ.copy()
        src_path = str(Path(__file__).parent.parent / 'src')
        existing_pythonpath = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = f'{src_path}:{existing_pythonpath}' if existing_pythonpath else src_path

        child_args = [sys.executable, str(_CHILD_SCRIPT), str(queue_dir)]

        proc_a = subprocess.Popen(child_args + ['resolve', esc_id, 'a', '1'], env=env)
        proc_b = subprocess.Popen(child_args + ['resolve', esc_id, 'b', '1'], env=env)

        rc_a = rc_b = None
        try:
            rc_a = proc_a.wait(timeout=25)
            rc_b = proc_b.wait(timeout=25)
        finally:
            for proc in (proc_a, proc_b):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        assert rc_a == 0, f'Child process A exited with rc={rc_a}'
        assert rc_b == 0, f'Child process B exited with rc={rc_b}'

        # Queue root file must be absent — archived by the winning resolve()
        assert not (queue_dir / f'{esc_id}.json').exists(), (
            f'Queue root file {esc_id}.json was not archived after concurrent resolves'
        )

        # Exactly one archive copy must exist — the losing resolve() is a no-op
        archive_files = list((queue_dir / 'archive').rglob(f'{esc_id}.json'))
        assert len(archive_files) == 1, (
            f'Expected exactly 1 archive copy, found {len(archive_files)}: {archive_files}'
        )


# ---------------------------------------------------------------------------
# Step-7: Deterministic spy test proving submit/submit_resolved/resolve adopt lock (RED)
# ---------------------------------------------------------------------------

class TestSubmitLogsIdTaskIdDivergence:
    """submit() makes an id/task_id divergence OBSERVABLE — and never rejects it.

    ``make_id``'s argument is an id-NAMESPACE key, not a task_id, so a record's
    filename stem need not encode its stored ``task_id``.  Five production sites
    diverge deliberately (curator_escalator.py x3 via ``make_id('curator')``
    with ``task_id='task-curator'``; ticket_janitor.py x2 via
    ``make_id('ticket-janitor')``).  Believing the false identity
    ``stem.startswith(f'esc-{record.task_id}-')`` has already cost two design
    cycles (task 3999's 2026-08-11 amendment and
    plans/resume-charter-loss-remediation-prd.md, both withdrawn 2026-08-20 as
    ruling esc-3999-2), so the divergence is logged where it is CREATED rather
    than being rediscovered by the next failed design.
    """

    #: The stable fragment of the guard's message.  Asserting on this plus the
    #: two interpolated values, rather than on the full sentence, keeps the
    #: tests from pinning prose.
    MARKER = 'does not encode its task_id'

    def _esc(self, esc_id: str, task_id: str) -> Escalation:
        return Escalation(
            id=esc_id,
            task_id=task_id,
            agent_role='curator',
            severity='info',
            category='cleanup_needed',
            summary='curator surfaced a ticket',
        )

    def test_divergent_stem_is_logged_with_both_values(self, tmp_path: Path, caplog):
        """(a) The LIVE specimen is logged, showing BOTH halves of the divergence.

        A reader who hits this line must be able to see the divergence itself,
        not be told one half of it — so the id and the task_id are both on it.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        with caplog.at_level(logging.INFO, logger='escalation.queue'):
            queue.submit(self._esc('esc-curator-1', 'task-curator'))

        matching = [
            r for r in caplog.records
            if r.name == 'escalation.queue'
            and r.levelno >= logging.INFO
            and 'esc-curator-1' in r.getMessage()
            and 'task-curator' in r.getMessage()
            and self.MARKER in r.getMessage()
        ]
        assert len(matching) == 1, (
            'Expected exactly one escalation.queue record naming both the id and '
            f'the task_id; got: {[r.getMessage() for r in caplog.records]}'
        )

    def test_conforming_stem_logs_no_divergence_line(self, tmp_path: Path, caplog):
        """(b) Silent on the conforming majority — 97 of 102 construction sites.

        A guard that fired on every submit would be noise nobody reads.  Filters
        on the marker rather than counting records, since submit already emits an
        unconditional 'Escalation submitted: ...' INFO of its own.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        with caplog.at_level(logging.INFO, logger='escalation.queue'):
            queue.submit(self._esc('esc-42-1', '42'))

        divergence = [r for r in caplog.records if self.MARKER in r.getMessage()]
        assert not divergence, (
            'A conforming id must not log a divergence line; got: '
            f'{[r.getMessage() for r in divergence]}'
        )

    def test_divergent_submit_is_still_written_and_retrievable(self, tmp_path: Path):
        """(c) OBSERVABILITY ONLY — the guard must never reject and never raise.

        The five divergent production sites are legitimate by design.  Turning
        this into enforcement would break them, which is why the record must
        still land and still be findable BY ITS STORED task_id.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        queue.submit(self._esc('esc-curator-1', 'task-curator'))

        assert queue.get('esc-curator-1') is not None, (
            'the divergent record must still be written'
        )
        assert 'esc-curator-1' in {e.id for e in queue.get_by_task('task-curator')}, (
            'the divergent record must still be retrievable by its STORED task_id'
        )


class TestSubmitResolveAdoptLock:
    """Spy test: submit, submit_resolved, and resolve must call escalation_id_lock with correct id."""

    def _make_pending_escalation(self, esc_id: str, task_id: str = '1') -> Escalation:
        return Escalation(
            id=esc_id,
            task_id=task_id,
            agent_role='orchestrator',
            severity='blocking',
            category='task_failure',
            summary='Lock adoption test',
            level=0,
        )

    def test_submit_acquires_lock_for_escalation_id(self, tmp_path: Path):
        """(a) queue.submit(esc) records a lock acquisition for esc.id."""
        import escalation.queue as queue_mod
        from escalation.queue import escalation_id_lock as real_lock

        acquired: list[tuple[Path, str]] = []

        @contextlib.contextmanager
        def recording_lock(queue_dir: Path, escalation_id: str):
            acquired.append((queue_dir, escalation_id))
            with real_lock(queue_dir, escalation_id):
                yield

        queue = EscalationQueue(tmp_path / 'queue')
        esc = self._make_pending_escalation('esc-1-1')

        with patch.object(queue_mod, 'escalation_id_lock', recording_lock):
            queue.submit(esc)

        assert any(eid == 'esc-1-1' for _, eid in acquired), (
            f'Expected lock acquisition for esc-1-1; got {acquired}'
        )

    def test_submit_resolved_acquires_lock_for_escalation_id(self, tmp_path: Path):
        """(b) queue.submit_resolved(esc, ...) records a lock acquisition for esc.id."""
        import escalation.queue as queue_mod
        from escalation.queue import escalation_id_lock as real_lock

        acquired: list[tuple[Path, str]] = []

        @contextlib.contextmanager
        def recording_lock(queue_dir: Path, escalation_id: str):
            acquired.append((queue_dir, escalation_id))
            with real_lock(queue_dir, escalation_id):
                yield

        queue = EscalationQueue(tmp_path / 'queue')
        esc = self._make_pending_escalation('esc-2-1', task_id='2')

        with patch.object(queue_mod, 'escalation_id_lock', recording_lock):
            queue.submit_resolved(esc, resolution='Auto-resolved at submit')

        assert any(eid == 'esc-2-1' for _, eid in acquired), (
            f'Expected lock acquisition for esc-2-1; got {acquired}'
        )

    def test_resolve_acquires_lock_for_escalation_id(self, tmp_path: Path):
        """(c) queue.resolve('esc-3-1', ...) on a pending escalation records a lock for 'esc-3-1'."""
        import escalation.queue as queue_mod
        from escalation.queue import escalation_id_lock as real_lock

        queue = EscalationQueue(tmp_path / 'queue')
        esc = self._make_pending_escalation('esc-3-1', task_id='3')
        queue.submit(esc)  # seed without spy

        acquired: list[tuple[Path, str]] = []

        @contextlib.contextmanager
        def recording_lock(queue_dir: Path, escalation_id: str):
            acquired.append((queue_dir, escalation_id))
            with real_lock(queue_dir, escalation_id):
                yield

        with patch.object(queue_mod, 'escalation_id_lock', recording_lock):
            queue.resolve('esc-3-1', resolution='Fixed')

        assert any(eid == 'esc-3-1' for _, eid in acquired), (
            f'Expected lock acquisition for esc-3-1; got {acquired}'
        )


class TestPatchResolutionMetadataLock:
    """patch_resolution_metadata must serialize its read-modify-write per id.

    It is the LONE mutator in this module that did not take
    ``escalation_id_lock`` — submit, resolve, park, submit_resolved,
    add_members_to_l2, stamp_triage, attach_dedupe_child and
    note_suppressed_refile all do.  Its read-modify-write is on the FULL record,
    so an unlocked interleave with any of them drops the loser's change
    wholesale: not just the two patched fields, but every field the loser's
    in-memory copy carried.
    """

    def _resolved(self, queue: EscalationQueue, esc_id: str = 'esc-1-1') -> Escalation:
        """Seed an ARCHIVED, resolved record.

        patch_resolution_metadata returns None for anything still pending, so a
        pending record would make these tests vacuous.
        """
        esc = _make_escalation(esc_id, level=1)
        esc.category = 'provenance_unattributed'
        esc.citation_sha = 'b' * 40
        _submit_escalation(queue, esc)
        resolved = queue.resolve(esc_id, 'confirmed benign', resolved_by='escalation-watcher-auto')
        assert resolved is not None
        return resolved

    def test_patch_resolution_metadata_acquires_lock_for_escalation_id(self, tmp_path: Path):
        """(a) The cheap direct assertion: a lock is acquired for the right id.

        Paired with (b) on purpose — on its own this would pass even if the lock
        wrapped nothing at all.
        """
        import escalation.queue as queue_mod
        from escalation.queue import escalation_id_lock as real_lock

        queue = EscalationQueue(tmp_path / 'queue')
        self._resolved(queue)  # seed WITHOUT the spy

        acquired: list[tuple[Path, str]] = []

        @contextlib.contextmanager
        def recording_lock(queue_dir: Path, escalation_id: str):
            acquired.append((queue_dir, escalation_id))
            with real_lock(queue_dir, escalation_id):
                yield

        with patch.object(queue_mod, 'escalation_id_lock', recording_lock):
            queue.patch_resolution_metadata(
                'esc-1-1', resolved_by='steward-patch', resolution_turns=5,
            )

        assert any(eid == 'esc-1-1' for _, eid in acquired), (
            f'Expected lock acquisition for esc-1-1; got {acquired}'
        )

    @pytest.mark.timeout(30)
    def test_patch_holds_the_lock_across_its_whole_read_modify_write(self, tmp_path: Path, monkeypatch):
        """(b) The SEMANTIC test — the lock must span read..write, not just exist.

        Deliberately NOT the probabilistic two-process shape used by
        TestAttachDedupeChildConcurrency, for a reason specific to this method:
        both fields it patches are idempotent last-write-wins SETs, so a
        patch-vs-patch race produces the correct final value either way and a
        lost update is INVISIBLE.  The defect is observable only against a
        mutator whose loss shows, so this races the patch against
        note_suppressed_refile's ``refiles_suppressed`` INCREMENT.

        Timing is then made deterministic by interposing on the instance's
        _atomic_write_path, which launches the child BETWEEN the patch's read
        and its write:

        - WITHOUT the lock: the child finds the sidecar free, bumps 0->1 and
          writes; the patch's real write then lands its stale in-memory copy and
          the increment is LOST.  refiles_suppressed reads 0 EVERY time.
        - WITH the lock: the child BLOCKS on the flock, the 3s wait times out,
          the patch completes and releases, and the child then bumps on top of
          the patched record.  refiles_suppressed reads 1 and resolved_by reads
          'steward-patch' EVERY time.

        The ~3s wait is paid only on the green path.  This shape is what
        _suppressed_refile_child.py's own docstring records as the fix for a
        MEASURED failure mode: two processes that never actually overlap make a
        concurrency test pass even with the lock deleted.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)
        self._resolved(queue)

        env = os.environ.copy()
        src_path = str(Path(__file__).parent.parent / 'src')
        existing = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = f'{src_path}:{existing}' if existing else src_path

        # Pre-create the go-file: the child is barrier-aware, and here we want it
        # to run IMMEDIATELY on launch rather than park.  The ready-file path is
        # required by its CLI but nothing waits on it.
        go = tmp_path / 'go'
        go.write_text('go')
        ready = tmp_path / 'ready-child'

        real_write = queue._atomic_write_path
        launched: list[subprocess.Popen] = []

        def interposing_write(path: Path, json_text: str, *, durable: bool = False) -> None:
            # Fire once, on the patch's own write — between its read and its write.
            if not launched:
                proc = subprocess.Popen(
                    [
                        sys.executable, str(_SUPPRESSED_REFILE_CHILD), str(queue_dir),
                        'esc-1-1', '1', str(ready), str(go),
                    ],
                    env=env,
                )
                launched.append(proc)
                # Returns fast when the sidecar is FREE (the unlocked bug);
                # times out when the patch is correctly holding it.  Either way
                # the real write below runs — the timeout IS the green path.
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=3)
            real_write(path, json_text, durable=durable)

        monkeypatch.setattr(queue, '_atomic_write_path', interposing_write)

        try:
            queue.patch_resolution_metadata('esc-1-1', resolved_by='steward-patch')
            assert launched, 'the interposing write never fired — the test is vacuous'
            rc = launched[0].wait(timeout=15)
        finally:
            for proc in launched:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        assert rc == 0, f'child exited rc={rc} (rc=3 means the barrier wedged)'

        record = queue.get('esc-1-1')
        assert record is not None
        assert record.refiles_suppressed == 1, (
            'the concurrent locked INCREMENT was clobbered by the unlocked patch: '
            f'expected refiles_suppressed=1, got {record.refiles_suppressed}'
        )
        assert record.resolved_by == 'steward-patch', (
            f"the patch's own write was lost: resolved_by={record.resolved_by!r}"
        )

        # No resurrection: the record stays where it lives, in exactly one place.
        assert not (queue.queue_dir / 'esc-1-1.json').exists(), (
            'patching an archived record must not resurrect it into the queue root'
        )
        archived = list(queue.queue_dir.glob('archive/*/esc-1-1.json'))
        assert len(archived) == 1, f'expected exactly one archive copy, found {archived}'


class TestArchiveListingMemoisation:
    """get() must memoise the archive listing so repeated calls scan at most once."""

    def test_archive_scanned_at_most_once_across_repeated_gets(self, tmp_path: Path):
        """Calling get(id) three times on a FRESH instance must scan the archive <=1x.

        Instance A: submit + resolve 'esc-1-1' (moves it to archive).
        Instance B: fresh, cache unbuilt.  Spy _scan_archive_listing (wraps).
        Three sequential B.get('esc-1-1') calls.
        (a) all calls return status='resolved'.
        (b) spy.call_count <= 1 (_scan_archive_listing called at most once total).

        The listing is built by _scan_archive_listing (a single rglob); subsequent
        gets use the cached dict.  Spying _iter_archive_paths would always show 0
        calls because the new code path never calls it for get() lookups.
        """
        queue_dir = tmp_path / 'queue'

        # Instance A: submit and resolve so the file moves to archive.
        instance_a = EscalationQueue(queue_dir)
        instance_a.submit(_make_escalation('esc-1-1'))
        instance_a.resolve('esc-1-1', 'archived by instance A')

        # Instance B: fresh, no cache yet.
        instance_b = EscalationQueue(queue_dir)

        with patch.object(
            instance_b, '_scan_archive_listing', wraps=instance_b._scan_archive_listing,
        ) as spy:
            result1 = instance_b.get('esc-1-1')
            result2 = instance_b.get('esc-1-1')
            result3 = instance_b.get('esc-1-1')

        # (a) Every call must return the resolved escalation.
        for i, result in enumerate([result1, result2, result3], start=1):
            assert result is not None, f'Call {i}: expected Escalation, got None'
            assert result.status == 'resolved', (
                f'Call {i}: expected status=resolved, got {result.status!r}'
            )

        # (b) Archive must be scanned at most once (memoised listing).
        assert spy.call_count <= 1, (
            f'Expected _scan_archive_listing called <=1x but got '
            f'{spy.call_count}x across three get() calls'
        )

    def test_newly_resolved_id_visible_without_rescan(self, tmp_path: Path):
        """After resolving a NEW id, get() finds it via incremental cache update, not rescan.

        Sequence on a SINGLE instance:
        1. Submit + resolve 'esc-1-1' (archives it).
        2. Call get('esc-1-1') to force the listing cache to build (snapshot captured).
        3. Spy _scan_archive_listing AFTER the cache is built.
        4. Submit + resolve 'esc-2-1' (must update the cache incrementally).
        5. Call get('esc-2-1').
        Assert:
        (a) get('esc-2-1') returns the resolved escalation (not None).
        (b) spy.call_count == 0 — the new id was found via incremental update, not a
            second _scan_archive_listing call.

        Spying _scan_archive_listing (not _iter_archive_paths) is correct because
        the listing is built by _scan_archive_listing's rglob; incremental updates
        mutate the cached dict directly without calling any scan helper.

        RED on main-with-only-step-2: cache built after step 2 (snapshot lacks esc-2-1)
        → get('esc-2-1') returns None → assertion (a) fails.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)

        # Step 1: archive esc-1-1.
        queue.submit(_make_escalation('esc-1-1'))
        queue.resolve('esc-1-1', 'first resolve')

        # Step 2: force the listing cache to build (snapshot excludes esc-2-1).
        result = queue.get('esc-1-1')
        assert result is not None, 'Setup: esc-1-1 must be found'

        # Step 3: spy AFTER the cache is already populated.
        with patch.object(
            queue, '_scan_archive_listing', wraps=queue._scan_archive_listing,
        ) as spy:
            # Step 4: archive a NEW escalation.
            queue.submit(_make_escalation('esc-2-1', task_id='2'))
            queue.resolve('esc-2-1', 'second resolve')

            # Step 5: look up the new id.
            result2 = queue.get('esc-2-1')

        # (a) Must return the resolved escalation (incremental update made it visible).
        assert result2 is not None, (
            'Expected esc-2-1 to be found via incremental listing update, got None'
        )
        assert result2.status == 'resolved', (
            f'Expected status=resolved, got {result2.status!r}'
        )

        # (b) No rescan occurred — the new id was in the updated cache.
        assert spy.call_count == 0, (
            f'Expected 0 _scan_archive_listing calls (incremental update used instead) '
            f'but got {spy.call_count}x'
        )

    def test_pruned_archive_file_returns_none_not_raise(self, tmp_path: Path):
        """A stale listing entry whose file was pruned must return None, not raise.

        Sequence on a SINGLE instance:
        1. Submit + resolve 'esc-1-1' (archives it).
        2. Call get('esc-1-1') to build the listing cache (entry present).
        3. Delete the archived file directly from disk (simulates out-of-process prune).
        4. Call get('esc-1-1').
        Assert: returns None and does NOT raise.

        RED on main-with-steps-2/4: cache still lists the id, _locate_path returns
        the now-missing path, Escalation.from_json(path.read_text()) raises
        FileNotFoundError (not in get()'s caught set) → clean RED.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)

        # Step 1: archive the escalation.
        queue.submit(_make_escalation('esc-1-1'))
        queue.resolve('esc-1-1', 'to be pruned')

        # Step 2: build the listing cache.
        result = queue.get('esc-1-1')
        assert result is not None, 'Setup: esc-1-1 must be found before pruning'

        # Step 3: simulate out-of-process pruning by deleting the archive file.
        archive_files = list((queue_dir / 'archive').rglob('esc-1-1.json'))
        assert len(archive_files) == 1, 'Setup: exactly one archive file expected'
        archive_files[0].unlink()

        # Step 4: get() must return None gracefully, not raise.
        result_after_prune = queue.get('esc-1-1')
        assert result_after_prune is None, (
            f'Expected None after pruning but got {result_after_prune!r}'
        )


class TestCrossProcessArchiveStaleness:
    """Reproduces the esc-2799-1 'vanishing pending L2 escalation' incident.

    The escalation MCP server holds a long-lived EscalationQueue instance
    (``server_q`` below); the orchestrator harness holds its OWN separate
    EscalationQueue instance (``harness_q``) over the SAME on-disk queue_dir.
    If ``server_q``'s ``_archive_listing`` memo is built (e.g. by any archive
    miss lookup) BEFORE ``harness_q`` resolves+archives an escalation,
    ``server_q``'s memo is stale: it lacks the newly-archived id, so
    ``_locate_path`` finds it in neither the queue root (moved out) nor the
    memoised archive listing (predates the move) and incorrectly reports the
    escalation as gone, even though it is resolved and sitting in the archive.

    This is distinct from — and NOT reproduced by — ``TestArchiveListingMemoisation``,
    whose cross-instance test uses a FRESH instance B (unbuilt memo -> complete
    first scan finds the cross-instance archive) and whose same-id-visibility
    test archives via the SAME instance (incremental update keeps the memo warm).
    The uncovered gap here is: memo already BUILT, then a DIFFERENT instance
    archives.
    """

    def test_get_finds_id_archived_by_another_instance_after_memo_built(self, tmp_path: Path):
        """server_q.get() must find an id resolved+archived by harness_q even
        though server_q's archive-listing memo was built beforehand (and is
        therefore stale w.r.t. harness_q's archival).

        RED on main: _locate_path's archive fallback is memo-only, so the
        stale memo yields zero candidates and get() returns None.
        """
        queue_dir = tmp_path / 'queue'
        server_q = EscalationQueue(queue_dir)
        harness_q = EscalationQueue(queue_dir)

        # harness_q submits while the escalation is still pending, in queue root.
        harness_q.submit(_make_escalation('esc-2799-1', task_id='2799', level=2))

        # Force server_q's archive-listing memo to build while esc-2799-1 is
        # still pending (an archive miss lookup for an unrelated absent id
        # triggers the lazy build).
        assert server_q.get('esc-absent-0') is None, 'Setup: unrelated id must be absent'
        assert server_q._archive_listing is not None, 'Setup: memo must be built by now'

        # harness_q resolves + archives esc-2799-1 OUT OF BAND — server_q's
        # memo, already built, does not know about this move.
        resolved = harness_q.resolve('esc-2799-1', 'resolved out-of-band', resolution_class='actionable')
        assert resolved is not None and resolved.status == 'resolved', (
            'Setup: harness_q must have resolved+archived esc-2799-1'
        )

        # server_q must still find it despite the stale memo.
        result = server_q.get('esc-2799-1')
        assert result is not None, (
            'Stale archive-listing memo caused a false "not found" for '
            'esc-2799-1 archived by a different EscalationQueue instance — '
            'this is the esc-2799-1 vanishing-L2-escalation incident'
        )
        assert result.status == 'resolved', (
            f'Expected status=resolved, got {result.status!r}'
        )

    def test_patch_resolution_metadata_finds_id_archived_by_another_instance(
        self, tmp_path: Path,
    ):
        """patch_resolution_metadata() shares _locate_path with get(), so it
        must exhibit the same cross-process-staleness robustness.

        RED on main: same stale-memo defect -> _locate_path returns None ->
        patch_resolution_metadata returns None instead of the patched Escalation.
        """
        queue_dir = tmp_path / 'queue'
        server_q = EscalationQueue(queue_dir)
        harness_q = EscalationQueue(queue_dir)

        harness_q.submit(_make_escalation('esc-2799-2', task_id='2799', level=2))

        # Force server_q's memo to build while esc-2799-2 is still pending.
        assert server_q.get('esc-absent-1') is None, 'Setup: unrelated id must be absent'
        assert server_q._archive_listing is not None, 'Setup: memo must be built by now'

        harness_q.resolve('esc-2799-2', 'resolved out-of-band', resolution_class='actionable')

        result = server_q.patch_resolution_metadata('esc-2799-2', resolved_by='steward')
        assert result is not None, (
            'Stale archive-listing memo caused patch_resolution_metadata to '
            'return None for esc-2799-2 archived by a different EscalationQueue instance'
        )
        assert result.resolved_by == 'steward', (
            f"Expected resolved_by='steward'; got {result.resolved_by!r}"
        )

    def test_reprobe_result_folded_into_memo_bounds_rescan_to_one_call(
        self, tmp_path: Path,
    ):
        """A re-probe hit must be folded into the memo so a REPEATED get() for
        the same archived-elsewhere id does not re-scan the archive every
        call — bounding a polled server (e.g. the escalation MCP server) to
        at most one targeted rglob per id.

        RED against a step-2-only fix (re-probes on every miss without
        folding the hit back into _archive_listing): spy.call_count would be
        2, one per get() call.
        """
        queue_dir = tmp_path / 'queue'
        server_q = EscalationQueue(queue_dir)
        harness_q = EscalationQueue(queue_dir)

        harness_q.submit(_make_escalation('esc-2799-3', task_id='2799', level=2))

        # Force server_q's memo to build while esc-2799-3 is still pending.
        assert server_q.get('esc-absent-2') is None, 'Setup: unrelated id must be absent'
        assert server_q._archive_listing is not None, 'Setup: memo must be built by now'

        harness_q.resolve('esc-2799-3', 'resolved out-of-band', resolution_class='actionable')

        with patch.object(
            server_q, '_iter_archive_paths', wraps=server_q._iter_archive_paths,
        ) as spy:
            result1 = server_q.get('esc-2799-3')
            result2 = server_q.get('esc-2799-3')

        assert result1 is not None and result1.status == 'resolved', (
            f'First get() must find the archived-elsewhere escalation; got {result1!r}'
        )
        assert result2 is not None and result2.status == 'resolved', (
            f'Second get() must find the archived-elsewhere escalation; got {result2!r}'
        )
        assert spy.call_count == 1, (
            f'Expected exactly 1 _iter_archive_paths call (first get() re-probes '
            f'and folds the id into the memo; second get() must be a cache hit) '
            f'but got {spy.call_count}x'
        )

    def test_reprobe_miss_is_negative_cached_bounds_rescan_to_one_call(
        self, tmp_path: Path,
    ):
        """A re-probe MISS (a genuinely nonexistent id) must be negative-cached
        so a REPEATED get() for that same nonexistent id does not re-scan the
        archive every call — this is the path a polling client (or a typo'd /
        stale / already-swept id) hits hardest, since it never becomes a
        positive-memo cache hit.

        RED against a fix that re-probes on every miss without negative
        caching: spy.call_count would be 2, one per get() call.
        """
        queue_dir = tmp_path / 'queue'
        server_q = EscalationQueue(queue_dir)
        harness_q = EscalationQueue(queue_dir)

        # Give the archive subtree real (unrelated) content so the reprobe
        # walks a non-trivial directory, not just an existence check.
        harness_q.submit(_make_escalation('esc-2799-4', task_id='2799', level=2))
        harness_q.resolve('esc-2799-4', 'unrelated archived id', resolution_class='actionable')

        # Force server_q's memo to build (finds esc-2799-4, since it was
        # already archived by the time this scan runs).
        assert server_q.get('esc-2799-4') is not None, 'Setup: memo build sanity check'

        with patch.object(
            server_q, '_iter_archive_paths', wraps=server_q._iter_archive_paths,
        ) as spy:
            result1 = server_q.get('esc-does-not-exist-anywhere')
            result2 = server_q.get('esc-does-not-exist-anywhere')

        assert result1 is None, f'Expected None for a genuinely absent id, got {result1!r}'
        assert result2 is None, f'Expected None for a genuinely absent id, got {result2!r}'
        assert spy.call_count == 1, (
            f'Expected exactly 1 _iter_archive_paths call (first get() re-probes '
            f'and negative-caches the absent id; second get() must be a '
            f'negative-cache hit, skipping the re-probe) but got {spy.call_count}x'
        )

    def test_negative_cache_cleared_on_next_self_archival(self, tmp_path: Path):
        """A negative-cached id must become re-probable again after THIS
        instance performs its own next archival (_archive_resolved) — the
        self-archival is a natural checkpoint bounding how long a negative
        result can keep masking an id some OTHER instance archived meanwhile.
        """
        queue_dir = tmp_path / 'queue'
        server_q = EscalationQueue(queue_dir)
        harness_q = EscalationQueue(queue_dir)

        # esc-2799-5 does not exist anywhere yet: server_q negative-caches it.
        assert server_q.get('esc-2799-5') is None, 'Setup: must be absent initially'
        assert 'esc-2799-5' in server_q._archive_negative_cache, (
            'Setup: absent id must be negative-cached after the first miss'
        )

        # harness_q creates AND archives esc-2799-5 out of band, AFTER
        # server_q already negative-cached it as absent.
        harness_q.submit(_make_escalation('esc-2799-5', task_id='2799', level=2))
        harness_q.resolve('esc-2799-5', 'resolved out-of-band after negative-cache', resolution_class='actionable')

        # server_q performs an unrelated self-archival — this must clear the
        # negative cache wholesale.
        server_q.submit(_make_escalation('esc-2799-6', task_id='2799', level=2))
        server_q.resolve('esc-2799-6', 'unrelated self-archival', resolution_class='actionable')
        assert 'esc-2799-5' not in server_q._archive_negative_cache, (
            'Expected the negative cache to be cleared by the self-archival'
        )

        # Now server_q must find esc-2799-5 (re-probe is allowed again).
        result = server_q.get('esc-2799-5')
        assert result is not None and result.status == 'resolved', (
            f'Expected esc-2799-5 to be found after the negative cache was '
            f'cleared by a self-archival, got {result!r}'
        )


def _make_esc_with_category(
    esc_id: str,
    task_id: str,
    category: str,
    *,
    status: str = 'pending',
    level: int = 1,
    dedupe_fingerprint: str | None = None,
) -> Escalation:
    """An Escalation with a caller-chosen category (the top-level _make_escalation
    hardcodes category='task_failure', so has_open_l1 signature tests need this)."""
    esc = Escalation(
        id=esc_id,
        task_id=task_id,
        agent_role='orchestrator',
        severity='blocking',
        category=category,
        summary='merge blocked',
        level=level,
        dedupe_fingerprint=dedupe_fingerprint,
    )
    esc.status = status
    return esc


class TestHasOpenL1CategoryFilter:
    """has_open_l1 gains an optional keyword-only `category` signature filter (task 2757).

    A NEW root cause (different category) must no longer be suppressed by an
    UNRELATED open L1; the default (no category arg) preserves exact current
    behavior, and the existing level/status filters still apply.
    """

    def test_back_compat_no_category_arg(self, tmp_path: Path) -> None:
        """has_open_l1(task_id) with no category is True when a pending L1 exists."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_esc_with_category('esc-T-1', 'T', 'merge_error'))
        assert queue.has_open_l1('T') is True

    def test_matching_category_is_true(self, tmp_path: Path) -> None:
        """A pending L1 with the SAME category returns True (signature match)."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_esc_with_category('esc-T-1', 'T', 'merge_error'))
        assert queue.has_open_l1('T', category='merge_error') is True

    def test_different_category_not_suppressed(self, tmp_path: Path) -> None:
        """An UNRELATED open L1 (different category) does NOT suppress a new signature."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_esc_with_category('esc-T-1', 'T', 'merge_error'))
        assert queue.has_open_l1('T', category='post_merge_verify') is False

    def test_level0_does_not_count_as_open_l1(self, tmp_path: Path) -> None:
        """A level-0 escalation with a matching category is not an open L1 (level filter)."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_esc_with_category('esc-T-1', 'T', 'merge_error', level=0))
        assert queue.has_open_l1('T', category='merge_error') is False

    def test_resolved_l1_does_not_count(self, tmp_path: Path) -> None:
        """A resolved level-1 escalation with a matching category is not open (status filter)."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(
            _make_esc_with_category('esc-T-1', 'T', 'merge_error', status='resolved')
        )
        assert queue.has_open_l1('T', category='merge_error') is False


class TestHasOpenL1FingerprintFilter:
    """has_open_l1 gains an optional keyword-only `dedupe_fingerprint` filter.

    The scheduled memory-eval runner files every metric of one eval under the
    same synthetic task id, so without this filter one open alarm would
    suppress every OTHER metric's alarm.  Default None keeps prior behaviour.
    """

    def _queue_with(self, tmp_path: Path, esc: Escalation) -> EscalationQueue:
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(esc)
        return queue

    def test_matching_fingerprint_is_open(self, tmp_path: Path) -> None:
        queue = self._queue_with(tmp_path, _make_esc_with_category(
            'esc-memory-eval-e1-1', 'memory-eval-e1', 'eval_regression',
            dedupe_fingerprint='fp-a',
        ))
        assert queue.has_open_l1(
            'memory-eval-e1', category='eval_regression', dedupe_fingerprint='fp-a',
        ) is True

    def test_new_fingerprint_not_suppressed_by_unrelated_open_one(
        self, tmp_path: Path,
    ) -> None:
        queue = self._queue_with(tmp_path, _make_esc_with_category(
            'esc-memory-eval-e1-1', 'memory-eval-e1', 'eval_regression',
            dedupe_fingerprint='fp-a',
        ))
        assert queue.has_open_l1(
            'memory-eval-e1', category='eval_regression', dedupe_fingerprint='fp-b',
        ) is False

    def test_resolved_matching_fingerprint_is_not_open(self, tmp_path: Path) -> None:
        queue = self._queue_with(tmp_path, _make_esc_with_category(
            'esc-memory-eval-e1-1', 'memory-eval-e1', 'eval_regression',
            status='resolved', dedupe_fingerprint='fp-a',
        ))
        assert queue.has_open_l1(
            'memory-eval-e1', category='eval_regression', dedupe_fingerprint='fp-a',
        ) is False

    def test_level0_matching_fingerprint_is_not_open(self, tmp_path: Path) -> None:
        queue = self._queue_with(tmp_path, _make_esc_with_category(
            'esc-memory-eval-e1-1', 'memory-eval-e1', 'eval_regression',
            level=0, dedupe_fingerprint='fp-a',
        ))
        assert queue.has_open_l1(
            'memory-eval-e1', category='eval_regression', dedupe_fingerprint='fp-a',
        ) is False

    def test_matching_fingerprint_other_category_is_not_open(
        self, tmp_path: Path,
    ) -> None:
        queue = self._queue_with(tmp_path, _make_esc_with_category(
            'esc-memory-eval-e1-1', 'memory-eval-e1', 'merge_error',
            dedupe_fingerprint='fp-a',
        ))
        assert queue.has_open_l1(
            'memory-eval-e1', category='eval_regression', dedupe_fingerprint='fp-a',
        ) is False

    def test_default_none_keeps_prior_behaviour(self, tmp_path: Path) -> None:
        queue = self._queue_with(tmp_path, _make_esc_with_category(
            'esc-memory-eval-e1-1', 'memory-eval-e1', 'eval_regression',
        ))
        assert queue.has_open_l1('memory-eval-e1', category='eval_regression') is True
        assert queue.has_open_l1(
            'memory-eval-e1', category='eval_regression', dedupe_fingerprint=None,
        ) is True

    def test_fingerprint_applies_without_category(self, tmp_path: Path) -> None:
        queue = self._queue_with(tmp_path, _make_esc_with_category(
            'esc-memory-eval-e1-1', 'memory-eval-e1', 'eval_regression',
            dedupe_fingerprint='fp-a',
        ))
        assert queue.has_open_l1('memory-eval-e1', dedupe_fingerprint='fp-a') is True
        assert queue.has_open_l1('memory-eval-e1', dedupe_fingerprint='fp-b') is False


class TestDismissIfCovered:
    """``dismiss_if_covered`` dismisses an L0 under an open L1 of its own
    category only, and tells that L1 what it absorbed (unblock-4917)."""

    RESOLVER = 'harness-orphan-reaper'

    @staticmethod
    def _l0(queue: EscalationQueue, category: str) -> Escalation:
        esc = _make_esc_with_category('esc-T-9', 'T', category, level=0)
        esc.summary, esc.detail = 'disk quota hit', 'df shows 100%'
        queue.submit(esc)
        return esc

    @staticmethod
    def _get(queue: EscalationQueue, esc_id: str) -> Escalation:
        esc = queue.get(esc_id)
        assert esc is not None
        return esc

    def test_a_same_category_l1_covers_and_carries_the_dismissed_record(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_esc_with_category('esc-T-1', 'T', 'infra_issue'))
        l0 = self._l0(queue, 'infra_issue')

        assert queue.dismiss_if_covered(l0, resolver=self.RESOLVER) == ['esc-T-1']

        dismissed = self._get(queue, l0.id)
        assert (dismissed.status, dismissed.resolved_by) == ('dismissed', self.RESOLVER)
        assert 'esc-T-1' in (dismissed.resolution or '')
        (amendment,) = self._get(queue, 'esc-T-1').amendments
        assert amendment['agent_role'] == self.RESOLVER
        carried = amendment['summary'] + amendment['detail']
        assert all(fact in carried for fact in (l0.id, 'disk quota hit', 'df shows 100%'))

    @pytest.mark.parametrize(('category', 'status'), [
        ('task_failure', 'pending'), ('infra_issue', 'resolved'),
    ], ids=['another-category', 'closed-l1'])
    def test_no_open_same_category_l1_writes_nothing(self, tmp_path: Path, category, status):
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_esc_with_category('esc-T-1', 'T', category, status=status))
        l0 = self._l0(queue, 'infra_issue')

        assert queue.dismiss_if_covered(l0, resolver=self.RESOLVER) == []

        assert self._get(queue, l0.id).status == 'pending'
        assert self._get(queue, 'esc-T-1').amendments == []

    def test_a_legacy_category_is_matched_without_raising(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'queue')
        for esc_id, level in (('esc-T-1', 1), ('esc-T-9', 0)):
            legacy = _make_esc_with_category(esc_id, 'T', 'retired_category', level=level)
            (queue.queue_dir / f'{esc_id}.json').write_text(legacy.to_json())

        assert queue.dismiss_if_covered(self._get(queue, 'esc-T-9'), resolver=self.RESOLVER) == [
            'esc-T-1',
        ]
        assert self._get(queue, 'esc-T-9').status == 'dismissed'


class TestMultipleCoOpenL1Resolution:
    """Signature-aware dedup permits N co-open L1s per task; resolving one must
    leave the task blocked until the others are resolved (task 2757; reviewer
    robustness follow-up, queue-layer portion).

    The bare, no-category ``has_open_l1(task_id)`` is the unblock gate: it stays
    True while ANY pending L1 remains open, so resolving one of several co-open
    L1s never prematurely unblocks a task that still has an open root cause.
    (The dashboards/reapers portion of the reviewer note is out of scope for
    this task's locked modules and left to a follow-up.)
    """

    def test_resolving_one_of_two_co_open_l1s_keeps_task_blocked(
        self, tmp_path: Path
    ) -> None:
        """Two co-open L1s of different categories; resolving one leaves the
        bare unblock gate True until the second is also resolved."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_esc_with_category('esc-T-1', 'T', 'merge_error'))
        queue.submit(_make_esc_with_category('esc-T-2', 'T', 'post_merge_verify'))

        # Both root causes open: bare gate blocks; both signatures present.
        assert queue.has_open_l1('T') is True
        assert queue.has_open_l1('T', category='merge_error') is True
        assert queue.has_open_l1('T', category='post_merge_verify') is True

        # Resolve ONE of the two co-open L1s.
        queue.resolve('esc-T-1', 'human unblocked merge_error')

        # Bare unblock gate STILL True — the second L1 keeps the task blocked.
        assert queue.has_open_l1('T') is True
        # Its own signature is cleared, but the unrelated one still stands.
        assert queue.has_open_l1('T', category='merge_error') is False
        assert queue.has_open_l1('T', category='post_merge_verify') is True

        # Resolve the second: only now is the task fully unblocked.
        queue.resolve('esc-T-2', 'human unblocked post_merge_verify')
        assert queue.has_open_l1('T') is False
        assert queue.has_open_l1('T', category='post_merge_verify') is False


class TestAtomicWriteDurability:
    """`_atomic_write` gains an optional `durable` kwarg forwarding to
    `_atomic_write_path`'s existing fsync branch (queue.py:1099-1136) — the
    same durability guarantee `_write_seq_counter` already uses (queue.py:
    1198-1205). Task 2846: a just-filed born-at-L2 escalation must be at
    least as crash-durable as the seq counter that names it.
    """

    def test_atomic_write_durable_kwarg_fsyncs_file_and_dir(self, tmp_path: Path):
        """durable=True fsyncs the temp-file fd before rename and the
        containing-directory fd after rename; omitting `durable` preserves
        the existing non-durable (zero-fsync) default for backward
        compatibility with resolve()/submit_resolved()/_rewrite().

        RED on main: _atomic_write() does not yet accept a `durable` keyword
        argument at all, so the durable=True call raises TypeError.
        """
        queue = EscalationQueue(tmp_path / 'queue')

        with patch('escalation.queue.os.fsync', wraps=os.fsync) as fsync_spy:
            queue._atomic_write('esc-9-1', '{}', durable=True)

        assert fsync_spy.call_count >= 2, (
            f'Expected >=2 fsync calls (temp-file fd + dir fd) for durable=True, '
            f'got {fsync_spy.call_count}'
        )
        written_path = tmp_path / 'queue' / 'esc-9-1.json'
        assert written_path.exists()
        assert written_path.read_text() == '{}'

        with patch('escalation.queue.os.fsync', wraps=os.fsync) as fsync_spy2:
            queue._atomic_write('esc-9-2', '{}')

        assert fsync_spy2.call_count == 0, (
            f'Expected 0 fsync calls when durable is omitted (default), '
            f'got {fsync_spy2.call_count}'
        )


class TestSubmitDurability:
    """submit() must persist a just-filed record at least as durably as the
    per-task seq counter that names it (queue.py:1198-1205,
    _write_seq_counter, durable=True) — closing the window where a
    born-at-L2 gate escalation (the task 2841/2842/2844 vanished shape)
    could be dropped by a crash/power-loss/restart landing between the
    non-durable rename and the next fsync checkpoint, while the durable
    seq counter and the orchestrator's gate_escalated_at stamp survived.
    """

    def test_submit_persists_born_at_l2_record_durably(self, tmp_path: Path):
        """A pure-gate-shaped L2 escalation (mirrors vanished esc-2842-1) is
        fsync-flushed to stable storage during submit(), and a FRESH
        EscalationQueue instance over the same directory observes it as
        pending — proving the record is durable, not merely atomically
        renamed.

        RED after step-2: submit() still calls _atomic_write() with the
        default durable=False, so 0 fsyncs fire here. A durably-issued seq
        counter must never outlive a non-durably-written record it names.
        Note: submit() takes a pre-built id and does not call make_id(), so
        no counter fsyncs pollute this count.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)
        esc = _make_escalation('esc-2842-1', task_id='2842', level=2)

        with patch('escalation.queue.os.fsync', wraps=os.fsync) as fsync_spy:
            queue.submit(esc)

        assert fsync_spy.call_count >= 2, (
            f'Expected >=2 fsync calls (temp-file fd + dir fd) during submit(), '
            f'got {fsync_spy.call_count}'
        )

        # A fresh instance (simulating a separate process / post-restart
        # observer such as the escalation server) must see the record as
        # pending — it was durably flushed, not just renamed in a since-lost
        # page-cache write.
        fresh_queue = EscalationQueue(queue_dir)
        pending_ids = {e.id for e in fresh_queue.get_pending()}
        assert 'esc-2842-1' in pending_ids

        by_task = fresh_queue.get_by_task('2842', status='pending')
        assert [e.id for e in by_task] == ['esc-2842-1']


class TestResolveGrantedFiles:
    """EscalationQueue.resolve() accepts an optional granted_files grant (task 2505).

    granted_files is the steward's structured scope-expansion grant — a
    file-level, project-relative list distinct from the free-text
    `resolution` rationale string. Not propagated through the member cascade:
    grants are L0 scope_violations, which carry empty members lists.
    """

    def test_granted_files_round_trips_to_queue_get_and_archive(self, tmp_path: Path):
        """resolve(..., granted_files=[...]) -> queue.get() and the archived JSON both carry it."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'ok', granted_files=['crate/Cargo.toml'])

        updated = queue.get('esc-1-1')
        assert updated is not None
        assert updated.status == 'resolved'
        assert updated.granted_files == ['crate/Cargo.toml']

        archived_files = list((queue.queue_dir / 'archive').rglob('esc-1-1.json'))
        assert len(archived_files) == 1
        data = json.loads(archived_files[0].read_text())
        assert data['granted_files'] == ['crate/Cargo.toml'], (
            f"Expected archived JSON granted_files=['crate/Cargo.toml']; "
            f"got {data.get('granted_files')!r}"
        )

    def test_resolve_without_granted_files_leaves_it_empty(self, tmp_path: Path):
        """resolve(...) with no granted_files argument leaves granted_files==[]."""
        queue = EscalationQueue(tmp_path / 'esc')
        queue.submit(_make_escalation('esc-1-1'))

        queue.resolve('esc-1-1', 'ok')

        updated = queue.get('esc-1-1')
        assert updated is not None
        assert updated.granted_files == []


class TestResolvedAtIsStampedFromTheLiveClock:
    """REGRESSION PIN, not a fix — companion to the models-side pin (task 3236).

    See ``test_models.py::TestTimestampIsStampedFromTheLiveClock``: no
    cached/session clock exists in the stamping code, so this pins the
    falsifiable part — resolved_at is stamped, tz-aware, and ordered after the
    record's own timestamp.
    """

    def test_resolve_stamps_resolved_at_after_timestamp(self, tmp_path):
        """resolved_at is stamped, tz-aware, and never precedes timestamp."""
        from datetime import datetime

        queue = EscalationQueue(tmp_path / 'esc')
        esc = _make_escalation('esc-1-1')
        queue.submit(esc)

        resolved = queue.resolve('esc-1-1', 'fixed', resolved_by='steward')

        assert resolved is not None
        assert resolved.resolved_at is not None, 'resolve() left resolved_at unstamped'
        stamped = datetime.fromisoformat(resolved.resolved_at)
        assert stamped.tzinfo is not None, f'Naive resolved_at: {resolved.resolved_at!r}'
        assert stamped >= datetime.fromisoformat(resolved.timestamp), (
            f'resolved_at {resolved.resolved_at!r} precedes timestamp '
            f'{resolved.timestamp!r} for the same record'
        )


class TestAddMembersToL2SeverityFloor:
    """add_members_to_l2 applies an UPWARD-ONLY severity floor (task 3976).

    Invariant: **an L2's severity is monotonically non-decreasing after mint.**

    This closes a regression that promote_to_l2's new inherited default would
    otherwise introduce.  Before, every L2 was born 'blocking', so this method
    never touching severity was harmless.  Once an L2 can be born 'info', a
    genuine blocker folding into it under the same root_cause would sit at
    'info' forever — under-escalation, the exact mirror of the inflation this
    task removes.
    """

    def _make_l2(
        self,
        queue: EscalationQueue,
        severity: str = 'info',
        task_id: str = 'task-1',
    ) -> Escalation:
        esc = Escalation(
            id=queue.make_id(task_id),
            task_id=task_id,
            agent_role='escalation-watcher-auto',
            severity=severity,
            category='design_concern',
            summary='L2 cluster for severity-floor test',
            level=2,
            root_cause='Bad merge strategy',
            members=['esc-l1-0'],
        )
        queue.submit(esc)
        return esc

    def _on_disk(self, queue: EscalationQueue, esc_id: str) -> dict[str, Any]:
        return json.loads((queue.queue_dir / f'{esc_id}.json').read_text())

    def test_floor_promotes_info_l2_to_blocking(self, tmp_path: Path):
        """(a) A blocking floor raises an info L2 — in the return value AND on disk."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue, severity='info')

        result = queue.add_members_to_l2(l2.id, ['esc-new'], severity_floor='blocking')

        assert result is not None
        assert result.severity == 'blocking', (
            f'Expected the floor to raise info→blocking, got {result.severity!r}'
        )
        assert self._on_disk(queue, l2.id)['severity'] == 'blocking', (
            'The promoted severity must be persisted, not only returned'
        )

    def test_floor_never_demotes(self, tmp_path: Path):
        """(b) A lower floor is a no-op — the floor can only ever add attention."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue, severity='blocking')

        result = queue.add_members_to_l2(l2.id, ['esc-new'], severity_floor='info')

        assert result is not None
        assert result.severity == 'blocking', (
            f'A floor must never demote; got {result.severity!r}'
        )

    def test_floor_is_ranked_not_string_compared(self, tmp_path: Path):
        """(c) critical outranks blocking, and blocking does not outrank critical."""
        queue = EscalationQueue(tmp_path / 'esc')
        blocking_l2 = self._make_l2(queue, severity='blocking', task_id='task-1')
        critical_l2 = self._make_l2(queue, severity='critical', task_id='task-2')

        raised = queue.add_members_to_l2(
            blocking_l2.id, ['esc-new'], severity_floor='critical',
        )
        held = queue.add_members_to_l2(
            critical_l2.id, ['esc-new'], severity_floor='blocking',
        )

        assert raised is not None
        assert raised.severity == 'critical'
        assert held is not None
        assert held.severity == 'critical', (
            f'blocking must not outrank critical; got {held.severity!r}'
        )

    def test_omitting_the_floor_is_a_no_op(self, tmp_path: Path):
        """(d) Every existing caller is unaffected — severity is untouched."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue, severity='info')

        result = queue.add_members_to_l2(l2.id, ['esc-new'])

        assert result is not None
        assert result.severity == 'info', (
            f'Omitting severity_floor must not change severity; got {result.severity!r}'
        )

    def test_severity_only_change_bumps_updated_at(self, tmp_path: Path):
        """(e) A severity-only change IS a content change — it must bump updated_at.

        The watcher's re-assess protocol keys off updated_at > triaged_at
        ('Triage-ack freshness contract'), so a record that silently got more
        severe without bumping would be stamp-then-skipped forever.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue, severity='info')
        # No NEW member ids — 'esc-l1-0' is already present.
        assert l2.updated_at is None

        result = queue.add_members_to_l2(
            l2.id, ['esc-l1-0'], severity_floor='blocking',
        )

        assert result is not None
        assert result.severity == 'blocking'
        assert result.updated_at is not None, (
            'A severity-only promotion must stamp updated_at'
        )

        before = result.updated_at
        raised_again = queue.add_members_to_l2(
            l2.id, ['esc-l1-0'], severity_floor='critical',
        )
        assert raised_again is not None
        assert raised_again.updated_at is not None
        assert raised_again.updated_at > before, (
            f'Expected updated_at to strictly increase, got {before!r} -> '
            f'{raised_again.updated_at!r}'
        )

    def test_no_op_stays_a_no_op(self, tmp_path: Path):
        """(f) No new members AND a floor at/below current severity → no bump.

        Do not manufacture a re-assess trigger for nothing.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue, severity='blocking')

        result = queue.add_members_to_l2(l2.id, ['esc-l1-0'], severity_floor='info')

        assert result is not None
        assert result.severity == 'blocking'
        assert result.updated_at is None, (
            f'Expected no updated_at bump for a true no-op, got {result.updated_at!r}'
        )

    def test_unknown_floor_does_not_corrupt_the_record(self, tmp_path: Path, caplog):
        """(g) An unknown floor fails soft to rank 0 — the record keeps its severity."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue, severity='blocking')

        with caplog.at_level(logging.WARNING):
            result = queue.add_members_to_l2(
                l2.id, ['esc-new'], severity_floor='warn',
            )

        assert result is not None
        assert result.severity == 'blocking', (
            f'An unknown floor must not corrupt severity; got {result.severity!r}'
        )
        assert self._on_disk(queue, l2.id)['severity'] == 'blocking'
        warned = [
            r for r in caplog.records
            if r.levelno >= logging.WARNING and 'warn' in r.getMessage()
        ]
        assert warned, (
            'Expected a WARNING naming the unrecognised severity; got: '
            f'{[r.getMessage() for r in caplog.records]}'
        )


class TestAddMembersToL2RootCauseVariants:
    """`root_cause_variants` — the distinct PRE-canonical spellings a cluster folded (task 3998).

    Canonicalising the root-cause match makes MORE promotes fold by design, so
    the failure it introduces is OVER-folding: distinct causes silently merged
    under one canonical key.  The only observable signature is the set of
    mutually-distinct spellings one L2 has been addressed by, which is what
    `add_members_to_l2` — the SOLE writer — accumulates here.
    """

    def _make_l2(
        self, queue: EscalationQueue, task_id: str = 'task-1',
        root_cause: str = 'Watcher lease stolen.',
    ) -> Escalation:
        esc = Escalation(
            id=queue.make_id(task_id),
            task_id=task_id,
            agent_role='escalation-watcher-auto',
            severity='blocking',
            category='design_concern',
            summary='L2 cluster',
            level=2,
            root_cause=root_cause,
            members=['esc-l1-0'],
        )
        queue.submit(esc)
        return esc

    def test_first_fold_seeds_the_records_own_spelling_then_appends(self, tmp_path: Path):
        """(a) The record's OWN spelling is seeded first, then the incoming one.

        Seeding matters: the distinct count must reflect every spelling the
        cluster has EVER been addressed by, not only the post-mint ones —
        otherwise the first fold reads as "1 variant" when two distinct spellings
        have already reached this L2.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)

        queue.add_members_to_l2(l2.id, ['esc-l1-1'], root_cause='watcher  lease STOLEN')

        record = queue.get(l2.id)
        assert record is not None
        assert record.root_cause_variants == [
            'Watcher lease stolen.', 'watcher  lease STOLEN',
        ], f'expected own-then-incoming, got {record.root_cause_variants!r}'
        assert record.root_cause_variants_truncated == 0

    def test_byte_identical_respelling_adds_nothing_and_does_not_bump_updated_at(
        self, tmp_path: Path,
    ):
        """(b) A repeat of an already-listed spelling is not a new variant.

        It must also not manufacture a spurious `updated_at` bump, which would
        re-trigger the watcher's re-assess protocol on a true no-op.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)
        queue.add_members_to_l2(l2.id, ['esc-l1-1'], root_cause='watcher  lease STOLEN')
        before = queue.get(l2.id)
        assert before is not None

        # Same members, same spelling — nothing new on any axis.
        queue.add_members_to_l2(l2.id, ['esc-l1-1'], root_cause='watcher  lease STOLEN')

        after = queue.get(l2.id)
        assert after is not None
        assert after.root_cause_variants == before.root_cause_variants, (
            f'a repeated spelling must not be listed twice: {after.root_cause_variants!r}'
        )
        assert after.updated_at == before.updated_at, (
            f'no-op fold must not bump updated_at: '
            f'{before.updated_at!r} -> {after.updated_at!r}'
        )

    def test_two_spellings_of_one_canonical_key_produce_two_variants(
        self, tmp_path: Path,
    ):
        """(c) THE POINT: canonically-equal spellings are separately recorded.

        The match folded them together; the pre-canonical spellings are the only
        evidence that the fold happened at all.
        """
        from escalation.canonical import canonical_root_cause

        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)

        queue.add_members_to_l2(l2.id, ['esc-l1-1'], root_cause='watcher  lease STOLEN')
        queue.add_members_to_l2(l2.id, ['esc-l1-2'], root_cause='WATCHER-LEASE-STOLEN')

        record = queue.get(l2.id)
        assert record is not None
        # All three canonicalise to ONE key — that is exactly why they must be
        # kept apart on the record.
        canonical = {canonical_root_cause(v) for v in record.root_cause_variants}
        assert len(canonical) == 1, f'expected one canonical class, got {canonical!r}'
        assert len(record.root_cause_variants) == 3, (
            f'expected 3 distinct spellings, got {record.root_cause_variants!r}'
        )

    def test_framing_free_fold_touches_neither_field(self, tmp_path: Path):
        """(d) A plain member append carries no spelling and records none."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)

        queue.add_members_to_l2(l2.id, ['esc-l1-1'])

        record = queue.get(l2.id)
        assert record is not None
        assert record.root_cause_variants == [], (
            f'a framing-free fold must not seed variants: {record.root_cause_variants!r}'
        )
        assert record.root_cause_variants_truncated == 0

    def test_cap_sheds_oldest_and_counts_every_drop(self, tmp_path: Path):
        """(e) Oldest-shed at `_MAX_ROOT_CAUSE_VARIANTS`, each drop counted durably.

        The TRUE distinct count stays `len(variants) + truncated`, so the loss is
        a structured fact on the record rather than log-only (INV-8).
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)

        overshoot = 5
        total_spellings = _MAX_ROOT_CAUSE_VARIANTS + overshoot
        # -1 because the record's own spelling is seeded by the first fold.
        for i in range(total_spellings - 1):
            queue.add_members_to_l2(l2.id, [f'esc-l1-{i}'], root_cause=f'cause number {i}')

        record = queue.get(l2.id)
        assert record is not None
        assert len(record.root_cause_variants) == _MAX_ROOT_CAUSE_VARIANTS, (
            f'list must be capped, got {len(record.root_cause_variants)}'
        )
        assert record.root_cause_variants_truncated == overshoot, (
            f'expected {overshoot} drops counted, got {record.root_cause_variants_truncated}'
        )
        assert (
            len(record.root_cause_variants) + record.root_cause_variants_truncated
            == total_spellings
        ), 'the true distinct count must stay recoverable from the record'
        # OLDEST shed: the record's own seeded spelling is the first to go.
        assert 'Watcher lease stolen.' not in record.root_cause_variants
        assert f'cause number {total_spellings - 2}' in record.root_cause_variants, (
            'the most recent spelling must survive'
        )

    def test_long_spelling_is_elided_with_the_in_band_marker(self, tmp_path: Path):
        """(e cont.) Each stored spelling is capped by the existing `elide` helper."""
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)
        long_cause = 'x' * (MAX_AMENDMENT_LINE_CHARS + 250)

        queue.add_members_to_l2(l2.id, ['esc-l1-1'], root_cause=long_cause)

        record = queue.get(l2.id)
        assert record is not None
        stored = record.root_cause_variants[-1]
        assert stored != long_cause, 'an over-long spelling must be elided'
        assert stored.startswith('x' * MAX_AMENDMENT_LINE_CHARS)
        assert 'elided' in stored, (
            f'elision must be MARKED IN-BAND, not silent: {stored[-120:]!r}'
        )

    def test_outcome_reports_variant_facts_on_every_return_path(self, tmp_path: Path):
        """(f) `variant_added` / `variants` are complete on every return, like recorded/dropped.

        Reported from INSIDE `escalation_id_lock` where they are already
        computed — a caller re-deriving them from a pre-read would be wrong in
        both directions under the cross-process folds this queue is built for.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)

        # (i) NOT-FOUND early return — every key still present.
        missing: AmendmentOutcome = {
            'recorded': True, 'dropped': 9, 'variant_added': True, 'variants': 99,
        }
        assert queue.add_members_to_l2('esc-nope-1', ['x'], outcome=missing) is None
        assert missing['variant_added'] is False, f'not-found must reset: {missing}'
        assert missing['variants'] == 0, f'not-found must reset: {missing}'

        # (ii) NO-OP early return (no members, no floor, no framing).
        noop: AmendmentOutcome = {
            'recorded': True, 'dropped': 9, 'variant_added': True, 'variants': 99,
        }
        assert queue.add_members_to_l2(l2.id, [], outcome=noop) is not None
        assert noop['variant_added'] is False, f'no-op must reset: {noop}'
        assert noop['variants'] == 0, f'no-op must reset: {noop}'

        # (iii) a real variant-adding fold.
        first: AmendmentOutcome = {
            'recorded': False, 'dropped': 0, 'variant_added': False, 'variants': 0,
        }
        queue.add_members_to_l2(
            l2.id, ['esc-l1-1'], root_cause='watcher  lease STOLEN', outcome=first,
        )
        assert first['variant_added'] is True, f'expected a new variant: {first}'
        assert first['variants'] == 2, (
            f'own spelling + incoming = 2 distinct: {first}'
        )

        # (iv) a REPEAT fold adds nothing but still reports the running total.
        repeat: AmendmentOutcome = {
            'recorded': False, 'dropped': 0, 'variant_added': True, 'variants': 0,
        }
        queue.add_members_to_l2(
            l2.id, ['esc-l1-1'], root_cause='watcher  lease STOLEN', outcome=repeat,
        )
        assert repeat['variant_added'] is False, f'a repeat adds no variant: {repeat}'
        assert repeat['variants'] == 2, (
            f'the running DISTINCT total is still reported: {repeat}'
        )

    def test_variants_count_includes_truncated_drops(self, tmp_path: Path):
        """(f cont.) `variants` is the TRUE distinct total, not just the list length.

        Past the cap the list stops growing, so reporting `len(list)` would make
        the over-fold signal plateau exactly when it matters most.
        """
        queue = EscalationQueue(tmp_path / 'esc')
        l2 = self._make_l2(queue)
        for i in range(_MAX_ROOT_CAUSE_VARIANTS + 2):
            queue.add_members_to_l2(l2.id, [f'esc-l1-{i}'], root_cause=f'cause number {i}')

        outcome: AmendmentOutcome = {
            'recorded': False, 'dropped': 0, 'variant_added': False, 'variants': 0,
        }
        queue.add_members_to_l2(
            l2.id, ['esc-l1-last'], root_cause='a brand new spelling', outcome=outcome,
        )

        record = queue.get(l2.id)
        assert record is not None
        assert outcome['variants'] == (
            len(record.root_cause_variants) + record.root_cause_variants_truncated
        ), f'reported total must match the record: {outcome}'
        assert outcome['variants'] > _MAX_ROOT_CAUSE_VARIANTS, (
            f'the count must keep climbing past the cap: {outcome}'
        )


class TestAddMembersToL2VariantConcurrency:
    """Two-OS-process test: concurrent variant-carrying folds must lose no spelling."""

    @pytest.mark.timeout(30)
    def test_concurrent_variant_folds_preserve_the_union(self, tmp_path: Path):
        """Variants accumulate inside the SAME `escalation_id_lock` as members.

        Without that, each process reads the same pre-mutation snapshot and the
        second write clobbers the first's spelling — and the over-fold signal
        would silently under-count exactly under the concurrent load that makes
        an over-fold likely.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)
        l2 = Escalation(
            id=queue.make_id('task-1'),
            task_id='task-1',
            agent_role='escalation-watcher-auto',
            severity='info',
            category='design_concern',
            summary='Concurrent variant test',
            level=2,
            root_cause='seeded spelling',
            members=[],
        )
        queue.submit(l2)

        env = os.environ.copy()
        src_path = str(Path(__file__).parent.parent / 'src')
        existing = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = f'{src_path}:{existing}' if existing else src_path

        # Kept well under the cap so the assertion is about the LOCK, not the
        # trimmer: 2*count + 1 seeded spelling must all fit.
        count = (_MAX_ROOT_CAUSE_VARIANTS - 1) // 2
        child_args = [sys.executable, str(_CHILD_SCRIPT), str(queue_dir)]
        proc_a = subprocess.Popen(
            child_args + ['add_members_with_variant', l2.id, 'a', str(count)], env=env,
        )
        proc_b = subprocess.Popen(
            child_args + ['add_members_with_variant', l2.id, 'b', str(count)], env=env,
        )
        rc_a = rc_b = None
        try:
            rc_a = proc_a.wait(timeout=25)
            rc_b = proc_b.wait(timeout=25)
        finally:
            for proc in (proc_a, proc_b):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        assert rc_a == 0, f'Child process A exited with rc={rc_a}'
        assert rc_b == 0, f'Child process B exited with rc={rc_b}'

        record = queue.get(l2.id)
        assert record is not None
        assert record.root_cause_variants_truncated == 0, (
            'this scenario must stay under the cap so it tests the lock'
        )
        expected = {'seeded spelling'} | {
            f'cause {prefix} {i}' for prefix in ('a', 'b') for i in range(count)
        }
        assert set(record.root_cause_variants) == expected, (
            'concurrent folds lost spellings — missing: '
            f'{sorted(expected - set(record.root_cause_variants))}'
        )


class TestFindTerminalByCitation:
    """EscalationQueue.find_terminal_by_citation() — "was this exact evidence already adjudicated?"

    The complement of ``has_open_l1``, which asks "is a duplicate still OPEN?"
    and reads PENDING records only.  Once the auto-watcher resolves a
    ``provenance_unattributed`` L1 the pending guard goes False, and because the
    reject condition is ABSORBING the very next tick refiles the identical
    finding — a close-then-refile ping-pong.  This read closes that loop by
    matching the TERMINAL record carrying the same
    ``(task_id, category, citation_sha)`` triple (task 4499).
    """

    CITATION = 'b' * 40
    CATEGORY = 'provenance_unattributed'

    def _filed(
        self,
        queue: EscalationQueue,
        esc_id: str,
        *,
        task_id: str = '1',
        citation_sha: str | None = _UNSET,
        category: str | None = None,
    ) -> Escalation:
        """Submit a provenance-shaped L1 carrying *citation_sha*.

        *citation_sha* defaults to the ``_UNSET`` sentinel rather than to
        ``None`` so that ``citation_sha=None`` seeds a record whose identity is
        genuinely ABSENT — the state a ``no_citation`` reject files.  Defaulting
        on ``None`` would silently substitute ``CITATION`` there and make the
        "stored without a citation" cell unreachable (amendment pass).
        """
        esc = _make_escalation(esc_id, task_id=task_id, level=1)
        esc.category = category if category is not None else self.CATEGORY
        esc.citation_sha = self.CITATION if citation_sha is _UNSET else citation_sha
        _submit_escalation(queue, esc)
        return esc

    def _archived_path(self, queue: EscalationQueue, esc_id: str) -> Path:
        matches = list((queue.queue_dir / 'archive').rglob(f'{esc_id}.json'))
        assert len(matches) == 1, f'expected exactly one archive copy of {esc_id}; got {matches}'
        return matches[0]

    def _force_resolved_at(self, queue: EscalationQueue, esc_id: str, stamp: str) -> None:
        """Rewrite an archived record's resolved_at so ordering is clock-independent."""
        path = self._archived_path(queue, esc_id)
        data = json.loads(path.read_text())
        data['resolved_at'] = stamp
        path.write_text(json.dumps(data, indent=2))

    def test_resolved_record_matching_the_triple_is_returned(self, tmp_path: Path):
        """(1) The whole point — a resolved record on this exact evidence is found."""
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1')
        queue.resolve('esc-1-1', 'confirmed benign', resolved_by='escalation-watcher-auto')

        found = queue.find_terminal_by_citation('1', self.CATEGORY, self.CITATION)

        assert found is not None, 'a resolved record on this citation must be found'
        assert found.id == 'esc-1-1', f'wrong record returned: {found.id!r}'

    def test_dismissed_record_is_also_terminal(self, tmp_path: Path):
        """(2) A dismissal is an equally terminal decision on that exact evidence."""
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1')
        queue.resolve('esc-1-1', 'not a real defect', dismiss=True)

        found = queue.find_terminal_by_citation('1', self.CATEGORY, self.CITATION)

        assert found is not None, 'a DISMISSED record adjudicates the evidence just as a resolved one does'
        assert found.status == 'dismissed', f'expected dismissed; got {found.status!r}'

    def test_different_citation_sha_does_not_match(self, tmp_path: Path):
        """(3) Genuine NEW evidence must escape — a different sha is a different finding."""
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1')
        queue.resolve('esc-1-1', 'confirmed benign')

        assert queue.find_terminal_by_citation('1', self.CATEGORY, 'c' * 40) is None

    def test_different_category_does_not_match(self, tmp_path: Path):
        """(4) A different root cause must escape suppression."""
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1', category='task_failure')
        queue.resolve('esc-1-1', 'confirmed benign')

        assert queue.find_terminal_by_citation('1', self.CATEGORY, self.CITATION) is None

    def test_pending_record_is_not_reported(self, tmp_path: Path):
        """(5) A pending match is has_open_l1's contract, deliberately not this one's."""
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1')

        assert queue.find_terminal_by_citation('1', self.CATEGORY, self.CITATION) is None, (
            'a still-pending record must NOT be reported as adjudicated'
        )

    @pytest.mark.parametrize('falsy', [None, ''])
    def test_falsy_lookup_key_short_circuits(self, tmp_path: Path, falsy: str | None):
        """(6a) LOOKUP-KEY half — a no_citation verdict carries no identity to match on.

        The record here deliberately carries a FULL identity (``CITATION``): the
        point is that the incoming filing has none, so the ``find_dedupe_parent``
        falsy-key short-circuit answers None before any record is compared.  A
        no_citation reject can therefore never be suppressed — not even against
        a resolution on the very same task and category.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1')
        queue.resolve('esc-1-1', 'confirmed benign')

        assert queue.find_terminal_by_citation('1', self.CATEGORY, falsy) is None, (
            f'falsy lookup key {falsy!r} must short-circuit to None, never match'
        )

    @pytest.mark.parametrize('stored', [None, ''])
    def test_record_stored_without_a_citation_never_matches_a_real_sha(
        self, tmp_path: Path, stored: str | None,
    ):
        """(6b) STORED-IDENTITY half — the other direction, and the one the short-circuit misses.

        A resolution filed with no evidence identity (the ``no_citation`` arm)
        must never be returned for a filing that DOES carry a sha: that would be
        a cross-finding collapse, suppressing real evidence against an
        adjudication of something else entirely.  Pinned separately from (6a)
        because it survives the falsy-key short-circuit being moved or removed —
        the per-record ``esc.citation_sha != citation_sha`` comparison is what
        has to reject it.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1', citation_sha=stored)
        queue.resolve('esc-1-1', 'confirmed benign')
        seeded = queue.get('esc-1-1')
        assert seeded is not None and seeded.citation_sha == stored, (
            'Pre-condition: the record must really be stored WITHOUT an identity'
        )

        assert queue.find_terminal_by_citation('1', self.CATEGORY, self.CITATION) is None, (
            f'a record stored with citation_sha={stored!r} matched a real sha — '
            'unrelated findings would collapse into one another'
        )

    def test_no_record_at_all_returns_none(self, tmp_path: Path):
        """(7) An empty queue answers None rather than raising."""
        queue = EscalationQueue(tmp_path / 'queue')

        assert queue.find_terminal_by_citation('1', self.CATEGORY, self.CITATION) is None

    def test_glob_over_match_on_hyphenated_sibling_task_is_rejected(self, tmp_path: Path):
        """(8) `esc-{task_id}-*.json` over-matches sibling hyphenated ids.

        The hyphen hazard `_recover_seq_from_disk` documents: the glob for task
        '1-2' also matches esc-1-2-3-9.json, which belongs to task '1-2-3'.  The
        record's OWN task_id field is the authoritative filter.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-2-3-9', task_id='1-2-3')
        queue.resolve('esc-1-2-3-9', 'confirmed benign')

        assert queue.find_terminal_by_citation('1-2', self.CATEGORY, self.CITATION) is None, (
            "task '1-2-3' record leaked into task '1-2' via the glob over-match"
        )
        assert queue.find_terminal_by_citation('1-2-3', self.CATEGORY, self.CITATION) is not None, (
            'the owning task must still find its own record'
        )

    def test_newest_terminal_record_wins(self, tmp_path: Path):
        """(9) Several terminal matches — the newest by resolved_at is returned."""
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1')
        queue.resolve('esc-1-1', 'first adjudication')
        self._filed(queue, 'esc-1-2')
        queue.resolve('esc-1-2', 'second adjudication')
        self._force_resolved_at(queue, 'esc-1-1', '2026-01-01T00:00:00+00:00')
        self._force_resolved_at(queue, 'esc-1-2', '2026-06-01T00:00:00+00:00')

        found = queue.find_terminal_by_citation('1', self.CATEGORY, self.CITATION)

        assert found is not None
        assert found.id == 'esc-1-2', (
            f'expected the NEWEST adjudication esc-1-2; got {found.id!r}'
        )

    def test_malformed_resolved_at_sorts_oldest_and_never_displaces(self, tmp_path: Path):
        """A malformed stamp is treated as oldest — it never displaces a well-formed newer match.

        Loud-over-silent: the record is still a legitimate adjudication, so it is
        never dropped; it simply loses the newest-wins comparison.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1')
        queue.resolve('esc-1-1', 'well-formed adjudication')
        self._filed(queue, 'esc-1-2')
        queue.resolve('esc-1-2', 'adjudication with a broken stamp')
        self._force_resolved_at(queue, 'esc-1-1', '2026-01-01T00:00:00+00:00')
        self._force_resolved_at(queue, 'esc-1-2', 'not-a-timestamp')

        found = queue.find_terminal_by_citation('1', self.CATEGORY, self.CITATION)

        assert found is not None, 'a malformed stamp must not drop the record entirely'
        assert found.id == 'esc-1-1', (
            f'the malformed-stamp record displaced a well-formed one: {found.id!r}'
        )



class TestNewestTerminalByTask:
    """EscalationQueue.newest_terminal_by_task() — the targeted per-task terminal reader.

    The caller states its own identity as a *matches* predicate; the queue owns
    the targeted glob, the authoritative task_id and category filters, the
    terminal-status filter and the newest-by-resolved_at selection.
    ``find_terminal_by_citation`` is the predicate ``citation_sha == sha``.
    """

    CATEGORY = 'task_failure'

    def _filed(
        self, queue: EscalationQueue, esc_id: str, *, summary: str, task_id: str = '1',
        category: str | None = None,
    ) -> Escalation:
        esc = _make_escalation(esc_id, task_id=task_id)
        esc.summary = summary
        if category is not None:
            esc.category = category
        _submit_escalation(queue, esc)
        return esc

    def _force_resolved_at(self, queue: EscalationQueue, esc_id: str, stamp: str) -> None:
        (path,) = (queue.queue_dir / 'archive').rglob(f'{esc_id}.json')
        data = json.loads(path.read_text())
        data['resolved_at'] = stamp
        path.write_text(json.dumps(data, indent=2))

    @staticmethod
    def _is_wanted(esc: Escalation) -> bool:
        return esc.summary == 'wanted'

    def test_newest_matching_terminal_record_wins_over_a_newer_rejected_one(
        self, tmp_path: Path,
    ):
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1', summary='wanted')
        queue.resolve('esc-1-1', 'first adjudication')
        self._filed(queue, 'esc-1-2', summary='wanted')
        queue.resolve('esc-1-2', 'second adjudication', dismiss=True)
        self._filed(queue, 'esc-1-3', summary='unwanted')
        queue.resolve('esc-1-3', 'newest, but rejected by the predicate')
        self._force_resolved_at(queue, 'esc-1-1', '2026-01-01T00:00:00+00:00')
        self._force_resolved_at(queue, 'esc-1-2', '2026-06-01T00:00:00+00:00')
        self._force_resolved_at(queue, 'esc-1-3', '2026-09-01T00:00:00+00:00')

        found = queue.newest_terminal_by_task('1', self.CATEGORY, self._is_wanted)

        assert found is not None
        assert found.id == 'esc-1-2', f'expected the newest MATCHING record esc-1-2; got {found.id!r}'

    def test_pending_record_is_never_returned(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1', summary='wanted')

        assert queue.newest_terminal_by_task('1', self.CATEGORY, self._is_wanted) is None, (
            'a still-pending record must not be reported as terminal'
        )

    def test_record_of_another_category_is_not_returned(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1', summary='wanted', category='infra_issue')
        queue.resolve('esc-1-1', 'confirmed benign')

        assert queue.newest_terminal_by_task('1', self.CATEGORY, self._is_wanted) is None

    def test_glob_over_match_on_hyphenated_sibling_task_is_rejected(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-2-3-9', summary='wanted', task_id='1-2-3')
        queue.resolve('esc-1-2-3-9', 'confirmed benign')

        assert queue.newest_terminal_by_task('1-2', self.CATEGORY, self._is_wanted) is None, (
            "task '1-2-3' record leaked into task '1-2' via the glob over-match"
        )
        assert queue.newest_terminal_by_task('1-2-3', self.CATEGORY, self._is_wanted) is not None

    def test_returns_none_when_nothing_matches(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'queue')
        assert queue.newest_terminal_by_task('1', self.CATEGORY, self._is_wanted) is None

        self._filed(queue, 'esc-1-1', summary='unwanted')
        queue.resolve('esc-1-1', 'confirmed benign')

        assert queue.newest_terminal_by_task('1', self.CATEGORY, self._is_wanted) is None

    def test_archived_record_is_found(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'queue')
        self._filed(queue, 'esc-1-1', summary='wanted')
        queue.resolve('esc-1-1', 'confirmed benign')
        assert not (queue.queue_dir / 'esc-1-1.json').exists(), (
            'Pre-condition: the resolved record must have left the queue root'
        )
        assert len(list((queue.queue_dir / 'archive').rglob('esc-1-1.json'))) == 1

        found = queue.newest_terminal_by_task('1', self.CATEGORY, self._is_wanted)

        assert found is not None and found.id == 'esc-1-1'

class TestNoteSuppressedRefile:
    """EscalationQueue.note_suppressed_refile() — the INV-4 storm counter (task 4499).

    Bumping ``refiles_suppressed`` on the RESOLUTION makes "this adjudication
    has absorbed N identical refiles" a durable structured fact rather than
    log-only (INV-2).  Shares ``patch_resolution_metadata``'s locate-then-patch-
    in-place shape, so the same no-resurrection contract applies: the archived
    copy is rewritten where it lives, never lifted back into the queue root.
    """

    def _resolved(self, queue: EscalationQueue, esc_id: str = 'esc-1-1') -> Escalation:
        esc = _make_escalation(esc_id, level=1)
        esc.category = 'provenance_unattributed'
        esc.citation_sha = 'b' * 40
        _submit_escalation(queue, esc)
        resolved = queue.resolve(esc_id, 'confirmed benign', resolved_by='escalation-watcher-auto')
        assert resolved is not None
        return resolved

    def test_increments_from_zero_and_returns_the_updated_record(self, tmp_path: Path):
        """(1) The base case — 0 -> 1, and the updated Escalation comes back."""
        queue = EscalationQueue(tmp_path / 'queue')
        self._resolved(queue)

        result = queue.note_suppressed_refile('esc-1-1')

        assert result is not None, 'note_suppressed_refile must return the updated Escalation'
        assert result.refiles_suppressed == 1, (
            f'expected 1 absorbed refile; got {result.refiles_suppressed!r}'
        )

    def test_is_repeatable_and_accumulates_on_disk(self, tmp_path: Path):
        """(2) Three calls -> 3, re-read from DISK each time (not from the return value).

        A storm counter that only accumulated in memory would read 1 forever to
        the next process, which is precisely the storm case.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        self._resolved(queue)

        for expected in (1, 2, 3):
            queue.note_suppressed_refile('esc-1-1')
            reread = queue.get('esc-1-1')
            assert reread is not None
            assert reread.refiles_suppressed == expected, (
                f'on-disk counter should read {expected}; got {reread.refiles_suppressed!r}'
            )

    def test_patches_in_place_without_resurrecting_into_the_queue_root(self, tmp_path: Path):
        """(3) The archive copy is bumped where it lives; the root stays clean."""
        queue = EscalationQueue(tmp_path / 'queue')
        self._resolved(queue)
        assert not (queue.queue_dir / 'esc-1-1.json').exists(), (
            'Pre-condition: a resolved record lives in the archive, not the root'
        )

        queue.note_suppressed_refile('esc-1-1')

        assert not (queue.queue_dir / 'esc-1-1.json').exists(), (
            'RESURRECTION BUG: the archived record was written back into the queue root'
        )
        archived = list((queue.queue_dir / 'archive').rglob('esc-1-1.json'))
        assert len(archived) == 1, f'expected exactly one archive copy; got {archived}'
        assert json.loads(archived[0].read_text())['refiles_suppressed'] == 1

    def test_leaves_the_resolution_untouched(self, tmp_path: Path):
        """(4) Only the counter moves — the adjudication itself is immutable here."""
        queue = EscalationQueue(tmp_path / 'queue')
        before = self._resolved(queue)

        queue.note_suppressed_refile('esc-1-1')

        after = queue.get('esc-1-1')
        assert after is not None
        assert after.status == before.status, f'status changed: {after.status!r}'
        assert after.resolution == before.resolution, f'resolution changed: {after.resolution!r}'
        assert after.resolved_at == before.resolved_at, f'resolved_at changed: {after.resolved_at!r}'
        assert after.resolved_by == before.resolved_by, f'resolved_by changed: {after.resolved_by!r}'
        assert after.citation_sha == before.citation_sha, (
            f'citation_sha changed: {after.citation_sha!r} — the identity must stay stable'
        )

    def test_unknown_id_returns_none(self, tmp_path: Path):
        """(5) A missing record is answered, not raised on."""
        queue = EscalationQueue(tmp_path / 'queue')

        assert queue.note_suppressed_refile('esc-nope-1') is None

    def test_pending_record_is_not_counted_and_not_written(self, tmp_path: Path):
        """(6) Terminal-only, mirroring patch_resolution_metadata's guard.

        A pending record has absorbed nothing — its own open-L1 veto is what
        suppresses the refile, and stamping a counter on it would misattribute
        the storm.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-1-1', level=1)
        esc.category = 'provenance_unattributed'
        _submit_escalation(queue, esc)
        before = (queue.queue_dir / 'esc-1-1.json').read_text()

        assert queue.note_suppressed_refile('esc-1-1') is None

        assert (queue.queue_dir / 'esc-1-1.json').read_text() == before, (
            'a pending record must be left byte-identical'
        )

    @pytest.mark.timeout(60)
    def test_concurrent_bumps_lose_no_count(self, tmp_path: Path):
        """(7) TWO OS PROCESSES — the increment runs under the lock, so no bump is lost.

        The one property `escalation_id_lock` exists to provide here, and the
        only test in this class that can see it: every other test is
        single-process and sequential, so the lock could be deleted outright (or
        the read-modify-write hoisted out of the ``with`` block) and they would
        all still pass.

        This matters because the counter is an INCREMENT, not the last-write-
        wins field SET that ``patch_resolution_metadata`` performs — two
        processes that both read N and both write N+1 silently lose one, and a
        lost bump is invisible in the final value unless the expected total is
        known exactly.  The under-count would land precisely under the
        concurrent load that makes a storm likely, which is when the counter is
        the only signal anyone has.

        Mirrors ``TestAddMembersToL2VariantConcurrency`` above, which pins the
        analogous lost-update on ``root_cause_variants``.

        The RENDEZVOUS BARRIER is what makes it non-vacuous, and was added only
        after measuring that its absence made it so: spawn-and-wait alone has
        the children racing their own interpreter startup rather than the
        counter, so process A finished all its bumps before B had imported and
        the test passed with the lock deleted.  Releasing both children from a
        barrier — after each has paid its startup and parked — is what puts two
        read-modify-writes on the same record at the same time.
        """
        queue_dir = tmp_path / 'queue'
        queue = EscalationQueue(queue_dir)
        self._resolved(queue)

        env = os.environ.copy()
        src_path = str(Path(__file__).parent.parent / 'src')
        existing = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = f'{src_path}:{existing}' if existing else src_path

        count = 150
        go = tmp_path / 'go'
        ready = {tag: tmp_path / f'ready-{tag}' for tag in ('a', 'b')}
        child_args = [
            sys.executable, str(_SUPPRESSED_REFILE_CHILD), str(queue_dir), 'esc-1-1',
            str(count),
        ]
        procs = {
            tag: subprocess.Popen(child_args + [str(ready[tag]), str(go)], env=env)
            for tag in ('a', 'b')
        }
        rc_a = rc_b = None
        try:
            deadline = time.monotonic() + 40
            while not all(p.exists() for p in ready.values()):
                assert time.monotonic() < deadline, (
                    'children never reached the barrier: '
                    f'{ {tag: p.exists() for tag, p in ready.items()} }'
                )
                time.sleep(0.005)
            go.write_text('go')

            rc_a = procs['a'].wait(timeout=50)
            rc_b = procs['b'].wait(timeout=50)
        finally:
            for proc in procs.values():
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        assert rc_a == 0, f'Child process A exited with rc={rc_a}'
        assert rc_b == 0, f'Child process B exited with rc={rc_b}'

        record = queue.get('esc-1-1')
        assert record is not None
        assert record.refiles_suppressed == 2 * count, (
            'concurrent bumps were LOST — the storm counter under-reports under '
            f'exactly the load that makes a storm likely: expected {2 * count}, '
            f'got {record.refiles_suppressed}'
        )
        assert record.status == 'resolved', (
            f'the concurrent bumps disturbed the adjudication: {record.status!r}'
        )


class TestResolveOutcomeOutParam:
    """`resolve(..., outcome=...)` reports what the call DID, on every return path.

    An OUT-PARAM for the same reason `AmendmentOutcome` is one (see its
    docstring): the `Escalation` is `resolve()`'s primary return value and every
    existing call site reads it directly, and the facts a caller wants —
    "did my text actually apply?" — are only exact when computed INSIDE
    `escalation_id_lock`.  Re-deriving them in `server.resolve_issue` from a
    pre-call `queue.get` would be a real TOCTOU: this queue is built for
    cross-process mutators, so a concurrent auto-dismiss landing between the
    pre-read and the call makes the reported flag wrong.
    """

    @staticmethod
    def _poisoned() -> ResolveOutcome:
        """A pre-seeded outcome whose every key is WRONG.

        Seeding the opposite of the expected value is what makes "the key was
        left stale on this return path" distinguishable from "the key happens
        to already hold the right value".
        """
        return {
            'applied': True,
            'prior_status': 'poison',
            'prior_resolved_by': 'poison',
            'late_resolution_captured': True,
            'resolution_class_corrected': 'poison',
        }

    def test_unknown_id_reports_not_applied_with_no_prior_state(self, tmp_path: Path):
        """(a) The not-found early return still resets every key."""
        queue = EscalationQueue(tmp_path / 'queue')
        out = self._poisoned()

        assert queue.resolve('esc-nope-1', 'never lands', outcome=out) is None

        assert out['applied'] is False, f'nothing was applied: {out}'
        assert out['prior_status'] is None, f'there was no prior record: {out}'
        assert out['prior_resolved_by'] is None, f'there was no prior record: {out}'
        assert out['late_resolution_captured'] is False, f'nothing was captured: {out}'
        assert out['resolution_class_corrected'] is None, f'nothing was corrected: {out}'

    def test_pending_record_reports_applied(self, tmp_path: Path):
        """(b) The ordinary path: the resolution took effect."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1'))
        out = self._poisoned()

        result = queue.resolve('esc-1-1', 'Fixed', resolved_by='interactive', outcome=out)

        assert result is not None and result.status == 'resolved'
        assert out['applied'] is True, f'a pending record accepts the resolve: {out}'
        assert out['prior_status'] == 'pending', f'prior status must be exact: {out}'
        assert out['prior_resolved_by'] is None, (
            f'an unresolved record has no prior resolver: {out}'
        )
        assert out['late_resolution_captured'] is False, (
            f'nothing was captured — the text APPLIED: {out}'
        )
        assert out['resolution_class_corrected'] is None, f'nothing was corrected: {out}'

    def test_already_terminal_record_reports_not_applied_and_echoes_prior_state(
        self, tmp_path: Path,
    ):
        """(c) The already-terminal branch reports the state that WON the race."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1'))
        queue.resolve('esc-1-1', 'Fixed once', resolved_by='interactive')

        out = self._poisoned()
        result = queue.resolve('esc-1-1', 'Fixed again', resolved_by='interactive', outcome=out)

        # The stored record is still what comes back — the contract
        # `TestResolveIdempotent` pins is unchanged.
        assert result is not None
        assert result.resolution == 'Fixed once'
        assert out['applied'] is False, (
            f'the second resolve is a no-op and must say so: {out}'
        )
        assert out['prior_status'] == 'resolved', (
            f'prior_status names the state that won: {out}'
        )
        assert out['prior_resolved_by'] == 'interactive', (
            f'prior_resolved_by names WHO won: {out}'
        )

    def test_existing_call_sites_stay_byte_compatible(self, tmp_path: Path):
        """(d) The out-param changed nothing for the callers that ignore it.

        `resolve()` has callers that pass positionally (`resolve(id, text,
        dismiss)`), plus its own member cascade — none of which want the
        out-param.  Keyword-only with a None default is what
        keeps them untouched, asserted the way those callers experience it: a
        third POSITIONAL argument still means `dismiss` (it would have meant
        `outcome` had the new parameter been added positionally), and a call
        that passes no out-param at all still resolves exactly as before.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1'))
        queue.submit(_make_escalation('esc-1-2'))

        positional = queue.resolve('esc-1-1', 'Fixed', True)
        assert positional is not None and positional.status == 'dismissed', (
            'the third positional argument must still bind to dismiss: '
            f'{positional and positional.status!r}'
        )

        omitted = queue.resolve('esc-1-2', 'Fixed')
        assert omitted is not None and omitted.status == 'resolved', (
            'a call with no out-param must behave exactly as before: '
            f'{omitted and omitted.status!r}'
        )


class TestResolveCapturesLateResolution:
    """The esc-3902-1 shape at the queue level: a late resolve is CAPTURED, not dropped.

    THE RACE.  The W9-δ steward auto-dismiss closes a capped L0 with
    `resolved_by='auto-dismissed'`.  A `resolve_issue` already in flight from
    the killed agent session lands microseconds later.  `resolve()` correctly
    refuses to re-close the record — its status check is an atomic check-and-set
    inside `escalation_id_lock` — but it also used to DISCARD the incoming text,
    so the steward's actual finding was destroyed and the record kept the
    `resolution_class='benign'` the automated dismissal derived.
    """

    LATE_TEXT = "the steward's real finding: the verify command was never run"
    LATE_RESOLVER = 'claude-task-3902-steward'

    def _auto_dismissed(self, tmp_path: Path) -> EscalationQueue:
        """A queue holding one L0 an automated sweep has already dismissed."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-3902-1', task_id='3902'))
        queue.resolve(
            'esc-3902-1',
            'Auto-dismissed: steward interrupted (attempt cap)',
            dismiss=True,
            resolved_by='auto-dismissed',
        )
        return queue

    def test_late_substantive_resolve_is_captured(self, tmp_path: Path, caplog):
        """(a)(b)(c)(e) The text survives, the terminal state does not move, and it is loud."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-3902-1', task_id='3902'))
        queue.resolve(
            'esc-3902-1',
            'Auto-dismissed: steward interrupted (attempt cap)',
            dismiss=True,
            resolved_by='auto-dismissed',
        )
        dismissed = queue.get('esc-3902-1')
        assert dismissed is not None
        stored_resolved_at = dismissed.resolved_at
        assert stored_resolved_at is not None, 'setup: the dismissal must be stamped'

        out: ResolveOutcome = {
            'applied': True, 'prior_status': None, 'prior_resolved_by': None,
            'late_resolution_captured': False, 'resolution_class_corrected': None,
        }
        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            returned = queue.resolve(
                'esc-3902-1', self.LATE_TEXT,
                resolved_by=self.LATE_RESOLVER, outcome=out,
            )

        record = queue.get('esc-3902-1')
        assert record is not None

        # --- (a) exactly ONE entry, carrying the incoming facts.
        assert len(record.late_resolutions) == 1, (
            f'expected exactly one captured late resolution: {record.late_resolutions!r}'
        )
        entry = record.late_resolutions[0]
        assert entry['resolution'] == self.LATE_TEXT, (
            f"the steward's finding was lost or mangled: {entry!r}"
        )
        assert entry['resolved_by'] == self.LATE_RESOLVER, f'wrong attribution: {entry!r}'
        assert entry['dismiss'] is False, f'the late call did not ask to dismiss: {entry!r}'
        # The timestamp is stamped by the QUEUE at write time — a caller cannot
        # backdate a capture, the same contract Amendment/stamp_triage carry.
        stamped = datetime.fromisoformat(entry['timestamp'])
        assert stamped.tzinfo is not None, f'timestamp must be tz-aware: {entry!r}'
        assert stamped >= datetime.fromisoformat(stored_resolved_at), (
            f'the capture cannot predate the dismissal it followed: {entry!r}'
        )

        # --- (b) the record's OWN terminal state is untouched.  Downstream
        # waiters (_resolve_callback -> harness -> the workflow resume) already
        # consumed it; flipping it now would rewrite history already acted on.
        assert record.status == 'dismissed', f'status must not move: {record.status!r}'
        assert record.resolution == 'Auto-dismissed: steward interrupted (attempt cap)', (
            f'the stored resolution must not be overwritten: {record.resolution!r}'
        )
        assert record.resolved_at == stored_resolved_at, (
            f'resolved_at must not move: {record.resolved_at!r}'
        )
        assert record.resolved_by == 'auto-dismissed', (
            f'resolved_by must not move: {record.resolved_by!r}'
        )

        # --- (c) the return value is still the stored record; the outcome tells
        # the caller its text did NOT apply but WAS preserved.
        assert returned is not None
        assert returned.status == 'dismissed'
        assert out['applied'] is False, f'the late text did not apply: {out}'
        assert out['late_resolution_captured'] is True, (
            f'the caller must learn its text was captured late: {out}'
        )
        assert out['prior_resolved_by'] == 'auto-dismissed', (
            f'the outcome names the automated dismisser that won: {out}'
        )

        # --- (e) the capture is LOUD as well as durable.
        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert any(
            'esc-3902-1' in m and 'auto-dismissed' in m and self.LATE_RESOLVER in m
            for m in warnings
        ), (
            'expected a WARNING naming the escalation id, the stored '
            f'auto-dismisser and the late resolver; got: {warnings}'
        )

    def test_capture_writes_in_place_with_no_resurrected_root_copy(self, tmp_path: Path):
        """(d) The write lands at the ARCHIVE path, never back in the queue root.

        `_atomic_write` is hard-wired to `queue_dir/{id}.json`, so using it here
        would write a SECOND copy beside the archived one — resurrecting a
        closed record into the pending-scan surface and creating exactly the
        orphan state `TestResolveIdempotent` exists to prevent.
        """
        queue = self._auto_dismissed(tmp_path)

        archived_before = list((queue.queue_dir / 'archive').rglob('esc-3902-1.json'))
        assert len(archived_before) == 1, f'setup: {archived_before}'

        queue.resolve('esc-3902-1', self.LATE_TEXT, resolved_by=self.LATE_RESOLVER)

        archived_after = list((queue.queue_dir / 'archive').rglob('esc-3902-1.json'))
        assert len(archived_after) == 1, (
            f'expected exactly one archive copy after the capture (no orphan), '
            f'got {[str(p) for p in archived_after]}'
        )
        assert archived_after[0] == archived_before[0], (
            f'archive path moved: {archived_before[0]} -> {archived_after[0]}'
        )
        assert not (queue.queue_dir / 'esc-3902-1.json').exists(), (
            'the capture resurrected a root copy of an archived record — it '
            'would reappear on the pending scan surface'
        )

        # And the capture is genuinely ON DISK, not merely on the in-memory
        # object the call returned.
        on_disk = Escalation.from_json(archived_after[0].read_text())
        assert len(on_disk.late_resolutions) == 1, (
            f'the capture did not reach disk: {on_disk.late_resolutions!r}'
        )
        assert on_disk.late_resolutions[0]['resolution'] == self.LATE_TEXT


class TestLateResolutionCaptureFailsClosed:
    """The capture WRITE did not land — so nothing may be reported as captured.

    `_write_late_resolution` is fail-closed by contract: a missing
    `_locate_path` or a raising write returns False, and the capture then rolls
    back FOUR pieces of in-memory state (the entry list, the truncation
    counter, the elision counter and the corrected stamp) so the record the
    caller gets back is what is actually on disk.  Nothing else pins that, and
    every way it can break is silent: a reported capture that never reached
    disk, a returned record disagreeing with disk on one un-rolled-back field,
    or the exception escaping and killing the `resolve()` it rode in on — the
    call whose real business (reporting the record's terminal state) is already
    done.
    """

    #: Long enough to be ELIDED, so the elision counter's rollback is
    #: observable, and prefixed so the fail-closed WARNING can be identified.
    LATE_TEXT = 'UNPERSISTABLE FINDING: ' + 'detail. ' * 300

    def _break_the_write(self, monkeypatch, mode: str) -> None:
        """Install one of the two ways `_write_late_resolution` returns False.

        `missing_path` lets the FIRST `_locate_path` call through — the one
        `resolve()`'s in-lock `get()` makes to read the record — and loses the
        file for every call after it, which is exactly the window the
        fail-closed branch defends: another process moved or removed the
        archived file between that read and the capture's write.  A blanket
        None would instead make `get()` itself miss, and `resolve()` would
        return None long before reaching the code under test.
        """
        if mode == 'write_raises':
            def _boom(self, path: Path, content: str) -> None:
                raise OSError(28, 'No space left on device')
            monkeypatch.setattr(EscalationQueue, '_atomic_write_path', _boom)
            return

        real_locate = EscalationQueue._locate_path
        seen: list[str] = []

        def _vanishing(self, escalation_id: str) -> Path | None:
            seen.append(escalation_id)
            return real_locate(self, escalation_id) if len(seen) == 1 else None

        monkeypatch.setattr(EscalationQueue, '_locate_path', _vanishing)

    def _at_the_cap(self, tmp_path: Path) -> EscalationQueue:
        """A dismissed record already holding a FULL `late_resolutions` list.

        At the cap the next capture would BOTH trim (moving
        `late_resolutions_truncated`) and correct the stamp, so a rollback that
        forgot either is observable rather than merely theoretical.  The
        fillers pass `resolution_class='benign'` explicitly — a candidate equal
        to the stored stamp is not a correction, so the record keeps the
        DERIVED 'benign' the sweep left and the failing capture below is still
        one the correction would fire on.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-3902-1', task_id='3902'))
        queue.resolve(
            'esc-3902-1', 'Auto-dismissed: steward interrupted (attempt cap)',
            dismiss=True, resolved_by='auto-dismissed',
        )
        for i in range(_MAX_LATE_RESOLUTIONS):
            queue.resolve(
                'esc-3902-1', f'earlier finding {i}',
                resolved_by='claude-task-3902-steward', resolution_class='benign',
            )
        return queue

    @pytest.mark.parametrize('mode', ['write_raises', 'missing_path'])
    def test_a_capture_that_never_reached_disk_is_not_reported_as_one(
        self, tmp_path: Path, caplog, monkeypatch, mode: str,
    ):
        queue = self._at_the_cap(tmp_path)
        before = queue.get('esc-3902-1')
        assert before is not None
        assert len(before.late_resolutions) == _MAX_LATE_RESOLUTIONS, 'setup: at the cap'
        assert before.resolution_class == 'benign', f'setup: {before.resolution_class!r}'
        self._break_the_write(monkeypatch, mode)

        out: ResolveOutcome = {
            'applied': True, 'prior_status': None, 'prior_resolved_by': None,
            'late_resolution_captured': True, 'resolution_class_corrected': 'poison',
        }
        # The eight setup captures each logged a (correct) capture WARNING; this
        # test asserts on what the FAILING one logs, so they are dropped first.
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            returned = queue.resolve(
                'esc-3902-1', self.LATE_TEXT,
                resolved_by='claude-task-3902-steward', outcome=out,
            )
        # The failure is armed for the capture ONLY — every assertion below
        # reads the record back through the real code.
        monkeypatch.undo()

        # --- the resolve itself survives: a capture failure must not crash the
        # call it rode in on, whose real business is already done.
        assert returned is not None, 'the capture failure killed the resolve'
        assert returned.status == 'dismissed'
        assert returned.resolution == 'Auto-dismissed: steward interrupted (attempt cap)'

        # --- nothing is reported as captured or corrected.
        assert out['late_resolution_captured'] is False, (
            f'the write did not land, so nothing was captured: {out}'
        )
        assert out['resolution_class_corrected'] is None, (
            f'a rolled-back stamp was never corrected: {out}'
        )
        assert out['applied'] is False, f'the text still did not apply: {out}'
        assert out['prior_resolved_by'] == 'auto-dismissed', (
            f'the prior state is still reported exactly: {out}'
        )

        # --- all FOUR rolled-back fields, on the returned object AND on disk:
        # a record that disagrees with disk is the silent half of this defect.
        on_disk = queue.get('esc-3902-1')
        assert on_disk is not None
        for label, record in (('returned', returned), ('on-disk', on_disk)):
            assert record.late_resolutions == before.late_resolutions, (
                f'{label}: the unpersisted entry survived in memory: '
                f'{record.late_resolutions!r}'
            )
            assert record.late_resolutions_truncated == 0, (
                f'{label}: a trim that never reached disk was counted: '
                f'{record.late_resolutions_truncated!r}'
            )
            assert record.late_resolutions_chars_elided == (
                before.late_resolutions_chars_elided
            ), (
                f'{label}: an elision that never reached disk was counted: '
                f'{record.late_resolutions_chars_elided!r}'
            )
            assert record.resolution_class == 'benign', (
                f'{label}: the stamp was corrected for a capture that never '
                f'landed: {record.resolution_class!r}'
            )

        # --- degraded to log-only, never silently lost.
        warnings = [
            r.getMessage() for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        assert any(
            'esc-3902-1' in m and 'UNPERSISTABLE FINDING' in m for m in warnings
        ), (
            'the text that could not be persisted must survive in the log line '
            f'that reports the failure; got: {warnings}'
        )
        assert not any('CAPTURED in late_resolutions' in m for m in warnings), (
            f'nothing was captured, so no capture may be announced: {warnings}'
        )


class TestLateResolutionCapturePredicate:
    """The NEGATIVES: the capture stays narrow, so it cannot become noise.

    A high-signal forensic field is only high-signal while it stays rare.  Each
    case below is a shape that ALREADY happens routinely in this system; if any
    of them captured, `late_resolutions` would fill with entries nobody filed a
    race about, and the one entry that matters would be indistinguishable.

    Every case also re-asserts `TestResolveIdempotent`'s no-orphan-archive
    guarantee: a suppressed capture must write NOTHING, not write a no-change
    record to a fresh path.
    """

    LATE_TEXT = "the steward's real finding"

    def _archive_state(self, queue: EscalationQueue, esc_id: str) -> tuple[list[Path], list[str]]:
        """(archive paths, their bytes) — the on-disk footprint of *esc_id*."""
        paths = sorted((queue.queue_dir / 'archive').rglob(f'{esc_id}.json'))
        return paths, [p.read_text() for p in paths]

    def _assert_nothing_written(
        self, queue: EscalationQueue, esc_id: str,
        before: tuple[list[Path], list[str]],
    ) -> None:
        """No entry appended, no orphan copy, and the on-disk BYTES unchanged."""
        record = queue.get(esc_id)
        assert record is not None
        assert record.late_resolutions == [], (
            f'capture must be suppressed for this shape: {record.late_resolutions!r}'
        )
        after = self._archive_state(queue, esc_id)
        assert after[0] == before[0], (
            f'archive layout changed: {before[0]} -> {after[0]}'
        )
        assert after[1] == before[1], 'on-disk bytes changed despite a suppressed capture'
        assert not (queue.queue_dir / f'{esc_id}.json').exists(), (
            'a suppressed capture resurrected a queue-root copy of an archived record'
        )

    def _seeded(
        self, tmp_path: Path, *, dismiss: bool, resolved_by: str, resolution: str,
    ) -> EscalationQueue:
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-3902-1', task_id='3902'))
        queue.resolve('esc-3902-1', resolution, dismiss=dismiss, resolved_by=resolved_by)
        return queue

    def test_stored_human_resolver_does_not_capture(self, tmp_path: Path):
        """(a) A HUMAN closed it, so a second resolve is an ordinary double-close.

        `resolved_by='interactive'` classifies as tier 'human', not
        'reaper-sweep'.  Without this conjunct every idempotent re-resolve of a
        human-closed record would append an entry.
        """
        queue = self._seeded(
            tmp_path, dismiss=True, resolved_by='interactive', resolution='closed by hand',
        )
        before = self._archive_state(queue, 'esc-3902-1')

        queue.resolve('esc-3902-1', self.LATE_TEXT, resolved_by='claude-task-3902-steward')

        self._assert_nothing_written(queue, 'esc-3902-1', before)

    def test_stored_resolved_status_does_not_capture(self, tmp_path: Path):
        """(b) Only a DISMISSAL loses information — a resolve already carries a finding."""
        queue = self._seeded(
            tmp_path, dismiss=False, resolved_by='auto-dismissed', resolution='closed',
        )
        before = self._archive_state(queue, 'esc-3902-1')

        queue.resolve('esc-3902-1', self.LATE_TEXT, resolved_by='claude-task-3902-steward')

        self._assert_nothing_written(queue, 'esc-3902-1', before)

    def test_incoming_automated_dismissal_does_not_capture(self, tmp_path: Path):
        """(c) An auto-dismisser re-closing an auto-dismissed record is routine.

        THIS is the conjunct that keeps workflow.py's five idempotent
        auto-dismiss backstops and test_workflow_escalated_steward_stall.py's
        deliberate re-dismissals silent.  Without it they would each append an
        entry every time they re-closed an already-closed record.
        """
        queue = self._seeded(
            tmp_path, dismiss=True, resolved_by='auto-dismissed',
            resolution='Auto-dismissed: steward interrupted',
        )
        before = self._archive_state(queue, 'esc-3902-1')

        queue.resolve(
            'esc-3902-1', 'Auto-dismissed: workflow backstop',
            dismiss=True, resolved_by='auto-dismissed',
        )

        self._assert_nothing_written(queue, 'esc-3902-1', before)

    def test_other_reaper_sweep_resolvers_are_also_excluded_incoming(self, tmp_path: Path):
        """(c cont.) The exclusion is the TIER, not the literal 'auto-dismissed'.

        Both sides derive from `classify.classify_resolver_tier`, so a future
        member added to `_REAPER_SWEEP_RESOLVERS` is covered automatically
        rather than silently starting to generate noise (INV-5).
        """
        queue = self._seeded(
            tmp_path, dismiss=True, resolved_by='harness-orphan-reaper',
            resolution='swept: orphaned',
        )
        before = self._archive_state(queue, 'esc-3902-1')

        queue.resolve(
            'esc-3902-1', 'swept again: orphaned',
            dismiss=True, resolved_by='harness-escalation-revalidation-sweep',
        )

        self._assert_nothing_written(queue, 'esc-3902-1', before)

    def test_empty_incoming_resolution_does_not_capture(self, tmp_path: Path):
        """(d) There is nothing to preserve."""
        queue = self._seeded(
            tmp_path, dismiss=True, resolved_by='auto-dismissed',
            resolution='Auto-dismissed: steward interrupted',
        )
        before = self._archive_state(queue, 'esc-3902-1')

        queue.resolve('esc-3902-1', '', resolved_by='claude-task-3902-steward')

        self._assert_nothing_written(queue, 'esc-3902-1', before)

    def test_identical_incoming_resolution_does_not_capture(self, tmp_path: Path):
        """(d cont.) A byte-identical retry preserves nothing the record lacks."""
        stored = 'Auto-dismissed: steward interrupted (attempt cap)'
        queue = self._seeded(
            tmp_path, dismiss=True, resolved_by='auto-dismissed', resolution=stored,
        )
        before = self._archive_state(queue, 'esc-3902-1')

        queue.resolve('esc-3902-1', stored, resolved_by='claude-task-3902-steward')

        self._assert_nothing_written(queue, 'esc-3902-1', before)


class TestCascadeForwardIsCapturedButNotReportedAsARace:
    """An L2 member cascade is an ORDINARY close path — capture it, don't cry race.

    `resolve()`'s cascade re-resolves every member of an L2 under
    `l2-cascade:<id>`, so a member an automated sweep had already dismissed
    passes the capture predicate.  That is deliberate: the text being forwarded
    is the L2's own resolution, which can be a human's substantive finding about
    the whole cluster — the same loss the capture exists to prevent, arriving
    through a different door.  What must NOT happen is describing it as a late
    arrival that beat a dismissal, at the WARNING level the genuine race owns:
    the field's signal is defended in the LOG, not by dropping the finding.
    """

    MEMBER = 'esc-3902-member'
    L2 = 'esc-3902-l2'

    def _capture_lines(self, caplog) -> list[tuple[int, str]]:
        """(level, message) for every queue log line reporting a capture."""
        return [
            (r.levelno, r.getMessage()) for r in caplog.records
            if r.name == 'escalation.queue' and 'CAPTURED in late_resolutions' in r.getMessage()
        ]

    def _l2_over_an_auto_dismissed_member(self, tmp_path: Path) -> EscalationQueue:
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation(self.MEMBER, task_id='3902', level=1))
        l2 = _make_escalation(self.L2, task_id='3902', level=2)
        l2.members = [self.MEMBER]
        queue.submit(l2)
        queue.resolve(
            self.MEMBER, 'Auto-dismissed: steward interrupted (attempt cap)',
            dismiss=True, resolved_by='auto-dismissed',
        )
        return queue

    def test_cascade_forward_is_captured_and_logged_at_info(self, tmp_path: Path, caplog):
        """(a) The human's cluster finding reaches the member — at INFO, as a forward."""
        queue = self._l2_over_an_auto_dismissed_member(tmp_path)

        with caplog.at_level(logging.INFO, logger='escalation.queue'):
            queue.resolve(
                self.L2, 'root cause was a stale lockfile across the whole cluster',
                resolved_by='interactive', resolution_class='actionable',
            )

        record = queue.get(self.MEMBER)
        assert record is not None
        # The finding is NOT dropped — that is what the cascade is carrying.
        assert len(record.late_resolutions) == 1, (
            f"the L2's resolution must reach the already-closed member: "
            f'{record.late_resolutions!r}'
        )
        entry = record.late_resolutions[0]
        assert entry['resolution'] == 'root cause was a stale lockfile across the whole cluster'
        assert entry['resolved_by'] == f'l2-cascade:{self.L2}'
        assert entry['prior_resolution_class'] == 'benign'
        assert record.resolution_class == 'actionable', (
            f'a human resolve cascading onto a swept member corrects the derived '
            f'stamp like any other capture: {record.resolution_class!r}'
        )

        # …but it is reported as the routine forward it is.
        lines = self._capture_lines(caplog)
        assert len(lines) == 1, f'expected exactly one capture line: {lines}'
        level, message = lines[0]
        assert level == logging.INFO, (
            f'a cascade forward is not a race and must not claim the WARNING the '
            f'genuine race owns: {logging.getLevelName(level)} — {message}'
        )
        assert 'CASCADE forward' in message, (
            f'the line must name what actually happened: {message}'
        )
        assert 'arriving after that automated dismissal' not in message, (
            f'no dismissal was beaten here — nothing raced: {message}'
        )
        assert self.MEMBER in message and f'l2-cascade:{self.L2}' in message, (
            f'the line must name the member and the cascade it came from: {message}'
        )

    def test_a_genuine_late_arrival_still_warns(self, tmp_path: Path, caplog):
        """(b) The race the field exists for keeps its WARNING, unchanged.

        The INFO demotion is scoped to the cascade tier by
        `classify_resolver_tier`; a direct resolve from an agent session is the
        esc-3902-1 shape and must stay loud.
        """
        queue = self._l2_over_an_auto_dismissed_member(tmp_path)

        with caplog.at_level(logging.INFO, logger='escalation.queue'):
            queue.resolve(
                self.MEMBER, "the steward's real finding",
                resolved_by='claude-task-3902-steward',
            )

        lines = self._capture_lines(caplog)
        assert len(lines) == 1, f'expected exactly one capture line: {lines}'
        level, message = lines[0]
        assert level == logging.WARNING, (
            f'a late arrival that beat nothing but the sweep is the reported harm '
            f'and stays loud: {logging.getLevelName(level)} — {message}'
        )
        assert 'arriving after that automated dismissal' in message, (
            f'the line must name the race it is reporting: {message}'
        )
        assert 'CASCADE' not in message, f'nothing cascaded here: {message}'


class TestLateResolutionCorrectsResolutionClass:
    """The reported harm: "recorded as resolution_class=benign instead of carrying
    the steward's actual finding".

    `resolved_by='auto-dismissed'` classifies as tier 'reaper-sweep', which
    `default_resolution_class_for_resolver` maps to 'benign' — so the sweep's
    own stamp says "nothing actionable happened here" about a record whose
    actual resolution was a real finding.  Capturing the text without correcting
    the stamp would leave the dashboard aggregation still reading the lie.
    """

    LATE_TEXT = "the steward's real finding: verify never ran"
    LATE_RESOLVER = 'claude-task-3902-steward'

    def _auto_dismissed(
        self, tmp_path: Path, *, stored_class: str | None = None,
    ) -> EscalationQueue:
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-3902-1', task_id='3902'))
        queue.resolve(
            'esc-3902-1', 'Auto-dismissed: steward interrupted (attempt cap)',
            dismiss=True, resolved_by='auto-dismissed', resolution_class=stored_class,
        )
        return queue

    @staticmethod
    def _outcome() -> ResolveOutcome:
        return {
            'applied': True, 'prior_status': None, 'prior_resolved_by': None,
            'late_resolution_captured': False, 'resolution_class_corrected': 'poison',
        }

    def test_derived_benign_is_corrected_to_actionable(self, tmp_path: Path):
        """(a)(d)(e) The derived stamp is re-stamped, the prior one preserved."""
        queue = self._auto_dismissed(tmp_path)
        seeded = queue.get('esc-3902-1')
        assert seeded is not None
        assert seeded.resolution_class == 'benign', (
            f'setup: the auto-dismiss must derive benign, got {seeded.resolution_class!r}'
        )

        out = self._outcome()
        queue.resolve(
            'esc-3902-1', self.LATE_TEXT, resolved_by=self.LATE_RESOLVER, outcome=out,
        )

        record = queue.get('esc-3902-1')
        assert record is not None
        assert record.resolution_class == 'actionable', (
            f'the derived benign stamp must be corrected: {record.resolution_class!r}'
        )
        assert out['resolution_class_corrected'] == 'actionable', (
            f'the caller must learn the stamp was re-derived: {out}'
        )
        # (d) the correction DESTROYS nothing — the superseded stamp is on the entry.
        assert record.late_resolutions[0]['prior_resolution_class'] == 'benign', (
            f'the superseded stamp must be preserved: {record.late_resolutions[0]!r}'
        )
        # (e) the dashboard aggregation now reads the truth rather than the lie.
        assert effective_benign(record) == ('actionable', 'stamped'), (
            f'effective_benign must report the corrected stamp: {effective_benign(record)}'
        )

    def test_explicit_incoming_class_wins_over_the_actionable_default(self, tmp_path: Path):
        """(b) 'actionable' is the DEFAULT, not an override of the caller."""
        queue = self._auto_dismissed(tmp_path)

        out = self._outcome()
        queue.resolve(
            'esc-3902-1', self.LATE_TEXT, resolved_by=self.LATE_RESOLVER,
            resolution_class='stale-strand', outcome=out,
        )

        record = queue.get('esc-3902-1')
        assert record is not None
        assert record.resolution_class == 'stale-strand', (
            f'an explicit incoming class must win: {record.resolution_class!r}'
        )
        assert out['resolution_class_corrected'] == 'stale-strand', f'{out}'
        assert record.late_resolutions[0]['prior_resolution_class'] == 'benign'

    @pytest.mark.parametrize('stored_class', ['actionable', 'moot-terminal-subject'])
    def test_a_non_benign_stamp_is_never_overwritten(self, tmp_path: Path, stored_class: str):
        """(c) Only the DERIVED benign is corrected.

        'moot-terminal-subject' is task 2724's deliberately-distinct sweep stamp:
        it says something specific about WHY the record was closed, and silently
        flattening it to 'actionable' would destroy that distinction.  An
        'actionable' stamp is already the truth this correction aims at.
        """
        queue = self._auto_dismissed(tmp_path, stored_class=stored_class)

        out = self._outcome()
        queue.resolve(
            'esc-3902-1', self.LATE_TEXT, resolved_by=self.LATE_RESOLVER, outcome=out,
        )

        record = queue.get('esc-3902-1')
        assert record is not None
        assert record.resolution_class == stored_class, (
            f'a non-benign stamp must survive: {record.resolution_class!r}'
        )
        assert out['resolution_class_corrected'] is None, (
            f'nothing was corrected, so nothing must be reported: {out}'
        )
        # The TEXT is still captured — the capture and the correction are
        # independent; only the correction is conditional on the stamp.
        assert len(record.late_resolutions) == 1, (
            f'the text must still be preserved: {record.late_resolutions!r}'
        )
        assert record.late_resolutions[0]['prior_resolution_class'] is None, (
            f'no stamp was superseded, so none is recorded: {record.late_resolutions[0]!r}'
        )

    def test_a_candidate_equal_to_the_stored_stamp_is_not_a_correction(
        self, tmp_path: Path, caplog,
    ):
        """(a)(b)(c) Re-deriving the SAME stamp is not a correction, and is not reported as one.

        `resolution_class='benign'` on a record already stamped the derived
        'benign' passes the capture predicate — the TEXT is a genuine late
        finding — but nothing about the stamp changed.  Reporting a correction
        here would contradict both documented contracts: `ResolveOutcome`'s
        'the stamp this call re-derived, or None' (queue.py:301) and the
        entry's `prior_resolution_class`, which names the stamp this capture
        SUPERSEDED.  Nothing was superseded.
        """
        queue = self._auto_dismissed(tmp_path)

        out = self._outcome()
        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            queue.resolve(
                'esc-3902-1', self.LATE_TEXT, resolved_by=self.LATE_RESOLVER,
                resolution_class='benign', outcome=out,
            )

        record = queue.get('esc-3902-1')
        assert record is not None
        # (a) nothing was re-derived, so nothing is reported as re-derived.
        assert out['resolution_class_corrected'] is None, (
            f'a candidate equal to the stored stamp is not a correction: {out}'
        )
        assert record.late_resolutions[0]['prior_resolution_class'] is None, (
            f'no stamp was superseded, so none is recorded: {record.late_resolutions[0]!r}'
        )
        # (b) capture and correction stay independent — the TEXT still lands.
        assert out['late_resolution_captured'] is True, (
            f'the text is still a genuine late finding: {out}'
        )
        assert len(record.late_resolutions) == 1, (
            f'exactly one entry must be captured: {record.late_resolutions!r}'
        )
        assert record.late_resolutions[0]['resolution'] == self.LATE_TEXT
        assert record.resolution_class == 'benign', (
            f'the stamp is unchanged, not re-written: {record.resolution_class!r}'
        )
        # (c) a log reader is not told about a change that did not happen.
        messages = [
            r.getMessage() for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        assert any('CAPTURED in late_resolutions' in m for m in messages), (
            f'setup: the capture WARNING must have fired: {messages}'
        )
        assert not any('resolution_class corrected' in m for m in messages), (
            f'no correction happened, so none may be logged: {messages}'
        )

    def test_the_l2_member_cascade_reaches_the_no_op_correction_for_real(
        self, tmp_path: Path, caplog,
    ):
        """(d) The same shape, driven end-to-end rather than via an explicit kwarg.

        Resolving a reaper-sweep L2 forwards its OWN derived 'benign' stamp to
        each member (queue.py:1476) under `resolved_by='l2-cascade:<id>'`, whose
        tier is 'cascade' — so the incoming side of the capture predicate passes
        and a member already auto-dismissed 'benign' gets a candidate identical
        to its stored stamp.  This is how the no-op arises in production, with
        no caller ever typing `resolution_class='benign'`.
        """
        queue = EscalationQueue(tmp_path / 'queue')
        member = _make_escalation('esc-3902-member', task_id='3902', level=1)
        queue.submit(member)
        l2 = _make_escalation('esc-3902-l2', task_id='3902', level=2)
        l2.members = ['esc-3902-member']
        queue.submit(l2)
        queue.resolve(
            'esc-3902-member', 'Auto-dismissed: steward interrupted (attempt cap)',
            dismiss=True, resolved_by='auto-dismissed',
        )
        seeded = queue.get('esc-3902-member')
        assert seeded is not None
        assert seeded.resolution_class == 'benign', f'setup: {seeded.resolution_class!r}'

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            queue.resolve(
                'esc-3902-l2', 'aged out', dismiss=True, resolved_by='auto-dismissed',
            )

        parent = queue.get('esc-3902-l2')
        assert parent is not None
        assert parent.resolution_class == 'benign', f'setup: {parent.resolution_class!r}'
        record = queue.get('esc-3902-member')
        assert record is not None
        assert len(record.late_resolutions) == 1, (
            f'the cascade text is still captured: {record.late_resolutions!r}'
        )
        assert record.resolution_class == 'benign', (
            f'the member stamp must be untouched: {record.resolution_class!r}'
        )
        assert record.late_resolutions[0]['prior_resolution_class'] is None, (
            f'no stamp was superseded: {record.late_resolutions[0]!r}'
        )
        messages = [
            r.getMessage() for r in caplog.records
            if r.name == 'escalation.queue' and r.levelno >= logging.WARNING
        ]
        assert not any('resolution_class corrected' in m for m in messages), (
            f'no correction happened on the cascade path either: {messages}'
        )

    def test_patch_resolution_metadata_preserves_the_capture_and_correction(
        self, tmp_path: Path,
    ):
        """(f) The new field rides along through that method's full-record RMW.

        `patch_resolution_metadata` is a `from_json` -> mutate -> `to_json`
        rewrite of the WHOLE record (serialised under the same per-id lock since
        commit 226c1ad696), and the steward calls it on records in exactly this
        family.  A field it did not know about must survive it.
        """
        queue = self._auto_dismissed(tmp_path)
        queue.resolve('esc-3902-1', self.LATE_TEXT, resolved_by=self.LATE_RESOLVER)

        patched = queue.patch_resolution_metadata(
            'esc-3902-1', resolved_by='claude-task-3902-steward-repatched',
        )

        assert patched is not None
        assert patched.resolved_by == 'claude-task-3902-steward-repatched', 'setup: patch applied'
        assert len(patched.late_resolutions) == 1, (
            f'the RMW clobbered the capture: {patched.late_resolutions!r}'
        )
        assert patched.late_resolutions[0]['resolution'] == self.LATE_TEXT
        assert patched.resolution_class == 'actionable', (
            f'the RMW clobbered the correction: {patched.resolution_class!r}'
        )

        # And on disk, not merely on the returned object.
        record = queue.get('esc-3902-1')
        assert record is not None
        assert len(record.late_resolutions) == 1
        assert record.resolution_class == 'actionable'


class TestLateResolutionRecordsTheRulingAssertion:
    """A late resolve keeps its ruled_by_human assertion on the captured entry.

    Like the rest of the terminal state, the record's own flag is not moved, so
    the record stays in the sweep's tier.
    """

    def _swept(self, queue: EscalationQueue, esc_id: str, *, level: int = 1) -> None:
        queue.submit(_make_escalation(esc_id, task_id='8562', level=level))
        queue.resolve(esc_id, 'Auto-dismissed: aged out', dismiss=True, resolved_by='auto-dismissed')

    @pytest.mark.parametrize('flag', [True, False, None])
    def test_a_late_resolve_records_its_ruling_flag_on_the_entry(
        self, tmp_path: Path, flag: bool | None,
    ):
        queue = EscalationQueue(tmp_path / 'queue')
        self._swept(queue, 'esc-8562-1')

        queue.resolve(
            'esc-8562-1', 'Leo ruled: a real defect', resolved_by='interactive',
            ruled_by_human=flag,
        )

        record = queue.get('esc-8562-1')
        assert record is not None
        assert [entry.get('ruled_by_human') for entry in record.late_resolutions] == [flag]
        assert record.ruled_by_human is None
        assert resolver_tier(record) == 'reaper-sweep'

    def test_an_l2_ruling_cascading_onto_a_swept_member_is_recorded_on_its_entry(
        self, tmp_path: Path,
    ):
        queue = EscalationQueue(tmp_path / 'queue')
        self._swept(queue, 'esc-8562-2')
        l2 = _make_escalation('esc-8562-3', task_id='8562', level=2)
        l2.members = ['esc-8562-2']
        queue.submit(l2)

        queue.resolve(
            'esc-8562-3', 'Leo ruled on the cluster', resolved_by='interactive',
            resolution_class='actionable', ruled_by_human=True,
        )

        member = queue.get('esc-8562-2')
        assert member is not None
        assert [entry.get('ruled_by_human') for entry in member.late_resolutions] == [True]


class TestLateResolutionBounds:
    """`late_resolutions` is SIZE-bounded, and every loss is a durable fact.

    The same no-silent-cap policy `MAX_AMENDMENTS` already models: the oldest
    entries are shed, each drop is counted ON THE RECORD (not merely logged), an
    over-long entry is elided with an in-band marker naming what was dropped, and
    the dropped character total is likewise durable — so `len(list) + truncated`
    never plateaus and INV-8 (loss is assertable from the record) holds.
    """

    def _auto_dismissed(self, tmp_path: Path) -> EscalationQueue:
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-3902-1', task_id='3902'))
        queue.resolve(
            'esc-3902-1', 'Auto-dismissed: steward interrupted (attempt cap)',
            dismiss=True, resolved_by='auto-dismissed',
        )
        return queue

    def test_oldest_entries_are_shed_at_the_cap_and_counted(self, tmp_path: Path, caplog):
        """(a)(c) Past the cap the OLDEST go, each drop counted, and it is loud.

        The list is read from DISK after every single call, so an
        over-cap list that existed durably even momentarily — a trim in a
        second write rather than the same one as the append — would be caught.
        """
        queue = self._auto_dismissed(tmp_path)
        overshoot = 3

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            for i in range(_MAX_LATE_RESOLUTIONS + overshoot):
                queue.resolve(
                    'esc-3902-1', f'finding number {i}',
                    resolved_by='claude-task-3902-steward',
                )
                on_disk = queue.get('esc-3902-1')
                assert on_disk is not None
                assert len(on_disk.late_resolutions) <= _MAX_LATE_RESOLUTIONS, (
                    f'an over-cap list existed on disk after call {i}: '
                    f'{len(on_disk.late_resolutions)} > {_MAX_LATE_RESOLUTIONS} — '
                    'the trim must share the append\'s single write'
                )

        record = queue.get('esc-3902-1')
        assert record is not None
        assert len(record.late_resolutions) == _MAX_LATE_RESOLUTIONS
        assert record.late_resolutions_truncated == overshoot, (
            f'every drop must be counted on the record: '
            f'{record.late_resolutions_truncated!r} != {overshoot}'
        )
        # OLDEST-shed: the survivors are the most recent window, and the true
        # total (kept + truncated) never plateaus.
        kept = [e['resolution'] for e in record.late_resolutions]
        assert kept == [
            f'finding number {i}'
            for i in range(overshoot, _MAX_LATE_RESOLUTIONS + overshoot)
        ], f'expected the most-recent window, got {kept}'
        assert len(record.late_resolutions) + record.late_resolutions_truncated == (
            _MAX_LATE_RESOLUTIONS + overshoot
        ), 'the TRUE total must keep climbing past the cap'

        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert any('shed' in m and 'esc-3902-1' in m for m in warnings), (
            f'the shed must be LOUD as well as counted; got: {warnings}'
        )

    def test_over_long_resolution_is_elided_in_band_and_the_loss_is_durable(
        self, tmp_path: Path, caplog,
    ):
        """(b)(c) Elision is MARKED, and the dropped characters land on the record.

        A silently truncated finding is worse than a dropped one: a reader
        cannot tell "this is all of it" from "this is the head of it".
        """
        queue = self._auto_dismissed(tmp_path)
        overshoot = 250
        long_text = 'x' * (_MAX_LATE_RESOLUTION_CHARS + overshoot)

        with caplog.at_level(logging.WARNING, logger='escalation.queue'):
            queue.resolve(
                'esc-3902-1', long_text, resolved_by='claude-task-3902-steward',
            )

        record = queue.get('esc-3902-1')
        assert record is not None
        stored = record.late_resolutions[0]['resolution']
        assert stored != long_text, 'an over-long resolution must be elided'
        assert stored.startswith('x' * _MAX_LATE_RESOLUTION_CHARS), (
            'the HEAD of the finding must be what is kept'
        )
        assert 'elided' in stored, (
            f'elision must be MARKED IN-BAND, not silent: {stored[-120:]!r}'
        )
        # INV-8: the loss is assertable FROM THE RECORD, never log-only.
        assert record.late_resolutions_chars_elided == overshoot, (
            f'dropped characters must be counted on the record: '
            f'{record.late_resolutions_chars_elided!r} != {overshoot}'
        )

        warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        assert any('elid' in m and 'esc-3902-1' in m for m in warnings), (
            f'the elision must be LOUD as well as counted; got: {warnings}'
        )

    def test_chars_elided_accumulates_across_captures(self, tmp_path: Path):
        """(b cont.) The counter is a RUNNING total, not the last call's loss."""
        queue = self._auto_dismissed(tmp_path)
        overshoot = 100

        for i in range(3):
            queue.resolve(
                'esc-3902-1', f'{i}' + 'y' * (_MAX_LATE_RESOLUTION_CHARS + overshoot - 1),
                resolved_by='claude-task-3902-steward',
            )

        record = queue.get('esc-3902-1')
        assert record is not None
        assert record.late_resolutions_chars_elided == 3 * overshoot, (
            f'expected a running total: {record.late_resolutions_chars_elided!r}'
        )


class TestTripFactsPersistence:
    """A pause detector's structured trip facts survive the real queue writer."""

    def test_ewa_rate_trip_round_trips_through_disk(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'queue')
        esc = _make_escalation('esc-orchestrator-1', task_id='orchestrator')
        esc.ewa_rate_trip = {
            'ewa': 73.59,
            'threshold': 24.6,
            'ratio': 82.0,
            'window_secs': 3600.0,
            'dones_in_window': 1,
            'submissions_in_step': 82,
            'dominant_category': {
                'category': 'retry_cap_exhausted',
                'count': 22,
                'total': 29,
                'top_cause': {'cause': 'warm_lane_steal_failed', 'count': 22},
            },
        }

        esc_id = queue.submit(esc)

        stored = queue.get(esc_id)
        assert stored is not None
        assert stored.ewa_rate_trip == esc.ewa_rate_trip


class TestGetPendingByTask:
    """``get_pending_by_task`` groups ONE root listing by task id (task 8073).

    For every task id it must yield exactly what
    ``get_by_task(task_id, status='pending')`` yields over the same files.
    """

    def _seed(self, queue: EscalationQueue) -> None:
        queue.submit(_make_escalation('esc-1-1', task_id='1'))
        queue.submit(_make_escalation('esc-1-2', task_id='1', level=2))
        queue.submit(_make_escalation('esc-2-1', task_id='2'))
        queue.submit(_make_escalation('esc-2-2', task_id='2'))
        queue.resolve('esc-2-2', 'archived, no longer pending')
        resolved_in_root = _make_escalation('esc-3-1', task_id='3', status='resolved')
        (queue.queue_dir / 'esc-3-1.json').write_text(resolved_in_root.to_json())
        (queue.queue_dir / 'esc-4-1.json').write_text('{not json')
        (queue.queue_dir / 'esc-5-1.json.lock').write_text('')
        (queue.queue_dir / 'esc-5.seq').write_text('7')

    def test_each_group_matches_the_per_task_pending_read(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'queue')
        self._seed(queue)

        grouped = queue.get_pending_by_task()

        for task_id in ('1', '2', '3', '4', '5', 'absent'):
            expected = queue.get_by_task(task_id, status='pending')
            assert [e.to_json() for e in grouped.get(task_id, [])] == [
                e.to_json() for e in expected
            ], task_id
        assert set(grouped) == {'1', '2'}

    def test_a_duplicated_id_dedups_within_a_task_but_not_across_tasks(
        self, tmp_path: Path,
    ):
        """``get_by_task``'s ``seen`` set lives for one task's call, so a
        second file carrying the same id counts once for its own task and
        still counts for a different task."""
        queue = EscalationQueue(tmp_path / 'queue')
        queue.submit(_make_escalation('esc-1-1', task_id='1'))
        (queue.queue_dir / 'esc-1-1-copy.json').write_text(
            _make_escalation('esc-1-1', task_id='1').to_json(),
        )
        (queue.queue_dir / 'esc-1-1-elsewhere.json').write_text(
            _make_escalation('esc-1-1', task_id='2').to_json(),
        )

        grouped = queue.get_pending_by_task()

        for task_id in ('1', '2'):
            assert [e.id for e in grouped[task_id]] == [
                e.id for e in queue.get_by_task(task_id, status='pending')
            ] == ['esc-1-1']


class TestLevel2ResolutionClassRequired:
    """A level-2 close must carry a resolution_class (plans/instruments-honesty-prd.md decision 8).

    The refusal raises inside the lock before any write, so the record is
    unchanged on disk and nothing is archived.
    """

    def _submit(self, queue: EscalationQueue, esc_id: str, *, level: int, members=()) -> Escalation:
        esc = _make_escalation(esc_id, task_id=f'task-{esc_id}', level=level)
        esc.members = list(members)
        queue.submit(esc)
        return esc

    def _on_disk(self, queue: EscalationQueue, esc_id: str) -> dict:
        return json.loads((queue.queue_dir / f'{esc_id}.json').read_text())

    def _archived(self, queue: EscalationQueue) -> list[Path]:
        return sorted((queue.queue_dir / 'archive').glob('*/*.json'))

    @pytest.mark.parametrize('dismiss', [False, True], ids=['resolve', 'dismiss'])
    @pytest.mark.parametrize('resolved_by', ['escalation-watcher', 'interactive', None])
    def test_an_unclassified_level_2_close_is_refused_and_changes_nothing(
        self, tmp_path: Path, resolved_by: str | None, dismiss: bool,
    ):
        queue = EscalationQueue(tmp_path / 'esc')
        self._submit(queue, 'esc-2-1', level=2)
        before = self._on_disk(queue, 'esc-2-1')
        outcome: ResolveOutcome = {
            'applied': True, 'prior_status': None, 'prior_resolved_by': None,
            'late_resolution_captured': False, 'resolution_class_corrected': None,
        }

        with pytest.raises(ResolutionClassRequired) as raised:
            queue.resolve(
                'esc-2-1', 'closing it', dismiss=dismiss, resolved_by=resolved_by, outcome=outcome,
            )

        assert raised.value.code == RESOLUTION_CLASS_REQUIRED_CODE == 'resolution_class_required'
        message = str(raised.value)
        assert 'esc-2-1' in message
        assert 'level 2' in message
        assert repr(resolved_by) in message
        assert self._on_disk(queue, 'esc-2-1') == before
        record = queue.get('esc-2-1')
        assert record is not None and record.status == 'pending'
        assert self._archived(queue) == []
        assert outcome['applied'] is False

    def test_a_reaper_sweep_level_2_close_is_not_refused(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        self._submit(queue, 'esc-2-1', level=2)

        closed = queue.resolve(
            'esc-2-1', 'swept', dismiss=True, resolved_by='harness-escalation-revalidation-sweep',
        )

        assert closed is not None and closed.status == 'dismissed'
        assert closed.resolution_class is not None

    @pytest.mark.parametrize('level', [0, 1])
    def test_an_unclassified_level_0_or_1_close_still_closes(self, tmp_path: Path, level: int):
        queue = EscalationQueue(tmp_path / 'esc')
        self._submit(queue, 'esc-2-1', level=level)

        closed = queue.resolve('esc-2-1', 'done', resolved_by='escalation-watcher')

        assert closed is not None and closed.status == 'resolved'
        assert closed.resolution_class is None

    def test_a_human_ruling_on_an_l2_is_stamped_on_the_head_and_each_member(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        self._submit(queue, 'esc-2-2', level=1)
        self._submit(queue, 'esc-2-3', level=1)
        self._submit(queue, 'esc-2-1', level=2, members=['esc-2-2', 'esc-2-3'])

        queue.resolve(
            'esc-2-1', 'Leo ruled', resolved_by='escalation-watcher',
            resolution_class='actionable', ruled_by_human=True,
        )

        head = queue.get('esc-2-1')
        assert head is not None
        assert head.ruled_by_human is True
        assert head.resolution_class is not None
        for member_id in ('esc-2-2', 'esc-2-3'):
            member = queue.get(member_id)
            assert member is not None
            assert member.status == 'resolved'
            assert member.resolved_by == 'l2-cascade:esc-2-1'
            assert member.resolution_class == head.resolution_class
            assert member.ruled_by_human is True

    def test_an_omitted_ruling_flag_stays_none_on_the_head_and_members(self, tmp_path: Path):
        queue = EscalationQueue(tmp_path / 'esc')
        self._submit(queue, 'esc-2-2', level=1)
        self._submit(queue, 'esc-2-1', level=2, members=['esc-2-2'])

        queue.resolve('esc-2-1', 'closed', resolved_by='escalation-watcher', resolution_class='actionable')

        for esc_id in ('esc-2-1', 'esc-2-2'):
            record = queue.get(esc_id)
            assert record is not None
            assert record.ruled_by_human is None

    def test_an_already_dismissed_level_2_resolved_again_unclassified_does_not_raise(
        self, tmp_path: Path,
    ):
        queue = EscalationQueue(tmp_path / 'esc')
        self._submit(queue, 'esc-2-1', level=2)
        queue.resolve('esc-2-1', 'swept', dismiss=True, resolved_by='auto-dismissed')

        again = queue.resolve('esc-2-1', 'a late human close', resolved_by='interactive')

        assert again is not None and again.status == 'dismissed'

    def test_submit_resolved_of_an_unclassified_level_2_is_refused_before_mutation(
        self, tmp_path: Path,
    ):
        queue = EscalationQueue(tmp_path / 'esc')
        esc = _make_escalation('esc-2-1', level=2)
        before = esc.to_dict()

        with pytest.raises(ResolutionClassRequired):
            queue.submit_resolved(esc, 'closed at filing', resolved_by='interactive')

        assert esc.to_dict() == before
        assert queue.get('esc-2-1') is None
