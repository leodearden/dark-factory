"""The already-landed gate's silent-abstain memo, through its public seam."""

import dataclasses
import re

import pytest

from orchestrator.already_landed_abstain_memo import (
    DEFAULT_MAX_ENTRIES,
    MEMOISABLE_REASONS,
    SilentAbstainKey,
    SilentAbstainMemo,
    silent_abstain_key,
)
from orchestrator.already_landed_tick_view import AlreadyLandedTickView
from orchestrator.merge_lane.landing_evidence import (
    EvidenceSource,
    LandingMethod,
    LandingReason,
    LandingVerdict,
)

_TIP = 'a' * 40
_OTHER_TIP = 'e' * 40
_MAIN_1 = '1' * 40
_MAIN_2 = '2' * 40

_SILENT_REJECTS = (
    LandingReason.not_landed,
    LandingReason.no_op_landing,
    LandingReason.degenerate_branch,
    LandingReason.no_attribution,
)


def _key(
    task_id: str = 'T',
    *,
    tip: str = _TIP,
    main: str = _MAIN_1,
    base: str | None = None,
) -> SilentAbstainKey:
    return SilentAbstainKey(
        task_id=task_id, branch_tip_sha=tip, main_sha=main, branch_base_sha=base,
    )


def _verdict(reason: LandingReason | str, **probe_facts: str) -> LandingVerdict:
    accepted = reason == LandingReason.landed
    return LandingVerdict(
        accepted=accepted,
        evidence_sha=_TIP if accepted else None,
        reason=reason,
        probe={'reason': str(reason), **probe_facts},
        method=LandingMethod.patch_id,
    )


_REJECT = _verdict(LandingReason.not_landed)


class TestEmptyMemo:
    def test_a_fresh_memo_holds_no_key(self):
        assert SilentAbstainMemo().holds(_key()) is False

    def test_an_unknown_key_never_holds_and_is_never_remembered(self):
        memo = SilentAbstainMemo()

        memo.remember(None, _REJECT)

        assert memo.holds(None) is False
        assert len(memo) == 0


class TestWhatIsMemoised:
    def test_the_allowlist_is_exactly_the_silent_rejects(self):
        assert frozenset(_SILENT_REJECTS) == MEMOISABLE_REASONS

    @pytest.mark.parametrize('reason', _SILENT_REJECTS)
    def test_a_silent_reject_holds_for_an_equal_key(self, reason: LandingReason):
        memo = SilentAbstainMemo()

        memo.remember(_key(), _verdict(reason))

        assert memo.holds(_key()) is True

    @pytest.mark.parametrize('reason', [
        LandingReason.landed,
        LandingReason.git_error,
        LandingReason.no_citation,
        LandingReason.effect_absent,
        'a_reason_no_vocabulary_has',
    ])
    def test_anything_else_is_never_remembered(self, reason: LandingReason | str):
        memo = SilentAbstainMemo()

        memo.remember(_key(), _verdict(reason))

        assert memo.holds(_key()) is False
        assert len(memo) == 0

    def test_a_no_attribution_from_an_unresolved_merge_base_is_never_remembered(self):
        memo = SilentAbstainMemo()

        memo.remember(_key(), _verdict(
            LandingReason.no_attribution, evidence_source=EvidenceSource.merge_base_unresolved,
        ))

        assert memo.holds(_key()) is False
        assert len(memo) == 0

    def test_a_no_attribution_that_searched_main_is_remembered(self):
        memo = SilentAbstainMemo()

        memo.remember(_key(), _verdict(
            LandingReason.no_attribution, evidence_source=EvidenceSource.no_equivalent_on_main,
        ))

        assert memo.holds(_key()) is True


class TestTheKeyIsComplete:
    @pytest.mark.parametrize('moved', [
        _key(tip=_OTHER_TIP),
        _key(base='b' * 40),
    ], ids=['tip', 'branch_base_sha'])
    def test_a_moved_tip_or_base_misses_and_drops_the_stale_entry(
        self, moved: SilentAbstainKey,
    ):
        memo = SilentAbstainMemo()
        memo.remember(_key(), _REJECT)

        assert memo.holds(moved) is False

        assert len(memo) == 0
        assert memo.holds(_key()) is False

    def test_a_lookup_under_a_moved_main_drops_every_entry(self):
        memo = SilentAbstainMemo()
        memo.remember(_key('A'), _REJECT)
        memo.remember(_key('B'), _REJECT)

        assert memo.holds(_key('A', main=_MAIN_2)) is False

        assert len(memo) == 0
        assert memo.holds(_key('A')) is False
        assert memo.holds(_key('B')) is False

    def test_a_remember_under_a_moved_main_drops_every_older_entry(self):
        memo = SilentAbstainMemo()
        memo.remember(_key('A'), _REJECT)
        memo.remember(_key('B'), _REJECT)

        memo.remember(_key('C', main=_MAIN_2), _REJECT)

        assert len(memo) == 1
        assert memo.holds(_key('C', main=_MAIN_2)) is True
        assert memo.holds(_key('A')) is False
        assert memo.holds(_key('B')) is False


class TestForget:
    def test_forget_drops_only_that_task(self):
        memo = SilentAbstainMemo()
        memo.remember(_key('T'), _REJECT)
        memo.remember(_key('U'), _REJECT)

        memo.forget('T')

        assert memo.holds(_key('T')) is False
        assert memo.holds(_key('U')) is True

    def test_forgetting_an_unknown_task_is_a_no_op(self):
        memo = SilentAbstainMemo()
        memo.remember(_key('T'), _REJECT)

        memo.forget('never-seen')

        assert len(memo) == 1
        assert memo.holds(_key('T')) is True


class TestCap:
    def test_the_oldest_entry_is_evicted_at_the_cap(self):
        memo = SilentAbstainMemo(max_entries=2)
        for task_id in ('A', 'B', 'C'):
            memo.remember(_key(task_id), _REJECT)

        assert len(memo) == 2
        assert memo.holds(_key('A')) is False
        assert memo.holds(_key('B')) is True
        assert memo.holds(_key('C')) is True

    def test_re_remembering_a_held_task_evicts_nothing(self):
        memo = SilentAbstainMemo(max_entries=2)
        memo.remember(_key('A'), _REJECT)
        memo.remember(_key('B'), _REJECT)

        memo.remember(_key('A', tip=_OTHER_TIP), _REJECT)

        assert len(memo) == 2
        assert memo.holds(_key('B')) is True
        assert memo.holds(_key('A', tip=_OTHER_TIP)) is True

    def test_the_default_cap_is_default_max_entries(self):
        memo = SilentAbstainMemo()
        for n in range(DEFAULT_MAX_ENTRIES + 1):
            memo.remember(_key(str(n)), _REJECT)

        assert len(memo) == DEFAULT_MAX_ENTRIES
        assert memo.holds(_key('0')) is False
        assert memo.holds(_key(str(DEFAULT_MAX_ENTRIES))) is True

    @pytest.mark.parametrize('max_entries', [0, -3])
    def test_a_cap_below_one_is_refused_naming_the_value(self, max_entries: int):
        with pytest.raises(ValueError, match=re.escape(str(max_entries))):
            SilentAbstainMemo(max_entries=max_entries)


class TestSilentAbstainKey:
    _VIEW = AlreadyLandedTickView(local_branches=frozenset(), main_sha=_MAIN_1)

    @pytest.mark.parametrize(('tip', 'view'), [
        (None, _VIEW),
        (_TIP, None),
        (_TIP, AlreadyLandedTickView(local_branches=frozenset(), main_sha=None)),
    ], ids=['tip-unknown', 'no-view', 'main-unknown'])
    def test_an_unknown_tip_or_main_builds_no_key(
        self, tip: str | None, view: AlreadyLandedTickView | None,
    ):
        assert silent_abstain_key(
            'T', branch_tip_sha=tip, tick_view=view, metadata={},
        ) is None

    def test_a_known_tip_and_main_build_the_full_key(self):
        key = silent_abstain_key(
            'T', branch_tip_sha=_TIP, tick_view=self._VIEW,
            metadata={'branch_base_sha': 'b' * 40, 'unrelated': 1},
        )

        assert key == _key('T', tip=_TIP, main=_MAIN_1, base='b' * 40)

    def test_an_absent_branch_base_sha_keys_as_none(self):
        key = silent_abstain_key(
            'T', branch_tip_sha=_TIP, tick_view=self._VIEW, metadata={},
        )

        assert key == _key('T', base=None)

    def test_the_key_is_frozen(self):
        pytest.raises(
            dataclasses.FrozenInstanceError, setattr, _key(), 'branch_tip_sha', _OTHER_TIP,
        )
