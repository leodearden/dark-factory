"""Tests for the SEGMENTED fallback verify — task 3338 / esc-3062-2.

The fallback verify config's ``test_command`` is an `&&` chain across every
subproject in the fleet, and ``_run_or_skip_timed`` hands it to a single
``/bin/bash -c``. The `&&` short-circuit is the SHELL's, so an unrelated
earlier subproject's red means a task's OWN assigned-file tests are never
executed at all — and the orchestrator sees exactly one rc, with no way to
tell "skipped" from "passed". That inversion is what esc-3062-2 reports: the
triaging agent's job becomes proving an unrelated red is unrelated, instead of
reading its own result.

``verify._run_segmented`` is the fix. It runs EVERY segment — no short-circuit
— aggregating to one ``(rc, output, timed_out, segments)``, under ONE shared
wall-clock deadline so the total wall-clock contract ``run_verification``
already has is preserved exactly.

``run_one`` is injected rather than importing ``_run_cmd`` directly, so this
module exercises the aggregator with a recording fake and spawns no
subprocesses.
"""

from __future__ import annotations

import pathlib
import re
from typing import Literal

import pytest
from _verify_config_corpus import DF_CONFIG_PATH, load_config_scalar

from orchestrator.defect_tests_config import DefectTestsConfig, DefectTestsMode
from orchestrator.verify_cmd import (
    ChainSegment,
    parse_config_command,
    render,
    split_and_chain_segments,
    with_defect_plugin,
)

pytestmark = pytest.mark.medium

# Loaded from the COMMITTED config rather than hand-copied a third time.
# ``test_verify_config_corpus.TestRootScalarsMatchLiveYaml`` already pins
# this same file against its ``ROOT_TEST_COMMAND`` corpus constant, so
# reading it here keeps the two suites describing one chain instead of two
# copies free to drift apart.
_FLEET_TEST_COMMAND = load_config_scalar(DF_CONFIG_PATH, 'test_command')

_SEGMENT_KEYS = {
    'index',
    'label',
    'cwd',
    'cmd',
    'status',
    'rc',
    'timed_out',
    'duration_secs',
    'skip_reason',
    'scope_launch_refused',
}


def _as_the_test_leg_runs_it(command: str) -> str:
    """*command* as a segment runs it under the default defect mode: with ``-p _df_defect_plugin``."""
    return render(with_defect_plugin(parse_config_command(command)))


def _as_the_cost_report_renders_it(command: str) -> str:
    """*command* re-rendered from its parse, as injecting a cost report's ``--junitxml`` renders it, minus that flag."""
    return render(parse_config_command(command))


def _fleet_segments() -> list[ChainSegment]:
    """The committed fleet chain's runnable segments."""
    segments = split_and_chain_segments(_FLEET_TEST_COMMAND)
    assert segments is not None, 'the committed fleet chain must be segmentable'
    return segments


def _the_fleet_segment(matches: list[ChainSegment], what: str) -> ChainSegment:
    assert len(matches) == 1, f'expected exactly one {what} in the fleet chain, got {matches}'
    return matches[0]


def _cockpit_segment() -> ChainSegment:
    """The presence-guarded cockpit subshell, which writes no junit of its own."""
    return _the_fleet_segment(
        [s for s in _fleet_segments() if s.command.startswith('(') and 'cockpit' in s.command],
        'cockpit subshell',
    )


def _scripts_segment() -> ChainSegment:
    """The `tests/scripts/` clause esc-3062-2 reports never ran."""
    return _the_fleet_segment(
        [s for s in _fleet_segments() if 'tests/scripts/' in s.command], 'tests/scripts/ clause',
    )


def _member_segment(cwd_rel: str) -> ChainSegment:
    return _the_fleet_segment(
        [s for s in _fleet_segments() if s.cwd_rel == cwd_rel], f'segment at cwd {cwd_rel!r}',
    )


def _test_run_entry(runs_capture: list) -> dict:
    """The `test` entry of the runs dict `run_verification` hands downstream.

    Captured off `_persist_attempt_logs`'s argument rather than reconstructed,
    because that list — `[c.to_dict() for c in attempt.checks]` — is exactly
    what `_build_summary_payload` and the review/merge tooling read, so it is
    what the segment facts have to arrive on.

    This seam stops at the ARGUMENT. That the facts also survive the whitelist
    rebuild into the persisted `attempt-N[.<prefix>].summary.json` is pinned
    separately, by reading the written file, in
    `TestSegmentsReachThePersistedSummaryJson`.
    """
    assert runs_capture, 'run_verification recorded no runs dict'
    return next(r for r in runs_capture[-1] if r['label'] == 'test')


class _Clock:
    """A monotonic clock the FAKE ``run_one`` advances, not the test body.

    Advancing on each simulated run (rather than on each ``now()`` read) keeps
    these tests decoupled from how many times the implementation happens to
    read the clock, so a refactor that reads it once more does not have to
    rewrite the assertions.
    """

    def __init__(self, cost_per_segment: float = 0.0) -> None:
        self.t = 0.0
        self.cost_per_segment = cost_per_segment

    def __call__(self) -> float:
        return self.t

    def tick(self) -> None:
        self.t += self.cost_per_segment


class _RecordingRunOne:
    """An async fake for ``run_one`` that records every call and scripts results.

    *results* maps a 0-based segment index to ``(rc, output, timed_out)``;
    anything unlisted is a pass. The recorded call list is what proves segments
    AFTER a red one still ran — the regression esc-3062-2 is about.
    """

    def __init__(self, clock: _Clock, results: dict[int, tuple[int, str, bool]] | None = None):
        self.clock = clock
        self.results = results or {}
        self.calls: list[tuple[str, pathlib.Path, float, str]] = []

    async def __call__(self, cmd: str, cwd, timeout: float, label: str):
        index = len(self.calls)
        self.calls.append((cmd, cwd, timeout, label))
        self.clock.tick()
        return self.results.get(index, (0, f'ok {label}', False))


class TestRunSegmentedRunsEverySegment:
    """The no-short-circuit contract: every segment runs, whatever came before.

    This is the whole product of task 3338. A future "optimisation" that stops
    at the first red is not a speed-up — it is a re-introduction of the exact
    bug, and this class is what catches it.
    """

    @pytest.mark.asyncio
    async def test_all_green_reports_pass_and_runs_each_segment_in_its_own_cwd(self, tmp_path):
        clock = _Clock(cost_per_segment=5.0)
        run_one = _RecordingRunOne(clock)
        segments = _fleet_segments()
        from orchestrator.verify import _run_segmented

        rc, output, timed_out, seg_dicts = await _run_segmented(
            segments,
            run_one=run_one,
            worktree=tmp_path,
            budget_secs=10_000.0,
            now=clock,
        )

        assert rc == 0
        assert timed_out is False
        assert len(seg_dicts) == len(segments)
        assert [d['status'] for d in seg_dicts] == ['passed'] * len(segments)
        assert len(run_one.calls) == len(segments)
        # Each segment ran in the cwd the shell's own `cd` folding would have
        # put it in — that is the whole reason `cd` clauses are folded rather
        # than executed.
        assert [call[1] for call in run_one.calls] == [
            tmp_path / segment.cwd_rel for segment in segments
        ]
        assert [call[0] for call in run_one.calls] == [segment.command for segment in segments]
        assert output != ''

    @pytest.mark.asyncio
    async def test_segment_dicts_carry_the_full_per_segment_shape(self, tmp_path):
        """The facts a triaging agent reads, and that land in the summary JSON."""
        clock = _Clock(cost_per_segment=5.0)
        run_one = _RecordingRunOne(clock, results={2: (1, 'boom', False)})
        segments = _fleet_segments()
        from orchestrator.verify import _run_segmented

        _rc, _output, _timed_out, seg_dicts = await _run_segmented(
            segments,
            run_one=run_one,
            worktree=tmp_path,
            budget_secs=10_000.0,
            now=clock,
        )

        for position, (entry, segment) in enumerate(
            zip(seg_dicts, segments, strict=True), start=1,
        ):
            assert set(entry) == _SEGMENT_KEYS
            assert entry['index'] == position
            assert entry['label'] == segment.label
            assert entry['cwd'] == segment.cwd_rel
            assert entry['cmd'] == segment.command
            assert entry['duration_secs'] == 5.0
        assert seg_dicts[2]['status'] == 'failed'
        assert seg_dicts[2]['rc'] == 1
        assert seg_dicts[2]['timed_out'] is False
        assert seg_dicts[2]['skip_reason'] is None

    @pytest.mark.asyncio
    async def test_a_red_orchestrator_segment_does_not_skip_the_segments_after_it(self, tmp_path):
        """THE regression test for esc-3062-2.

        With one `/bin/bash -c '<chain>'`, a red `orchestrator` clause means
        every later subproject — including the `tests/scripts/` clause a
        task's own assigned files may live in — is never executed, and the
        single rc cannot say so. Here they all run, and that clause carries
        its OWN recorded result.
        """
        segments = _fleet_segments()
        n = len(segments)
        red = segments.index(_member_segment('orchestrator'))
        assert red < segments.index(_scripts_segment())
        clock = _Clock(cost_per_segment=1.0)
        run_one = _RecordingRunOne(clock, results={red: (1, 'orchestrator tests failed', False)})
        from orchestrator.verify import _run_segmented

        rc, _output, timed_out, seg_dicts = await _run_segmented(
            segments,
            run_one=run_one,
            worktree=tmp_path,
            budget_secs=10_000.0,
            now=clock,
        )

        assert len(run_one.calls) == n, 'segments after the red one were skipped'
        assert [call[3] for call in run_one.calls] == [s.label for s in segments]
        # The clause esc-3062-2 is about, with its own verdict rather than
        # silence.
        scripts_clause = next(d for d in seg_dicts if 'tests/scripts/' in d['cmd'])
        assert scripts_clause['status'] == 'passed'
        assert scripts_clause['rc'] == 0
        # ...and the overall verdict is still RED. Running the later segments
        # buys information, never leniency.
        assert rc == 1
        assert timed_out is False
        assert [d['status'] for d in seg_dicts] == (
            ['passed'] * red + ['failed'] + ['passed'] * (n - red - 1)
        )

    @pytest.mark.asyncio
    async def test_multiple_reds_aggregate_to_the_first_nonzero_rc(self, tmp_path):
        """rc is the FIRST non-zero, matching what the `&&` chain would have returned.

        The shell reports the rc of the clause that stopped it; preserving that
        keeps every downstream rc consumer reading the same number as before,
        while the per-segment dicts carry the reds it used to hide.
        """
        clock = _Clock(cost_per_segment=1.0)
        run_one = _RecordingRunOne(
            clock,
            results={1: (3, 'escalation red', False), 4: (2, 'dashboard red', False)},
        )
        segments = _fleet_segments()
        from orchestrator.verify import _run_segmented

        rc, _output, _timed_out, seg_dicts = await _run_segmented(
            segments,
            run_one=run_one,
            worktree=tmp_path,
            budget_secs=10_000.0,
            now=clock,
        )

        assert rc == 3
        assert len(run_one.calls) == len(segments)
        assert seg_dicts[1]['status'] == 'failed'
        assert seg_dicts[1]['rc'] == 3
        assert seg_dicts[4]['status'] == 'failed'
        assert seg_dicts[4]['rc'] == 2
        assert [d['index'] for d in seg_dicts if d['status'] == 'failed'] == [2, 5]

    @pytest.mark.asyncio
    async def test_a_timed_out_segment_is_recorded_and_does_not_stop_the_chain(self, tmp_path):
        """A segment that blew its own timeout is `timed_out`, not `not_run`.

        It RAN and produced no verdict; the distinction matters because
        `not_run` is reserved for segments the shared deadline never reached
        (step-9), which must never be conflated with one that executed.
        """
        clock = _Clock(cost_per_segment=1.0)
        run_one = _RecordingRunOne(clock, results={0: (124, 'timed out', True)})
        segments = _fleet_segments()
        from orchestrator.verify import _run_segmented

        rc, _output, timed_out, seg_dicts = await _run_segmented(
            segments,
            run_one=run_one,
            worktree=tmp_path,
            budget_secs=10_000.0,
            now=clock,
        )

        assert len(run_one.calls) == len(segments)
        assert seg_dicts[0]['status'] == 'timed_out'
        assert seg_dicts[0]['timed_out'] is True
        assert seg_dicts[0]['rc'] == 124
        assert seg_dicts[0]['skip_reason'] is None
        assert timed_out is True
        assert rc == 124


class TestRunSegmentedSharedDeadline:
    """ONE wall-clock deadline across all segments, and the `not_run` encoding.

    ``run_verification`` resolves a SINGLE timeout for the test leg today
    (``_resolve_verify_timeout``), and that total wall-clock contract is
    preserved exactly: each segment gets ``deadline - now()``, not a fresh full
    budget. A per-segment full timeout would silently multiply the worst case
    by the segment count and could wedge the merge queue.

    This path is load-bearing, not theoretical. The committed config's own
    measured table records a measured subset of the chain's suites whose sum is
    the fleet chain floor, dominated by `orchestrator`, whose figure comes from
    task 3353's census — and that floor is a LOWER bound, because the suites in
    UNMEASURED_FLEET_SEGMENTS carry no measurement at all. Under the 3600s
    ceiling in force when task 4902 re-measured, the orchestrator segment alone
    approached that ceiling and one attempt was logged as a false
    infra_timeout, which is why the ceiling was raised. The shared deadline
    stays load-bearing under the raised one: a red segment plus host
    contention can still exhaust it mid-run.

    The figures are deliberately NOT copied into this docstring. They live once,
    in MEASURED_FLEET_SEGMENT_SECS / UNMEASURED_FLEET_SEGMENTS in
    tests/scripts/test_fallback_verify_config.py and ORCHESTRATOR_BUDGET_CENSUS
    in tests/scripts/verify_budget_census_records.py; a number restated here
    would be one more copy to raise in lockstep.

    A segment the deadline never reached is `not_run` with ``rc=None``: the
    UNCONFLATABLE encoding. `rc=0` would read as a pass, which is precisely the
    silent-fail-soft this whole task exists to remove.
    """

    @staticmethod
    async def _exhaust_after_two(tmp_path):
        """A 10s budget at 5s per segment — the first 2 run, every later one does not."""
        clock = _Clock(cost_per_segment=5.0)
        run_one = _RecordingRunOne(clock)
        segments = _fleet_segments()
        from orchestrator.verify import _run_segmented

        rc, output, timed_out, seg_dicts = await _run_segmented(
            segments,
            run_one=run_one,
            worktree=tmp_path,
            budget_secs=10.0,
            now=clock,
        )
        return run_one, rc, output, timed_out, seg_dicts

    @pytest.mark.asyncio
    async def test_no_subprocess_is_spawned_once_the_budget_is_gone(self, tmp_path):
        """The deadline is a real stop, not a label applied after the fact."""
        run_one, _rc, _output, _timed_out, seg_dicts = await self._exhaust_after_two(tmp_path)

        assert len(run_one.calls) == 2
        assert [d['status'] for d in seg_dicts] == (
            ['passed'] * 2 + ['not_run'] * (len(_fleet_segments()) - 2)
        )

    @pytest.mark.asyncio
    async def test_not_run_segments_carry_rc_none_and_a_skip_reason(self, tmp_path):
        """`rc is None`, never 0 — the anti-conflation assertion.

        A reader (human or agent) must be structurally unable to mistake a
        segment that never ran for one that passed.
        """
        _run_one, _rc, _output, _timed_out, seg_dicts = await self._exhaust_after_two(tmp_path)

        for entry in seg_dicts[2:]:
            assert entry['status'] == 'not_run'
            assert entry['rc'] is None
            assert entry['rc'] != 0  # explicit: `not_run` is not a pass
            assert entry['skip_reason']
            assert entry['duration_secs'] == 0.0

    @pytest.mark.asyncio
    async def test_a_green_so_far_run_with_unrun_segments_is_never_green(self, tmp_path):
        """Every segment that ACTUALLY ran passed — and the verdict is still red.

        Reporting 0 here would claim a fleet-wide pass on the strength of two
        subprojects. ``timed_out=True`` additionally keeps the failure
        classified as `infra_timeout` (retryable), exactly as a single-chain
        timeout is today, so run_verification's retry/env-recovery machinery
        needs no change.
        """
        _run_one, rc, _output, timed_out, seg_dicts = await self._exhaust_after_two(tmp_path)

        assert all(d['status'] == 'passed' for d in seg_dicts[:2])
        assert rc != 0
        assert timed_out is True

    @pytest.mark.asyncio
    async def test_each_executed_segment_gets_the_remaining_budget(self, tmp_path):
        """`deadline - now()`, not a fresh `budget_secs` per segment."""
        run_one, _rc, _output, _timed_out, _seg_dicts = await self._exhaust_after_two(tmp_path)

        assert [call[2] for call in run_one.calls] == [10.0, 5.0]

    @pytest.mark.asyncio
    async def test_not_run_output_says_unknown_rather_than_pass(self, tmp_path):
        """The output blob is what a triaging agent reads; it must not imply a pass."""
        _run_one, _rc, output, _timed_out, seg_dicts = await self._exhaust_after_two(tmp_path)

        assert 'NOT RUN' in output
        for entry in seg_dicts[2:]:
            assert entry['label'] in output
        lowered = output.lower()
        assert 'unknown' in lowered
        assert entry['skip_reason'] in output

    @pytest.mark.asyncio
    async def test_a_red_segment_before_the_deadline_still_wins_the_rc(self, tmp_path):
        """A real failure outranks the synthetic not-run rc — AND its flag.

        The cause_hint a triaging agent needs is the genuine red, so a
        budget-exhausted tail must not overwrite it.

        The same now holds for the timeout FLAG, and it has to:
        ``verify_classify.classify_failure``'s guard 2 (``if timed_out: return
        FailureCategory.INFRA_TIMEOUT``) wins over EVERY output pattern, so a
        SYNTHESISED ``timed_out`` relabels a genuine red as a timeout no matter
        what the output says. Downstream that also makes
        ``VerifyAttempt.pure_timeout_failure`` true (the test check has rc!=0
        AND timed_out=True, satisfying its ``all(c.rc == 0 or c.timed_out ...)``
        clause), so the run is re-run ``max_retries`` times at a full budget
        each and routed to infra-hold instead of the debugger.

        That would be a REGRESSION against the pre-change baseline: under the
        `&&` chain the shell short-circuited at the red, so the check finished
        fast with rc=1, timed_out=False and a clean `test_failure`. Nothing is
        hidden by dropping the flag — the unrun tail stays visible via the
        segment dicts (`rc=None`, non-empty `skip_reason`), the NOT RUN output
        blocks and roster lines, and the `| segments not run:` cause_hint
        suffix. Only the CLASSIFICATION moves, and only toward the truth.
        """
        clock = _Clock(cost_per_segment=5.0)
        run_one = _RecordingRunOne(clock, results={1: (7, 'escalation red', False)})
        segments = _fleet_segments()
        from orchestrator.verify import _run_segmented

        rc, _output, timed_out, seg_dicts = await _run_segmented(
            segments,
            run_one=run_one,
            worktree=tmp_path,
            budget_secs=10.0,
            now=clock,
        )

        assert rc == 7
        assert timed_out is False
        assert [d['status'] for d in seg_dicts] == (
            ['passed', 'failed'] + ['not_run'] * (len(segments) - 2)
        )

    @pytest.mark.asyncio
    async def test_a_green_so_far_run_whose_tail_is_unrun_still_reports_timed_out(
        self, tmp_path,
    ):
        """The contrasting half of the rule the test above states.

        Making the synthetic flag conditional must NOT weaken the not-run
        contract — it only stops it firing when a REAL red is already there to
        report. With no red anywhere, a truncated chain is exactly the case the
        synthetic flag exists for: rc!=0 AND timed_out=True, so it classifies
        as `infra_timeout` (retryable) precisely as a single-chain timeout does
        today. Read this and the test above as one rule, not two.
        """
        clock = _Clock(cost_per_segment=5.0)
        run_one = _RecordingRunOne(clock)  # every executed segment passes
        segments = _fleet_segments()
        from orchestrator.verify import _run_segmented

        rc, _output, timed_out, seg_dicts = await _run_segmented(
            segments,
            run_one=run_one,
            worktree=tmp_path,
            budget_secs=10.0,
            now=clock,
        )

        assert [d['status'] for d in seg_dicts] == (
            ['passed'] * 2 + ['not_run'] * (len(segments) - 2)
        )
        assert rc != 0
        assert timed_out is True

    @pytest.mark.asyncio
    async def test_a_red_segment_then_a_deadline_bound_timeout_is_a_test_failure(
        self, tmp_path,
    ):
        """The MID-FLIGHT half of the budget-exhaustion rule, via the real flag.

        `test_a_red_segment_before_the_deadline_still_wins_the_rc` covers the
        boundary-exact case: the budget runs out cleanly BETWEEN two segments,
        so the tail is `not_run` and only the SYNTHETIC flag is in play. That
        is the rarer shape. The common one is mid-flight: a segment is handed
        `remaining = deadline - now()` — never the full budget once anything
        ran before it — straddles the deadline and comes back
        `timed_out=True`. That sets `any_timed_out`, which used to be
        UNCONDITIONAL, so the same `infra_timeout` relabelling the sibling test
        forbids came back through the other door.

        With a genuine red already recorded, the run must still classify as
        `test_failure`: under the old `&&` chain the shell short-circuited at
        the red and the later segment never ran at all, so nothing it reports
        may upgrade the category. Reporting `infra_timeout` here would re-run
        the whole fleet `max_retries` times at a full budget each
        (`VerifyAttempt.pure_timeout_failure`) and route it to infra-hold
        instead of the debugger.
        """
        clock = _Clock(cost_per_segment=2.0)
        run_one = _RecordingRunOne(
            clock,
            results={
                1: (7, _PYTEST_RED, False),          # genuine red, segment 2
                3: (124, 'timed out', True),         # straddles the deadline
            },
        )
        segments = _fleet_segments()
        from orchestrator.verify import _run_segmented
        from orchestrator.verify_categories import FailureCategory
        from orchestrator.verify_classify import classify_failure
        from orchestrator.verify_cmd import ToolKind

        rc, output, timed_out, seg_dicts = await _run_segmented(
            segments,
            run_one=run_one,
            worktree=tmp_path,
            budget_secs=10_000.0,
            now=clock,
        )

        # The timeout is still recorded as a FACT on its own segment — only the
        # aggregate flag is withheld. Nothing is hidden, only reclassified.
        assert seg_dicts[3]['status'] == 'timed_out'
        assert seg_dicts[3]['timed_out'] is True
        assert rc == 7
        assert timed_out is False
        assert classify_failure(
            ToolKind.PYTEST, rc, output, timed_out,
        ) is FailureCategory.TEST_FAILURE

    @pytest.mark.asyncio
    async def test_a_lone_hang_with_no_earlier_red_is_still_an_infra_timeout(
        self, tmp_path,
    ):
        """The contrasting half: withholding the flag must not swallow a hang.

        With nothing red before it, a segment that blows its wall clock is the
        genuine article — the `&&` chain would have reached it and reported
        exactly this — so the flag stays unconditional there and the category
        stays `infra_timeout` (retryable). Read this and the test above as one
        rule: a timeout counts iff the shell would have gotten that far.
        """
        clock = _Clock(cost_per_segment=2.0)
        run_one = _RecordingRunOne(clock, results={2: (124, 'timed out', True)})
        segments = _fleet_segments()
        from orchestrator.verify import _run_segmented
        from orchestrator.verify_categories import FailureCategory
        from orchestrator.verify_classify import classify_failure
        from orchestrator.verify_cmd import ToolKind

        rc, output, timed_out, _seg_dicts = await _run_segmented(
            segments,
            run_one=run_one,
            worktree=tmp_path,
            budget_secs=10_000.0,
            now=clock,
        )

        assert rc == 124
        assert timed_out is True
        assert classify_failure(
            ToolKind.PYTEST, rc, output, timed_out,
        ) is FailureCategory.INFRA_TIMEOUT


_PYTEST_RED = (
    'collected 412 items\n'
    '.......F\n'
    'FAILED tests/test_scheduler.py::test_claims_are_exclusive - AssertionError\n'
    '===== 1 failed, 411 passed in 88.20s ====='
)


class TestRunSegmentedRoster:
    """The roster block: index/label/status for every segment, at the TOP.

    This is what turns the triaging agent's job from "prove this unrelated red
    is unrelated" into "read your own segment's line" — the human-time cost
    esc-3062-2 is actually about. It leads the output so a reader hits it
    first rather than after scrolling six subprojects of pytest chatter.

    But ``_summarize_checks`` derives cause_hint and category by
    PATTERN-SCANNING that same output, so a roster carrying tokens like
    `FAILED` or `error:` would shadow the genuine failure line. The `#` prefix
    plus a neutral status vocabulary keeps it inert to those scanners, and
    that is pinned here rather than assumed.
    """

    @staticmethod
    async def _mixed_run(tmp_path, red_output: str = 'segment blew up'):
        """One red, one not_run, the rest passed — all three statuses present."""
        clock = _Clock(cost_per_segment=5.0)
        run_one = _RecordingRunOne(clock, results={2: (1, red_output, False)})
        segments = _fleet_segments()
        from orchestrator.verify import _run_segmented

        # At 5s per segment, a budget one segment short of the whole chain is
        # exhausted exactly as the last segment is reached, leaving it unrun.
        return await _run_segmented(
            segments,
            run_one=run_one,
            worktree=tmp_path,
            budget_secs=5.0 * (len(segments) - 1),
            now=clock,
        )

    @pytest.mark.asyncio
    async def test_output_starts_with_a_hash_prefixed_roster_of_every_segment(self, tmp_path):
        _rc, output, _timed_out, seg_dicts = await self._mixed_run(tmp_path)

        lines = output.splitlines()
        n = len(_fleet_segments())
        roster = [line for line in lines[: len(seg_dicts)]]
        assert len(roster) == len(seg_dicts) == n
        for line in roster:
            assert line.startswith('#'), f'roster line is not `#`-prefixed: {line!r}'
        for entry, line in zip(seg_dicts, roster, strict=True):
            assert f'{entry["index"]}/{n}' in line
            assert entry['label'] in line
        # The roster leads; per-segment output blocks come after it.
        assert lines[len(seg_dicts)].startswith('=====') or lines[len(seg_dicts)] == ''

    @pytest.mark.asyncio
    async def test_roster_shows_all_three_statuses_distinctly(self, tmp_path):
        _rc, output, _timed_out, seg_dicts = await self._mixed_run(tmp_path)

        n = len(_fleet_segments())
        assert [d['status'] for d in seg_dicts] == (
            ['passed'] * 2 + ['failed'] + ['passed'] * (n - 4) + ['not_run']
        )
        roster = output.splitlines()[:n]
        assert 'NOT RUN' in roster[-1]
        # A reader must be able to tell the red from the greens and from the
        # one that never ran, without decoding rc numbers.
        assert roster[2] != roster[0]
        assert roster[-1] != roster[2]
        assert len({roster[0], roster[2], roster[-1]}) == 3

    @pytest.mark.asyncio
    async def test_roster_is_inert_to_the_cause_hint_and_category_scanners(self, tmp_path):
        """The SAME output with and without the roster must classify identically.

        If the roster could move either answer, it would be shadowing the
        genuine failing segment — turning a reporting improvement into a
        diagnosis regression.
        """
        _rc, output, _timed_out, seg_dicts = await self._mixed_run(tmp_path, _PYTEST_RED)
        from orchestrator.verify import _summarize_checks

        roster_lines = len(seg_dicts)
        without_roster = '\n'.join(output.splitlines()[roster_lines:])
        assert without_roster != output

        def _classify(test_out: str):
            passed, category, cause_hint, _summary, _leg_categories = _summarize_checks(
                1, test_out, False, 'uv run pytest tests/',
                0, '', False, 'uv run ruff check src/',
                0, '', False, 'npx pyright',
            )
            return passed, category, cause_hint

        assert _classify(output) == _classify(without_roster)

    @pytest.mark.asyncio
    async def test_the_real_pytest_failure_line_surfaces_not_a_roster_line(self, tmp_path):
        """The hint is the red segment's own output, not the report about it."""
        _rc, output, _timed_out, _seg_dicts = await self._mixed_run(tmp_path, _PYTEST_RED)
        from orchestrator.verify import _summarize_checks

        _passed, _category, cause_hint, _summary, _leg_categories = _summarize_checks(
            1, output, False, 'uv run pytest tests/',
            0, '', False, 'uv run ruff check src/',
            0, '', False, 'npx pyright',
        )

        assert cause_hint == (
            'FAILED tests/test_scheduler.py::test_claims_are_exclusive - AssertionError'
        )
        assert not cause_hint.startswith('#')


class TestRunVerificationSegmentChainedTestWiring:
    """`run_verification`'s opt-in flag — default OFF, byte-identical to today.

    Making run_verification segment any chain it is handed would silently
    change the global tail, the cargo-scoped path,
    `merge_queue._run_unscoped_typechecks` and every module_configs run — a
    wide, unrequested change in a function dozens of tests stub. The reported
    defect is the FALLBACK path, so the flag defaults False and only that call
    site passes True (step-14 / test_verify.py).
    """

    @staticmethod
    def _fallback_config(test_command: str):
        from orchestrator.config import ModuleConfig

        return ModuleConfig(
            prefix='__fallback__',
            test_command=test_command,
            lint_command='uv run ruff check src/',
            type_check_command='npx pyright',
        )

    @staticmethod
    async def _run(
        tmp_path,
        test_command: str,
        *,
        config_overrides: dict | None = None,
        run_cmd_result=None,
        **kwargs,
    ):
        """Drive run_verification with _run_cmd stubbed; return (result, calls).

        *config_overrides* is merged over this harness's inline
        ``OrchestratorConfig`` construction, overrides winning. The default
        ``None`` leaves the constructed config — and therefore every existing
        caller — byte-identical; it exists because the admission-gated knobs
        (``verify_admission_enabled``, ``verify_admission_pytest_n``,
        ``verify_admission_slots_dir``) are otherwise unreachable through this
        driver, which hardcodes admission OFF. Task 3478's per-segment ``-n``
        tests need admission ON with a numeric cap.

        *run_cmd_result* is a ``(cmd) -> (rc, output, timed_out)`` callable
        deciding what the stub returns for each spawn. The default ``None``
        keeps the unconditional green ``(0, 'ok', False)`` every existing
        caller relies on; it exists because run_verification's RECOVERY paths
        (the env-transient serial retry, task 3478's round-trip pin) are only
        reachable from a first pass that actually goes red with recognisable
        output, which an always-green stub can never produce.
        """
        from unittest.mock import patch

        from orchestrator.config import OrchestratorConfig
        from orchestrator.verify import run_verification

        (tmp_path / '.task').mkdir(parents=True, exist_ok=True)
        calls: list[dict] = []

        async def fake_run_cmd(cmd, cwd, timeout, env=None, log_path=None, **_kw):
            calls.append({
                'cmd': cmd,
                'cwd': cwd,
                'timeout': timeout,
                'log_path': log_path,
                'defect_plugin': _kw.get('defect_plugin', False),
            })
            if run_cmd_result is None:
                return 0, 'ok', False
            return run_cmd_result(cmd)

        config_kwargs: dict = {'project_root': tmp_path, 'verify_admission_enabled': False}
        config_kwargs.update(config_overrides or {})
        config = OrchestratorConfig(**config_kwargs)
        runs_capture: list = []

        def spy_persist(*args, **kwargs):
            for candidate in (*args, *kwargs.values()):
                if isinstance(candidate, list) and candidate and isinstance(candidate[0], dict):
                    runs_capture.append(candidate)
            return []

        with patch('orchestrator.verify._run_cmd', side_effect=fake_run_cmd), \
             patch('orchestrator.verify._persist_attempt_logs', side_effect=spy_persist):
            result = await run_verification(
                tmp_path,
                config,
                TestRunVerificationSegmentChainedTestWiring._fallback_config(test_command),
                attempt_id=1,
                # task_id is load-bearing, not decoration: run_verification
                # persists the runs dict only when attempt_id AND task_id are
                # both set (the task path's `elif attempt_id is not None and
                # task_id is not None`), so omitting it leaves `spy_persist`
                # never called and the capture seam silently empty — on a
                # green run as much as a red one.
                task_id='3338',
                max_retries=0,
                **kwargs,
            )
        return result, calls, runs_capture

    @pytest.mark.asyncio
    async def test_default_off_issues_exactly_one_run_cmd_for_the_whole_chain(self, tmp_path):
        """Every non-fallback caller keeps today's behaviour, byte for byte."""
        result, calls, _runs = await self._run(tmp_path, _FLEET_TEST_COMMAND)

        test_calls = [c for c in calls if 'pytest' in c['cmd']]
        assert len(test_calls) == 1
        assert test_calls[0]['cmd'] == _FLEET_TEST_COMMAND
        assert result.passed is True

    @pytest.mark.asyncio
    async def test_flag_on_issues_one_run_cmd_per_segment_in_its_own_cwd(self, tmp_path):
        _result, calls, _runs = await self._run(
            tmp_path, _FLEET_TEST_COMMAND, segment_chained_test=True,
        )
        segments = _fleet_segments()

        test_calls = [c for c in calls if 'pytest' in c['cmd']]
        assert len(test_calls) == len(segments)
        assert [_without_cost_report(c['cmd']) for c in test_calls] == [
            _as_the_test_leg_runs_it(s.command) for s in segments
        ]
        assert [c['cwd'] for c in test_calls] == [tmp_path / s.cwd_rel for s in segments]

    @pytest.mark.asyncio
    async def test_every_segment_but_the_cockpit_subshell_carries_the_plugin_and_its_path(
        self, tmp_path,
    ):
        """Both halves of the injection, per segment: the `-p` pair and the PYTHONPATH merge.

        The presence-guarded cockpit subshell is not structured pytest, so it
        is left byte-identical and gets no PYTHONPATH merge either.
        """
        _result, calls, _runs = await self._run(
            tmp_path, _FLEET_TEST_COMMAND, segment_chained_test=True,
        )
        cockpit = _cockpit_segment().command
        test_calls = [c for c in calls if 'pytest' in c['cmd']]
        expected = [s.command != cockpit for s in _fleet_segments()]

        assert [' -p _df_defect_plugin ' in c['cmd'] for c in test_calls] == expected
        assert [c['defect_plugin'] for c in test_calls] == expected
        assert cockpit in [c['cmd'] for c in test_calls]

    @pytest.mark.asyncio
    async def test_check_run_keeps_the_original_chain_as_cmd_and_carries_segments(self, tmp_path):
        """Persisted-log compatibility: CheckRun.cmd is still the WHOLE chain.

        It feeds _persist_attempt_logs/_build_summary_payload/_summarize_checks,
        so preserving it keeps every persisted artifact and every failure
        classification identical. The per-segment facts ride alongside it on
        the new `segments` field instead of replacing it.
        """
        result, _calls, runs = await self._run(
            tmp_path, _FLEET_TEST_COMMAND, segment_chained_test=True,
        )

        assert result.passed is True
        test_run = _test_run_entry(runs)
        assert test_run['cmd'] == _FLEET_TEST_COMMAND
        assert test_run['segments'] is not None
        n = len(_fleet_segments())
        assert len(test_run['segments']) == n
        assert [s['status'] for s in test_run['segments']] == ['passed'] * n

    @pytest.mark.asyncio
    async def test_each_segment_streams_to_its_own_log_path(self, tmp_path):
        """Several segments share cwd `.`, so index-suffixed labels are load-bearing."""
        _result, calls, _runs = await self._run(
            tmp_path, _FLEET_TEST_COMMAND, segment_chained_test=True,
        )
        n = len(_fleet_segments())

        test_paths = [c['log_path'] for c in calls if 'pytest' in c['cmd']]
        assert len(test_paths) == n
        assert all(p is not None for p in test_paths)
        assert len(set(test_paths)) == n
        for path, segment in zip(test_paths, _fleet_segments(), strict=True):
            assert path.name == f'attempt-1.__fallback__.test.{segment.label}.log'

    @pytest.mark.asyncio
    async def test_a_refused_chain_falls_back_to_one_unsegmented_run(self, tmp_path):
        """REFUSE => byte-identical to today, with `segments is None` saying so."""
        opaque = 'uv run pytest tests/ --timeout=300 || true'
        result, calls, runs = await self._run(tmp_path, opaque, segment_chained_test=True)

        test_calls = [c for c in calls if 'pytest' in c['cmd']]
        assert len(test_calls) == 1
        assert test_calls[0]['cmd'] == opaque
        assert result.passed is True
        assert _test_run_entry(runs)['segments'] is None

    @pytest.mark.asyncio
    async def test_lint_and_type_legs_are_untouched_by_the_flag(self, tmp_path):
        """Only the test leg is wired; the others stay one call each."""
        _result, calls, _runs = await self._run(
            tmp_path, _FLEET_TEST_COMMAND, segment_chained_test=True,
        )

        assert len([c for c in calls if 'ruff check' in c['cmd']]) == 1
        assert len([c for c in calls if 'pyright' in c['cmd']]) == 1


class TestSegmentsAreDashNCapped:
    """An operator's configured `-n` cap must reach each SEGMENT (task 3478).

    Task 2394 T6's `-n` gate is ``admission and role in {'task','background'}
    and verify_admission_pytest_n not in {'', 'auto'}`` — and those roles are
    EXACTLY the segmented-path roles, since ``run_scoped_verification`` opts
    in with ``segment_chained_test=role != 'merge'``. So unlike junitxml (see
    TestPerSegmentJunitIsDeliberatelyUnwired) the cap is not structurally
    excluded here; it is live and silently DROPPED, because the rewrite lands
    on `cmd` while the segmented branch builds its segments from `config_cmd`.

    Task 3338's comment framed wiring this as a risk — "a per-segment `-n`
    would silently change verify parallelism". That inverts on inspection:
    ``_run_segmented`` runs segments SEQUENTIALLY, so a per-segment `-n N`
    caps N workers at any instant, which is exactly what `-n N` means for a
    single pytest command — not N times the parallelism. Silently discarding
    a cap the operator configured is the degradation; honouring it is the fix.

    ``verify_admission_pytest_n`` still SHIPS as 'auto', which
    ``apply_pytest_numprocesses`` already no-ops, so the blast radius at the
    DEFAULT remains zero and the last two tests pin that — a future change
    cannot start rewriting commands at the default.

    SUPERSEDED (task 4456, 2026-08-19): this block used to add "and the
    committed YAML does not override it". That is no longer true — this repo's
    dark-factory-orchestrator.yaml now sets ``verify_admission_pytest_n: "8"``
    as an interim operator cap pending task 3589. THIS MODULE is unaffected
    regardless, for two reasons that do not depend on the deployed value: its
    shared driver hardcodes ``verify_admission_enabled: False``, and its capped
    tests pass ``verify_admission_pytest_n`` explicitly via
    ``_CAPPED_OVERRIDES``. dark_factory is now itself "a project that
    deliberately set a numeric cap", which is the case this class exists to
    cover.
    """

    _CAPPED_OVERRIDES = {
        'verify_admission_enabled': True,
        'verify_admission_pytest_n': '4',
    }

    @staticmethod
    async def _run_capped(tmp_path, *, role: str = 'task', **overrides):
        """Drive the shared harness with admission really ON and a numeric cap.

        ``verify_admission_slots_dir`` goes under tmp_path so these tests do
        not contend on the shared ``/tmp/df-verify-slots-<uid>`` directory
        across xdist workers, matching what
        test_verify_admission_pytest_n.py::TestPytestNWiring already does.

        *role* is a real parameter, not a constant, because the cap's gate is
        ``role in {'task', 'background'}`` and BOTH are segmented-path roles
        (``run_scoped_verification`` opts in as ``segment_chained_test=role !=
        'merge'``). Exercising only 'task' would leave half the gate's live
        surface unpinned.
        """
        config_overrides = {
            **TestSegmentsAreDashNCapped._CAPPED_OVERRIDES,
            'verify_admission_slots_dir': str(tmp_path / 'slots'),
            **overrides,
        }
        return await TestRunVerificationSegmentChainedTestWiring._run(
            tmp_path,
            _FLEET_TEST_COMMAND,
            config_overrides=config_overrides,
            segment_chained_test=True,
            role=role,
        )

    @staticmethod
    def _unwrap_nice(cmd: str) -> str:
        """Strip the per-segment admission nice wrap, returning the real command.

        With admission genuinely ON (these tests carry
        ``real_verify_admission``), ``_run_one_segment`` wraps each segment as
        ``nice -n 15 ionice -c2 -n7 /bin/bash -c <shlex.quote(segment)>``
        (task 2390 T2). That wrap is pre-existing and orthogonal to the `-n`
        cap, but it hides the command inside a quoted argument — so a
        substring assertion would still pass on a mis-rewritten segment, and
        a ``bash -n`` check would pass on ANY inner text at all. Unwrapping
        first is what keeps those assertions about the command that actually
        runs.
        """
        import shlex

        tokens = shlex.split(cmd)
        if len(tokens) >= 3 and tokens[-3].endswith('bash') and tokens[-2] == '-c':
            return tokens[-1]
        return cmd

    @classmethod
    def _segment_cmds(cls, calls: list) -> list[str]:
        return [cls._unwrap_nice(_without_cost_report(c['cmd'])) for c in calls if 'pytest' in c['cmd']]

    @pytest.mark.real_verify_admission
    @pytest.mark.parametrize('role', ['task', 'background'])
    @pytest.mark.asyncio
    async def test_every_structured_segment_carries_the_cap(self, tmp_path, role):
        """Both gated roles, because both reach the segmented path.

        'background' is in the cap's ``role in {'task','background'}`` gate
        and is a segmented-path role exactly as 'task' is; pinning only
        'task' would let a future narrowing of the gate to one role pass
        unnoticed.
        """
        _result, calls, _runs = await self._run_capped(tmp_path, role=role)

        cmds = self._segment_cmds(calls)
        assert len(cmds) == len(_fleet_segments())
        for cmd in cmds:
            assert '-n 4' in cmd, f'segment was not -n capped under role={role}: {cmd}'

    @pytest.mark.real_verify_admission
    @pytest.mark.asyncio
    async def test_the_cockpit_subshell_is_capped_inside_its_parens(self, tmp_path):
        """The mixed-chain segment degrades CORRECTLY, not merely gracefully.

        This clause — ``( [ -d cockpit ] || exit 0; cd cockpit && uv run
        pytest tests/ --timeout=300 )`` — parses PYTEST raw-retained, NOT
        opaque, so it does get rewritten. Task 3478 step-0b is what makes
        that safe: the raw rewrite used to append after the closing paren,
        producing a command bash refuses to parse. Assert the flag lands
        INSIDE the subshell and the result is still valid bash.
        """
        import subprocess

        _result, calls, _runs = await self._run_capped(tmp_path)

        cockpit = next(c for c in self._segment_cmds(calls) if 'cockpit' in c)
        assert cockpit.rstrip().endswith(')'), f'subshell must close last: {cockpit}'
        assert '-n 4' in cockpit
        syntax = subprocess.run(
            ['bash', '-n', '-c', cockpit], capture_output=True, text=True, check=False,
        )
        assert syntax.returncode == 0, f'segment is not valid bash:\n{cockpit}\n{syntax.stderr}'

    @pytest.mark.real_verify_admission
    @pytest.mark.asyncio
    async def test_the_3338_segmentation_contract_is_untouched(self, tmp_path):
        """Capping must not disturb segment count, order or per-segment cwd."""
        _result, calls, _runs = await self._run_capped(tmp_path)
        segments = _fleet_segments()

        test_calls = [c for c in calls if 'pytest' in c['cmd']]
        assert len(test_calls) == len(segments)
        assert [c['cwd'] for c in test_calls] == [tmp_path / s.cwd_rel for s in segments]
        assert len({c['log_path'] for c in test_calls}) == len(segments)

    @pytest.mark.real_verify_admission
    @pytest.mark.asyncio
    async def test_check_run_cmd_is_still_the_unrewritten_chain(self, tmp_path):
        """CheckRun.cmd stays the operator's configured chain, uncapped.

        Same treatment the nice prefix and cpu-governance already get: an
        execution detail layered onto the segment, not the persisted config
        command that feeds _persist_attempt_logs/_build_summary_payload/
        _summarize_checks.
        """
        _result, _calls, runs = await self._run_capped(tmp_path)

        assert _test_run_entry(runs)['cmd'] == _FLEET_TEST_COMMAND

    @pytest.mark.real_verify_admission
    @pytest.mark.asyncio
    async def test_the_shipped_auto_default_rewrites_nothing(self, tmp_path):
        """Blast-radius guard: this repo's live value must add no flag to any segment."""
        _result, calls, _runs = await self._run_capped(
            tmp_path, verify_admission_pytest_n='auto',
            defect_tests=DefectTestsConfig(mode=DefectTestsMode.OFF),
        )

        assert self._segment_cmds(calls) == [_as_the_cost_report_renders_it(s.command) for s in _fleet_segments()]

    @pytest.mark.real_verify_admission
    @pytest.mark.asyncio
    async def test_admission_disabled_rewrites_nothing(self, tmp_path):
        """The other half of the gate: no admission, no cap, even with '4'.

        Carries the marker like its siblings so the gate is driven by the
        CONFIG value under test, not by conftest's autouse neutraliser —
        which would force admission off and make the assertion vacuous.
        """
        _result, calls, _runs = await self._run_capped(
            tmp_path, verify_admission_enabled=False,
            defect_tests=DefectTestsConfig(mode=DefectTestsMode.OFF),
        )

        assert self._segment_cmds(calls) == [_as_the_cost_report_renders_it(s.command) for s in _fleet_segments()]


class TestTheSerialRecoveryRoundTripStaysUncapped:
    """`-p no:xdist` must survive serial -> segment -> cap (task 3478).

    Task 3478 made the per-segment `-n` cap reachable, and that newly composes
    it with a path no earlier test covers: on an ENV_TRANSIENT red,
    `run_verification` re-enters `_run_or_skip_timed` with
    ``_serial_pytest_str(attempt.test.cmd, invocation_dir=worktree)``, and on a task/background-role
    verify THAT chain is segmented too — so every recovery segment is now
    handed to the cap.

    ``apply_pytest_numprocesses`` guards this with ``_is_serial_forced``, but
    the guard is only as good as ``no:xdist`` surviving the round trip. If
    segmentation or the detection ever changed shape, each recovery segment
    would gain ``-n <n>`` on an xdist-DISABLED pytest and die with ``pytest:
    error: unrecognized arguments: -n`` — which is itself an
    ``_ENV_TRANSIENT_PATTERNS`` match. The safety net would not merely stop
    working: it would fail as a guaranteed red wearing the mask of the very
    transient it exists to recover from, and the merge lane would read that
    back as an infra hold. That self-reinforcing misattribution is why this
    composition gets its own pin rather than riding on the unit-level
    ``_is_serial_forced`` test.

    The composition is CORRECT today (all recovery segments no-op). This class
    is a regression pin, not a bug report.
    """

    # The task-2045 grounded form of the vanished-xdist transient. Matched by
    # `_ENV_TRANSIENT_PATTERNS`, so a first pass emitting it classifies
    # ENV_TRANSIENT and arms the serial retry — which is the only way to reach
    # the round trip under test.
    _XDIST_VANISHED = "ModuleNotFoundError: No module named 'xdist'"

    @classmethod
    async def _run_recovering(cls, tmp_path, *, role: str = 'task'):
        """Drive the REAL env-transient recovery, capped, segmented.

        The stub reds every pytest spawn that still has xdist enabled and
        greens the ones that do not, so the first (capped) pass fails
        ENV_TRANSIENT and the serial retry passes — exercising
        run_verification's own recovery wiring rather than hand-feeding
        `_run_or_skip_timed` a pre-serialised chain.
        """
        def result_for(cmd: str):
            if 'pytest' not in cmd:
                return 0, 'ok', False
            if 'no:xdist' in cmd:
                return 0, 'ok', False
            return 4, cls._XDIST_VANISHED, False

        return await TestRunVerificationSegmentChainedTestWiring._run(
            tmp_path,
            _FLEET_TEST_COMMAND,
            config_overrides={
                **TestSegmentsAreDashNCapped._CAPPED_OVERRIDES,
                'verify_admission_slots_dir': str(tmp_path / 'slots'),
            },
            run_cmd_result=result_for,
            segment_chained_test=True,
            role=role,
        )

    @staticmethod
    def _recovery_chain_segments(worktree) -> list[str]:
        """What the recovery pass's segments must be, derived not hardcoded.

        Computed as ``split_and_chain_segments(_serial_pytest_str(chain, invocation_dir=worktree))``,
        each segment then given the default defect mode's plugin pair by
        ``_as_the_test_leg_runs_it`` — the transforms production composes — so if `serial_pytest`'s
        emitted form ever changes, this expectation follows it and the test
        keeps asserting "the cap added nothing" rather than freezing one
        rendering of the recovery chain.
        """
        from orchestrator.verify import _serial_pytest_str

        serial = _serial_pytest_str(_FLEET_TEST_COMMAND, invocation_dir=worktree)
        # `_serial_pytest_str` is typed `str | None -> str | None` because it
        # returns its argument unchanged on a None/non-parsing command; the
        # None arm is unreachable for a str argument, so narrow it explicitly
        # rather than leaving `split_and_chain_segments(str)` a type error.
        assert serial is not None, 'serialising a str command must return a str'
        assert serial != _FLEET_TEST_COMMAND, 'the fleet chain must actually serialise'
        segments = split_and_chain_segments(serial)
        assert segments is not None, 'the serialised chain must still be segmentable'
        return [_as_the_test_leg_runs_it(s.command) for s in segments]

    @pytest.mark.real_verify_admission
    @pytest.mark.asyncio
    async def test_recovery_segments_are_byte_identical_to_the_uncapped_serial_chain(
        self, tmp_path,
    ):
        """The strong form: the cap contributes NOTHING to the recovery pass.

        Asserting equality against the independently-composed serial chain
        catches every spelling a leaked cap could take (`-n 4`, `-n4`,
        `--numprocesses 4`) — and equally catches a reformatting no-op, where
        a from-scratch render of an untouched parse comes back merely
        argv-equivalent instead of byte-identical.
        """
        n_segments = len(_fleet_segments())
        result, calls, _runs = await self._run_recovering(tmp_path)

        cmds = TestSegmentsAreDashNCapped._segment_cmds(calls)
        assert len(cmds) == 2 * n_segments, (
            f'expected one capped pass then one recovery pass, got {len(cmds)} spawns'
        )
        assert cmds[n_segments:] == self._recovery_chain_segments(tmp_path)
        assert result.passed is True, 'the serial recovery must actually recover'

    @pytest.mark.real_verify_admission
    @pytest.mark.asyncio
    async def test_the_first_pass_is_capped_so_the_round_trip_is_not_vacuous(self, tmp_path):
        """Guards the test above from going green for the wrong reason.

        If the cap ever stopped applying at all, the recovery assertions would
        still pass while saying nothing. Pin the near half of the round trip:
        the pre-recovery segments DO carry the cap, so the recovery segments'
        lack of it is the `_is_serial_forced` guard working, not the feature
        being dead.
        """
        n_segments = len(_fleet_segments())
        _result, calls, _runs = await self._run_recovering(tmp_path)

        first_pass = TestSegmentsAreDashNCapped._segment_cmds(calls)[:n_segments]
        assert len(first_pass) == n_segments
        for cmd in first_pass:
            assert '-n 4' in cmd, f'first-pass segment was not -n capped: {cmd}'

    @pytest.mark.real_verify_admission
    @pytest.mark.parametrize('role', ['task', 'background'])
    @pytest.mark.asyncio
    async def test_no_recovery_segment_loses_no_xdist_or_gains_a_worker_flag(
        self, tmp_path, role,
    ):
        """The two halves of the guard, stated directly and per gated role.

        Equality above proves it globally; this says WHICH property has to
        hold, so a failure reads as "the serial marker vanished" or "a worker
        flag leaked" rather than as an opaque list diff. Both cap-gated roles
        run it because both reach the segmented path.
        """
        import shlex

        n_segments = len(_fleet_segments())
        _result, calls, _runs = await self._run_recovering(tmp_path, role=role)

        for cmd in TestSegmentsAreDashNCapped._segment_cmds(calls)[n_segments:]:
            assert 'no:xdist' in cmd, f'recovery segment lost its serial marker: {cmd}'
            tokens = shlex.split(cmd)
            assert '-n' not in tokens, f'recovery segment gained an xdist worker flag: {cmd}'
            assert '--numprocesses' not in tokens, (
                f'recovery segment gained an xdist worker flag: {cmd}'
            )


class TestPerSegmentJunitIsDeliberatelyUnwired:
    """Per-segment ATTRIBUTION junit stays unwired, and says so out loud (task 3478).

    Task 3338 left the junitxml branch on the segmented path as a recorded
    follow-up. For the junit that ATTRIBUTES failures, reading the two gates
    rather than the comment shows it is not a deferred feature but
    STRUCTURALLY UNREACHABLE code:

    - an attributing report exists only when ``role == 'merge'`` and breadth
      is 'full' (verify.py's ``_prepare_junit_report_path`` call site);
    - segmentation is opted into by exactly one call site,
      ``run_scoped_verification``'s fallback, as
      ``segment_chained_test=role != 'merge'``.

    The stated motivation for it, node-id attribution for the triaging
    agent, is already served here by ``_extract_failing_test_ids``, the
    stdout-regex counterpart, over ``_run_segmented``'s aggregate output.

    That claim is narrower than it once was. A task leg whose verify names
    its attempt and task writes a COST-record junit (task 5671), and a
    segmented one writes one per segment at distinct paths (see
    ``TestSegmentedTaskLegsArchivePerSegmentJunit``). Those are archived
    only when the verify has an archive destination, and are read for cost
    alone, never for failure attribution, so they attribute nothing.

    A decision that lives only in a comment is one nobody reads, so the
    second half of this class pins the LOUD guard instead: construct the
    otherwise-unreachable co-occurrence and assert verify warns rather than
    silently handing every pytest segment one last-writer-wins path.
    """

    @staticmethod
    async def _run_merge_role_segmented(tmp_path, *, caplog):
        """Force the co-occurrence the two production gates make impossible.

        ``run_verification``'s public signature accepts ``role='merge'`` and
        ``segment_chained_test=True`` independently — only the single
        production call site couples them — so this is the exact future
        change the guard exists to catch: someone segmenting a merge-role
        verify, where a junit path IS computed.
        """
        import logging

        with caplog.at_level(logging.WARNING, logger='orchestrator.verify'):
            result, calls, runs = await TestRunVerificationSegmentChainedTestWiring._run(
                tmp_path,
                _FLEET_TEST_COMMAND,
                config_overrides={'merge_verify_breadth': 'full'},
                segment_chained_test=True,
                role='merge',
            )
        # Preconditions, so neither guard test can pass vacuously: BOTH sides
        # of the co-occurrence must really be present. `_prepare_junit_report_path`
        # creates `.df-verify-junit` exactly when it returns a path, and one
        # `_run_cmd` call per fleet segment means the chain really did segment.
        assert (tmp_path / '.df-verify-junit').exists(), 'no junit path was computed'
        assert len([c for c in calls if 'pytest' in c['cmd']]) == len(_fleet_segments()), (
            'chain did not segment'
        )
        return result, calls, runs

    @pytest.mark.asyncio
    async def test_task_role_segmented_run_writes_no_attributing_junit(self, tmp_path):
        """Even with breadth explicitly 'full', a task-role segmented run writes
        no attributing report (that gate is ``role == 'merge' and ...``, the
        mutual exclusion the decision rests on): no report directory. Its
        segments' cost reports, written with or without an archive destination
        since task 11794, go to ``.task/verify/`` at one path per segment.
        """
        _result, calls, _runs = await TestRunVerificationSegmentChainedTestWiring._run(
            tmp_path,
            _FLEET_TEST_COMMAND,
            config_overrides={'merge_verify_breadth': 'full'},
            segment_chained_test=True,
            role='task',
        )

        assert not (tmp_path / '.df-verify-junit').exists()
        targets = [_segment_junit_target(c['cmd']) for c in calls if '--junitxml' in c['cmd']]
        assert targets
        assert all(t is not None and t.is_relative_to((tmp_path / '.task').resolve()) for t in targets)
        assert len(set(targets)) == len(targets)

    @pytest.mark.asyncio
    async def test_task_role_segmented_run_reports_no_junit_derived_test_ids(self, tmp_path):
        """The consumer half: no junit path means no junit-derived node ids."""
        result, _calls, _runs = await TestRunVerificationSegmentChainedTestWiring._run(
            tmp_path,
            _FLEET_TEST_COMMAND,
            config_overrides={'merge_verify_breadth': 'full'},
            segment_chained_test=True,
            role='task',
        )

        assert result.failing_test_ids is None

    @pytest.mark.asyncio
    async def test_the_co_occurrence_warns_naming_the_unwritten_path(self, tmp_path, caplog):
        """RED until the guard exists: segmentation + a junit path must be loud.

        Silence here is the failure mode worth catching — a future change
        that made these co-occur would otherwise hand every segment the same
        junit path, last-writer-wins, and look like it was working.
        """
        await self._run_merge_role_segmented(tmp_path, caplog=caplog)

        warnings = [r for r in caplog.records if r.levelname == 'WARNING']
        junit_warnings = [r for r in warnings if 'junit' in r.getMessage().lower()]
        assert junit_warnings, (
            'segmentation co-occurring with a junit path must warn; '
            f'got warnings: {[r.getMessage() for r in warnings]}'
        )
        message = junit_warnings[0].getMessage()
        assert '.df-verify-junit' in message, (
            f'the warning must name the path that will NOT be written: {message}'
        )
        assert f'({len(_fleet_segments())} segments)' in message, (
            f'the warning must state how many segments: {message}'
        )

    @pytest.mark.asyncio
    async def test_the_guard_warns_instead_of_injecting_a_shared_junit_path(
        self, tmp_path, caplog,
    ):
        """It must not 'helpfully' inject: one path for every segment is last-writer-wins."""
        _result, calls, _runs = await self._run_merge_role_segmented(
            tmp_path, caplog=caplog,
        )

        assert not any('--junitxml' in c['cmd'] for c in calls)


class _SegmentedBudgetClock:
    """A monotonic clock that blows ``_run_segmented``'s budget after N segments.

    The budget is whatever ``_resolve_verify_timeout`` resolves for this config
    — deliberately NOT hard-coded here. The clock reads it off
    ``_run_segmented``'s own ``budget_secs`` argument and sizes each tick as a
    fraction of it, so "every segment past the Nth never ran" holds whatever the configured
    ceiling happens to be (it has already moved 1800 -> 3600 -> 5400 across
    tasks 3348/3350; a hard-coded number here would rot on the next bump).

    ``blow_after=None`` means "never exhaust" — the clock stays frozen at 0 and
    every segment gets the full remaining budget.
    """

    def __init__(self, blow_after: int | None = None) -> None:
        self.t = 0.0
        self.blow_after = blow_after
        self.per_tick = 0.0

    def arm(self, budget_secs: float) -> None:
        if self.blow_after is not None:
            # After exactly `blow_after` ticks the elapsed time must EXCEED the
            # budget: `blow_after` segments run, every later one is not_run.
            self.per_tick = budget_secs / self.blow_after * 1.01

    def __call__(self) -> float:
        return self.t

    def tick(self) -> None:
        self.t += self.per_tick


class TestRunVerificationSegmentedAcceptance:
    """End-to-end through ``run_verification`` — the acceptance test for esc-3062-2.

    REVALIDATION NOTE. Task 3350 landed ``tests/scripts/orchestrator.yaml``, so
    a diff confined to ``tests/scripts/`` NO LONGER reaches the fallback:
    ``_build_fallback_config`` is consulted only when ``module_configs`` is
    EMPTY, so that diff now takes the module-config path. Reproducing the
    incident by scoping a ``tests/scripts/``-only diff would therefore take a
    path that has nothing to do with the defect and assert nothing about it —
    a green test proving the wrong thing. These tests construct the fallback
    ``ModuleConfig`` DIRECTLY instead.

    3350 removed one TRIGGER of the defect, not the defect: any diff that still
    falls through to ``__fallback__`` (repo-root files, ``plans/``, ``hooks/``,
    ``.github/``, mixes with no single subproject) short-circuits exactly as
    reported.
    """

    @staticmethod
    async def _run(tmp_path, *, red_labels=(), blow_budget_after=None):
        """Drive the fallback path with per-segment rc scripted by label.

        ``_run_cmd`` is stubbed and segments are identified by their streamed
        log path (``attempt-1.__fallback__.test.<label>.log``), which is the
        same per-segment namespacing production uses — so the script keys are
        the real labels rather than a positional index that would silently
        re-target if the committed chain gained a clause.
        """
        from unittest.mock import patch

        from orchestrator import verify as verify_mod
        from orchestrator.config import OrchestratorConfig

        (tmp_path / '.task').mkdir(parents=True, exist_ok=True)
        calls: list[dict] = []
        clock = _SegmentedBudgetClock(blow_budget_after)

        def _segment_label(log_path) -> str | None:
            if log_path is None or '.test.' not in log_path.name:
                return None
            return log_path.name.split('.test.', 1)[1].removesuffix('.log')

        async def fake_run_cmd(cmd, cwd, timeout, env=None, log_path=None, **_kw):
            label = _segment_label(log_path)
            calls.append({
                'cmd': cmd, 'cwd': cwd, 'timeout': timeout,
                'log_path': log_path, 'segment': label,
            })
            if label is None:  # the unsegmented lint / type legs
                return 0, 'ok', False
            clock.tick()
            if label in red_labels:
                return 1, f'FAILED tests/test_thing.py::test_thing in {label}', False
            return 0, f'ok {label}', False

        real_run_segmented = verify_mod._run_segmented

        async def clocked_run_segmented(*args, **kwargs):
            # `now` exists on _run_segmented precisely so the shared deadline is
            # controllable; injecting it here keeps the REAL aggregator (and the
            # real run_verification wiring) under test and fakes only the clock.
            clock.arm(kwargs['budget_secs'])
            kwargs['now'] = clock
            return await real_run_segmented(*args, **kwargs)

        config = OrchestratorConfig(project_root=tmp_path, verify_admission_enabled=False)
        runs_capture: list = []

        def spy_persist(*args, **kwargs):
            for candidate in (*args, *kwargs.values()):
                if isinstance(candidate, list) and candidate and isinstance(candidate[0], dict):
                    runs_capture.append(candidate)
            return []

        with patch('orchestrator.verify._run_cmd', side_effect=fake_run_cmd), \
             patch('orchestrator.verify._run_segmented', side_effect=clocked_run_segmented), \
             patch('orchestrator.verify._persist_attempt_logs', side_effect=spy_persist):
            result = await verify_mod.run_verification(
                tmp_path,
                config,
                TestRunVerificationSegmentChainedTestWiring._fallback_config(
                    _FLEET_TEST_COMMAND,
                ),
                attempt_id=1,
                task_id='3338',
                max_retries=0,
                segment_chained_test=True,
            )
        return result, calls, runs_capture

    @pytest.mark.asyncio
    async def test_an_unrelated_red_no_longer_skips_the_tests_scripts_segment(self, tmp_path):
        """THE acceptance test for esc-3062-2.

        `orchestrator` goes red before `tests/scripts/` is reached. Under the
        old single-shell `&&` chain the shell short-circuited there and
        `tests/scripts/` — the clause a task's OWN assigned files can live in —
        was never executed, with one rc that could not say so. Here it runs,
        and is recorded `passed` on its own evidence.
        """
        fleet = _fleet_segments()
        red = _member_segment('orchestrator')
        scripts = _scripts_segment()
        red_index = fleet.index(red)
        assert red_index < fleet.index(scripts)
        result, _calls, runs = await self._run(tmp_path, red_labels={red.label})

        test_run = _test_run_entry(runs)
        assert test_run['cmd'] == _FLEET_TEST_COMMAND, 'the persisted cmd is still the whole chain'
        segments = test_run['segments']
        assert segments is not None
        assert len(segments) == len(fleet)

        by_label = {s['label']: s for s in segments}
        # The fact the old &&-chain could NEVER produce.
        assert by_label[scripts.label]['status'] == 'passed'
        assert by_label[scripts.label]['rc'] == 0
        # Substring, not a full literal: this segment's command comes from the
        # LIVE committed yaml, whose target LIST grows as the fleet gains
        # script suites (it gained `scripts/tests/` on 2026-08-02). What
        # esc-3062-2 is about is that the `tests/scripts/` clause RAN, not how
        # many targets it happens to carry today — pinning the whole string
        # here just re-breaks this test on every unrelated config edit.
        # `test_verify_cmd.TestSplitAndChainSegmentsLiveConfigDrift` is the
        # single place that guards the exact text.
        assert 'tests/scripts/' in by_label[scripts.label]['cmd']
        # Nothing after the red was skipped.
        assert [s['status'] for s in segments] == (
            ['passed'] * red_index + ['failed'] + ['passed'] * (len(fleet) - red_index - 1)
        )
        # ...and the unrelated red is still a red overall. Running the later
        # segments buys information, never leniency.
        assert by_label[red.label]['status'] == 'failed'
        assert result.passed is False

    @pytest.mark.asyncio
    async def test_a_not_run_segment_is_never_green_and_never_silent(self, tmp_path):
        """Every segment that RAN passed — and the verdict still names the rest.

        A green-so-far run with unrun segments must not report green, and the
        one-line verdict a triaging agent reads must SAY which segments have no
        result, not merely be non-green.
        """
        result, _calls, runs = await self._run(tmp_path, blow_budget_after=2)

        segments = _test_run_entry(runs)['segments']
        not_run = [s for s in segments if s['status'] == 'not_run']
        assert [s['label'] for s in not_run] == [s.label for s in _fleet_segments()[2:]]
        # Every segment that actually executed passed...
        assert all(s['status'] == 'passed' for s in segments if s['status'] != 'not_run')
        # ...and `rc is None`, never 0, is what makes "no result" unconflatable
        # with "passed" for every downstream consumer.
        assert all(s['rc'] is None for s in not_run)
        assert all(s['skip_reason'] for s in not_run)

        assert result.passed is False, 'a run with unrun segments is never green'
        for segment in not_run:
            assert segment['label'] in result.cause_hint, (
                f'cause_hint must NAME the unrun segment {segment["label"]!r}; '
                f'got {result.cause_hint!r}'
            )

    @pytest.mark.asyncio
    async def test_a_not_run_segment_keeps_the_existing_timeout_classification(self, tmp_path):
        """`timed_out` stays True so the timeout-retry path is reached unchanged.

        Forcing it is what keeps a budget-exhausted chain classified as
        `infra_timeout` (retryable) exactly as a single-chain timeout is today,
        leaving run_verification's retry/env-recovery machinery untouched.

        Pinned as an explicit PAIR with
        ``test_a_genuine_red_survives_budget_exhaustion_as_a_test_failure``
        below: with no red present the run IS a timeout, and with one present it
        is not. Asserting the category on both sides keeps the two outcomes
        stated rather than one asserted and the other assumed.
        """
        result, _calls, runs = await self._run(tmp_path, blow_budget_after=2)

        assert any(s['status'] == 'not_run' for s in _test_run_entry(runs)['segments'])
        assert result.timed_out is True
        assert result.category == 'infra_timeout'

    @pytest.mark.asyncio
    async def test_a_genuine_red_survives_budget_exhaustion_as_a_test_failure(self, tmp_path):
        """A real red plus an exhausted budget is a `test_failure`, not a timeout.

        This is the COMMON shape of a red fallback verify, not a corner case:
        removing the `&&` short-circuit — the whole point of task 3338 — makes
        budget exhaustion strictly MORE likely, because every segment now
        always runs where the shell previously stopped at the first red. The
        committed config's own measured table already sums a measured subset of
        the chain's suites into the fleet chain floor (the figure itself lives
        once, in MEASURED_FLEET_SEGMENT_SECS in
        tests/scripts/test_fallback_verify_config.py, not here).

        Synthesising `timed_out` on exhaustion would relabel this genuine red as
        an `infra_timeout` (``classify_failure`` guard 2 wins over every output
        pattern), making ``VerifyAttempt.pure_timeout_failure`` true and routing
        the run to infra-hold — re-run ``max_retries`` times at a full budget
        each — instead of to the debugger. Under the old `&&` chain the shell
        short-circuited at the red and the check finished fast with
        rc=1/timed_out=False/`test_failure`, so without this the segmentation
        would be a regression against its own baseline.

        And no information is lost in exchange: the hint must still carry BOTH
        the genuine failure line AND the names of every segment with no result.
        """
        fleet = _fleet_segments()
        red = fleet[1]
        result, _calls, runs = await self._run(
            tmp_path, red_labels={red.label}, blow_budget_after=3,
        )

        segments = _test_run_entry(runs)['segments']
        assert [s['status'] for s in segments] == (
            ['passed', 'failed', 'passed'] + ['not_run'] * (len(fleet) - 3)
        )

        assert result.passed is False
        assert result.timed_out is False, 'a genuine red is not a timeout'
        assert result.category == 'test_failure', (
            'the run must reach the debugger/test_failure path, not infra-hold; '
            f'got {result.category!r} with cause_hint {result.cause_hint!r}'
        )
        # Nothing is silently greened: the genuine red AND every unrun segment
        # are both still named in the one line a triaging agent reads.
        assert f'FAILED tests/test_thing.py::test_thing in {red.label}' in result.cause_hint
        assert 'segments not run:' in result.cause_hint
        for entry in segments:
            if entry['status'] == 'not_run':
                assert entry['label'] in result.cause_hint, (
                    f'cause_hint must still NAME the unrun segment {entry["label"]!r}; '
                    f'got {result.cause_hint!r}'
                )


class TestSegmentsReachThePersistedSummaryJson:
    """The segment facts must survive into the FILE, not just the runs dict.

    Every other test in this module spies on ``_persist_attempt_logs``'
    ARGUMENT. That seam cannot see what happens next: ``_build_summary_payload``
    rebuilds each ``commands`` entry from an explicit key WHITELIST rather than
    passing the run dict through, so a new key on ``CheckRun`` reaches the
    argument and is then silently dropped on the way to disk. ``segments`` was
    dropped exactly that way until this amendment, leaving the one STRUCTURED
    record of which segments never ran surviving only as free text inside the
    aggregated ``.log`` blob — the docstrings claimed the JSON, and the tests
    asserting the JSON were asserting the argument.

    So these tests read the written
    ``.task/verify/attempt-1.__fallback__.summary.json`` and run
    ``_persist_attempt_logs`` for real.
    """

    @staticmethod
    async def _run_persisting(
        tmp_path,
        *,
        red_labels=(),
        blow_budget_after=None,
        test_command=_FLEET_TEST_COMMAND,
        config_overrides: dict | None = None,
        role: Literal['merge', 'task', 'background'] = 'task',
    ):
        """Drive the fallback path with ``_persist_attempt_logs`` UNPATCHED.

        *config_overrides* is merged over the admission-OFF config, as in
        ``TestRunVerificationSegmentChainedTestWiring._run``.
        """
        import json
        from unittest.mock import patch

        from orchestrator import verify as verify_mod
        from orchestrator.config import OrchestratorConfig

        (tmp_path / '.task').mkdir(parents=True, exist_ok=True)
        clock = _SegmentedBudgetClock(blow_budget_after)

        def _segment_label(log_path) -> str | None:
            if log_path is None or '.test.' not in log_path.name:
                return None
            return log_path.name.split('.test.', 1)[1].removesuffix('.log')

        async def fake_run_cmd(cmd, cwd, timeout, env=None, log_path=None, **_kw):
            label = _segment_label(log_path)
            if label is None:  # the unsegmented lint / type legs
                return 0, 'ok', False
            clock.tick()
            if label in red_labels:
                return 1, f'FAILED tests/test_thing.py::test_thing in {label}', False
            return 0, f'ok {label}', False

        real_run_segmented = verify_mod._run_segmented

        async def clocked_run_segmented(*args, **kwargs):
            clock.arm(kwargs['budget_secs'])
            kwargs['now'] = clock
            return await real_run_segmented(*args, **kwargs)

        config = OrchestratorConfig(**{
            'project_root': tmp_path,
            'verify_admission_enabled': False,
            **(config_overrides or {}),
        })
        with patch('orchestrator.verify._run_cmd', side_effect=fake_run_cmd), \
             patch('orchestrator.verify._run_segmented', side_effect=clocked_run_segmented):
            result = await verify_mod.run_verification(
                tmp_path,
                config,
                TestRunVerificationSegmentChainedTestWiring._fallback_config(
                    test_command,
                ),
                attempt_id=1,
                task_id='3338',
                max_retries=0,
                segment_chained_test=True,
                role=role,
            )
        # The fallback ModuleConfig's `__fallback__` prefix is the filename
        # infix _persist_attempt_logs inserts to keep concurrent per-subproject
        # runs from clobbering one another.
        summary_path = tmp_path / '.task' / 'verify' / 'attempt-1.__fallback__.summary.json'
        assert summary_path.exists(), (
            f'run_verification persisted no summary JSON at {summary_path}; '
            f'wrote {sorted(p.name for p in (tmp_path / ".task" / "verify").glob("*"))}'
        )
        return result, json.loads(summary_path.read_text(encoding='utf-8'))

    @staticmethod
    def _command_entry(summary: dict, label: str) -> dict:
        return next(c for c in summary['commands'] if c['label'] == label)

    @pytest.mark.asyncio
    async def test_the_written_summary_json_carries_every_segment(self, tmp_path):
        """A triaging agent reading the persisted artifact sees the per-segment facts."""
        red = _member_segment('orchestrator')
        _result, summary = await self._run_persisting(tmp_path, red_labels={red.label})

        segments = self._command_entry(summary, 'test')['segments']
        assert segments is not None, (
            '_build_summary_payload rebuilds each command entry from a key '
            'whitelist; `segments` must be in it or the facts never reach disk'
        )
        assert [s['label'] for s in segments] == [s.label for s in _fleet_segments()]
        by_label = {s['label']: s for s in segments}
        assert by_label[red.label]['status'] == 'failed'
        # The fact the old &&-chain could never write down: the LAST clause ran
        # anyway, and the persisted artifact says so on its own evidence.
        assert by_label[_fleet_segments()[-1].label]['status'] == 'passed'

    @pytest.mark.asyncio
    async def test_unrun_segments_are_readable_from_the_file_not_only_the_log_text(
        self, tmp_path,
    ):
        """`rc=None` + a skip_reason is the unconflatable encoding — structurally, on disk."""
        _result, summary = await self._run_persisting(tmp_path, blow_budget_after=3)

        segments = self._command_entry(summary, 'test')['segments']
        assert [s['status'] for s in segments] == (
            ['passed'] * 3 + ['not_run'] * (len(_fleet_segments()) - 3)
        )
        for entry in segments:
            if entry['status'] == 'not_run':
                assert entry['rc'] is None, 'a segment that never ran must not read as rc 0'
                assert entry['skip_reason']

    @pytest.mark.asyncio
    async def test_unsegmented_checks_persist_segments_as_null(self, tmp_path):
        """`None`, not an absent key — the same absent-vs-null contract `to_dict` keeps.

        A conditionally-present key would leave a consumer unable to tell "this
        artifact predates segments" from "this check was not segmented".
        """
        _result, summary = await self._run_persisting(tmp_path)

        for label in ('lint', 'type'):
            entry = self._command_entry(summary, label)
            assert 'segments' in entry, f'{label}: key must be present unconditionally'
            assert entry['segments'] is None


class TestEachSegmentRecordsItsOwnXdist:
    """Each persisted segment says what ``-n`` it actually ran with (task 5671).

    Since task 3478 every structured pytest segment is ``-n`` capped, but the
    only xdist stamp was the check-level one, which reads ``None`` for an
    ``&&`` chain (the chain as a whole is not one invocation). So the flag
    every segment really ran with was recorded nowhere. Each segment dict now
    carries ``xdist``, the same ``{n_flag, auto_num_workers}`` shape, read
    off that segment's own rendered command.
    """

    _CHAIN = (
        'cd shared && uv run pytest tests/ -q'
        ' && uv run --project shared pytest tests/scripts/ -q'
    )

    @pytest.fixture(autouse=True)
    def _no_ambient_worker_count(self, monkeypatch, code_default_config):
        """Pin ``PYTEST_XDIST_AUTO_NUM_WORKERS`` absent at both of its sources.

        The same pinning, for the same reasons, as
        test_verify_load_stamp.py::TestTheStampIsTakenOnTheRealPath.
        """
        monkeypatch.delenv('PYTEST_XDIST_AUTO_NUM_WORKERS', raising=False)

    @staticmethod
    def _capped(tmp_path):
        return {
            'verify_admission_enabled': True,
            'verify_admission_pytest_n': '8',
            'verify_admission_slots_dir': str(tmp_path / 'slots'),
        }

    @staticmethod
    def _test_entry(summary):
        return TestSegmentsReachThePersistedSummaryJson._command_entry(summary, 'test')

    @pytest.mark.real_verify_admission
    @pytest.mark.asyncio
    async def test_every_capped_segment_records_the_cap(self, tmp_path):
        _result, summary = await TestSegmentsReachThePersistedSummaryJson._run_persisting(
            tmp_path, test_command=self._CHAIN, config_overrides=self._capped(tmp_path),
        )

        entry = self._test_entry(summary)
        assert [seg['xdist'] for seg in entry['segments']] == [
            {'n_flag': '8', 'auto_num_workers': None},
            {'n_flag': '8', 'auto_num_workers': None},
        ]
        assert entry['load']['xdist']['n_flag'] is None, (
            'the whole chain is not one invocation, so it names no single flag'
        )

    @pytest.mark.asyncio
    async def test_each_segment_reads_its_own_command_not_the_config(self, tmp_path):
        _result, summary = await TestSegmentsReachThePersistedSummaryJson._run_persisting(
            tmp_path,
            test_command=(
                'cd shared && uv run pytest tests/ -q -n 4'
                ' && uv run --project shared pytest tests/scripts/ -q'
            ),
        )

        assert [seg['xdist']['n_flag'] for seg in self._test_entry(summary)['segments']] == [
            '4', None,
        ]

    @pytest.mark.asyncio
    async def test_a_segment_that_never_ran_ran_with_nothing(self, tmp_path):
        _result, summary = await TestSegmentsReachThePersistedSummaryJson._run_persisting(
            tmp_path, blow_budget_after=3,
        )

        segments = self._test_entry(summary)['segments']
        not_run = [seg for seg in segments if seg['status'] == 'not_run']
        assert not_run, 'precondition: the budget clock left segments unrun'
        assert all(seg['xdist'] is None for seg in not_run)
        assert all(seg['xdist'] is not None for seg in segments if seg not in not_run)

    @pytest.mark.real_verify_admission
    @pytest.mark.asyncio
    async def test_the_fleet_chain_records_every_structured_segments_cap(self, tmp_path):
        _result, summary = await TestSegmentsReachThePersistedSummaryJson._run_persisting(
            tmp_path, config_overrides=self._capped(tmp_path),
        )

        segments = self._test_entry(summary)['segments']
        assert all('xdist' in seg for seg in segments)
        by_label = {seg['label']: seg['xdist']['n_flag'] for seg in segments}
        # Measured: the cockpit subshell parses raw-retained, and _xdist_workers
        # names no flag for a raw-retained command although its text carries -n 8.
        assert by_label.pop(_cockpit_segment().label) is None
        assert set(by_label.values()) == {'8'}


_COST_REPORT_FLAG = re.compile(r' --junitxml \S+')


def _without_cost_report(cmd: str) -> str:
    """*cmd* without the ``--junitxml`` a task leg's cost report injects (task 11794 writes it with no archive)."""
    return _COST_REPORT_FLAG.sub('', cmd)


def _segment_junit_target(cmd: str) -> pathlib.Path | None:
    """The report path a rendered segment command was told to write, if any."""
    import shlex

    tokens = shlex.split(cmd)
    for index, token in enumerate(tokens[:-1]):
        if token == '--junitxml':
            return pathlib.Path(tokens[index + 1])
    return None


def _segment_report(label: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?><testsuites>'
        f'<testsuite name="{label}" tests="1" failures="0">'
        f'<testcase classname="tests.test_{label}" name="test_ok" time="0.01"/>'
        '</testsuite></testsuites>'
    )


class TestSegmentedTaskLegsArchivePerSegmentJunit:
    """A segmented task leg archives one junit cost record PER SEGMENT (task 5671).

    The fallback full-suite legs are the most expensive task legs, so leaving
    them out would miss the population the cost record exists for. Each
    segment writes to its own path, so the last-writer-wins hazard task 3478
    warned about cannot arise, and only segments that actually ran are
    archived.
    """

    @staticmethod
    async def _run_archiving(tmp_path, *, blow_budget_after=None):
        """Drive the segmented fallback with an archive, every segment writing
        a report naming itself wherever it is told to.

        Returns ``(result, calls, archive_root)``.
        """
        from unittest.mock import patch

        from orchestrator import verify as verify_mod
        from orchestrator.config import OrchestratorConfig

        (tmp_path / '.task').mkdir(parents=True, exist_ok=True)
        archive_root = tmp_path / 'archive'
        calls: list[dict] = []
        clock = _SegmentedBudgetClock(blow_budget_after)

        async def fake_run_cmd(cmd, cwd, timeout, env=None, log_path=None, **_kw):
            if log_path is None or '.test.' not in log_path.name:
                return 0, 'ok', False
            label = log_path.name.split('.test.', 1)[1].removesuffix('.log')
            calls.append({'cmd': cmd, 'segment': label})
            clock.tick()
            target = _segment_junit_target(cmd)
            if target is not None:
                target.write_text(_segment_report(label), encoding='utf-8')
            return 0, f'ok {label}', False

        real_run_segmented = verify_mod._run_segmented

        async def clocked_run_segmented(*args, **kwargs):
            clock.arm(kwargs['budget_secs'])
            kwargs['now'] = clock
            return await real_run_segmented(*args, **kwargs)

        config = OrchestratorConfig(project_root=tmp_path, verify_admission_enabled=False)
        with patch('orchestrator.verify._run_cmd', side_effect=fake_run_cmd), \
             patch('orchestrator.verify._run_segmented', side_effect=clocked_run_segmented):
            result = await verify_mod.run_verification(
                tmp_path,
                config,
                TestRunVerificationSegmentChainedTestWiring._fallback_config(
                    _FLEET_TEST_COMMAND,
                ),
                attempt_id=1,
                task_id='3338',
                max_retries=0,
                segment_chained_test=True,
                role='task',
                archive_root=archive_root,
            )
        return result, calls, archive_root

    @staticmethod
    def _archived(archive_root, label):
        return sorted(
            (archive_root / '3338').glob(f'attempt-1.__fallback__.{label}.junit-*.xml.gz'),
        )

    @pytest.mark.asyncio
    async def test_every_structured_segment_writes_its_own_report(self, tmp_path):
        _result, calls, _archive = await self._run_archiving(tmp_path)

        targets = {c['segment']: _segment_junit_target(c['cmd']) for c in calls}
        assert len(targets) == len(_fleet_segments())
        # Measured: the cockpit subshell parses raw-retained, which
        # with_junitxml leaves untouched rather than risk a mis-scoped injection.
        assert targets.pop(_cockpit_segment().label) is None
        assert None not in targets.values()
        assert len(set(targets.values())) == len(targets), (
            f'two segments were handed one report path: {targets}'
        )

    @pytest.mark.asyncio
    async def test_each_segment_that_wrote_a_report_is_archived_as_itself(self, tmp_path):
        import gzip

        _result, calls, archive_root = await self._run_archiving(tmp_path)

        wrote = [c['segment'] for c in calls if _segment_junit_target(c['cmd'])]
        assert set(wrote) == {s.label for s in _fleet_segments()} - {_cockpit_segment().label}
        for label in wrote:
            archived = self._archived(archive_root, label)
            assert len(archived) == 1, (label, archived)
            assert gzip.decompress(archived[0].read_bytes()).decode('utf-8') == (
                _segment_report(label)
            )
        assert len(list((archive_root / '3338').glob('*.junit-*.xml.gz'))) == len(wrote)

    @pytest.mark.asyncio
    async def test_a_segment_that_never_ran_archives_no_stale_report(self, tmp_path):
        from orchestrator.verify import _task_junit_report_path

        (tmp_path / '.task').mkdir(parents=True, exist_ok=True)
        last = _fleet_segments()[-1].label
        stale = _task_junit_report_path(tmp_path, 1, '__fallback__', segment_label=last)
        assert stale is not None
        stale.write_text(_segment_report('an-earlier-pass'), encoding='utf-8')

        _result, calls, archive_root = await self._run_archiving(
            tmp_path, blow_budget_after=3,
        )

        assert last not in {c['segment'] for c in calls}, (
            f'precondition: the budget clock left {last} unrun'
        )
        assert self._archived(archive_root, last) == []

    @pytest.mark.asyncio
    async def test_task_path_attribution_is_unchanged(self, tmp_path):
        result, _calls, _archive = await self._run_archiving(tmp_path)

        assert result.failing_test_ids is None

    @pytest.mark.asyncio
    async def test_a_task_path_segmented_run_does_not_warn_about_junit(
        self, tmp_path, caplog,
    ):
        import logging

        with caplog.at_level(logging.WARNING, logger='orchestrator.verify'):
            await self._run_archiving(tmp_path)

        loud = [
            r.getMessage() for r in caplog.records
            if r.levelno >= logging.WARNING and 'junit' in r.getMessage().lower()
        ]
        assert loud == []

    @pytest.mark.asyncio
    async def test_the_whole_chain_is_not_reported_as_a_suppressed_injection(
        self, tmp_path, caplog,
    ):
        """The per-segment reports ARE collected, so no line may say otherwise.

        The whole ``&&`` chain is pytest but not structured, so offering it the
        leg-level path logs task 3218's INFO that no report will be collected
        there. On a segmented leg that is false, and a false line on every
        fallback verify trains operators to ignore the true ones, such as the
        cockpit subshell segment's, which really does write none.
        """
        import logging

        with caplog.at_level(logging.INFO, logger='orchestrator.verify'):
            await self._run_archiving(tmp_path)

        suppressed = [
            r.getMessage() for r in caplog.records
            if 'junitxml injection suppressed' in r.getMessage()
        ]
        assert not [m for m in suppressed if 'attempt-1.__fallback__.test.junit.xml' in m]
        cockpit = _cockpit_segment().label
        assert [m for m in suppressed if f'.test.{cockpit}.junit.xml' in m], (
            'precondition: the cockpit segment, which truly writes no report, '
            'still says so'
        )

    def test_the_archive_name_carries_the_segment_label(self, tmp_path):
        from orchestrator.verify import _archive_junit_report

        report = tmp_path / 'report.xml'
        report.write_text(_segment_report('orchestrator-3'), encoding='utf-8')

        dest = _archive_junit_report(
            report, tmp_path / 'archive', '3338', 1,
            module_prefix='__fallback__', segment_label='orchestrator-3',
        )

        assert dest is not None
        assert dest.name.startswith('attempt-1.__fallback__.orchestrator-3.junit-')
        assert dest.name.endswith('.xml.gz')

    def test_no_segment_label_keeps_the_5670_name(self, tmp_path):
        import re

        from orchestrator.verify import _archive_junit_report

        report = tmp_path / 'report.xml'
        report.write_text(_segment_report('whole'), encoding='utf-8')

        dest = _archive_junit_report(
            report, tmp_path / 'archive', '3338', 1, module_prefix='__fallback__',
        )

        assert dest is not None
        assert re.fullmatch(
            r'attempt-1\.__fallback__\.junit-\d{8}T\d{6}_\d{6}Z\.xml\.gz', dest.name,
        ), dest.name


class TestMergeRoleFallbackIsNotSegmented:
    """The merge lane keeps the fail-fast `&&` chain — end to end, at `_run_cmd`.

    `TestRunScopedVerificationOptsFallbackIntoSegmentedTest` (test_verify.py)
    pins the KEYWORD the fallback branch passes; this pins the OBSERVABLE
    consequence, one process for the whole chain, through the real
    `run_verification` with only `_run_cmd` stubbed. Both are needed: the
    keyword could keep its value while the wiring below it changed.

    Why merge is excluded at all — removing the short-circuit is a trade that
    inverts here. The per-segment diagnostic exists so a task AGENT can read
    its own assigned-file result instead of proving an unrelated red unrelated;
    a merge failure goes straight to a human, who has the whole chain anyway.
    Meanwhile the cost — seven more suites, up to the full resolved budget, with
    the queue blocked — lands on the path `_run_or_skip_timed`'s `-n`-cap
    comment already singles out as latency-critical.
    """

    @staticmethod
    async def _run_scoped(tmp_path, *, role):
        """Drive `run_scoped_verification`'s FALLBACK branch with `_run_cmd` stubbed."""
        from unittest.mock import patch

        from orchestrator import verify as verify_mod
        from orchestrator.config import ModuleConfig, OrchestratorConfig

        (tmp_path / 'shared').mkdir(exist_ok=True)
        (tmp_path / 'shared' / 'thing.py').write_text('x = 1\n', encoding='utf-8')
        calls: list[dict] = []

        async def fake_run_cmd(cmd, cwd, timeout, env=None, log_path=None, **_kw):
            calls.append({'cmd': cmd, 'cwd': cwd})
            # RED on the first thing it runs: under the `&&` chain the shell
            # stopped here, and that fail-fast is what the merge lane keeps.
            return 1, 'FAILED tests/test_thing.py::test_thing', False

        fallback = ModuleConfig(
            prefix='__fallback__',
            test_command=_FLEET_TEST_COMMAND,
            lint_command=None,
            type_check_command=None,
        )
        config = OrchestratorConfig(project_root=tmp_path, verify_admission_enabled=False)
        with patch('orchestrator.verify._build_fallback_config', return_value=fallback), \
             patch('orchestrator.verify._run_cmd', side_effect=fake_run_cmd):
            result = await verify_mod.run_scoped_verification(
                tmp_path,
                config,
                [],
                task_files=['shared/thing.py'],
                max_retries=0,
                role=role,
            )
        return result, [c for c in calls if 'pytest' in c['cmd']]

    @pytest.mark.asyncio
    async def test_merge_role_runs_the_chain_as_one_process(self, tmp_path):
        result, test_calls = await self._run_scoped(tmp_path, role='merge')

        assert len(test_calls) == 1, (
            'the merge lane must keep the single fail-fast `/bin/bash -c` chain; '
            f'got {len(test_calls)} segment invocations'
        )
        assert test_calls[0]['cmd'].endswith(_FLEET_TEST_COMMAND), (
            'the one process must still receive the WHOLE chain verbatim '
            '(a cpu-governance/nice prefix may lead it)'
        )
        assert result.passed is False

    @pytest.mark.asyncio
    async def test_task_role_still_runs_every_segment(self, tmp_path):
        """The control: same red, same fallback — the task lane segments it.

        Without this the merge assertion above would keep passing if the opt-in
        regressed to OFF everywhere, silently undoing task 3338.
        """
        result, test_calls = await self._run_scoped(tmp_path, role='task')

        assert len(test_calls) == len(_fleet_segments())
        assert result.passed is False
