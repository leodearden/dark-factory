"""Contract for ``orchestrator/scripts/warm-lane/lib_lane_state.sh``.

Task 3074 (PRD ``plans/warm-lane-infra-repatriation-prd.md`` leaf β, Phase 1).

The warm-lane scripts need two facts that dark-factory — not reify — owns:

1. **A lane's lifecycle state**, from the orchestrator's own durable record at
   ``<worktree_base>/.lane-state/<lane>.json`` (``LaneState`` in
   ``orchestrator/src/orchestrator/lane_lifecycle.py``).
2. **Which worktree bands are protected** from a reclaim sweep
   (``PROTECTED_PREFIXES`` in ``orchestrator/src/orchestrator/git_ops.py``).

Before this leaf, (1) existed only as a private reader inside
``warm-lane-audit.sh`` and (2) existed only as a hand-copied glob literal in
``warm-lane-gc.sh`` — an INV-5 (no-lockstep-duplication) violation whose
failure mode is silent: a band added to ``PROTECTED_PREFIXES`` that nobody
mirrors into the sweep's default becomes a live managed worktree the reaper
will happily remove.

These tests drive the REAL shipped bash via subprocess against a synthetic
``tmp_path`` mount — the same "exercise the file that actually ships" pattern
as ``test_warm_lane_scripts_shipped.py`` — never a fixture copy of it.
"""
from __future__ import annotations

import fnmatch
import json
import shlex
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pytest
from _orch_helpers import env_resolving_running_interpreter

# Reused verbatim from the sibling shipped-script contract rather than
# re-derived: WARM_LANE_SCRIPT_DIR is resolved from __file__ (not the process
# CWD, which differs between the merge-verify harness and a plain
# `pytest orchestrator/tests`), and _sanitized_env strips the resolution-hostile
# keys (REIFY_WARM_LANE_MOUNT, GIT_DIR, GIT_WORK_TREE) that git hooks and
# `git rebase --exec` export — without which a passing result here could be an
# artifact of the ambient checkout instead of the synthetic mount.
from test_warm_lane_scripts_shipped import (
    WARM_LANE_SCRIPT_DIR,
    _sanitized_env,
)

pytestmark = pytest.mark.medium

LIB = WARM_LANE_SCRIPT_DIR / 'lib_lane_state.sh'

#: Resolved ONCE, absolutely, so a case may replace ``PATH`` wholesale to hide
#: ``python3`` from the library without also hiding the interpreter this harness
#: needs to launch it.
_BASH = shutil.which('bash') or '/bin/bash'


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------

def _sanitized_env_with_test_python3(
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """``_sanitized_env`` with a bare ``python3`` bound to the interpreter running this test.

    That interpreter is capable by construction (this module imports
    ``orchestrator.git_ops``), so a bridge case never depends on what the host's
    ``PATH`` carries.  A ``PATH`` in *extra* is refused: prepending a capable
    interpreter ahead of a stub would make a hostile-``PATH`` case pass vacuously.
    """
    if extra is not None and 'PATH' in extra:
        raise ValueError(
            "extra['PATH'] would be shadowed by the test interpreter's bin dir; "
            'a PATH-stubbing case must call _sanitized_env directly',
        )
    return env_resolving_running_interpreter(_sanitized_env(extra=extra))


def _run_sourced(
    snippet: str,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess[str]:
    """Source the SHIPPED lib in a fresh bash and run *snippet* against it.

    *timeout* is generous by default and raised further by the
    ``lane_protect_glob`` cases: unlike the pure-bash lane-state half, those
    pay a real ``python3`` interpreter start plus the ``orchestrator.git_ops``
    import chain, which on a loaded host (this repo's own fleet saturates it)
    measures single-digit seconds cold.  The default *env* binds a bare
    ``python3`` to the running interpreter, so a bridge case never depends on
    what the host's ``PATH`` carries.
    """
    script = f'source {shlex.quote(str(LIB))}\n{snippet}\n'
    return subprocess.run(
        [_BASH, '-c', script],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(cwd if cwd is not None else WARM_LANE_SCRIPT_DIR),
        env=_sanitized_env_with_test_python3() if env is None else env,
    )


def _mount(base: Path, lanes: dict[str, dict | str | None]) -> Path:
    """Build a synthetic warm-lane mount under *base*.

    Each key is a lane directory name; the value is its ``.lane-state`` record
    — a dict (written as JSON), a raw string (written verbatim, for corrupt /
    truncated records), or ``None`` for a lane with NO record at all.  The
    ``.lane-state`` directory is created only if at least one lane has a
    record, so "no state dir" is expressible.
    """
    base.mkdir(parents=True, exist_ok=True)
    for lane, record in lanes.items():
        (base / lane).mkdir(exist_ok=True)
        if record is None:
            continue
        state_dir = base / '.lane-state'
        state_dir.mkdir(exist_ok=True)
        text = record if isinstance(record, str) else json.dumps(record, indent=2)
        (state_dir / f'{lane}.json').write_text(text)
    return base


def _globals(stdout: str) -> dict[str, str]:
    """Parse the ``KEY=value`` block emitted by :data:`_ECHO_GLOBALS`."""
    out: dict[str, str] = {}
    for line in stdout.splitlines():
        if '=' in line:
            key, _, value = line.partition('=')
            out[key] = value
    return out


#: Appended to a snippet to publish the four globals for inspection.  Printed
#: one per line with no quoting so an empty value is an empty tail.
_ECHO_GLOBALS = (
    "printf 'RAW=%s\\nTASK=%s\\nCAUSE=%s\\nUPDATED=%s\\n' "
    '"$LANE_STATE_RAW" "$LANE_STATE_TASK_ID" "$LANE_STATE_CAUSE" '
    '"$LANE_STATE_UPDATED_AT"'
)

#: A realistic record: the shape ``LaneRecord`` actually serializes.
_ASSIGNED_RECORD = {
    'state': 'assigned',
    'task_id': '5551',
    'title': 'a lane held by a task',
    'branch': 'task/5551',
    'seeded_from_sha': 'abc123',
    'updated_at': '2026-07-30T07:00:00+00:00',
}


class TestLaneStateReadHappyPath:
    """``lane_state_read`` resolves a real record, and fails open without one.

    This reproduces the task's live-pool signal hermetically: on the operational
    pool ``_lane-28`` reads ``assigned 5551`` while a recordless ``_iact-*``
    reads ``unknown``.  Asserting it against the live pool would be asserting
    against mutable state that CI does not have, so the same two shapes are
    built from a synthetic record instead.
    """

    def test_reads_state_and_task_id_from_the_record(self, tmp_path: Path) -> None:
        base = _mount(tmp_path / 'mount', {'_lane-28': _ASSIGNED_RECORD})
        proc = _run_sourced(f'lane_state_read {shlex.quote(str(base / "_lane-28"))}')
        assert proc.returncode == 0, f'stderr={proc.stderr!r}'
        assert proc.stdout == 'assigned 5551\n', (
            'lane_state_read must print "<raw> <task_id>" for an assigned lane; '
            f'got {proc.stdout!r}'
        )

    def test_recordless_lane_reads_unknown(self, tmp_path: Path) -> None:
        base = _mount(
            tmp_path / 'mount',
            {'_lane-28': _ASSIGNED_RECORD, '_iact-demo': None},
        )
        proc = _run_sourced(f'lane_state_read {shlex.quote(str(base / "_iact-demo"))}')
        assert proc.returncode == 0, f'stderr={proc.stderr!r}'
        assert proc.stdout == 'unknown\n', (
            'a lane with no state record must fail OPEN to a bare "unknown" — '
            'every recordless _iact-* and manual operator worktree takes this '
            f'path; got {proc.stdout!r}'
        )

    def test_publishes_the_four_globals_for_an_assigned_lane(
        self, tmp_path: Path,
    ) -> None:
        base = _mount(tmp_path / 'mount', {'_lane-28': _ASSIGNED_RECORD})
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-28"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        assert proc.returncode == 0, f'stderr={proc.stderr!r}'
        published = _globals(proc.stdout)
        assert published == {
            'RAW': 'assigned',
            'TASK': '5551',
            'CAUSE': '',
            'UPDATED': _ASSIGNED_RECORD['updated_at'],
        }, (
            'the four globals must describe ONE observation of ONE record; '
            f'got {published!r}'
        )

    def test_publishes_the_four_globals_for_a_recordless_lane(
        self, tmp_path: Path,
    ) -> None:
        base = _mount(tmp_path / 'mount', {'_iact-demo': None})
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_iact-demo"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        assert proc.returncode == 0, f'stderr={proc.stderr!r}'
        published = _globals(proc.stdout)
        assert published['RAW'] == 'unknown', (
            f'LANE_STATE_RAW must default to "unknown"; got {published!r}'
        )
        assert published['TASK'] == '', (
            f'no record means no task id to publish; got {published!r}'
        )
        assert published['UPDATED'] == '', (
            f'no record means no timestamp to publish; got {published!r}'
        )

    def test_accepts_a_bare_lane_name_against_an_explicit_state_dir(
        self, tmp_path: Path,
    ) -> None:
        """The lane argument may be a bare name, not only a full directory path.

        ``warm-lane-audit.sh`` iterates lane NAMES and carries its own
        ``STATE_DIR``, so the name + explicit-state-dir form is the shape the
        audit's adapter needs.
        """
        base = _mount(tmp_path / 'mount', {'_lane-28': _ASSIGNED_RECORD})
        proc = _run_sourced(
            f'lane_state_read _lane-28 {shlex.quote(str(base / ".lane-state"))}',
        )
        assert proc.returncode == 0, f'stderr={proc.stderr!r}'
        assert proc.stdout == 'assigned 5551\n', (
            f'a bare lane name + explicit state dir must resolve; got {proc.stdout!r}'
        )


class TestLaneStateReadFailsOpenWithAnAttributableCause:
    """An unreadable record degrades that lane, never the run — and says why.

    ``LANE_STATE_CAUSE`` distinguishes the two causes because they send an
    operator to two different places: ``no-readable-record`` is a
    filesystem/permissions question (and is also the ordinary reading for every
    recordless ``_iact-*`` and manual operator worktree, which leaf γ routes to
    the /proc fallback), while ``unparseable-record`` means the record IS there
    and readable but corrupt, truncated, or reshaped.  Collapsing them into one
    cause would point triage at a missing file that is often sitting right
    there.
    """

    def test_corrupt_record_reads_unknown_with_unparseable_cause(
        self, tmp_path: Path,
    ) -> None:
        base = _mount(
            tmp_path / 'mount',
            {'_lane-9': '{"state": "assig'},   # truncated mid-write
        )
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-9"))}\n{_ECHO_GLOBALS}',
        )
        assert proc.returncode == 0, f'stderr={proc.stderr!r}'
        assert proc.stdout.startswith('unknown\n'), (
            f'a corrupt record must fail open to "unknown"; got {proc.stdout!r}'
        )
        published = _globals(proc.stdout)
        assert published['CAUSE'] == 'unparseable-record', (
            'a record that IS present and readable but yields no `state` string '
            f'is unparseable, not missing; got {published!r}'
        )

    def test_record_with_no_state_key_reads_unparseable(self, tmp_path: Path) -> None:
        base = _mount(tmp_path / 'mount', {'_lane-9': {'task_id': '77'}})
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-9"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        published = _globals(proc.stdout)
        assert published['RAW'] == 'unknown'
        assert published['CAUSE'] == 'unparseable-record', (
            f'a readable record with no `state` string is unparseable; {published!r}'
        )

    def test_absent_state_dir_reads_no_readable_record(self, tmp_path: Path) -> None:
        base = _mount(tmp_path / 'mount', {'_iact-demo': None})
        assert not (base / '.lane-state').exists(), 'fixture must have no state dir'
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_iact-demo"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        published = _globals(proc.stdout)
        assert published['RAW'] == 'unknown'
        assert published['CAUSE'] == 'no-readable-record', (
            f'no state dir at all is a missing record, not a corrupt one; {published!r}'
        )

    def test_present_state_dir_missing_record_reads_no_readable_record(
        self, tmp_path: Path,
    ) -> None:
        base = _mount(
            tmp_path / 'mount',
            {'_lane-28': _ASSIGNED_RECORD, '_lane-29': None},
        )
        assert (base / '.lane-state').is_dir(), 'fixture must have a state dir'
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-29"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        published = _globals(proc.stdout)
        assert published['RAW'] == 'unknown'
        assert published['CAUSE'] == 'no-readable-record', (
            f'a state dir with no record for this lane is missing; {published!r}'
        )

    def test_null_task_id_reads_empty_without_losing_the_state(
        self, tmp_path: Path,
    ) -> None:
        """``"task_id": null`` is the shape an UNASSIGNED lane's record carries.

        It must read as an empty task id — the audit's ``pin`` column falls back
        to the branch-derived id on exactly this signal — while the lane's state
        still resolves normally.
        """
        base = _mount(
            tmp_path / 'mount',
            {'_lane-7': '{"state": "released", "task_id": null}'},
        )
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-7"))}\n{_ECHO_GLOBALS}',
        )
        assert proc.stdout.startswith('released\n'), (
            f'a null task_id must not suppress the state; got {proc.stdout!r}'
        )
        published = _globals(proc.stdout)
        assert published == {
            'RAW': 'released', 'TASK': '', 'CAUSE': '', 'UPDATED': '',
        }, published

    def test_absent_task_id_key_reads_empty_without_losing_the_state(
        self, tmp_path: Path,
    ) -> None:
        base = _mount(tmp_path / 'mount', {'_lane-7': {'state': 'seed'}})
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-7"))}\n{_ECHO_GLOBALS}',
        )
        assert proc.stdout.startswith('seed\n'), proc.stdout
        published = _globals(proc.stdout)
        assert published == {
            'RAW': 'seed', 'TASK': '', 'CAUSE': '', 'UPDATED': '',
        }, published


class TestLaneStateReadIsNonCreating:
    """The read never brings the thing it is reading into existence.

    Same A1 guarantee the audit's ``_lane_record`` carries, and it matters for
    the same reason: this lib is about to be called by a reclaim sweep, and a
    read that MINTED an empty ``.lane-state/<lane>.json`` would manufacture the
    very record the sweep consults to decide whether a lane is free.
    """

    def test_reading_against_a_mount_with_no_state_dir_creates_nothing(
        self, tmp_path: Path,
    ) -> None:
        base = _mount(tmp_path / 'mount', {'_iact-demo': None})
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_iact-demo"))}',
        )
        assert proc.returncode == 0, f'stderr={proc.stderr!r}'
        assert not (base / '.lane-state').exists(), (
            'lane_state_read created the state directory — no mkdir is permitted'
        )
        assert sorted(p.name for p in base.iterdir()) == ['_iact-demo'], (
            f'lane_state_read created something under the mount: '
            f'{sorted(p.name for p in base.iterdir())}'
        )

    def test_reading_a_lane_with_no_record_creates_no_record(
        self, tmp_path: Path,
    ) -> None:
        base = _mount(
            tmp_path / 'mount',
            {'_lane-28': _ASSIGNED_RECORD, '_lane-29': None},
        )
        state_dir = base / '.lane-state'
        proc = _run_sourced(f'lane_state_read {shlex.quote(str(base / "_lane-29"))}')
        assert proc.returncode == 0, f'stderr={proc.stderr!r}'
        assert not (state_dir / '_lane-29.json').exists(), (
            'lane_state_read created the missing record — no `>`-open, no touch'
        )
        assert sorted(p.name for p in state_dir.iterdir()) == ['_lane-28.json'], (
            f'state dir gained an entry: {sorted(p.name for p in state_dir.iterdir())}'
        )


class TestLaneStateReadStateDirOverride:
    """An explicit ``<state-dir>`` is honoured verbatim, including outside the mount.

    ``warm-lane-audit.sh`` already supports ``--state-dir`` /
    ``REIFY_WARM_LANE_AUDIT_STATE_DIR``, documented as possibly pointing
    anywhere including outside the mount.  Deriving the state dir solely from
    the lane dir would silently drop that override during the refactor —
    changing observable audit behaviour under the banner of an extraction.
    """

    def test_explicit_state_dir_outside_the_mount_wins(self, tmp_path: Path) -> None:
        base = _mount(tmp_path / 'mount', {'_lane-28': None})
        elsewhere = tmp_path / 'somewhere-else'
        elsewhere.mkdir()
        (elsewhere / '_lane-28.json').write_text(json.dumps(_ASSIGNED_RECORD))

        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-28"))} '
            f'{shlex.quote(str(elsewhere))}',
        )
        assert proc.returncode == 0, f'stderr={proc.stderr!r}'
        assert proc.stdout == 'assigned 5551\n', (
            'an explicit state dir outside the mount must be honoured verbatim; '
            f'got {proc.stdout!r}'
        )

    def test_explicit_state_dir_is_not_silently_ignored_for_a_derivable_lane(
        self, tmp_path: Path,
    ) -> None:
        """The override WINS — it does not merely fill in for a missing default.

        The lane's derived state dir here holds a DIFFERENT record, so a read
        that answered from it would pass a weaker test while ignoring the
        operator's override.
        """
        base = _mount(tmp_path / 'mount', {'_lane-28': _ASSIGNED_RECORD})
        elsewhere = tmp_path / 'override'
        elsewhere.mkdir()
        (elsewhere / '_lane-28.json').write_text(
            json.dumps({'state': 'quarantined', 'task_id': '9999'}),
        )
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-28"))} '
            f'{shlex.quote(str(elsewhere))}',
        )
        assert proc.stdout == 'quarantined 9999\n', (
            'the derived default answered instead of the explicit override; '
            f'got {proc.stdout!r}'
        )


class TestLaneStateReadNeverInheritsAPredecessorsValues:
    """Every lane's triple is resolved from scratch.

    The globals are process-wide, so without a reset at entry a lane whose
    record cannot be read would report the PREVIOUS lane's task id — which in
    the audit's ``pin`` column reads as "lane X is held by task N", a claim
    about a lane the record never made.
    """

    def test_recordless_lane_after_an_assigned_lane_publishes_no_task_id(
        self, tmp_path: Path,
    ) -> None:
        base = _mount(
            tmp_path / 'mount',
            {'_lane-28': _ASSIGNED_RECORD, '_iact-demo': None},
        )
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-28"))} >/dev/null\n'
            f'lane_state_read {shlex.quote(str(base / "_iact-demo"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        published = _globals(proc.stdout)
        assert published['TASK'] == '', (
            'the recordless lane inherited its predecessor\'s task id — the '
            f'globals must be reset at entry; got {published!r}'
        )
        assert published['RAW'] == 'unknown', published
        assert published['CAUSE'] == 'no-readable-record', published

    def test_a_clean_read_clears_a_previous_lanes_cause(self, tmp_path: Path) -> None:
        base = _mount(
            tmp_path / 'mount',
            {'_iact-demo': None, '_lane-28': _ASSIGNED_RECORD},
        )
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_iact-demo"))} >/dev/null\n'
            f'lane_state_read {shlex.quote(str(base / "_lane-28"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        published = _globals(proc.stdout)
        assert published == {
            'RAW': 'assigned',
            'TASK': '5551',
            'CAUSE': '',
            'UPDATED': _ASSIGNED_RECORD['updated_at'],
        }, (
            'a successful read must clear the previous lane\'s UNKNOWN cause, or '
            f'the audit would warn about a lane that resolved fine; {published!r}'
        )


class TestLaneStateReadPublishesUpdatedAt:
    """``updated_at`` is the FOURTH global, from the SAME single slurp.

    ``warm-lane-gc.sh``'s Pass-1 record gate bounds an ASSIGNED preserve by the
    record's age, so it needs the record's timestamp alongside its state and
    task id.  Publishing it from the same slurp is the whole point: the
    orchestrator rewrites these records on every acquire and release, so a
    second read of the record would be a DIFFERENT INSTANT and could pair a
    state with a timestamp that never coexisted — which on the gc side would
    mean judging a live lane's freshness by a released record's stamp.

    The EMPTY string is the "age unjudgeable" reading the consumer acts on, and
    it must be reachable from every way a timestamp can be missing: no record,
    an unparseable record, and a readable record with no ``updated_at`` key.
    """

    def test_assigned_record_publishes_its_timestamp_verbatim(
        self, tmp_path: Path,
    ) -> None:
        base = _mount(tmp_path / 'mount', {'_lane-28': _ASSIGNED_RECORD})
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-28"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        assert proc.returncode == 0, f'stderr={proc.stderr!r}'
        published = _globals(proc.stdout)
        assert published['UPDATED'] == _ASSIGNED_RECORD['updated_at'], (
            'LANE_STATE_UPDATED_AT must carry the record\'s `updated_at` string '
            f'verbatim, unreformatted; got {published!r}'
        )

    def test_recordless_lane_publishes_the_empty_string(self, tmp_path: Path) -> None:
        base = _mount(tmp_path / 'mount', {'_iact-demo': None})
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_iact-demo"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        published = _globals(proc.stdout)
        assert published['UPDATED'] == '', (
            'a lane with no record has no age to judge, and that reading is the '
            'EMPTY string — not "unknown", which would be indistinguishable from '
            f'a record literally carrying that text; got {published!r}'
        )

    def test_corrupt_record_publishes_the_empty_string(self, tmp_path: Path) -> None:
        base = _mount(
            tmp_path / 'mount',
            {'_lane-9': '{"state": "assig'},   # truncated mid-write
        )
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-9"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        published = _globals(proc.stdout)
        assert published['CAUSE'] == 'unparseable-record', published
        assert published['UPDATED'] == '', (
            'a record truncated before its `updated_at` yields no timestamp; '
            f'got {published!r}'
        )

    def test_record_with_no_updated_at_key_publishes_the_empty_string(
        self, tmp_path: Path,
    ) -> None:
        """A readable ``assigned`` record can still lack the timestamp.

        This is the case that separates the two facts: the STATE is trustworthy
        and the AGE is not, which is exactly the split the gc gate's fail-safe
        direction turns on.
        """
        base = _mount(
            tmp_path / 'mount',
            {'_lane-9': {'state': 'assigned', 'task_id': '77'}},
        )
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-9"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        published = _globals(proc.stdout)
        assert published['RAW'] == 'assigned', (
            f'the state must still resolve normally; got {published!r}'
        )
        assert published['UPDATED'] == '', (
            f'an absent `updated_at` key yields no timestamp; got {published!r}'
        )

    def test_recordless_lane_after_an_assigned_one_never_inherits_its_timestamp(
        self, tmp_path: Path,
    ) -> None:
        """The reset-at-entry contract, extended to the fourth global.

        Without it a recordless lane would report the PREVIOUS lane's stamp —
        and on the gc side a fresh predecessor's timestamp would make an
        unjudgeable lane read as judgeably fresh, silently disabling the bound
        for exactly the lanes whose records are in the worst shape.
        """
        base = _mount(
            tmp_path / 'mount',
            {'_lane-28': _ASSIGNED_RECORD, '_iact-demo': None},
        )
        proc = _run_sourced(
            f'lane_state_read {shlex.quote(str(base / "_lane-28"))} >/dev/null\n'
            f'lane_state_read {shlex.quote(str(base / "_iact-demo"))} >/dev/null\n'
            f'{_ECHO_GLOBALS}',
        )
        published = _globals(proc.stdout)
        assert published['UPDATED'] == '', (
            'the recordless lane inherited its predecessor\'s timestamp — the '
            f'fourth global must be reset at entry too; got {published!r}'
        )

    def test_the_default_before_any_read_matches_a_failed_read(
        self, tmp_path: Path,
    ) -> None:
        """Sourcing the lib alone must publish the same fail-open shape.

        A caller that inspects the globals before its first read must not see an
        UNBOUND variable — under ``set -u`` (which ``warm-lane-gc.sh`` runs
        under) that is an abort, not a degraded read.
        """
        proc = _run_sourced(f'set -u\n{_ECHO_GLOBALS}')
        assert proc.returncode == 0, (
            'the published defaults must satisfy `set -u` before any read; '
            f'stderr={proc.stderr!r}'
        )
        published = _globals(proc.stdout)
        assert published['UPDATED'] == '', (
            f'the pre-read default must be the unjudgeable reading; {published!r}'
        )


def _epoch(timestamp: str) -> tuple[int, list[str]]:
    """Run the SHIPPED ``lane_state_epoch`` on *timestamp*: its rc, and stdout lines."""
    proc = _run_sourced(
        f'lane_state_epoch {shlex.quote(timestamp)}\nprintf \'RC=%s\\n\' "$?"',
    )
    lines = proc.stdout.splitlines()
    assert lines and lines[-1].startswith('RC='), (
        f'the snippet did not report a return code; stdout={proc.stdout!r} '
        f'stderr={proc.stderr!r}'
    )
    return int(lines[-1].removeprefix('RC=')), lines[:-1]


class TestLaneStateEpoch:
    """``lane_state_epoch`` is the ONE parse of a record's ``updated_at``.

    Two consumers judge a lane's age by it (warm-lane-gc.sh's Pass-1 gate and
    warm-lane-audit.sh's ``age_min``), so the unjudgeable readings must be the
    same in both: a non-zero return and NOTHING on stdout.
    """

    @pytest.mark.parametrize(
        'timestamp',
        [
            _ASSIGNED_RECORD['updated_at'],
            # datetime.isoformat() of an aware datetime with microseconds: the
            # shape LaneRecord actually stamps.
            '2026-07-26T12:43:10.704531+00:00',
        ],
    )
    def test_the_producers_shape_converts_to_epoch_seconds(self, timestamp: str) -> None:
        rc, printed = _epoch(timestamp)
        assert rc == 0, f'{timestamp!r} must be judgeable; printed={printed!r}'
        # GNU date truncates the fractional seconds, as int() does.
        assert printed == [str(int(datetime.fromisoformat(timestamp).timestamp()))], (
            f'{timestamp!r} must print exactly its epoch seconds; got {printed!r}'
        )

    def test_the_empty_string_is_unjudgeable(self) -> None:
        """The gotcha this function exists to own: GNU ``date -d ''`` exits 0.

        It answers today's midnight, so a parse that handed it an unstamped
        record's empty ``updated_at`` would read that record as stamped today.
        """
        rc, printed = _epoch('')
        assert rc == 1, f'an empty stamp must be unjudgeable; rc={rc} printed={printed!r}'
        assert printed == [], f'an unjudgeable stamp must print nothing; {printed!r}'

    def test_garbage_is_unjudgeable(self) -> None:
        rc, printed = _epoch('not-a-timestamp')
        assert rc == 1, f'garbage must be unjudgeable; rc={rc} printed={printed!r}'
        assert printed == [], f'an unjudgeable stamp must print nothing; {printed!r}'


class TestLaneStateClass:
    """``lane_state_class`` is the ONE normative raw-state -> column mapping.

    Before this leaf the table lived only inside ``warm-lane-audit.sh``'s
    ``_read_lane_assignment``.  It is normative because downstream consumers
    partition the whole pool on it: ASSIGNED means reserved for a task,
    RELEASED means in the pool and not reserved, QUARANTINED means withheld,
    and UNKNOWN is the fail-open bucket that is counted free (conservative).
    """

    @pytest.mark.parametrize(
        ('raw', 'column'),
        [
            ('assigned', 'ASSIGNED'),
            ('in_use', 'ASSIGNED'),
            ('released', 'RELEASED'),
            ('seed', 'RELEASED'),
            ('registered', 'RELEASED'),
            ('quarantined', 'QUARANTINED'),
            ('', 'UNKNOWN'),
            ('unknown', 'UNKNOWN'),
            ('reticulating', 'UNKNOWN'),
            ('ASSIGNED', 'UNKNOWN'),   # raw values are lowercase; no folding
        ],
    )
    def test_mapping_table(self, raw: str, column: str) -> None:
        proc = _run_sourced(f'lane_state_class {shlex.quote(raw)}')
        assert proc.returncode == 0, f'stderr={proc.stderr!r}'
        assert proc.stdout == f'{column}\n', (
            f'lane_state_class {raw!r} must be {column}; got {proc.stdout!r}'
        )

    def test_every_lane_state_enum_member_maps_to_a_known_column(self) -> None:
        """The drift gate: a new dark-factory ``LaneState`` fails LOUDLY here.

        This is what makes the bash mapping a genuine consumer of the Python
        enum rather than a hand-copy of it.  Without this guard, adding a
        seventh ``LaneState`` member would silently degrade every lane carrying
        it to ``assigned=UNKNOWN`` — and a pool-wide UNKNOWN spike is
        indistinguishable from a real state-dir outage, which is a triage trap.
        Green today (all six members are mapped); RED the moment one is added
        without teaching the mapping about it.
        """
        from orchestrator.lane_lifecycle import LaneState

        unmapped = []
        for member in LaneState:
            proc = _run_sourced(f'lane_state_class {shlex.quote(member.value)}')
            column = proc.stdout.strip()
            if column == 'UNKNOWN' or proc.returncode != 0:
                unmapped.append((member.name, member.value, column))
        assert not unmapped, (
            'LaneState members that lane_state_class does not recognise: '
            f'{unmapped!r}. Teach the `case` in '
            'orchestrator/scripts/warm-lane/lib_lane_state.sh about them — '
            'leaving them UNKNOWN silently degrades every lane in that state.'
        )


# ---------------------------------------------------------------------------
# warm-lane-audit.sh: the extract-and-unify contract (PRD §8)
# ---------------------------------------------------------------------------

AUDIT = WARM_LANE_SCRIPT_DIR / 'warm-lane-audit.sh'

#: A stub task-status oracle: echoes back the id it was asked about.  That is
#: what makes the record's task_id OBSERVABLE in the audit's `pin` column,
#: which otherwise reports the pinning task's STATUS rather than its id.
_STATUS_STUB = '#!/usr/bin/env bash\nprintf \'status-%s\\n\' "$1"\n'


def _git_worktree(path: Path) -> None:
    """Make *path* pass the audit's ``_is_git_worktree`` gate."""
    subprocess.run(
        ['git', 'init', '-q', '-b', 'main'],
        cwd=str(path),
        check=True,
        timeout=60,
        env=_sanitized_env(),
    )


def _audit_json(
    base: Path, *, status_cmd: Path, state_dir: Path | None = None,
) -> tuple[dict, str]:
    """Run the SHIPPED warm-lane-audit.sh over *base* and parse its JSON."""
    extra = {'REIFY_LANE_LEAK_STATUS_CMD': str(status_cmd)}
    if state_dir is not None:
        extra['REIFY_WARM_LANE_AUDIT_STATE_DIR'] = str(state_dir)
    proc = subprocess.run(
        [str(AUDIT), '--mount', str(base), '--format', 'json'],
        capture_output=True,
        text=True,
        timeout=180,
        cwd=str(WARM_LANE_SCRIPT_DIR),
        env=_sanitized_env(extra=extra),
    )
    assert proc.returncode == 0, (
        f'warm-lane-audit.sh must never abort (advisory-only); '
        f'rc={proc.returncode} stderr={proc.stderr!r}'
    )
    return json.loads(proc.stdout), proc.stderr


#: One mount covering every branch of the reader: each column, both task-id
#: shapes, and all three UNKNOWN causes.
_AUDIT_LANES: dict[str, dict | str | None] = {
    '_lane-1': {'state': 'assigned', 'task_id': '5551'},
    '_lane-2': {'state': 'in_use', 'task_id': '42'},
    '_lane-3': {'state': 'released', 'task_id': None},
    '_lane-4': {'state': 'quarantined', 'task_id': None},
    '_lane-5': '{"state": "assig',                         # unparseable-record
    '_lane-6': None,                                       # no-readable-record
    '_lane-7': {'state': 'reticulating', 'task_id': '9'},  # unrecognized-state
    '_lane-8': {'state': 'assigned', 'task_id': None},     # null id -> fallback
}


@pytest.fixture
def audit_mount(tmp_path: Path) -> tuple[Path, Path]:
    """A synthetic mount whose lanes are real git worktrees, plus the stub."""
    base = _mount(tmp_path / 'mount', _AUDIT_LANES)
    for lane in _AUDIT_LANES:
        _git_worktree(base / lane)
    status_cmd = tmp_path / 'status-stub.sh'
    status_cmd.write_text(_STATUS_STUB)
    status_cmd.chmod(0o755)
    return base, status_cmd


class TestAuditLaneStateBehaviourIsUnchanged:
    """The audit's observable per-lane verdict survives the extraction.

    Characterization test, written against the PRE-refactor script and required
    to keep passing after it: an "extraction" that changed what an operator
    reads off the audit would not be an extraction.  Every expected value here
    was captured from the reader as it shipped in warm-lane-audit.sh.
    """

    @pytest.mark.parametrize(
        ('lane', 'assigned', 'pin'),
        [
            ('_lane-1', 'ASSIGNED', 'status-5551'),
            ('_lane-2', 'ASSIGNED', 'status-42'),
            ('_lane-3', 'RELEASED', '-'),
            ('_lane-4', 'QUARANTINED', '-'),
            ('_lane-5', 'UNKNOWN', '-'),
            ('_lane-6', 'UNKNOWN', '-'),
            ('_lane-7', 'UNKNOWN', '-'),
            # `"task_id": null` on an ASSIGNED lane: the pin falls back to the
            # branch-derived id, which is absent here, so the column reports
            # `unknown` rather than inventing a holder.
            ('_lane-8', 'ASSIGNED', 'unknown'),
        ],
    )
    def test_assigned_column_and_pin(
        self,
        audit_mount: tuple[Path, Path],
        lane: str,
        assigned: str,
        pin: str,
    ) -> None:
        base, status_cmd = audit_mount
        report, _ = _audit_json(base, status_cmd=status_cmd)
        rows = {row['lane']: row for row in report['lanes']}
        assert lane in rows, f'{lane} missing from the report: {sorted(rows)}'
        assert rows[lane]['assigned'] == assigned, rows[lane]
        assert rows[lane]['pin'] == pin, rows[lane]

    @pytest.mark.parametrize(
        ('lane', 'cause'),
        [
            ('_lane-5', 'unparseable-record'),
            ('_lane-6', 'no-readable-record'),
            ('_lane-7', 'unrecognized-state:reticulating'),
        ],
    )
    def test_the_three_unknown_causes_are_still_named_on_stderr(
        self, audit_mount: tuple[Path, Path], lane: str, cause: str,
    ) -> None:
        """All three causes survive, including the one the lib does NOT set.

        ``unrecognized-state:<raw>`` is derived by the audit from a UNKNOWN
        class with a non-empty raw, not published by ``lane_state_read`` — and
        it is the load-bearing one: a mass state_unknown spike carrying one
        repeated raw value is the SCHEMA-DRIFT signal, and no other cause looks
        like that.
        """
        base, status_cmd = audit_mount
        _, stderr = _audit_json(base, status_cmd=status_cmd)
        assert f'lane={lane}: assignment state unknown ({cause})' in stderr, (
            f'the {cause!r} warning for {lane} is gone from stderr:\n{stderr}'
        )

    def test_headroom_counters_still_partition_the_pool(
        self, audit_mount: tuple[Path, Path],
    ) -> None:
        base, status_cmd = audit_mount
        report, _ = _audit_json(base, status_cmd=status_cmd)
        headroom = report['headroom']
        assert headroom['resident'] == len(_AUDIT_LANES), headroom
        assert headroom['assigned'] == 3, headroom       # _lane-1, -2, -8
        assert headroom['quarantined'] == 1, headroom    # _lane-4
        assert headroom['state_unknown'] == 3, headroom  # _lane-5, -6, -7
        assert headroom['pinned'] == 3, headroom

    def test_the_state_dir_override_still_wins(
        self, audit_mount: tuple[Path, Path], tmp_path: Path,
    ) -> None:
        """``REIFY_WARM_LANE_AUDIT_STATE_DIR`` may point outside the mount.

        Documented behaviour the extraction must not silently drop — which is
        exactly what deriving the state dir solely from the lane dir would do.
        """
        base, status_cmd = audit_mount
        elsewhere = tmp_path / 'state-elsewhere'
        elsewhere.mkdir()
        (elsewhere / '_lane-1.json').write_text(
            json.dumps({'state': 'quarantined', 'task_id': '777'}),
        )
        report, _ = _audit_json(base, status_cmd=status_cmd, state_dir=elsewhere)
        rows = {row['lane']: row for row in report['lanes']}
        assert rows['_lane-1']['assigned'] == 'QUARANTINED', (
            f'the override was ignored in favour of the derived default: '
            f'{rows["_lane-1"]}'
        )
        # Every other lane's record lives in the mount's own .lane-state, which
        # the override displaces — so they all go no-readable-record.
        assert rows['_lane-2']['assigned'] == 'UNKNOWN', rows['_lane-2']


class TestAuditReadsThroughTheLib:
    """The INV-5 guard: ONE definition site, and the audit is wired to it.

    The behavioural class above would pass just as well against a second copy
    of the reader living inside the audit — which is precisely the duplication
    this leaf exists to close.  These assertions are what make it an extraction
    rather than an addition.
    """

    #: The distinctive tail of the sed scalar-extraction idiom.  Matching on the
    #: idiom rather than the function NAME is deliberate: a copy that renamed
    #: the function would still be a copy.
    _SCALAR_IDIOM = '[[:space:]]*:[[:space:]]*\\"([^\\"]*)\\".*'

    def test_the_scalar_extraction_idiom_has_exactly_one_definition_site(
        self,
    ) -> None:
        hits = {
            path.name: path.read_text().count(self._SCALAR_IDIOM)
            for path in sorted(WARM_LANE_SCRIPT_DIR.glob('*.sh'))
            if self._SCALAR_IDIOM in path.read_text()
        }
        assert hits == {'lib_lane_state.sh': 1}, (
            'the lane-state record parser must have exactly ONE definition site '
            f'across the shipped warm-lane scripts; found {hits!r}'
        )

    def test_warm_lane_audit_sources_the_lib(self) -> None:
        text = AUDIT.read_text()
        assert 'source "$SCRIPT_DIR/lib_lane_state.sh"' in text, (
            'warm-lane-audit.sh does not source lib_lane_state.sh — its reader '
            'is still its own copy'
        )

    def test_warm_lane_audit_fails_loud_when_the_lib_is_missing(
        self, tmp_path: Path,
    ) -> None:
        """A missing lib is a DEPLOYMENT fault: exit 2, not a degraded run.

        The audit's "never abort" rule is about lane-level data problems (an
        unreadable record degrades that lane to UNKNOWN).  It is not about
        wiring: nothing about the invocation could have avoided an absent
        sibling and no retry fixes it, so this takes warm-lane-gc.sh's
        established exit-2 shape.  Degrading instead would report every lane as
        UNKNOWN — indistinguishable from a real pool-wide state-dir outage.
        """
        staged_dir = tmp_path / 'incomplete-deploy'
        staged_dir.mkdir()
        staged = staged_dir / 'warm-lane-audit.sh'
        staged.write_bytes(AUDIT.read_bytes())
        staged.chmod(0o755)
        # lib_portable.sh travels (it is a different guard's subject); the
        # lane-state lib deliberately does not.
        (staged_dir / 'lib_portable.sh').write_bytes(
            (WARM_LANE_SCRIPT_DIR / 'lib_portable.sh').read_bytes(),
        )
        proc = subprocess.run(
            [str(staged), '--help'],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=str(staged_dir),
            env=_sanitized_env(),
        )
        assert proc.returncode == 2, (
            'an absent lib_lane_state.sh must be the wiring sentinel exit 2, '
            f'not a degraded run; rc={proc.returncode} stderr={proc.stderr!r}'
        )
        assert 'lib_lane_state.sh not found next to warm-lane-audit.sh' in proc.stderr, (
            f'the fail-loud message must name the missing sibling; {proc.stderr!r}'
        )


# ---------------------------------------------------------------------------
# render_protect_glob: PROTECTED_PREFIXES, rendered for a bash consumer
# ---------------------------------------------------------------------------

class TestRenderProtectGlob:
    """The pure renderer that turns the band registry into a sweep's glob.

    ``PROTECTED_PREFIXES`` cannot be text-scraped from bash: five of its keys
    are computed constants and one more is config-driven, so any sed/awk parse
    would silently UNDER-render — and the failure mode of under-rendering is "a
    live managed worktree is no longer protected from the reaper".  A real
    import is the only faithful read, and this is what it renders.
    """

    def test_a_prefix_key_renders_as_a_glob_and_an_exact_name_verbatim(
        self,
    ) -> None:
        """The two documented key semantics, and nothing invented on top.

        ``git_ops.py``'s registry comment defines them: a key ending in ``-`` is
        a PREFIX (matched with ``str.startswith``); a key NOT ending in ``-`` is
        an EXACT worktree name (matched with ``==``).  Rendering an exact name
        as ``<name>*`` would silently widen the protected set — and rendering a
        prefix verbatim would silently narrow it, which is the direction that
        gets a live worktree reclaimed.
        """
        from orchestrator.git_ops import render_protect_glob

        rendered = render_protect_glob(
            {'_merge-': 'merge-queue', '_merge-verify': 'persistent-merge-verify'},
        )
        assert rendered == '_merge-*,_merge-verify', rendered

    def test_owned_bands_are_excluded(self) -> None:
        from orchestrator.git_ops import render_protect_glob

        rendered = render_protect_glob(
            {'_lane-': 'warm-lane-pool', '_merge-': 'merge-queue'},
            owned=('_lane-',),
        )
        assert rendered == '_merge-*', rendered

    def test_the_pool_bands_are_excluded_under_the_owned_pool_constant(
        self,
    ) -> None:
        """LOAD-BEARING, not cosmetic.

        A naive render would hand ``warm-lane-gc.sh`` ``_lane-*,_spec-*`` as
        PROTECTED.  gc would then skip every pool lane in both passes, reclaim
        would stop entirely, and the pool would accrete straight back to the
        2026-07-10 ENOSPC outage the sweep exists to prevent.
        """
        from orchestrator.git_ops import (
            PROTECT_GLOB_OWNED_POOL_BANDS,
            render_protect_glob,
        )

        rendered = render_protect_glob(owned=PROTECT_GLOB_OWNED_POOL_BANDS)
        bands = rendered.split(',')
        assert '_lane-*' not in bands, rendered
        assert '_spec-*' not in bands, rendered
        assert set(PROTECT_GLOB_OWNED_POOL_BANDS) == {'_lane-', '_spec-'}, (
            f'the owned-pool band set changed: {PROTECT_GLOB_OWNED_POOL_BANDS!r}'
        )

    def test_output_is_comma_joined_in_registry_order_and_stable(self) -> None:
        from orchestrator.git_ops import PROTECTED_PREFIXES, render_protect_glob

        first = render_protect_glob()
        assert first == render_protect_glob(), 'render is not deterministic'
        assert ' ' not in first, f'the glob must carry no spaces: {first!r}'

        # Registry order, not sorted order — a bash consumer splits on comma and
        # the order is what an operator diffs against the previous default.
        registry_order = [
            key if not key.endswith('-') else f'{key}*' for key in PROTECTED_PREFIXES
        ]
        rendered = first.split(',')
        assert rendered[: len(registry_order)] == registry_order, (
            f'rendered order {rendered!r} does not follow PROTECTED_PREFIXES '
            f'order {registry_order!r}'
        )

    def test_no_mapping_renders_every_registry_key_plus_the_default_iact_band(
        self,
    ) -> None:
        """``None`` means the DEFAULT band map, iact band included.

        A module constant alone cannot capture the authoritative map — the iact
        band is config-shaped — so the renderer's default has to come from
        ``default_protected_prefixes()`` rather than ``PROTECTED_PREFIXES``.
        """
        from orchestrator.git_ops import (
            PROTECTED_PREFIXES,
            default_protected_prefixes,
            render_protect_glob,
        )

        rendered = set(render_protect_glob().split(','))
        for key in PROTECTED_PREFIXES:
            expected = f'{key}*' if key.endswith('-') else key
            assert expected in rendered, f'{key!r} is missing from {rendered!r}'
        assert '_iact-*' in rendered, (
            f'the default interactive band is missing from {rendered!r}'
        )
        assert default_protected_prefixes()['_iact-'] == 'interactive'
        assert set(default_protected_prefixes()) == set(PROTECTED_PREFIXES) | {
            '_iact-',
        }

    def test_default_protected_prefixes_does_not_mutate_the_registry(self) -> None:
        from orchestrator.git_ops import PROTECTED_PREFIXES, default_protected_prefixes

        before = dict(PROTECTED_PREFIXES)
        merged = default_protected_prefixes()
        merged['_scribble-'] = 'nope'
        assert dict(PROTECTED_PREFIXES) == before, (
            'default_protected_prefixes() returned a view of the module registry'
        )


@pytest.fixture
def git_ops(tmp_path: Path):
    """A bare ``GitOps`` — ``protected_prefixes()`` reads only ``self.config``.

    Deliberately local rather than reusing ``test_git_ops.py``'s fixture, which
    drags in a real initialized repo this contract does not need.
    """
    from orchestrator.config import GitConfig
    from orchestrator.git_ops import GitOps

    return GitOps(GitConfig(), tmp_path)


class TestProtectedPrefixesInstanceViewIsUnchanged:
    """``GitOps.protected_prefixes()`` keeps its per-instance contract.

    It is refactored onto ``default_protected_prefixes()`` so the static-
    registry + iact-band merge exists in ONE place, but the observable answer —
    including a per-deployment ``iact_prefix`` override winning — must not move.
    """

    def test_returns_the_registry_merged_with_this_instances_iact_band(
        self, git_ops,
    ) -> None:
        from orchestrator.git_ops import PROTECTED_PREFIXES

        prefixes = git_ops.protected_prefixes()
        for key, owner in PROTECTED_PREFIXES.items():
            assert prefixes[key] == owner, key
        assert prefixes[git_ops.config.iact_prefix] == 'interactive'

    def test_an_overridden_iact_prefix_still_wins(self, git_ops) -> None:
        from orchestrator.git_ops import default_protected_prefixes

        git_ops.config.iact_prefix = '_custom-iact-'
        prefixes = git_ops.protected_prefixes()
        assert prefixes['_custom-iact-'] == 'interactive', prefixes
        assert '_iact-' not in prefixes or prefixes.get('_iact-') != 'interactive', (
            'the DEFAULT iact band leaked into an instance that overrode it — '
            f'{prefixes!r}'
        )
        # The default map is unaffected by the instance override.
        assert default_protected_prefixes()['_iact-'] == 'interactive'


# ---------------------------------------------------------------------------
# lane_protect_glob — the bash -> python bridge
# ---------------------------------------------------------------------------

#: `lane_protect_glob` pays a python3 start plus the `orchestrator.git_ops`
#: import chain.  Measured on this host under fleet load: ~2.4s warm, ~10s cold.
#: The ceiling is deliberately far above both — a timeout here would be a flaky
#: failure indistinguishable from the real bridge break the test exists to catch.
_BRIDGE_TIMEOUT = 120


def _stub_path_dir(tmp_path: Path, name: str, *, body: str | None = None) -> Path:
    """A directory fit to be the WHOLE ``PATH``, holding at most one executable.

    With *body* ``None`` the directory is EMPTY, which is how "``python3`` is
    absent" is expressed — the systemd-timer reading of this failure, where the
    unit's ``PATH`` need not carry the interpreter the interactive shell has.
    """
    stub = tmp_path / f'stub-bin-{name}'
    stub.mkdir(parents=True, exist_ok=True)
    if body is not None:
        exe = stub / name
        exe.write_text(body)
        exe.chmod(0o755)
    return stub


def _warn_lines(stderr: str) -> list[str]:
    """The ``[warn]``-prefixed lines, ignoring any other stderr noise.

    Bash's own ``python3: command not found`` is not part of the contract — the
    library's ONE attributable warning is.
    """
    return [line for line in stderr.splitlines() if line.lstrip().startswith('[warn]')]


#: The lib's own in-tree interpreter preference, resolved the same way it does.
#: ``WARM_LANE_SCRIPT_DIR`` is ``<root>/orchestrator/scripts/warm-lane``.
_REPO_ROOT = WARM_LANE_SCRIPT_DIR.parent.parent.parent
_IN_TREE_PYTHON = _REPO_ROOT / '.venv' / 'bin' / 'python3'

#: A checkout with no ``.venv`` is a real configuration (a fresh clone before
#: ``uv sync``), but this one is NOT guaranteed to have one, so the cases that
#: turn on its presence skip rather than assert a host property.
_needs_in_tree_venv = pytest.mark.skipif(
    not _IN_TREE_PYTHON.is_file(),
    reason='no in-tree .venv/bin/python3 in this checkout',
)


def _system_python_lacks_deps() -> bool:
    """Is ``/usr/bin/python3`` a REAL interpreter that cannot import pydantic?

    The middle case between the two shapes the other bridge cases cover — the
    fully-capable venv interpreter, and a stub that is not an interpreter at
    all.  It is the shape a ``systemd`` unit with a bare ``PATH=/usr/bin:/bin``
    actually gets, and the one that used to reduce the bridge to its static
    fallback on every sweep.
    """
    system = Path('/usr/bin/python3')
    if not system.is_file():
        return False
    probe = subprocess.run(
        [str(system), '-c', 'import pydantic'],
        capture_output=True, text=True, timeout=60,
    )
    return probe.returncode != 0


def _rootless_checkout(tmp_path: Path, *, witness: bool = True) -> Path:
    """A synthetic repo root: real ``src`` trees, and deliberately NO ``.venv``.

    The three ``src`` roots are SYMLINKED to this checkout's own rather than
    copied, so the only thing that differs from the real root is the absence of
    an in-tree interpreter — which is what makes a stubbed ``PATH`` govern the
    bridge again.  Without this the venv preference (rightly) wins and the stub
    is never consulted, so the fail-loud cases would pass vacuously.

    Cases point the SHIPPED lib at this root by assigning
    ``_LANE_STATE_REPO_ROOT`` after sourcing.  That is the one white-box reach
    in this file, and it is deliberate: the alternative is a fixture COPY of the
    library, and every case here exists to exercise the bytes that ship.

    With *witness* false the root carries no ``orchestrator/src`` at all — "the
    path arithmetic landed somewhere that is not a dark-factory checkout".
    """
    root = tmp_path / 'synthetic-checkout'
    root.mkdir(parents=True, exist_ok=True)
    if witness:
        for package in ('orchestrator', 'shared', 'escalation'):
            (root / package).mkdir(exist_ok=True)
            (root / package / 'src').symlink_to(_REPO_ROOT / package / 'src')
    assert not (root / '.venv').exists()
    return root


def _at_root(root: Path | str, snippet: str) -> str:
    """*snippet*, run against a lib whose repo root has been repointed.

    *root* is taken as a raw string, so ``''`` expresses "the resolution
    produced nothing" — ``Path('')`` would quietly become ``'.'``.
    """
    return f'_LANE_STATE_REPO_ROOT={shlex.quote(str(root))}\n{snippet}'


class TestLaneProtectGlobBridge:
    """``lane_protect_glob`` is the "readable from bash" half of this leaf.

    ``PROTECTED_PREFIXES`` cannot be faithfully text-scraped — five of its keys
    are computed constants and the ``_iact-`` band is config-driven — so the
    bridge shells a real import.  These cases run it end to end against the real
    shipped repo layout, from a HOSTILE cwd and with the resolution-hostile env
    keys stripped, so a pass cannot be an artifact of the ambient checkout.
    """

    def test_owned_pool_bands_render_exactly_as_python_computes_them(
        self, tmp_path: Path,
    ) -> None:
        """The contract the whole leaf exists for: bash sees what python sees."""
        from orchestrator.git_ops import (
            PROTECT_GLOB_OWNED_POOL_BANDS,
            render_protect_glob,
        )

        expected = render_protect_glob(owned=PROTECT_GLOB_OWNED_POOL_BANDS)
        proc = _run_sourced(
            'lane_protect_glob _lane- _spec-', cwd=tmp_path, timeout=_BRIDGE_TIMEOUT,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == expected, (
            f'bash rendered {proc.stdout.strip()!r}, python renders {expected!r}'
        )
        assert _warn_lines(proc.stderr) == [], proc.stderr
        # The load-bearing exclusion: handing a pool sweep its own bands as
        # PROTECTED would stop reclaim outright (2026-07-10 ENOSPC).
        rendered = set(proc.stdout.strip().split(','))
        assert '_lane-*' not in rendered and '_spec-*' not in rendered, rendered

    def test_with_no_arguments_it_renders_the_full_set(self, tmp_path: Path) -> None:
        """No ``owned`` means nothing is excluded — including the pool bands."""
        from orchestrator.git_ops import render_protect_glob

        proc = _run_sourced(
            'lane_protect_glob', cwd=tmp_path, timeout=_BRIDGE_TIMEOUT,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == render_protect_glob()
        rendered = set(proc.stdout.strip().split(','))
        assert {'_lane-*', '_spec-*'} <= rendered, rendered

    @pytest.mark.parametrize(
        ('label', 'body'),
        [
            ('python3-absent', None),
            ('python3-exits-nonzero', '#!/bin/sh\nexit 1\n'),
            ('python3-prints-nothing', '#!/bin/sh\nexit 0\n'),
        ],
    )
    def test_a_broken_bridge_fails_loud_and_never_answers_empty(
        self, tmp_path: Path, label: str, body: str | None,
    ) -> None:
        """Fail-open, but NEVER silently.

        An empty stdout with a zero exit would read downstream as "nothing is
        protected" — the exact silent widening of a reclaim sweep this leaf
        exists to close.  So a broken bridge prints nothing, returns non-zero
        (which aborts the ``set -euo pipefail`` callers rather than letting them
        proceed unprotected) and leaves exactly ONE attributable ``[warn]``
        line, the same warn-loud/fail-open stance ``_live_refs_env_probe``
        already established in this directory.

        Run against a venv-less synthetic root, because a stubbed ``PATH`` alone
        no longer breaks the bridge: the in-tree interpreter is preferred and
        would (correctly) render right past the stub, so these cases would pass
        while exercising nothing.
        """
        stub = _stub_path_dir(tmp_path, 'python3', body=body)
        proc = _run_sourced(
            _at_root(_rootless_checkout(tmp_path), 'lane_protect_glob _lane- _spec-'),
            cwd=tmp_path,
            env=_sanitized_env(extra={'PATH': str(stub)}),
            timeout=_BRIDGE_TIMEOUT,
        )
        assert proc.returncode != 0, (
            f'{label}: a broken bridge returned 0 — a caller checking only the '
            f'exit status would treat {proc.stdout!r} as authoritative'
        )
        assert proc.stdout.strip() == '', f'{label}: {proc.stdout!r}'
        warns = _warn_lines(proc.stderr)
        assert len(warns) == 1, f'{label}: expected exactly one [warn], got {warns!r}'
        assert 'python3' in warns[0], f'{label}: warning does not name the stage: {warns[0]!r}'

    def test_without_an_in_tree_venv_it_falls_back_to_path_python3(
        self, tmp_path: Path,
    ) -> None:
        """The venv is a PREFERENCE, not a requirement.

        A checkout that has not been ``uv sync``'d has no in-tree interpreter,
        and a capable ``PATH`` ``python3`` is then the only candidate left.  This
        also pins that the synthetic root the fail-loud cases above run against
        is faithful: the bridge works there whenever an interpreter does, so
        those cases fail for the reason they name and not because the root is
        broken.
        """
        from orchestrator.git_ops import (
            PROTECT_GLOB_OWNED_POOL_BANDS,
            render_protect_glob,
        )

        proc = _run_sourced(
            _at_root(_rootless_checkout(tmp_path), 'lane_protect_glob _lane- _spec-'),
            cwd=tmp_path,
            timeout=_BRIDGE_TIMEOUT,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == render_protect_glob(
            owned=PROTECT_GLOB_OWNED_POOL_BANDS,
        )
        assert _warn_lines(proc.stderr) == [], proc.stderr

    @_needs_in_tree_venv
    def test_the_in_tree_venv_is_preferred_over_a_hostile_path_python3(
        self, tmp_path: Path,
    ) -> None:
        """A ``PATH`` interpreter that cannot do the job must not win.

        The preference is stated as "prefer the venv", so the pin has to be a
        ``PATH`` ``python3`` that WOULD fail if it were consulted — a mere
        absent one would also pass under a "PATH first, venv second" order and
        prove nothing about which came first.
        """
        from orchestrator.git_ops import (
            PROTECT_GLOB_OWNED_POOL_BANDS,
            render_protect_glob,
        )

        stub = _stub_path_dir(tmp_path, 'python3', body='#!/bin/sh\nexit 1\n')
        proc = _run_sourced(
            'lane_protect_glob _lane- _spec-',
            cwd=tmp_path,
            env=_sanitized_env(extra={'PATH': str(stub)}),
            timeout=_BRIDGE_TIMEOUT,
        )
        assert proc.returncode == 0, (
            'the bridge consulted the hostile PATH python3 instead of the '
            f'in-tree venv: {proc.stderr}'
        )
        assert proc.stdout.strip() == render_protect_glob(
            owned=PROTECT_GLOB_OWNED_POOL_BANDS,
        )
        assert _warn_lines(proc.stderr) == [], proc.stderr

    @_needs_in_tree_venv
    @pytest.mark.skipif(
        not _system_python_lacks_deps(),
        reason='/usr/bin/python3 is absent or can already import pydantic',
    )
    def test_a_dependency_less_system_interpreter_does_not_degrade_the_sweep(
        self, tmp_path: Path,
    ) -> None:
        """The realistic middle case: a REAL interpreter without the deps.

        ``PATH=/usr/bin:/bin`` is the shape a ``systemd`` unit's environment
        actually has, and this lib's stated invocation paths (the audit timer,
        the disk-pressure sweep) run there.  ``orchestrator.git_ops``
        transitively imports pydantic, so that interpreter raises
        ``ModuleNotFoundError`` — which used to warn and degrade to the static
        fallback on EVERY sweep: permanently reduced while teaching operators
        that ``[warn]`` is noise.  Preferring the in-tree venv makes the same
        environment render authoritatively.
        """
        from orchestrator.git_ops import (
            PROTECT_GLOB_OWNED_POOL_BANDS,
            render_protect_glob,
        )

        proc = _run_sourced(
            'lane_protect_glob _lane- _spec-',
            cwd=tmp_path,
            env=_sanitized_env(extra={'PATH': '/usr/bin:/bin'}),
            timeout=_BRIDGE_TIMEOUT,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == render_protect_glob(
            owned=PROTECT_GLOB_OWNED_POOL_BANDS,
        )
        assert _warn_lines(proc.stderr) == [], proc.stderr

    def test_a_root_that_is_not_a_dark_factory_checkout_degrades_loudly(
        self, tmp_path: Path,
    ) -> None:
        """Wrong root -> ONE attributable warning, never a plausible answer.

        These scripts are relocatable (``GitOps._project_script`` prefers a
        project-local override copy), so a copy deployed at a different depth
        aims the three-levels-up arithmetic at an unrelated directory.  ``cd``
        succeeds on almost anything, so the resolution cannot self-report — it
        has to be probed against a witness file.  Degrading here is the whole
        point: a glob rendered from SOMEONE ELSE'S registry, returned with exit
        0, is authoritative-looking wrong data.
        """
        root = _rootless_checkout(tmp_path, witness=False)
        proc = _run_sourced(
            _at_root(root, 'lane_protect_glob _lane- _spec-'),
            cwd=tmp_path,
            timeout=_BRIDGE_TIMEOUT,
        )
        assert proc.returncode != 0, proc.stdout
        assert proc.stdout.strip() == ''
        warns = _warn_lines(proc.stderr)
        assert len(warns) == 1, warns
        assert 'orchestrator/src/orchestrator/git_ops.py' in warns[0], warns[0]
        assert str(root) in warns[0], warns[0]

    def test_an_unresolvable_repo_root_degrades_loudly(self, tmp_path: Path) -> None:
        """The empty-root branch is REACHABLE, and says which resolution failed.

        It only became reachable once the resolution stopped falling back to an
        ascent from the caller's CWD: that fallback answered *something* for
        every input, so a genuinely unresolvable lib dir used to surface as a
        wrong root rather than as no root.
        """
        proc = _run_sourced(
            _at_root('', 'lane_protect_glob'),
            cwd=tmp_path,
            timeout=_BRIDGE_TIMEOUT,
        )
        assert proc.returncode != 0, proc.stdout
        assert proc.stdout.strip() == ''
        warns = _warn_lines(proc.stderr)
        assert len(warns) == 1, warns
        assert '<unresolved repo root>' in warns[0], warns[0]

    def test_a_path_without_dirname_still_resolves_the_repo_root(
        self, tmp_path: Path,
    ) -> None:
        """Source-time resolution must not depend on anything being on ``PATH``.

        ``$(dirname ...)`` would be an external binary, and a ``PATH`` without it
        does NOT error: the substitution yields empty, ``cd ""`` succeeds as a
        no-op, and the lib dir silently becomes the CALLER'S CWD — a wrong root
        that ``cd`` and the witness probe may both accept when the caller happens
        to be sitting in another checkout.  ``cd``/``pwd`` are builtins, so the
        arithmetic needs nothing external.
        """
        empty = _stub_path_dir(tmp_path, 'nothing-here')
        proc = _run_sourced(
            'printf \'%s\\n\' "$_LANE_STATE_LIB_DIR" "$_LANE_STATE_REPO_ROOT"',
            cwd=tmp_path,
            env=_sanitized_env(extra={'PATH': str(empty)}),
        )
        assert proc.returncode == 0, proc.stderr
        lib_dir, repo_root = proc.stdout.split()
        assert Path(lib_dir) == WARM_LANE_SCRIPT_DIR, proc.stdout
        assert Path(repo_root) == _REPO_ROOT, proc.stdout


class TestLaneProtectGlobHonoursTheConfiguredIactBand:
    """The ``_iact-`` band is CONFIG, and the bridge must read the config one.

    Every other registry key is a constant, so rendering them from
    ``PROTECTED_PREFIXES`` cannot be wrong.  ``git.iact_prefix`` can: a
    deployment that renames its interactive band and gets the FIELD DEFAULT
    rendered instead receives a glob that protects a band it never mints and
    omits the band it does — so once leaf γ wires the sweep, the reaper could
    reclaim live interactive worktrees.  ``REIFY_WARM_LANE_IACT_PREFIX`` is how
    the caller names it (the sibling scripts' one env namespace).
    """

    def test_an_overridden_band_reaches_the_bash_render(self, tmp_path: Path) -> None:
        proc = _run_sourced(
            'lane_protect_glob _lane- _spec-',
            cwd=tmp_path,
            env=_sanitized_env_with_test_python3(
                extra={'REIFY_WARM_LANE_IACT_PREFIX': '_int-'},
            ),
            timeout=_BRIDGE_TIMEOUT,
        )
        assert proc.returncode == 0, proc.stderr
        rendered = proc.stdout.strip().split(',')
        assert '_int-*' in rendered, rendered
        # REPLACES rather than adds: protecting a band this deployment never
        # mints is the other half of the same mistake.
        assert '_iact-*' not in rendered, rendered

    def test_an_empty_override_falls_back_to_the_field_default(
        self, tmp_path: Path,
    ) -> None:
        """Empty means "unset", not "a band whose name is empty".

        An empty token would render as an empty element in the comma list, which
        a consumer splitting on ``,`` reads as a pattern rather than as an absent
        one — and an empty pattern is not a harmless no-op to every glob
        implementation.  An exported-but-empty variable is the ordinary shape of
        an unset one in a systemd unit or a wrapper script, so this is the
        default path, not an edge case.
        """
        from orchestrator.git_ops import render_protect_glob

        proc = _run_sourced(
            'lane_protect_glob',
            cwd=tmp_path,
            env=_sanitized_env_with_test_python3(
                extra={'REIFY_WARM_LANE_IACT_PREFIX': ''},
            ),
            timeout=_BRIDGE_TIMEOUT,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.strip() == render_protect_glob()
        assert '' not in proc.stdout.strip().split(','), proc.stdout


# ---------------------------------------------------------------------------
# THE DRIFT TEST — the INV-5 gate
# ---------------------------------------------------------------------------

#: Stands in for "any name in this band".  A literal no real worktree would
#: carry, so a fallback pattern matching it can only be matching the BAND.
_BAND_SENTINEL = 'zzrepresentativezz'


def _representative(band: str) -> str:
    """A concrete directory name that *band* — a RENDERED glob — matches.

    ``_merge-*`` -> ``_merge-<sentinel>``; an exact-name band such as
    ``_merge-verify`` is already concrete and stands for itself.
    """
    return band[:-1] + _BAND_SENTINEL if band.endswith('*') else band


def _uncovered_bands(rendered: str, fallback: str) -> list[str]:
    """Which of *rendered*'s bands NO pattern in *fallback* protects.

    Coverage is by glob match against a representative name rather than string
    equality, because the fallback is allowed to be BROADER than the render:
    ``_merge-verify`` is genuinely covered by ``_merge-*``.  Only a band nothing
    matches is drift, and drift in this direction is the dangerous one — an
    unprotected band means the reaper may remove a live managed worktree.
    """
    patterns = [p for p in fallback.split(',') if p]
    return [
        band
        for band in (b for b in rendered.split(',') if b)
        if not any(
            fnmatch.fnmatchcase(_representative(band), pattern) for pattern in patterns
        )
    ]


def _fallback_band_diff(rendered: str, fallback: str) -> tuple[list[str], list[str]]:
    """(bands only in *rendered*, bands only in *fallback*), each in its own order."""
    rendered_bands = [b for b in rendered.split(',') if b]
    fallback_bands = [b for b in fallback.split(',') if b]
    return (
        [b for b in rendered_bands if b not in fallback_bands],
        [b for b in fallback_bands if b not in rendered_bands],
    )


def _fallback_drift_report(rendered: str, fallback: str) -> str | None:
    """``None`` iff *fallback* is byte-equal to *rendered*, else a fix-it report."""
    if rendered == fallback:
        return None
    only_rendered, only_fallback = _fallback_band_diff(rendered, fallback)
    lines = [
        'LANE_PROTECT_GLOB_FALLBACK is not a verbatim render of PROTECTED_PREFIXES.',
        f'  in the render, missing from the fallback: {only_rendered}',
        f'  in the fallback, missing from the render: {only_fallback}',
    ]
    if not only_rendered and not only_fallback:
        lines.append('  same bands, different order')
    return '\n'.join([
        *lines,
        f'  rendered: {rendered}',
        f'  fallback: {fallback}',
        'Fix: in orchestrator/scripts/warm-lane/lib_lane_state.sh set',
        f"  LANE_PROTECT_GLOB_FALLBACK='{rendered}'",
        'Both gc suites pin REIFY_WARM_LANE_GC_PROTECT_GLOB to it, so until then '
        'they exercise warm-lane-gc.sh with a protect set production never uses.',
    ])


@pytest.fixture
def fallback() -> str:
    """``LANE_PROTECT_GLOB_FALLBACK``, read out of the SHIPPED lib."""
    proc = _run_sourced('printf \'%s\\n\' "${LANE_PROTECT_GLOB_FALLBACK:-}"')
    assert proc.returncode == 0, proc.stderr
    value = proc.stdout.strip()
    assert value, (
        'LANE_PROTECT_GLOB_FALLBACK is unset or empty in the shipped lib — the '
        'python3-outage backstop does not exist, so a bridge failure would '
        'leave a reclaim sweep with nothing to fall back to'
    )
    return value


class TestProtectGlobFallbackDrift:
    """``LANE_PROTECT_GLOB_FALLBACK`` may not drift from ``PROTECTED_PREFIXES``.

    This is the INV-5 gate leaf β exists to ship.  Note WHAT it pins and why
    that is the only useful subject: a glob rendered at runtime from
    ``PROTECTED_PREFIXES`` cannot drift from ``PROTECTED_PREFIXES`` — asserting
    that would be a tautology that passes forever and catches nothing.  The one
    artifact that CAN drift is the static fallback the bash side needs when the
    python bridge fails, so that is what is checked.

    The fallback is retained deliberately rather than deleted to remove the
    drift risk: ``_merge-*`` is ``_merge-verify``'s ONLY gc protection, so a
    systemd-timer sweep must not lose it to a python3 hiccup.  What changes
    versus the hand-copied glob in warm-lane-gc.sh is that the backstop now
    lives in ONE place and is MACHINE-CHECKED, instead of being maintained by a
    comment across a repo boundary.
    """

    def test_every_rendered_band_is_covered_by_the_fallback(self, fallback) -> None:
        from orchestrator.git_ops import (
            PROTECT_GLOB_OWNED_POOL_BANDS,
            render_protect_glob,
        )

        rendered = render_protect_glob(owned=PROTECT_GLOB_OWNED_POOL_BANDS)
        uncovered = _uncovered_bands(rendered, fallback)
        assert uncovered == [], (
            f'PROTECTED_PREFIXES has bands the python3-outage fallback does not '
            f'protect: {uncovered}. Add them to LANE_PROTECT_GLOB_FALLBACK in '
            f'orchestrator/scripts/warm-lane/lib_lane_state.sh — until you do, a '
            f'bridge failure leaves those worktrees reclaimable.\n'
            f'  rendered: {rendered}\n  fallback: {fallback}'
        )

    def test_the_drift_guard_actually_fires(self, fallback, monkeypatch) -> None:
        """The gate must go RED on a new band, not pass vacuously.

        Without this, the coverage assertion above could be green because the
        check is broken rather than because the fallback is complete — and a
        drift gate that cannot fail is worse than none, since it advertises a
        guarantee it is not providing.
        """
        from orchestrator import git_ops

        monkeypatch.setitem(git_ops.PROTECTED_PREFIXES, '_newband-', 'test-only')
        rendered = git_ops.render_protect_glob(
            owned=git_ops.PROTECT_GLOB_OWNED_POOL_BANDS,
        )
        assert '_newband-*' in rendered.split(','), rendered
        uncovered = _uncovered_bands(rendered, fallback)
        assert uncovered == ['_newband-*'], (
            'the coverage check did not flag an unmirrored band — the INV-5 gate '
            f'is not actually gating anything (uncovered={uncovered!r})'
        )

    def test_the_fallback_never_protects_a_band_the_sweep_owns(
        self, fallback,
    ) -> None:
        """A python3 outage must not FREEZE reclaim either.

        Fail-open is a two-sided obligation: the fallback must not lose
        ``_merge-*``, and it must not gain ``_lane-*``/``_spec-*``.  Protecting
        the pool bands would make warm-lane-gc.sh skip every lane in both
        passes, stopping reclaim outright — which is how the pool accreted to
        the 2026-07-10 ENOSPC outage in the first place.
        """
        from orchestrator.git_ops import PROTECT_GLOB_OWNED_POOL_BANDS

        patterns = [p for p in fallback.split(',') if p]
        for band in PROTECT_GLOB_OWNED_POOL_BANDS:
            offenders = [
                p
                for p in patterns
                if fnmatch.fnmatchcase(band + _BAND_SENTINEL, p)
            ]
            assert offenders == [], (
                f'the fallback protects pool band {band!r} via {offenders!r} — a '
                f'python3 outage would freeze reclaim instead of degrading it'
            )


class TestProtectGlobFallbackIsAVerbatimRender:
    """``LANE_PROTECT_GLOB_FALLBACK`` must equal the registry render byte for byte.

    Both gc suites pin ``REIFY_WARM_LANE_GC_PROTECT_GLOB`` to the fallback, which
    is behaviour-neutral only under that equality; production's python3-outage
    backstop needs only :class:`TestProtectGlobFallbackDrift`'s containment.
    """

    @staticmethod
    def _render() -> str:
        from orchestrator import git_ops

        return git_ops.render_protect_glob(owned=git_ops.PROTECT_GLOB_OWNED_POOL_BANDS)

    @staticmethod
    def _swap_registry(monkeypatch, registry: dict[str, str]) -> None:
        """Replace the registry whole: ``delitem``'s undo re-inserts at the END."""
        from orchestrator import git_ops

        monkeypatch.setattr(git_ops, 'PROTECTED_PREFIXES', registry)

    def test_the_fallback_is_a_verbatim_render_of_the_registry(self, fallback) -> None:
        rendered = self._render()
        assert _fallback_drift_report(rendered, fallback) is None, (
            _fallback_drift_report(rendered, fallback)
        )

    def test_the_equality_gate_fires_on_an_unmirrored_new_band(
        self, fallback, monkeypatch,
    ) -> None:
        from orchestrator import git_ops

        monkeypatch.setitem(git_ops.PROTECTED_PREFIXES, '_newband-', 'test-only')
        rendered = self._render()
        assert _fallback_band_diff(rendered, fallback) == (['_newband-*'], [])
        report = _fallback_drift_report(rendered, fallback)
        assert report is not None
        assert '_newband-*' in report, report
        assert f"LANE_PROTECT_GLOB_FALLBACK='{rendered}'" in report, report

    def test_the_equality_gate_catches_a_band_containment_waves_through(
        self, fallback, monkeypatch,
    ) -> None:
        from orchestrator import git_ops

        monkeypatch.setitem(git_ops.PROTECTED_PREFIXES, '_merge-extra', 'test-only')
        rendered = self._render()
        assert _uncovered_bands(rendered, fallback) == []
        assert _fallback_band_diff(rendered, fallback) == (['_merge-extra'], [])
        assert _fallback_drift_report(rendered, fallback) is not None

    def test_the_equality_gate_catches_a_strict_superset_fallback(
        self, fallback, monkeypatch,
    ) -> None:
        from orchestrator import git_ops

        self._swap_registry(monkeypatch, {
            key: owner
            for key, owner in git_ops.PROTECTED_PREFIXES.items()
            if key != '_solo-'
        })
        rendered = self._render()
        assert _uncovered_bands(rendered, fallback) == []
        assert _fallback_band_diff(rendered, fallback) == ([], ['_solo-*'])
        assert _fallback_drift_report(rendered, fallback) is not None

    def test_the_equality_gate_catches_an_order_only_difference(
        self, fallback, monkeypatch,
    ) -> None:
        from orchestrator import git_ops

        registry = dict(git_ops.PROTECTED_PREFIXES)
        moved = registry.pop('_merge-')
        self._swap_registry(monkeypatch, {**registry, '_merge-': moved})
        rendered = self._render()
        assert _fallback_band_diff(rendered, fallback) == ([], [])
        report = _fallback_drift_report(rendered, fallback)
        assert report is not None
        assert 'same bands, different order' in report, report
        assert f"LANE_PROTECT_GLOB_FALLBACK='{rendered}'" in report, report
