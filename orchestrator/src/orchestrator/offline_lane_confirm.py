"""The confirm of a red offline-lane pass, and the typed outcome it ends in.

A red pass ends in exactly one of ``Outage``, ``Confirmed`` or ``Unconfirmable``
(PRD ``plans/offline-lane-red-path-prd.md`` §5.2).  ``confirm`` decides between
the last two from the pass's detect record and one confirm sub-run: it narrows a
structured pytest command to the detection's failing tests and runs them
serially, and otherwise re-runs the whole command and intersects the two runs.
The numeric leg's outcome comes from its confirm alone.

A generic command's failing ids must keep their bracket pairs balanced.  On a
narrowed confirm they must also survive narrowing and re-parsing, and each must
be a failing node of the detection's junit report where that report can say,
because a parametrize id holding whitespace and a bracket can still balance
after the output parse truncates it.
"""

from __future__ import annotations

import asyncio
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from shared.verify_admission import nice_prefix

from orchestrator.offline_lane_records import EndedBy, Leg, ProbeResult, RunRecord
from orchestrator.offline_lane_runs import (
    INFRA_SCOPE,
    RUN_ALL_INFRA_SCRIPT,
    RUN_OFFLINE_DEEP_SCRIPT,
    ConfirmRunner,
    OutputFormat,
    command_cwd,
    junit_failing_node_ids,
)
from orchestrator.verify import (
    FailureKind,
    PytestFailure,
    _serial_confirm_pytest_str,
    _with_junitxml_str,
    _with_pytest_timeout_str,
    node_ids_of,
    reproduced_failures,
)
from orchestrator.verify_cmd import ToolKind, VerifyCmd, parse_config_command, render, scope_to

if TYPE_CHECKING:
    from orchestrator.config import LaneCommand

CONFIRM_TEST_TIMEOUT_SECS = 300
NUMERIC_CONFIRM_IDS_EXIT = 100

# Markers of reify verify.sh's usage()/error text (task 5308): a whole line that
# is exactly ``Usage:`` or ``Options:``, or a ``verify.sh: ERROR`` banner.
# run-offline-deep.sh merges stderr into stdout, so a malformed invocation
# floods the numeric confirm's id list with this text.
_VERIFY_USAGE_MARKER_RE = re.compile(r'^\s*(?:Usage|Options):\s*$|^\s*verify\.sh:\s*ERROR\b')

_T = TypeVar('_T')


class ConfirmMode(StrEnum):
    NARROWED = 'narrowed'
    INTERSECTED = 'intersected'
    LEG_NATIVE = 'leg_native'


class UnconfirmableReason(StrEnum):
    NO_DETECT_RECORD = 'no_detect_record'
    DETECT_SIGNAL_ENDED = 'detect_signal_ended'
    DETECT_TIMED_OUT = 'detect_timed_out'
    DETECT_RED_NAMED_NO_TEST = 'detect_red_named_no_test'
    ID_FAILED_ROUND_TRIP = 'id_failed_round_trip'
    CONFIRM_SIGNAL_ENDED = 'confirm_signal_ended'
    CONFIRM_TIMED_OUT = 'confirm_timed_out'
    CONFIRM_EXITED_NONZERO_NAMING_NO_TEST = 'confirm_exited_nonzero_naming_no_test'
    NUMERIC_EXIT = 'numeric_exit'
    USAGE_TEXT = 'usage_text'


_UNFINISHED_DETECT: Mapping[str, UnconfirmableReason] = {
    EndedBy.SIGNAL: UnconfirmableReason.DETECT_SIGNAL_ENDED,
    EndedBy.TIMEOUT: UnconfirmableReason.DETECT_TIMED_OUT,
}
_UNFINISHED_CONFIRM: Mapping[str, UnconfirmableReason] = {
    EndedBy.SIGNAL: UnconfirmableReason.CONFIRM_SIGNAL_ENDED,
    EndedBy.TIMEOUT: UnconfirmableReason.CONFIRM_TIMED_OUT,
}


@dataclass(frozen=True)
class Confirmed:
    """``reproduced``, ``cleared`` and ``inconclusive`` partition the detection's failing nodes, in detection order.

    LEG_NATIVE is the exception: ``reproduced`` is what the confirm printed, and the other two are empty.
    """

    mode: ConfirmMode
    reproduced: tuple[str, ...]
    cleared: tuple[str, ...]
    inconclusive: tuple[str, ...]


@dataclass(frozen=True)
class Unconfirmable:
    reason: UnconfirmableReason
    detail: str


@dataclass(frozen=True)
class Outage:
    probe: ProbeResult


PassOutcome = Outage | Confirmed | Unconfirmable


def _unfinished(record: RunRecord, reasons: Mapping[str, UnconfirmableReason]) -> Unconfirmable | None:
    """Why *record* is no evidence at all, when its run was cut off rather than ending on its own."""
    reason = reasons.get(record.ended_by)
    return None if reason is None else Unconfirmable(reason, str(record.returncode))


def outcome_to_json(outcome: PassOutcome) -> dict[str, Any]:
    match outcome:
        case Confirmed():
            return {
                'arm': 'confirmed',
                'mode': outcome.mode.value,
                'reproduced': list(outcome.reproduced),
                'cleared': list(outcome.cleared),
                'inconclusive': list(outcome.inconclusive),
            }
        case Unconfirmable():
            return {'arm': 'unconfirmable', 'reason': outcome.reason.value, 'detail': outcome.detail}
        case Outage():
            return {'arm': 'outage', 'probe': asdict(outcome.probe)}


def _field(payload: Mapping[str, Any], key: str, expected: type[_T]) -> _T:
    value = payload.get(key)
    if not isinstance(value, expected):
        raise ValueError(f'pass outcome {key!r} must be {expected.__name__}, got {value!r}')
    return value


def _nodes(payload: Mapping[str, Any], key: str) -> tuple[str, ...]:
    nodes = _field(payload, key, list)
    if not all(isinstance(node, str) for node in nodes):
        raise ValueError(f'pass outcome {key!r} must list strings')
    return tuple(nodes)


def outcome_from_json(payload: Mapping[str, Any]) -> PassOutcome:
    """The inverse of :func:`outcome_to_json`; ``ValueError`` on a malformed payload."""
    match _field(payload, 'arm', str):
        case 'confirmed':
            return Confirmed(
                ConfirmMode(_field(payload, 'mode', str)),
                _nodes(payload, 'reproduced'),
                _nodes(payload, 'cleared'),
                _nodes(payload, 'inconclusive'),
            )
        case 'unconfirmable':
            return Unconfirmable(
                UnconfirmableReason(_field(payload, 'reason', str)), _field(payload, 'detail', str),
            )
        case 'outage':
            return Outage(ProbeResult.from_json(payload.get('probe')))
        case arm:
            raise ValueError(f'unknown pass outcome arm {arm!r}')


@dataclass(frozen=True)
class ConfirmTarget:
    """What a pass confirms: a generic lane command, or one of the two legacy legs."""

    leg: Leg
    worktree: Path
    command: LaneCommand | None

    def __post_init__(self) -> None:
        if (self.leg is Leg.GENERIC) != (self.command is not None):
            raise ValueError(f'a {self.leg} confirm target takes a command exactly when it is generic')

    @classmethod
    def generic(cls, command: LaneCommand, worktree: Path) -> ConfirmTarget:
        return cls(Leg.GENERIC, worktree, command)

    @classmethod
    def numeric(cls, worktree: Path) -> ConfirmTarget:
        return cls(Leg.NUMERIC, worktree, None)

    @classmethod
    def infra(cls, worktree: Path) -> ConfirmTarget:
        return cls(Leg.INFRA, worktree, None)


def _narrowable(parsed: VerifyCmd) -> bool:
    return parsed.tool is ToolKind.PYTEST and parsed.raw is None


def _narrowed(cmd: LaneCommand, ids: Sequence[str]) -> str:
    return render(scope_to(parse_config_command(cmd.command), list(ids)))


def serial_confirm_command(
    cmd: LaneCommand, ids: Sequence[str], *, invocation_dir: Path, junit_path: Path,
) -> str:
    """The narrowed confirm of *ids*: serial, with a per-test timeout, writing junit to *junit_path*."""
    narrowed = _narrowed(cmd, ids)
    serial = _serial_confirm_pytest_str(narrowed, invocation_dir=invocation_dir) or narrowed
    timed = _with_pytest_timeout_str(serial, CONFIRM_TEST_TIMEOUT_SECS, invocation_dir=invocation_dir) or serial
    return _with_junitxml_str(timed, str(junit_path)) or timed


def reproduce_line(cmd: LaneCommand, ids: Sequence[str]) -> str | None:
    """The line a person runs to reproduce *ids* of *cmd*; ``None`` when *cmd* cannot be narrowed."""
    if not _narrowable(parse_config_command(cmd.command)):
        return None
    return f'cd {shlex.quote(cmd.cwd)} && {_narrowed(cmd, ids)}'


def confirm_mode(cmd: LaneCommand, detect: RunRecord) -> ConfirmMode:
    if _narrowable(parse_config_command(cmd.command)) and detect.ids_available:
        return ConfirmMode.NARROWED
    return ConfirmMode.INTERSECTED


_BRACKET_DEPTH = {'[': 1, ']': -1}


def _brackets_balance(node_id: str) -> bool:
    depth = 0
    for char in node_id:
        depth += _BRACKET_DEPTH.get(char, 0)
        if depth < 0:
            return False
    return depth == 0


def _first_unbalanced(ids: Sequence[str]) -> str | None:
    return next((node_id for node_id in ids if not _brackets_balance(node_id)), None)


def round_trip_failure(cmd: LaneCommand, ids: Sequence[str]) -> str | None:
    """The first of *ids* that does not survive narrowing *cmd* to it and re-parsing; ``None`` when all do."""
    parsed = parse_config_command(cmd.command)
    for node_id in ids:
        reparsed = parse_config_command(render(scope_to(parsed, [node_id])))
        if not _brackets_balance(node_id) or reparsed.targets != (node_id,):
            return node_id
    return None


async def _first_not_failing_in_junit(ids: Sequence[str], detect: RunRecord, cwd: Path) -> str | None:
    """The first of *ids* *detect*'s junit report does not name as failing; ``None`` if it names all or cannot say."""
    if detect.junit_path is None:
        return None
    failing = await asyncio.to_thread(junit_failing_node_ids, Path(detect.junit_path), cwd)
    if failing is None:
        return None
    return next((node_id for node_id in ids if node_id not in failing), None)


def _as_pytest_failures(record: RunRecord) -> tuple[PytestFailure, ...]:
    return tuple(
        PytestFailure(failure.node, FailureKind(failure.kind), failure.first_line)
        for failure in record.failures
    )


class _Verdict(StrEnum):
    REPRODUCED = 'reproduced'
    CLEARED = 'cleared'
    INCONCLUSIVE = 'inconclusive'


class InconclusiveReason(StrEnum):
    CONFIRM_KIND_DIFFERS = 'confirm_kind_differs'
    CONFIRM_DID_NOT_PASS = 'confirm_did_not_pass'
    CONFIRM_SESSION_INCOMPLETE = 'confirm_session_incomplete'


def inconclusive_reason(node: str, rerun: RunRecord) -> InconclusiveReason | None:
    """Why *rerun* leaves *node*, which it did not reproduce, inconclusive; ``None`` when it clears it."""
    if any(failure.node == node for failure in rerun.failures):
        return InconclusiveReason.CONFIRM_KIND_DIFFERS
    if rerun.outcomes is not None:
        return None if rerun.outcomes.get(node) == 'passed' else InconclusiveReason.CONFIRM_DID_NOT_PASS
    return None if rerun.session_complete else InconclusiveReason.CONFIRM_SESSION_INCOMPLETE


def _verdict(node: str, reproduced: set[str], rerun: RunRecord) -> _Verdict:
    if node in reproduced:
        return _Verdict.REPRODUCED
    return _Verdict.CLEARED if inconclusive_reason(node, rerun) is None else _Verdict.INCONCLUSIVE


def _nodes_with(verdicts: Mapping[str, _Verdict], wanted: _Verdict) -> tuple[str, ...]:
    return tuple(node for node, verdict in verdicts.items() if verdict is wanted)


def partition(
    detect: RunRecord, rerun: RunRecord,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """``(reproduced, cleared, inconclusive)`` over *detect*'s failing nodes, in detection order.

    Reproduced: *rerun* fails the node with a compatible kind
    (``orchestrator/src/orchestrator/verify.py::reproduced_failures``).
    Otherwise, where *rerun* has per-test evidence, the node is cleared only when
    that evidence says it passed: a skip, or no entry at all (pytest stopped the
    session before running it), is inconclusive.  Without per-test evidence it is
    cleared when *rerun* completed its session, else inconclusive.  A node *rerun*
    names with an incompatible kind is inconclusive.
    """
    original = _as_pytest_failures(detect)
    reproduced = {f.node_id for f in reproduced_failures(original, _as_pytest_failures(rerun))}
    verdicts = {node: _verdict(node, reproduced, rerun) for node in node_ids_of(original)}
    return (
        _nodes_with(verdicts, _Verdict.REPRODUCED),
        _nodes_with(verdicts, _Verdict.CLEARED),
        _nodes_with(verdicts, _Verdict.INCONCLUSIVE),
    )


def _compared(mode: ConfirmMode, detect: RunRecord, rerun: RunRecord) -> Confirmed | Unconfirmable:
    unfinished = _unfinished(rerun, _UNFINISHED_CONFIRM)
    if unfinished is not None:
        return unfinished
    if rerun.returncode != 0 and not rerun.failures:
        return Unconfirmable(
            UnconfirmableReason.CONFIRM_EXITED_NONZERO_NAMING_NO_TEST, str(rerun.returncode),
        )
    reproduced, cleared, inconclusive = partition(detect, rerun)
    return Confirmed(mode, reproduced, cleared, inconclusive)


async def _confirm_generic(
    cmd: LaneCommand, worktree: Path, detect: RunRecord, runner: ConfirmRunner,
) -> Confirmed | Unconfirmable:
    run_cwd = command_cwd(worktree, cmd)
    mode = confirm_mode(cmd, detect)
    ids = node_ids_of(_as_pytest_failures(detect))
    narrowed = mode is ConfirmMode.NARROWED
    if narrowed:
        failing_id = round_trip_failure(cmd, ids) or await _first_not_failing_in_junit(ids, detect, run_cwd)
    else:
        failing_id = _first_unbalanced(ids)
    if failing_id is not None:
        return Unconfirmable(UnconfirmableReason.ID_FAILED_ROUND_TRIP, failing_id)
    if narrowed:
        junit_path = runner.junit_path
        command = serial_confirm_command(cmd, ids, invocation_dir=run_cwd, junit_path=junit_path)
    else:
        junit_path = None
        command = _serial_confirm_pytest_str(cmd.command, invocation_dir=run_cwd) or cmd.command
    launched = await runner(
        [*nice_prefix('background'), 'sh', '-c', command],
        cwd=run_cwd,
        output_format=OutputFormat.PYTEST,
        junit_path=junit_path,
    )
    return _compared(mode, detect, launched.record)


def _usage_marker(text: str) -> str | None:
    return next(
        (line.strip() for line in text.splitlines() if _VERIFY_USAGE_MARKER_RE.search(line)), None,
    )


def _printed_ids(text: str) -> tuple[str, ...]:
    return tuple(line.strip() for line in text.splitlines() if line.strip())


async def _confirm_numeric(worktree: Path, runner: ConfirmRunner) -> Confirmed | Unconfirmable:
    launched = await runner(
        [RUN_OFFLINE_DEEP_SCRIPT, '--test-threads=1', '--confirm-failed'],
        cwd=worktree,
        output_format=OutputFormat.OPAQUE,
        junit_path=None,
    )
    record = launched.record
    unfinished = _unfinished(record, _UNFINISHED_CONFIRM)
    if unfinished is not None:
        return unfinished
    marker = _usage_marker(launched.text)
    if marker is not None:
        return Unconfirmable(UnconfirmableReason.USAGE_TEXT, marker)
    if record.returncode == NUMERIC_CONFIRM_IDS_EXIT:
        return Confirmed(ConfirmMode.LEG_NATIVE, _printed_ids(launched.text), (), ())
    if record.returncode == 0:
        return Confirmed(ConfirmMode.LEG_NATIVE, (), (), ())
    return Unconfirmable(UnconfirmableReason.NUMERIC_EXIT, str(record.returncode))


async def _confirm_infra(
    worktree: Path, detect: RunRecord, runner: ConfirmRunner,
) -> Confirmed | Unconfirmable:
    launched = await runner(
        [RUN_ALL_INFRA_SCRIPT, '--scope', INFRA_SCOPE],
        cwd=worktree,
        output_format=OutputFormat.INFRA,
        junit_path=None,
    )
    return _compared(ConfirmMode.INTERSECTED, detect, launched.record)


async def confirm(
    target: ConfirmTarget, detect: RunRecord | None, runner: ConfirmRunner,
) -> Confirmed | Unconfirmable:
    """Confirm a red pass of *target* whose detection left *detect*, running one confirm through *runner*."""
    if detect is None:
        return Unconfirmable(UnconfirmableReason.NO_DETECT_RECORD, '')
    unfinished = _unfinished(detect, _UNFINISHED_DETECT)
    if unfinished is not None:
        return unfinished
    if target.leg is not Leg.NUMERIC and not detect.failures:
        return Unconfirmable(UnconfirmableReason.DETECT_RED_NAMED_NO_TEST, str(detect.returncode))
    if target.command is not None:
        return await _confirm_generic(target.command, target.worktree, detect, runner)
    if target.leg is Leg.NUMERIC:
        return await _confirm_numeric(target.worktree, runner)
    return await _confirm_infra(target.worktree, detect, runner)

