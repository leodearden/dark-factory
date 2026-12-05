"""Tests for scripts/repair_wiped_metadata_files.py — the WRITE counterpart to
the read-only audit of the DONE-path ``metadata.files`` wipe.

The script backfills ``metadata.files`` on the records that
``orchestrator/src/orchestrator/workflow.py::TaskWorkflow._reconcile_metadata_files_for_done``
emptied before task 3113's fix reached main in 1f2f858e40. Task 3329 ran pass
one and task 3427 pass two. While the wiper was live the damaged population
kept growing — which is precisely why the repair re-runs the audit in-process
on every invocation instead of consuming a pasted candidate list.

NO TEST HERE ASSERTS A COUNT OR TASK ID DERIVED FROM THE LIVE DATABASES.
This norm is inherited verbatim from scripts/tests/test_audit_wiped_metadata_files.py:
tasks.db and runs.db are mutated continuously by the running orchestrator, so a
test pinning "the live DB yields N candidates" would be a guessed threshold that
goes red the moment another task merges. It is not a hypothetical here — three
read-only runs of the audit across this task's planning sessions measured the
candidate count moving 40 -> 43 -> 45, with one id (3086) MOVING between
signature classes in between. Every assertion below runs against synthetic
``WipeCandidate`` tuples or synthetic temp databases whose contents the test
controls exactly, and no test points at /home/leo/src/dark-factory.

Mirrors the audit's split: pure functions get direct pytest coverage; ``main()``
gets subprocess coverage.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

# All three modules live in <repo>/scripts, which tests/scripts/conftest.py puts
# on sys.path at collection time. As of task 3456, scripts/ is ALSO listed in
# [tool.pyright] extraPaths in the root pyproject.toml — a precondition for the
# `scripts` module's own declared type gate — so these imports resolve
# statically too and need no ignore. This comment
# previously asserted the opposite ("deliberately absent from extraPaths"); 3456
# falsified it. Same correction in
# tests/scripts/test_migrate_metadata_modules_to_files.py.
#
# The AUDIT_EXIT_* ladder is imported by the TEST only, never by
# repair_wiped_metadata_files.py itself (whose one _task_db_scan import is
# UNREADABLE_STORE_ERRORS) — see the lockstep guard at the bottom of this file
# for why that asymmetry is deliberate.
from _task_db_scan import (
    AUDIT_EXIT_FINDINGS,
    AUDIT_EXIT_NO_ROOT,
    AUDIT_EXIT_NOTHING_AUDITED,
    AUDIT_EXIT_OK,
)
from audit_wiped_metadata_files import (
    CLEAN_MERGE_SHA,
    CONFIRMED_NULL_SHA_DONE_PATH,
    CONTRADICTED_REAL_MERGE_SHA,
    FIDELITY_FILE_LEVEL,
    FIDELITY_LOCK_LEVEL,
    NO_MERGE_EVENT,
    NO_SUCCESSFUL_MERGE_SHA,
    PLAN_EVENT_TYPES,
    PLAN_EVENTS_SQL,
    AuditCoverage,
    WipeCandidate,
)
from repair_wiped_metadata_files import (
    _MAX_CONSECUTIVE_LIVE_READ_FAILURES,
    ALL_DISPOSITIONS,
    CLIENT_NAME,
    EXIT_LIVE_READ_FAILED,
    EXIT_NO_ROOT,
    EXIT_NOTHING_SCANNED,
    EXIT_OK,
    EXIT_SERVER_UNREACHABLE,
    EXIT_WRITE_FAILED,
    FAILED,
    FAILED_LIVE_READ,
    PROVENANCE_KEY,
    REPAIR,
    REPAIR_TASK_ID,
    SKIP_CONTRADICTED,
    SKIP_FILES_PRESENT,
    SKIP_LOCK_CHARTER,
    SKIP_LOCK_LEVEL_FIDELITY,
    SKIP_MISSING,
    SKIP_NOT_TERMINAL,
    RepairOutcome,
    RepairResult,
    _build_parser,
    _make_client,
    build_repair_payload,
    classify_live_task,
    classify_reply,
    format_summary,
    main_async,
    plan_files_rejection_reason,
    repair_one,
    repair_project,
    select_repairable_candidates,
    writable_plan_files,
)
from shared.task_store_schema import TASK_STORE_DDL
from shared.tasks_db_readonly import TaskDbProblem, TaskDbUnreadable
from shared.testing_sqlite_spill import (
    SPILL_PAD,
    SPILL_ROWS,
    require_sort_to_spill,
    run_unable_to_write_files,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT
from tasks_db_schema import columns_outside, introspect, introspect_ddl

from shared import project_layout

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

# ---------------------------------------------------------------------------
# Synthetic candidate builder.
#
# WipeCandidate carries a LEADING ``tag`` field, so it must be constructed by
# KEYWORD — a positional build would silently shift every field by one and make
# the fidelity/signature assertions below meaningless.
# ---------------------------------------------------------------------------


def _candidate(
    task_id=1,
    *,
    tag="master",
    status="done",
    plan_files=("orchestrator/src/orchestrator/workflow.py",),
    plan_files_source="meta_root_plan",
    plan_files_fidelity=FIDELITY_FILE_LEVEL,
    wipe_signature=CONFIRMED_NULL_SHA_DONE_PATH,
) -> WipeCandidate:
    return WipeCandidate(
        tag=tag,
        task_id=task_id,
        status=status,
        plan_files=tuple(plan_files),
        plan_files_source=plan_files_source,
        plan_files_fidelity=plan_files_fidelity,
        wipe_signature=wipe_signature,
    )


# ---------------------------------------------------------------------------
# select_repairable_candidates — constraints 1 (file-level only) and 2 (never
# repair a contradicted candidate), expressed as an EXCLUSION rule.
# ---------------------------------------------------------------------------


def test_select_drops_a_contradicted_candidate():
    """(a) constraint 2: a null-sha row AND a real merge sha coexist, so the
    null-sha DONE path is not what emptied this task. Never repair it."""
    kept = _candidate(1)
    dropped = _candidate(2, wipe_signature=CONTRADICTED_REAL_MERGE_SHA)

    assert select_repairable_candidates([kept, dropped]) == [kept]


def test_select_drops_a_lock_level_candidate_even_with_a_confirmed_signature():
    """(b) constraint 1: lock-level plan_files are MODULE paths, not plan.files
    entries. A confirmed wipe signature does not license writing them into
    metadata.files — fidelity is checked independently of signature."""
    dropped = _candidate(
        3,
        plan_files=("orchestrator/src/orchestrator",),
        plan_files_fidelity=FIDELITY_LOCK_LEVEL,
        wipe_signature=CONFIRMED_NULL_SHA_DONE_PATH,
    )

    assert select_repairable_candidates([dropped]) == []


def test_select_keeps_every_non_contradicted_file_level_signature():
    """(c) all four enumerated non-contradicted signatures are repairable —
    including CLEAN_MERGE_SHA, which the audit's own constant docstring states
    is NOT an exoneration: the ``if err is not None: files = []`` branch wipes
    WITH a real merge sha present."""
    candidates = [
        _candidate(10, wipe_signature=CONFIRMED_NULL_SHA_DONE_PATH),
        _candidate(11, wipe_signature=NO_MERGE_EVENT),
        _candidate(12, wipe_signature=NO_SUCCESSFUL_MERGE_SHA),
        _candidate(13, wipe_signature=CLEAN_MERGE_SHA),
    ]

    assert select_repairable_candidates(candidates) == candidates


def test_select_keeps_a_signature_class_the_audit_grows_later():
    """(d) THE POINT OF THE EXCLUSION FRAMING. An inclusion list of the three
    signatures the task description enumerates would have silently dropped
    CLEAN_MERGE_SHA, which did not exist in that snapshot but has members
    today. A future class must reach the report, not vanish from the feed."""
    future = _candidate(14, wipe_signature="some_future_signature")

    assert select_repairable_candidates([future]) == [future]


def test_select_preserves_input_order_and_does_not_mutate_the_input():
    """Ordering is the operator's audit trail; the caller's list is not ours."""
    candidates = [
        _candidate(30),
        _candidate(20, wipe_signature=CONTRADICTED_REAL_MERGE_SHA),
        _candidate(10),
    ]
    original = list(candidates)

    selected = select_repairable_candidates(candidates)

    assert [c.task_id for c in selected] == [30, 10]
    assert candidates == original


def test_select_on_an_empty_feed_returns_empty():
    assert select_repairable_candidates([]) == []


# ---------------------------------------------------------------------------
# plan_files_rejection_reason — the lock-charter PRE-CHECK.
#
# The interceptor's _reject_directory_locks_in_update_metadata
# (fused-memory/src/fused_memory/middleware/task_interceptor.py:5284) rejects a
# metadata.files write carrying a DIRECTORY entry with an opaque
# lock_charter_error. Pre-checking turns that into a named, attributable skip.
# ---------------------------------------------------------------------------


def test_plan_files_rejection_reason_accepts_an_all_file_level_list():
    """(a) every entry is file-level -> no reason. The systemd unit paths are
    deliberate: `timer` and `service` ARE in shared.locking.FILE_EXTENSIONS, so
    a naive "no dot-py suffix means directory" check would wrongly reject real
    repairable paths measured in today's population."""
    candidate = _candidate(
        1,
        plan_files=(
            "orchestrator/src/orchestrator/workflow.py",
            "scripts/reclaim-orphaned-worktrees.timer",
            "scripts/reclaim-orphaned-worktrees.service",
            "scripts/restart-all-orchestrators.sh",
            "dark-factory-orchestrator.yaml",
            "pyproject.toml",
        ),
    )

    assert plan_files_rejection_reason(candidate) is None


def test_plan_files_rejection_reason_names_every_directory_entry():
    """(b) a directory-looking entry -> a non-empty reason NAMING it, so the
    operator can act on the summary without re-deriving which path tripped."""
    candidate = _candidate(
        2,
        plan_files=(
            "orchestrator/src/orchestrator/workflow.py",
            "orchestrator/src/orchestrator",
            "shared/src/shared/",
        ),
    )

    reason = plan_files_rejection_reason(candidate)

    assert reason
    assert "orchestrator/src/orchestrator" in reason
    assert "shared/src/shared/" in reason
    # The clean entry is not slandered as an offender.
    assert "workflow.py" not in reason


def test_plan_files_rejection_reason_rejects_an_empty_plan_files():
    """(c) nothing to restore. A write setting files to [] would re-perform the
    very wipe this script exists to undo, so it must never be issued."""
    reason = plan_files_rejection_reason(_candidate(3, plan_files=()))

    assert reason
    assert "empty" in reason.lower()


def test_plan_files_rejection_reason_rejects_a_list_of_only_blanks():
    """A whitespace-only entry carries no scope either. directory_locks skips
    blanks, so a bare directory check would call this list clean and issue a
    write whose files list the server then coerces to nothing."""
    reason = plan_files_rejection_reason(_candidate(4, plan_files=("", "   ")))

    assert reason
    assert "empty" in reason.lower()


def test_the_gate_and_the_payload_read_one_sanitised_list(tmp_path):
    """VALIDATE-THEN-WRITE DIVERGENCE — the MIXED case, which is the one that
    actually reaches a write.

    The all-blank list above is rejected outright, so the divergence never
    shows there. ``("a.py", "   ")`` is the dangerous shape: the gate passes it
    on the filtered ``["a.py"]``, and a payload built from the RAW tuple would
    then ship ``["a.py", "   "]``. Nothing downstream catches that —
    ``shared.locking.directory_locks`` skips blanks, so the interceptor accepts
    the junk entry and it lands in metadata.files verbatim. The audit's
    ``_coerce_file_list`` KEEPS whitespace-only entries by design (see
    test_classify_live_task_agrees_with_the_audit_on_a_whitespace_only_entry),
    so this is a real reachable input, not a hypothetical.

    Asserted at all three layers that must agree: the helper, the payload, and
    the bytes actually handed to update_task.
    """
    candidate = _candidate(40, plan_files=("a.py", "   ", "", "b.py"))

    assert plan_files_rejection_reason(candidate) is None
    assert writable_plan_files(candidate) == ("a.py", "b.py")
    payload = build_repair_payload(candidate, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    assert payload["files"] == ["a.py", "b.py"]

    client = _FakeClient()
    outcome = asyncio.run(
        repair_one(client, _ROOT, candidate, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    _, arguments = client.calls[0]
    assert json.loads(arguments["metadata"])["files"] == ["a.py", "b.py"]
    # And the report cannot claim a wider scope than the write carried.
    assert outcome.files == ("a.py", "b.py")


# ---------------------------------------------------------------------------
# build_repair_payload — a MINIMAL ADDITIVE PATCH, never a lifecycle write.
#
# now_iso is INJECTED rather than stamped inside, so these tests pin an exact
# value instead of matching a regex against a clock.
# ---------------------------------------------------------------------------

_NOW = "2026-08-01T00:00:00+00:00"
_RUN_TASK_ID = "3427"


def test_build_repair_payload_has_exactly_two_top_level_keys():
    payload = build_repair_payload(_candidate(5), now_iso=_NOW, repair_task_id=_RUN_TASK_ID)

    assert set(payload) == {"files", PROVENANCE_KEY}


def test_build_repair_payload_files_is_a_plain_list_in_plan_order():
    """(a) plan_files is a TUPLE on the candidate; the payload must carry a
    JSON-serialisable list, in the plan's own order."""
    files = (
        "orchestrator/src/orchestrator/workflow.py",
        "shared/src/shared/locking.py",
        "scripts/audit_wiped_metadata_files.py",
    )
    payload = build_repair_payload(
        _candidate(6, plan_files=files), now_iso=_NOW, repair_task_id=_RUN_TASK_ID
    )

    assert payload["files"] == list(files)
    assert isinstance(payload["files"], list)


def test_build_repair_payload_provenance_carries_the_runs_task_id_and_the_audit_fields():
    """(b) the record says WHO wrote it, from WHICH recovered source, under
    WHICH wipe signature and fidelity, and WHEN — everything a later reader
    needs to judge the backfill without re-deriving the audit."""
    candidate = _candidate(
        7,
        plan_files_source="phase_skipped_event",
        wipe_signature=NO_MERGE_EVENT,
        plan_files_fidelity=FIDELITY_FILE_LEVEL,
    )

    payload = build_repair_payload(candidate, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    provenance = payload[PROVENANCE_KEY]

    assert provenance["task"] == _RUN_TASK_ID
    assert provenance["src"] == "phase_skipped_event"
    assert provenance["sig"] == NO_MERGE_EVENT
    assert provenance["fidelity"] == FIDELITY_FILE_LEVEL
    assert provenance["at"] == _NOW


def test_build_repair_payload_never_carries_done_provenance():
    """(c) DoneProvenanceWriteAuthorityError floor: update_task rejects any
    metadata write carrying done_provenance (set_task_status is its only
    sanctioned writer). Checked at the top level AND nested."""
    payload = build_repair_payload(_candidate(8), now_iso=_NOW, repair_task_id=_RUN_TASK_ID)

    assert "done_provenance" not in payload
    for value in payload.values():
        if isinstance(value, dict):
            assert "done_provenance" not in value


def test_build_repair_payload_is_never_a_lifecycle_or_tagger_write():
    """(d) no status (StatusWriteAuthorityError floor), and no modules /
    files_tagged_at — this patch restores scope, it does not re-run the tagger
    or move the task through its lifecycle."""
    payload = build_repair_payload(_candidate(9), now_iso=_NOW, repair_task_id=_RUN_TASK_ID)

    for forbidden in ("status", "modules", "files_tagged_at"):
        assert forbidden not in payload


def test_build_repair_payload_round_trips_through_json():
    """(e) the payload is handed to json.dumps by the write path, so anything
    non-serialisable here becomes a mid-batch TypeError instead of a write."""
    payload = build_repair_payload(_candidate(11), now_iso=_NOW, repair_task_id=_RUN_TASK_ID)

    assert json.loads(json.dumps(payload)) == payload


def test_build_repair_payload_provenance_key_uses_the_x_namespace():
    """docs/task-authoring.md Tier-C: a one-off annotation key must live in the
    x_ forward-compat namespace, which shared/src/shared/task_metadata.py:933
    exempts from the unknown_key census warning. A bare
    `files_backfill_provenance` is not in _BLESSED_METADATA_KEYS and would emit
    one schema_warning line per repaired task — 35+ lines of exactly the drift
    noise that census exists to surface."""
    assert PROVENANCE_KEY.startswith("x_")
    assert PROVENANCE_KEY == "x_files_backfill_provenance"


# ---------------------------------------------------------------------------
# classify_live_task — the immediately-before-write re-read gate.
#
# NOT CEREMONY. Task 3113's correction addendum documents _stamp_optimistic_path
# (orchestrator/src/orchestrator/workflow.py:4550 — the method MOVED from 4413
# since this plan was first written, so locate it by NAME) writing a task's
# STALE dispatch-time metadata snapshot back as a whole blob. A repair applied
# underneath a live workflow is therefore not merely racy: it is guaranteed to
# be undone.
# ---------------------------------------------------------------------------


def test_classify_live_task_repairs_a_terminal_task_with_empty_files():
    """(a) both terminal statuses, with files empty and with files absent."""
    candidate = _candidate(20)

    assert classify_live_task({"status": "done", "metadata": {"files": []}}, candidate) == REPAIR
    assert classify_live_task({"status": "cancelled", "metadata": {}}, candidate) == REPAIR


def test_classify_live_task_skips_every_non_terminal_status():
    """(b) a live workflow holds a dispatch-time metadata snapshot it writes
    back wholesale, so repairing underneath one would be undone."""
    candidate = _candidate(21)

    for status in ("pending", "in-progress", "blocked", "deferred", "review"):
        live = {"status": status, "metadata": {"files": []}}
        assert classify_live_task(live, candidate) == SKIP_NOT_TERMINAL, status


def test_classify_live_task_terminal_set_is_an_allowlist_so_new_statuses_fail_closed():
    """A status the system grows later must be SKIPPED, not written to — the
    check is `status in {done, cancelled}`, never `status not in {...}`."""
    live = {"status": "some_future_status", "metadata": {"files": []}}

    assert classify_live_task(live, _candidate(22)) == SKIP_NOT_TERMINAL


def test_classify_live_task_skips_a_task_whose_files_are_already_present():
    """(c) someone else repaired it, or this is a re-run. This arm is what
    makes the script idempotent and makes the post-3113 second pass a cheap
    re-run rather than a re-derivation."""
    live = {"status": "done", "metadata": {"files": ["a.py"]}}

    assert classify_live_task(live, _candidate(23)) == SKIP_FILES_PRESENT


def test_classify_live_task_skips_a_missing_or_empty_live_read():
    """(d) get_task returned nothing usable — never write blind."""
    for live in (None, {}, "not-a-dict", {"status": ""}):
        assert classify_live_task(live, _candidate(24)) == SKIP_MISSING, live


def test_classify_live_task_still_repairs_a_corrupt_files_value():
    """(e) the emptiness predicate is the audit's _coerce_file_list, NOT bare
    truthiness. A non-list `files`, or a list of only blanks/non-strings, is
    corrupt data carrying no scope — the audit already nominated the task on
    exactly that reading, so a divergent predicate here would make the two
    disagree about the same record."""
    candidate = _candidate(25)

    for corrupt in ("a.py", 7, {"a": 1}, [""], [None], [None, ""]):
        live = {"status": "done", "metadata": {"files": corrupt}}
        assert classify_live_task(live, candidate) == REPAIR, corrupt


def test_classify_live_task_agrees_with_the_audit_on_a_whitespace_only_entry():
    """THE BOUNDARY OF 'byte-identical', asserted rather than left implicit.

    _coerce_file_list drops empty strings and non-strings but KEEPS a
    whitespace-only entry (`"  "` is a truthy str). A task whose files is
    `["  "]` therefore has non-empty metadata_files by the audit's reading and
    is never nominated as a candidate at all. The repair must read it the same
    way — treating it as 'no scope' here would make the repair claim damage the
    audit does not see, which is the divergence reusing _coerce_file_list
    exists to prevent."""
    live = {"status": "done", "metadata": {"files": ["  "]}}

    assert classify_live_task(live, _candidate(27)) == SKIP_FILES_PRESENT


# ---------------------------------------------------------------------------
# classify_reply — the server-reply classifier shared by repair_one's write
# and repair_project's live re-read.
#
# `ok` mirrors fused_memory.middleware.task_interceptor.
# interceptor_write_succeeded (fused-memory/src/fused_memory/middleware/
# task_interceptor.py:5829-5868) — but NOT by transcribing it. As of task 4608
# classify_reply DELEGATES the whole `ok` decision to
# scripts/migrate_metadata_modules_to_files.py::write_failure_reason and only
# wraps the returned `str | None` in a ReplyVerdict; see classify_reply's own
# docstring for why delegation runs in that direction. The canonical predicate
# both descend from is still not importable from a scripts/ runtime context,
# and its own contract is independently pinned at
# fused-memory/tests/test_task_interceptor.py:10863+ ("task-1184:
# interceptor_write_succeeded helper contract") — auditing for drift means
# reading it too, since it can change without this table going red.
#
# `answered` is the second axis `interceptor_write_succeeded` has no need of:
# whether the server explained ITSELF (an explicit error/success:False
# marker) or said nothing usable at all (`{}`, non-dict -> indistinguishable
# from a dead transport). NOTE: `answered` alone is not sufficient for
# repair_project's live re-read to treat a reply as a benign, named skip —
# see repair_project for the full rule.
# ---------------------------------------------------------------------------


def test_classify_reply_truth_table():
    """One table, both axes, so `ok` and `answered` are read off one place."""
    from migrate_metadata_modules_to_files import (
        MCP_IS_ERROR_KEY,
        RAW_REPLY_KEY,
    )

    # Not a dict at all -> unanswered, non-empty detail naming what arrived.
    for reply in (None, "ok", []):
        verdict = classify_reply(reply)
        assert verdict.ok is False, reply
        assert verdict.answered is False, reply
        assert verdict.detail, reply

    # The detail for a non-dict names the type and carries the VALUE UNQUOTED
    # for a str. That wording was CHOSEN, not overlooked: delegating the
    # not-a-dict branch routes through migrate's `_clip`, which returns a `str`
    # as-is and only `repr`s non-strings, where the deleted transcription
    # applied `repr` unconditionally ("... str: 'boom'"). Nothing parses this
    # detail, and unquoted reads better for an operator staring at a
    # stringified error page. Pinned so the next reader sees it was decided.
    #
    # BY COMPONENT, NOT BY WHOLE STRING, deliberately. The prose belongs to
    # migrate's `_clip`; asserting it verbatim from this side would recreate —
    # in a test — the exact message-wording coupling classify_reply's docstring
    # refuses to take on in code, so a reword made entirely in the sibling file
    # would turn THIS file red. The three clauses below are the decision itself:
    # the type is named, the value survives, and it is NOT `repr`-quoted. The
    # exact wording is pinned once where `_clip` lives, at tests/scripts/
    # test_migrate_metadata_modules_to_files.py::
    # test_clip_passes_a_str_through_unquoted_and_reprs_everything_else.
    detail = classify_reply("boom").detail or ""
    assert "str" in detail
    assert "boom" in detail
    assert "'boom'" not in detail

    # Empty dict -> unanswered, non-empty detail naming the emptiness: `{}`
    # carries no positive write signal and must not be read as success.
    verdict = classify_reply({})
    assert verdict.ok is False
    assert verdict.answered is False
    assert verdict.detail
    assert "empty" in verdict.detail.lower()

    # An explicit error marker -> the server ANSWERED, and the detail carries
    # BOTH the error_type and the message — the wording
    # test_repair_project_reports_the_servers_own_reason_for_a_missing_task
    # (below) already depends on; must not be weakened.
    verdict = classify_reply(
        {"error": "No tasks found for ID(s): 2464", "error_type": "TaskNotFoundError"}
    )
    assert verdict.ok is False
    assert verdict.answered is True
    assert "TaskNotFoundError" in (verdict.detail or "")
    assert "No tasks found for ID(s): 2464" in (verdict.detail or "")

    # success: False -> answered, non-empty detail.
    verdict = classify_reply(
        {"success": False, "error_type": "DuplicateCandidateKeyError"}
    )
    assert verdict.ok is False
    assert verdict.answered is True
    assert verdict.detail

    # Any FALSY success value is a failure, not just a literal `False` —
    # matching interceptor_write_succeeded's own rule,
    # `bool(resp.get('success', True))`, exactly.
    for reply in ({"success": None}, {"success": 0}):
        verdict = classify_reply(reply)
        assert verdict.ok is False, reply
        assert verdict.answered is True, reply
        assert verdict.detail, reply

    # Ordinary success shapes -> ok, answered, no detail.
    for reply in (
        {"success": True},
        {"id": "2464", "status": "done"},
        {"id": "77", "status": "done", "metadata": {"files": []}},
    ):
        verdict = classify_reply(reply)
        assert verdict.ok is True, reply
        assert verdict.answered is True, reply
        assert verdict.detail is None, reply

    # THE TWO TRANSPORT-STAMPED SHAPES, closed by task 4608's delegation. Both
    # are NON-EMPTY dicts with no `error` and no `success` key, so the deleted
    # transcription fell straight through to its ok branch and reported each as
    # a REPAIR THAT NEVER HAPPENED — in a script that writes live task
    # metadata. `answered is False` because a transport stamp is not the server
    # explaining ITSELF: `_raw` is by construction a reply this script could not
    # read as structured JSON, and `_mcp_is_error` is the ENVELOPE's flag rather
    # than the tool body's verdict. The keys are IMPORTED, never re-spelled as
    # `'_raw'` / `'_mcp_is_error'` literals — a transcribed literal would keep
    # passing if migrate renamed a key, reintroducing at the test layer the very
    # drift class this task removes from the source.
    for reply in (
        {RAW_REPLY_KEY: "Error calling tool update_task: boom"},
        {MCP_IS_ERROR_KEY: True, "id": "9"},
    ):
        verdict = classify_reply(reply)
        assert verdict.ok is False, reply
        assert verdict.answered is False, reply
        assert verdict.detail, reply


def test_classify_reply_delegates_to_the_migrations_predicate_rather_than_restating_it(
    monkeypatch,
):
    """THE STRUCTURAL GUARD: one implementation, not two that currently agree.

    The truth table above pins WHAT classify_reply decides; a faithful
    re-transcription of write_failure_reason's cascade would satisfy every row
    of it. That is exactly the state task 4608 removed and exactly the state it
    must stay out of: the copy drifted once already, missing both transport
    checks for the whole life of task 4528's fix.

    So this pins WHERE the decision is made, by substitution — the same
    can-not-be-satisfied-by-a-copy shape as
    ``test_repair_client_does_not_restate_the_parents_handshake`` below, one
    level down. Method identity is unavailable for a module-level function
    reached through a caller, so the equivalent handle is monkeypatching the
    attribute on the migrate module and checking that classify_reply FOLLOWS
    it. This works because the import is function-scoped: ``from X import Y``
    inside the body re-reads the attribute off the module object on every call.
    A module-level import would bind the name once and silently make this test
    vacuous, which is why the source keeps the import where it is.

    Asserted in BOTH directions, so neither an unconditional pre-check nor an
    unconditional post-check can pass: a substitute that FAILS an ordinary
    success shape must be obeyed, and a substitute that PASSES `{}` — a shape
    every copy of this cascade rejects — must be obeyed too.
    """
    import migrate_metadata_modules_to_files as migrate_mod

    guidance = (
        "classify_reply stopped routing this shape through "
        "migrate_metadata_modules_to_files.write_failure_reason. If splitting "
        "them is deliberate and justified, DELETE THIS TEST in the same commit "
        "and say why in the message — do NOT satisfy it by re-transcribing the "
        "cascade into classify_reply, which is the exact silent-drift copy "
        "task 4608 removed (it had already lost both transport-stamped checks). "
        "The truth table above stays either way; it is what catches a copy that "
        "has drifted, but only AFTER it drifts."
    )

    sentinel = "the delegate said no"
    monkeypatch.setattr(
        migrate_mod, "write_failure_reason", lambda reply: sentinel,
    )
    verdict = classify_reply({"id": "9", "status": "done"})
    assert verdict.ok is False, guidance
    assert verdict.detail == sentinel, guidance

    monkeypatch.setattr(migrate_mod, "write_failure_reason", lambda reply: None)
    verdict = classify_reply({})
    assert verdict.ok is True, guidance
    assert verdict.detail is None, guidance


# ---------------------------------------------------------------------------
# repair_one — the write itself, against a FAKE client. No network, no MCP
# server, no live database.
# ---------------------------------------------------------------------------

_ROOT = "/tmp/proj"


class _FakeClient:
    """Records every call_tool invocation; optionally raises or returns a shape."""

    def __init__(self, *, raises=None, returns=None):
        self.calls: list[tuple[str, dict]] = []
        self._raises = raises
        self._returns = returns if returns is not None else {"success": True}

    async def call_tool(self, name: str, arguments: dict) -> dict:
        self.calls.append((name, arguments))
        if self._raises is not None:
            raise self._raises
        return self._returns


class _DuplicateCandidateKeyError(RuntimeError):
    """Shape-alike for the real fused_memory DuplicateCandidateKeyError.

    Defined in fused-memory/src/fused_memory/backends/task_backend_errors.py:37
    and raised from the update_task path at sqlite_task_backend.py:2543:
    candidate_key is recomputed from (title, files) on EVERY metadata-touching
    update, so backfilling files onto a batch of tasks can genuinely collide
    with another non-cancelled row. Simulated rather than imported so this test
    stays a pure unit test of repair_one's error handling."""


class _ConnectError(OSError):
    """Shape-alike for httpx.ConnectError — a dead socket mid-batch.

    Not httpx.ConnectError itself, and not imported: a pure unit test of
    repair_project's live re-read must not depend on a transport library, and
    the `except Exception` arm it exercises (scripts/repair_wiped_metadata_files.py)
    catches ANY exception type by construction — the fused-memory tool layer
    never raises across the wire (`@mcp_tool_errors` converts every
    server-side exception into an ordinary reply dict), so an exception
    reaching that arm can only ever be client-side/transport, and no
    sub-classification by exception type is needed or wanted there. A plain
    OSError subclass is a faithful enough stand-in for that purpose."""


def test_repair_one_issues_exactly_one_merge_mode_update_task():
    """(a) one update_task carrying id/project_root/metadata/metadata_mode."""
    client = _FakeClient()
    candidate = _candidate(2464, plan_files=("a.py", "b.py"))

    result = asyncio.run(
        repair_one(client, _ROOT, candidate, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert result.disposition == REPAIR
    assert len(client.calls) == 1
    name, arguments = client.calls[0]
    assert name == "update_task"
    assert arguments["id"] == "2464"
    assert isinstance(arguments["id"], str)
    assert arguments["project_root"] == _ROOT
    assert arguments["metadata_mode"] == "merge"
    assert json.loads(arguments["metadata"]) == build_repair_payload(
        candidate, now_iso=_NOW, repair_task_id=_RUN_TASK_ID
    )


def test_repair_one_never_uses_replace_or_append_mode():
    """(b) replace was the primitive that CAUSED this wipe class: _execute_combine
    (task_interceptor.py) used to write a 3-key blob in replace mode, and
    _merge_metadata (sqlite_task_backend.py) returns `incoming` verbatim for
    that mode, deleting every untouched key. Task 3446 switched _execute_combine
    to metadata_mode='merge', closing that hole, but this repair must still never
    use the wiper's own primitive."""
    client = _FakeClient()

    asyncio.run(repair_one(client, _ROOT, _candidate(1), now_iso=_NOW, repair_task_id=_RUN_TASK_ID))

    _, arguments = client.calls[0]
    assert arguments["metadata_mode"] not in ("replace", "append")
    assert "append" not in arguments


def test_repair_one_passes_no_status_argument():
    """(c) StatusWriteAuthorityError floor (sqlite_task_backend.py:2575) — a
    metadata write carrying status is rejected outright."""
    client = _FakeClient()

    asyncio.run(repair_one(client, _ROOT, _candidate(1), now_iso=_NOW, repair_task_id=_RUN_TASK_ID))

    _, arguments = client.calls[0]
    assert "status" not in arguments
    assert "done_provenance" not in json.loads(arguments["metadata"])


def test_repair_one_captures_a_raised_error_instead_of_propagating():
    """(d) a candidate_key collision is a genuine per-task risk across a
    35-task batch. It must be captured, attributed and reported — never allowed
    to abort the batch and strand the remaining candidates."""
    client = _FakeClient(
        raises=_DuplicateCandidateKeyError("candidate_key collides with task 9999")
    )

    result = asyncio.run(
        repair_one(client, _ROOT, _candidate(2464), now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert result.disposition == FAILED
    assert result.task_id == 2464
    assert "9999" in (result.detail or "")


def test_repair_one_treats_an_error_shaped_result_as_failed():
    """(e) the server can answer with an error PAYLOAD rather than raising. A
    truthy-response check would count that as a success and report a repair
    that never happened."""
    for payload in (
        {"error": "lock_charter_error: directory lock rejected"},
        {"success": False, "error_type": "DuplicateCandidateKeyError"},
    ):
        client = _FakeClient(returns=payload)

        result = asyncio.run(
            repair_one(client, _ROOT, _candidate(3), now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
        )

        assert result.disposition == FAILED, payload
        assert result.detail, payload


def test_repair_one_treats_an_empty_reply_as_failed():
    """An empty reply carries no positive write signal — indistinguishable
    from a wedged server that ACKed without writing — and must not be read
    as success. `classify_reply({}).ok` is False, so this lands in FAILED
    alongside the explicit-error-payload cases above."""
    client = _FakeClient(returns={})

    result = asyncio.run(
        repair_one(client, _ROOT, _candidate(4), now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert result.disposition == FAILED
    assert result.detail


def test_repair_one_treats_a_transport_stamped_reply_as_failed():
    """The closed hole on the WRITE path, asserted as a DISPOSITION.

    Both shapes are NON-EMPTY dicts carrying neither `error` nor `success`, so
    the transcribed twin classify_reply used to be fell straight through to its
    ok branch and this function returned REPAIR — a repair reported against a
    reply the transport could not even read, in a script that writes live task
    metadata. Task 4608's delegation closed it; this pins the outcome an
    operator actually reads, one level above the truth table.

    The keys are IMPORTED, never re-spelled as `'_raw'` / `'_mcp_is_error'`
    literals: a transcribed literal would keep passing if the migrate module
    renamed the marker it stamps.
    """
    from migrate_metadata_modules_to_files import MCP_IS_ERROR_KEY, RAW_REPLY_KEY

    for payload in (
        {RAW_REPLY_KEY: "Error calling tool update_task: boom"},
        {MCP_IS_ERROR_KEY: True, "id": "2464"},
    ):
        client = _FakeClient(returns=payload)

        result = asyncio.run(
            repair_one(client, _ROOT, _candidate(5), now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
        )

        assert result.disposition == FAILED, payload
        assert result.detail, payload


def test_repair_one_accepts_a_plain_success_shape():
    """The complement of the above: an ordinary success must not be misread as
    a failure just because it carries no explicit success flag. `{}` is NOT
    among these any more — an empty reply carries no positive write signal
    and is now covered by test_repair_one_treats_an_empty_reply_as_failed."""
    for payload in ({"success": True}, {"id": "2464", "status": "done"}):
        client = _FakeClient(returns=payload)

        result = asyncio.run(
            repair_one(client, _ROOT, _candidate(4), now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
        )

        assert result.disposition == REPAIR, payload


def test_repair_one_carries_the_candidates_tag_verbatim():
    """(f) THE TAG IS HALF THE PRIMARY KEY, AND OMITTING IT IS A SILENT RETARGET.

    ``WipeCandidate.tag`` is the FIRST field of the audit's NamedTuple
    (scripts/audit_wiped_metadata_files.py:501) because the audit nominates
    candidates under ``(tag, id)``: ``load_task_records``'s docstring (:460-465)
    states the schema "permits the same numeric id under two tags and collapsing
    them would silently merge two distinct tasks", and the coverage comment
    (:609-612) states one plan record "matches two DISTINCT tasks" in that case.

    ``update_task`` accepts an optional ``tag``, and when it is absent the
    backend does not error — it substitutes ``DEFAULT_TAG = 'master'``
    (fused-memory/src/fused_memory/backends/sqlite_task_backend.py:127, applied
    on the update_task path at :2612). So dropping the tag writes the recovered
    scope onto a DIFFERENT task that merely shares the id, which is exactly the
    failure the four-gate model exists to prevent.

    Asserted with a NON-master tag so a hardcoded or defaulted ``'master'``
    cannot pass, and on the exact value — never merely ``"tag" in arguments``.
    """
    client = _FakeClient()
    candidate = _candidate(77, tag="feature-x")

    result = asyncio.run(
        repair_one(client, _ROOT, candidate, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert result.disposition == REPAIR
    assert len(client.calls) == 1
    name, arguments = client.calls[0]
    assert name == "update_task"
    assert arguments["tag"] == "feature-x"


# ---------------------------------------------------------------------------
# format_summary — THE HONESTY ARTIFACT.
#
# The candidate list is an OBSERVABLE SUBSET. Most tasks have no recoverable
# plan scope at all and are UNKNOWN — neither clean nor damaged. A summary that
# let a reader mistake this run for "fixed the blast radius" would be the
# no-silent-fail-soft violation named in docs/legibility/design-invariants.md.
# ---------------------------------------------------------------------------

_COVERAGE = AuditCoverage(
    project_root=_ROOT,
    total_tasks=3363,
    tasks_with_file_level_signal=951,
    tasks_with_lock_level_signal_only=135,
    tasks_without_plan_signal=2277,
    plan_records_without_task=6,
    event_log_read=True,
)


def _outcome(task_id, disposition, *, detail=None, files=("a.py",)):
    return RepairOutcome(
        task_id=task_id,
        tag="master",
        disposition=disposition,
        files=tuple(files),
        detail=detail,
    )


def _result(outcomes=(), *, applied=True):
    return RepairResult(
        project_root=_ROOT,
        applied=applied,
        outcomes=list(outcomes),
        coverage=_COVERAGE,
    )


def _disposition_counts(summary: str) -> dict[str, int]:
    """Parse the rendered '-- dispositions --' block back into {name: count}.

    Asserting on the PARSED COUNT is the whole point. `disposition in summary`
    is satisfied by the itemised sections and by the disposition strings alone,
    so it would still pass if format_summary stopped printing zero buckets
    entirely — which is the exact regression the caller below exists to catch.
    """
    lines = summary.splitlines()
    counts: dict[str, int] = {}
    for line in lines[lines.index("  -- dispositions --") + 1:]:
        parts = line.split()
        if len(parts) != 2 or not parts[1].isdigit():
            break
        counts[parts[0]] = int(parts[1])
    return counts


def test_format_summary_prints_every_disposition_including_the_zero_ones():
    """(a) a bucket that is merely ABSENT reads as 'did not happen' when it may
    mean 'was never evaluated'. Every disposition gets a line WITH ITS COUNT,
    and the zeros are rendered as zeros rather than omitted."""
    summary = format_summary(_result([_outcome(1, REPAIR)]))

    assert _disposition_counts(summary) == {
        disposition: (1 if disposition == REPAIR else 0)
        for disposition in ALL_DISPOSITIONS
    }


def test_format_summary_lists_each_failure_individually_with_its_error():
    """(b) an aggregate '2 failed' is not actionable. Each id and error text
    must appear so the operator can act without re-deriving them."""
    summary = format_summary(
        _result(
            [
                _outcome(2464, FAILED, detail="DuplicateCandidateKeyError: collides with 9999"),
                _outcome(2465, FAILED, detail="server returned an error: lock_charter_error"),
            ]
        )
    )

    assert "2464" in summary and "9999" in summary
    assert "2465" in summary and "lock_charter_error" in summary


def test_format_summary_lists_each_lock_charter_skip_individually():
    """(b) same for the pre-check skips — the offending path must be named."""
    summary = format_summary(
        _result(
            [
                _outcome(
                    77,
                    SKIP_LOCK_CHARTER,
                    detail="directory-classified entries: orchestrator/src/orchestrator",
                )
            ]
        )
    )

    assert "77" in summary
    assert "orchestrator/src/orchestrator" in summary


def test_format_summary_lists_each_failed_live_read_individually():
    """(b) same again for FAILED_LIVE_READ — an aggregate count alone tells an
    operator nothing they can act on; the task id and the reason must both
    appear under a dedicated heading."""
    summary = format_summary(
        _result(
            [
                _outcome(
                    2464,
                    FAILED_LIVE_READ,
                    detail="live re-read: server reply was empty ({}) "
                    "— it carries no positive write signal",
                )
            ]
        )
    )

    assert "-- failed_live_read" in summary
    assert "2464" in summary
    assert "no positive write signal" in summary


def test_failed_live_read_is_a_registered_disposition():
    """FAILED_LIVE_READ must be a member of ALL_DISPOSITIONS, pinned
    DIRECTLY rather than left to the zero-count test above or the JSON
    `set(counts) == set(ALL_DISPOSITIONS)` assertion later in this file —
    both DERIVE their own expectations from ALL_DISPOSITIONS itself, so
    neither could ever notice FAILED_LIVE_READ going missing from it: the
    `-- dispositions --` count block format_summary prints iterates
    ALL_DISPOSITIONS directly, so a disposition absent from it would be
    silently dropped from the printed counts even while still correctly
    itemised elsewhere. (`_ITEMISED_DISPOSITIONS` membership needs no
    equivalent direct check here — it is already proven by
    test_format_summary_lists_each_failed_live_read_individually above,
    which can only pass if FAILED_LIVE_READ is a member.)"""
    assert FAILED_LIVE_READ in ALL_DISPOSITIONS


def test_format_summary_echoes_the_audit_coverage_block():
    """(c) the coverage counts travel with the result, verbatim."""
    summary = format_summary(_result([_outcome(1, REPAIR)]))

    for count in ("3363", "951", "135", "2277"):
        assert count in summary, count


def test_format_summary_states_the_observable_subset_caveat_even_with_zero_repairs():
    """(d) THE POINT. A run that repaired nothing must still say that 2277
    tasks are UNKNOWN — neither clean nor damaged — and must not read as
    'fixed the blast radius'."""
    summary = format_summary(_result([]))

    lowered = summary.lower()
    assert "observable subset" in lowered
    assert "unknown" in lowered
    assert "neither clean nor damaged" in lowered
    assert "2277" in summary


def test_format_summary_labels_a_dry_run_and_says_no_write_was_attempted():
    """(e) a dry-run summary that looked like an apply summary would let an
    operator believe a repair landed when nothing was written."""
    summary = format_summary(_result([_outcome(1, REPAIR)], applied=False))

    lowered = summary.lower()
    assert "dry run" in lowered or "dry-run" in lowered
    assert "no write" in lowered or "nothing was written" in lowered


def test_format_summary_apply_run_is_not_labelled_a_dry_run():
    """The complement: an apply run must not carry the dry-run disclaimer."""
    summary = format_summary(_result([_outcome(1, REPAIR)], applied=True))

    assert "no write was attempted" not in summary.lower()


def test_format_summary_reports_the_exclusions_as_decisions():
    """A contradicted or lock-level candidate was DECIDED against, not absent.
    Both must appear with their ids so the report and the audit agree on the
    same population."""
    summary = format_summary(
        _result(
            [
                _outcome(3086, SKIP_CONTRADICTED, detail="null-sha row and a REAL merge sha"),
                _outcome(3087, SKIP_LOCK_LEVEL_FIDELITY, detail="module paths, not plan.files"),
            ]
        )
    )

    assert "3086" in summary
    assert "3087" in summary


# ---------------------------------------------------------------------------
# main() / the CLI — by subprocess, mirroring the audit test's pattern.
#
# Every fixture below is a SYNTHETIC temp project root. Not one test points at
# /home/leo/src/dark-factory: those databases mutate continuously, so an
# assertion derived from them would be a guessed threshold.
# ---------------------------------------------------------------------------

_TASKS_SCHEMA = """
CREATE TABLE tasks (
    tag           TEXT NOT NULL DEFAULT 'master',
    id            INTEGER NOT NULL,
    title         TEXT NOT NULL,
    description   TEXT,
    details       TEXT,
    test_strategy TEXT,
    status        TEXT NOT NULL,
    priority      TEXT,
    metadata      TEXT,
    updated_at    TEXT NOT NULL,
    PRIMARY KEY (tag, id)
);
"""

_EVENTS_SCHEMA = """
CREATE TABLE events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT    NOT NULL,
    run_id      TEXT    NOT NULL,
    task_id     TEXT,
    event_type  TEXT    NOT NULL,
    phase       TEXT,
    role        TEXT,
    data        TEXT    DEFAULT '{}',
    cost_usd    REAL,
    duration_ms INTEGER
);
"""


def _make_tasks_db(dir_path: Path, rows: list[dict]) -> Path:
    """Copied from scripts/tests/test_audit_wiped_metadata_files.py — the two
    test directories cannot share imports (same note as
    orchestrator/tests/test_deterministic_runner.py:31-32). Schemas mirror the
    live ones so the audit exercises real column shapes; the subset guard below
    checks ``_TASKS_SCHEMA`` against
    ``shared/src/shared/task_store_schema.py::TASK_STORE_DDL``."""
    db_path = dir_path / "tasks.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_TASKS_SCHEMA)
        for row in rows:
            metadata = row.get("metadata")
            if metadata is not None and not isinstance(metadata, str):
                metadata = json.dumps(metadata)
            conn.execute(
                "INSERT INTO tasks (tag, id, title, description, details, "
                "test_strategy, status, priority, metadata, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    row.get("tag", "master"),
                    row["id"],
                    row.get("title", f"task {row['id']}"),
                    None,
                    None,
                    None,
                    row.get("status", "done"),
                    "medium",
                    metadata,
                    "2026-08-01T00:00:00+00:00",
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return db_path


def test_make_tasks_db_declares_only_columns_production_declares(tmp_path):
    with contextlib.closing(sqlite3.connect(_make_tasks_db(tmp_path, []))) as fixture_conn:
        assert columns_outside(introspect(fixture_conn), introspect_ddl(TASK_STORE_DDL)) == ()


def _make_runs_db(dir_path: Path, events: list[dict]) -> Path:
    db_path = dir_path / "runs.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_EVENTS_SCHEMA)
        for i, event in enumerate(events):
            data = event.get("data")
            if data is not None and not isinstance(data, str):
                data = json.dumps(data)
            conn.execute(
                "INSERT INTO events (timestamp, run_id, task_id, event_type, "
                "phase, role, data, cost_usd, duration_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    f"2026-08-01T00:00:{i:02d}+00:00",
                    "run-1",
                    None if event.get("task_id") is None else str(event["task_id"]),
                    event["event_type"],
                    None,
                    None,
                    data,
                    None,
                    None,
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return db_path


def _make_project(tmp_path, tasks=(), events=(), plans=(), name="proj") -> Path:
    """Build a whole synthetic project root with the three inputs audit_project
    reads. *plans* is a list of (worktree_name, plan_dict)."""
    root = tmp_path / name
    tasks_dir = root / ".taskmaster" / "tasks"
    tasks_dir.mkdir(parents=True)
    _make_tasks_db(tasks_dir, list(tasks))

    runs_dir = root / "data" / "orchestrator"
    runs_dir.mkdir(parents=True)
    _make_runs_db(runs_dir, list(events))

    worktrees = root / ".worktrees"
    worktrees.mkdir(parents=True)
    for wt_name, plan in plans:
        path = worktrees / ".task-meta" / wt_name / "plan.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(plan))
    return root


def _wiped_project(tmp_path, name="proj", task_id=2464):
    """A project with exactly one repairable candidate: a done task whose
    metadata.files is empty but whose plan declared a file-level scope."""
    return _make_project(
        tmp_path,
        tasks=[{"id": task_id, "status": "done", "metadata": {"files": []}}],
        plans=[(str(task_id), {"task_id": task_id, "files": ["a.py", "b.py"]})],
        name=name,
    )


# ---------------------------------------------------------------------------
# repair_project END-TO-END on the LIVE RE-READ path — gate 3 must interrogate
# the candidate's OWN task, not the master-tag row that happens to share its id.
# ---------------------------------------------------------------------------


def test_repair_project_re_reads_the_candidates_own_tag_not_the_default(tmp_path):
    """The companion to the repair_one assertion above, on the OTHER MCP call.

    ``get_task`` takes the same optional ``tag``
    (fused-memory/src/fused_memory/server/tools.py:4182-4186) and defaults it
    the same silent way. Dropped there, gate 3 (``classify_live_task``) judges
    the WRONG task's live status — and idempotency dies with it, because
    SKIP_FILES_PRESENT would be evaluated against the master-tag row, so a
    re-run would re-write.

    The whole project is synthetic and the task row carries ``tag="feature-x"``
    (``_make_tasks_db`` already honours ``row.get("tag", "master")``), so the
    tag travels the real path: tasks.db column -> audit -> WipeCandidate -> wire.
    """
    root = _make_project(
        tmp_path,
        tasks=[
            {
                "id": 77,
                "tag": "feature-x",
                "status": "done",
                "metadata": {"files": []},
            }
        ],
        plans=[("77", {"task_id": 77, "files": ["a.py", "b.py"]})],
    )
    # One payload serves both calls: get_task reads it as a terminal task with
    # empty files (so gate 3 says REPAIR and the run reaches the write), and
    # update_task reads it as a plain non-error success.
    client = _FakeClient(returns={"id": "77", "status": "done", "metadata": {"files": []}})

    result = asyncio.run(
        repair_project(client, str(root), apply=True, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert [o.disposition for o in result.outcomes] == [REPAIR]
    assert [o.tag for o in result.outcomes] == ["feature-x"]
    calls = dict(client.calls)
    assert set(calls) == {"get_task", "update_task"}
    assert calls["get_task"]["tag"] == "feature-x"


def test_repair_project_declines_to_write_when_the_live_task_is_not_terminal(tmp_path):
    """GATE 3'S ENFORCEMENT, not just its classifier.

    ``classify_live_task`` has thorough unit coverage above, but a unit test of
    a pure classifier proves nothing about whether repair_project ACTS on its
    verdict: a refactor that dropped the ``continue`` after the disposition
    check would leave every one of those tests green while writing to a live
    task. This is the single most safety-critical branch in the script — the
    whole "repairing underneath a live workflow is guaranteed to be undone"
    argument rests on it — so the wiring is asserted end-to-end, on the absence
    of the update_task call.
    """
    root = _wiped_project(tmp_path)
    client = _FakeClient(
        returns={"id": "2464", "status": "in-progress", "metadata": {"files": []}}
    )

    result = asyncio.run(
        repair_project(client, str(root), apply=True, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert [o.disposition for o in result.outcomes] == [SKIP_NOT_TERMINAL]
    called = [name for name, _ in client.calls]
    assert called == ["get_task"], f"gate 3 did not stop the write: {client.calls}"


def test_repair_project_declines_to_write_when_the_live_task_already_has_files(tmp_path):
    """The idempotency arm of gate 3, enforced rather than merely classified.
    A second pass (task 3427's, run after 3113 landed) must re-read cheaply and
    touch only what is still empty — so the write must not be issued here."""
    root = _wiped_project(tmp_path)
    client = _FakeClient(
        returns={"id": "2464", "status": "done", "metadata": {"files": ["a.py"]}}
    )

    result = asyncio.run(
        repair_project(client, str(root), apply=True, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert [o.disposition for o in result.outcomes] == [SKIP_FILES_PRESENT]
    called = [name for name, _ in client.calls]
    assert called == ["get_task"], f"an already-repaired task was rewritten: {client.calls}"


def test_repair_project_short_circuits_a_lock_charter_reject_before_any_mcp_call(tmp_path):
    """GATE 2 IS A PRE-CHECK, and its whole value is being one.

    The interceptor would reject a directory-carrying files list with an opaque
    lock_charter_error on task N of a batch. Catching it locally is only worth
    anything if it happens BEFORE the wire — so this asserts not merely that no
    write went out, but that the client was never called AT ALL.
    """
    root = _make_project(
        tmp_path,
        tasks=[{"id": 2464, "status": "done", "metadata": {"files": []}}],
        plans=[("2464", {"task_id": 2464, "files": ["orchestrator/src/orchestrator"]})],
    )
    client = _FakeClient(
        returns={"id": "2464", "status": "done", "metadata": {"files": []}}
    )

    result = asyncio.run(
        repair_project(client, str(root), apply=True, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert [o.disposition for o in result.outcomes] == [SKIP_LOCK_CHARTER]
    assert client.calls == [], f"the pre-check dialled the server: {client.calls}"
    assert "orchestrator/src/orchestrator" in (result.outcomes[0].detail or "")


def test_repair_project_reports_a_mid_batch_transport_death_as_failed_live_read(tmp_path):
    """A DEAD SOCKET MID-BATCH IS NOT A MISSING TASK. A server that dies
    partway through a batch must not report every remaining candidate as a
    benign skip indistinguishable from one the server genuinely said is
    gone — that would let the run exit 0 having left candidates unexamined.
    The `except` arm is transport-only BY CONSTRUCTION: ``@mcp_tool_errors``
    (fused-memory/src/fused_memory/server/tool_errors.py:44-59) converts
    every server-side exception into an ordinary reply dict, so nothing but a
    client-side/transport failure can ever reach it — hence no
    sub-classification by exception type here.
    """
    root = _wiped_project(tmp_path)
    client = _FakeClient(raises=_ConnectError("Connection refused"))

    result = asyncio.run(
        repair_project(client, str(root), apply=True, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert [o.disposition for o in result.outcomes] == [FAILED_LIVE_READ]
    detail = result.outcomes[0].detail or ""
    assert "_ConnectError" in detail
    assert "Connection refused" in detail
    assert "update_task" not in [name for name, _ in client.calls]


def test_repair_project_stops_dialling_after_repeated_transport_failures_mid_batch(tmp_path):
    """A CIRCUIT BREAKER, NOT AN UNBOUNDED RETRY. Once the transport has
    proven dead a few times in a row, every remaining candidate must be
    recorded as FAILED_LIVE_READ WITHOUT another get_task call — a realistic
    40+ candidate sweep must not spend 20+ minutes re-dialling (the client's
    timeout is 30s, migrate_metadata_modules_to_files.py) a socket that has
    already announced itself as dead, before the summary and exit code ever
    print. This preserves the module's resilience argument (not losing the
    record of writes already applied) without re-dialling a transport that
    has already proven dead.
    """
    task_ids = [11, 22, 33, 44, 55]
    root = _make_project(
        tmp_path,
        tasks=[{"id": tid, "status": "done", "metadata": {"files": []}} for tid in task_ids],
        plans=[(str(tid), {"task_id": tid, "files": ["a.py"]}) for tid in task_ids],
    )
    client = _FakeClient(raises=_ConnectError("Connection refused"))

    result = asyncio.run(
        repair_project(client, str(root), apply=True, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert [o.disposition for o in result.outcomes] == [FAILED_LIVE_READ] * len(task_ids)
    # EXACTLY _MAX_CONSECUTIVE_LIVE_READ_FAILURES calls, not one per
    # candidate — proves the breaker tripped rather than dialling every
    # remaining candidate against a socket already proven dead.
    assert len(client.calls) == _MAX_CONSECUTIVE_LIVE_READ_FAILURES
    tripped_detail = result.outcomes[-1].detail or ""
    assert "not re-dialled" in tripped_detail
    assert str(_MAX_CONSECUTIVE_LIVE_READ_FAILURES) in tripped_detail


def test_repair_project_treats_an_answered_backend_error_as_failed_live_read(tmp_path):
    """AN ANSWER IS NOT EVIDENCE OF ABSENCE UNLESS IT SAYS SO.
    ``answered=True`` only means the reply carried an explicit
    error/success:False marker — ``@mcp_tool_errors``
    (fused-memory/src/fused_memory/server/tool_errors.py:44-59) converts
    EVERY server-side exception into that same shape, so a locked database, a
    timeout, or a ``ReconciliationBacklogExceeded`` all "answer" too. Only
    ``TaskNotFoundError`` is the server confirming the task itself is gone;
    every other answered error leaves the candidate exactly as unjudged as a
    dead socket, and must not be filed as a benign SKIP_MISSING.
    """
    root = _wiped_project(tmp_path)
    client = _FakeClient(
        returns={"error": "database is locked", "error_type": "OperationalError"}
    )

    result = asyncio.run(
        repair_project(client, str(root), apply=True, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert [o.disposition for o in result.outcomes] == [FAILED_LIVE_READ]
    assert "OperationalError" in (result.outcomes[0].detail or "")


def test_repair_project_reports_an_unanswered_live_reread_as_failed_live_read(tmp_path):
    """AN UNANSWERED REPLY IS THE SAME UNJUDGED STATE AS A DEAD SOCKET. A
    wedged server that ACKs with a 202 or an empty body reaches this script
    as literally ``{}`` (``FusedMemoryClient._post``,
    scripts/migrate_metadata_modules_to_files.py:89-90) — genuinely reachable
    through this script's own transport, not a hypothetical. Filing it as a
    benign SKIP_MISSING would be the empty-reply fix (classify_reply) leaking
    straight back out here: the run would still exit 0 having left this
    candidate unexamined.
    """
    root = _wiped_project(tmp_path)
    client = _FakeClient(returns={})

    result = asyncio.run(
        repair_project(client, str(root), apply=True, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert [o.disposition for o in result.outcomes] == [FAILED_LIVE_READ]
    assert [name for name, _ in client.calls] == ["get_task"]


def test_repair_project_reports_a_transport_stamped_live_reread_as_failed_live_read(
    tmp_path,
):
    """THE HOLE TASK 4608 CLOSED, ASSERTED WHERE IT ACTUALLY BIT.

    Both shapes are NON-EMPTY dicts carrying neither `error` nor `success`, so
    before the delegation `classify_reply` called them ok and the reply flowed
    straight on into `classify_live_task(_unwrap_task(live), candidate)` —
    where, having no `status` key, it was judged as though the server had
    answered. A run could therefore file a benign skip, or attempt a WRITE,
    against a reply the transport could not read at all.

    The truth table above pins the VERDICT; this pins the DISPOSITION, which is
    what the summary prints and what the exit code is derived from. They are
    not the same guard: a refactor of the `if not verdict.ok:` arm, or of
    `_unwrap_task`, could regress this end-to-end behaviour with every unit
    test still green.

    `get_task` is asserted to be the ONLY call: an unreadable re-read must stop
    the candidate before the write, not merely relabel it afterwards. Distinct
    project names per iteration because `_wiped_project` builds a real tree.

    The keys are IMPORTED, never re-spelled — same reason as the truth table's.
    """
    from migrate_metadata_modules_to_files import MCP_IS_ERROR_KEY, RAW_REPLY_KEY

    replies = (
        {RAW_REPLY_KEY: "Error calling tool get_task: boom"},
        {MCP_IS_ERROR_KEY: True, "id": "9"},
    )
    for index, reply in enumerate(replies):
        root = _wiped_project(tmp_path, name=f"proj{index}")
        client = _FakeClient(returns=reply)

        result = asyncio.run(
            repair_project(client, str(root), apply=True, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
        )

        assert [o.disposition for o in result.outcomes] == [FAILED_LIVE_READ], reply
        assert [name for name, _ in client.calls] == ["get_task"], reply
        assert result.outcomes[0].detail, reply


def test_repair_project_still_skips_a_genuinely_missing_task_as_skip_missing(tmp_path):
    """REGRESSION GUARD, not a new behaviour. Reuses the exact payload from
    test_repair_project_reports_the_servers_own_reason_for_a_missing_task
    below: the server ANSWERED — it just said the task is gone — so this must
    stay a benign SKIP_MISSING. Without this guard, splitting the live
    re-read on ``answered`` could silently reclassify a genuinely-absent task
    as a transport failure, which would make exit 5 fire on a healthy run.
    """
    root = _wiped_project(tmp_path)
    client = _FakeClient(
        returns={
            "error": "No tasks found for ID(s): 2464",
            "error_type": "TaskNotFoundError",
        }
    )

    result = asyncio.run(
        repair_project(client, str(root), apply=True, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert [o.disposition for o in result.outcomes] == [SKIP_MISSING]
    assert "TaskNotFoundError" in (result.outcomes[0].detail or "")


def test_repair_project_reports_the_servers_own_reason_for_a_missing_task(tmp_path):
    """AN ERROR REPLY IS NOT AN EXCEPTION, and its text must not be discarded.

    fused-memory's tool layer never raises across the wire: ``@mcp_tool_errors``
    (fused-memory/src/fused_memory/server/tool_errors.py:44-59) turns every
    exception into an ordinary reply dict. A get_task for a task that no longer
    exists therefore arrives as a normal reply carrying
    ``error``/``error_type``, sails past the ``except`` arm, and — having no
    ``status`` key — would land in SKIP_MISSING with the generic detail 'live
    re-read immediately before the write'.

    ``RepairOutcome.detail``'s docstring promises the operator-actionable
    reason for EVERY non-REPAIR disposition, so the server's own explanation is
    read off the reply and carried through.
    """
    root = _wiped_project(tmp_path)
    client = _FakeClient(
        returns={
            "error": "No tasks found for ID(s): 2464",
            "error_type": "TaskNotFoundError",
        }
    )

    result = asyncio.run(
        repair_project(client, str(root), apply=True, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert [o.disposition for o in result.outcomes] == [SKIP_MISSING]
    detail = result.outcomes[0].detail or ""
    assert "TaskNotFoundError" in detail
    assert "No tasks found for ID(s): 2464" in detail
    assert "update_task" not in [name for name, _ in client.calls]


def test_repair_project_with_a_live_client_and_apply_false_issues_no_write(tmp_path):
    """THE DRY-RUN GUARANTEE, asserted where it actually lives.

    The subprocess dry-run test below proves today's CLI never dials. This is
    its companion one layer down: dry-run-ness must be a property of
    ``repair_project`` itself, not of the caller remembering to withhold the
    client. With a LIVE client and ``apply=False`` the candidate must still be
    reported as a would-be REPAIR (the selection is the dry run's whole
    output), the live re-read may happen, but ``update_task`` must never be
    called. Without the guard at the write site this records a real write and
    ``format_summary`` then prints ``NO WRITE WAS ATTEMPTED`` over the top of
    it.
    """
    root = _wiped_project(tmp_path)
    client = _FakeClient(returns={"id": "2464", "status": "done", "metadata": {"files": []}})

    result = asyncio.run(
        repair_project(client, str(root), apply=False, now_iso=_NOW, repair_task_id=_RUN_TASK_ID)
    )

    assert [o.disposition for o in result.outcomes] == [REPAIR]
    assert result.applied is False
    called = [name for name, _ in client.calls]
    assert "update_task" not in called, f"a dry run issued a write: {client.calls}"


_SCRIPT = str(Path(__file__).parent.parent.parent / "scripts" / "repair_wiped_metadata_files.py")

# A port nothing listens on. Pointing --server-url here PROVES the dry run
# never dials: if it did, the process would fail to connect rather than exit 0.
_CLOSED_PORT_URL = "http://127.0.0.1:9"


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, _SCRIPT, *args], capture_output=True, text=True
    )


def test_main_dry_run_is_the_default_and_never_dials_the_server(tmp_path):
    """(a) THE SAFETY PROPERTY. No --apply, an unreachable server URL, and a
    project that HAS a repairable candidate: the process must still exit 0
    having made zero MCP calls. An accidental bare invocation must be inert."""
    root = _wiped_project(tmp_path)

    result = _run_cli("--project-root", str(root), "--server-url", _CLOSED_PORT_URL)

    assert result.returncode == 0, result.stderr
    assert "DRY RUN" in result.stdout
    assert "2464" in result.stdout


def test_main_dry_run_summary_states_no_write_was_attempted(tmp_path):
    root = _wiped_project(tmp_path)

    result = _run_cli("--project-root", str(root))

    assert "NO WRITE WAS ATTEMPTED" in result.stdout


def test_main_dry_run_audits_an_event_log_whose_sort_spills_when_no_file_can_be_written(tmp_path):
    """A sandboxed run with no writable temp dir must audit a healthy event log,
    not skip it as an unreadable project and exit 3 (task 7251)."""
    root = _make_project(
        tmp_path,
        tasks=[{"id": 1, "status": "done", "metadata": {"files": []}}],
        events=[
            {"event_type": "phase_skipped", "task_id": i, "data": {"plan_files": ["a.py"], "pad": SPILL_PAD}}
            for i in range(SPILL_ROWS)
        ],
    )
    runs_db = project_layout.runs_db(root)
    # The live store carries this index (orchestrator/src/orchestrator/event_store.py); it makes the IN ... ORDER BY id query sort.
    with contextlib.closing(sqlite3.connect(runs_db)) as c:
        c.execute("CREATE INDEX idx_events_type ON events(event_type)")
        c.commit()
    require_sort_to_spill(runs_db, PLAN_EVENTS_SQL, PLAN_EVENT_TYPES)

    result = run_unable_to_write_files([sys.executable, _SCRIPT, "--project-root", str(root), "--json"])

    assert result.returncode == 0, result.stderr
    assert "unreadable" not in result.stderr
    project = json.loads(result.stdout)["projects"][0]
    assert project["applied"] is False
    assert [(o["task_id"], o["disposition"]) for o in project["outcomes"]] == [(1, REPAIR)]


def test_main_json_emits_an_object_with_both_outcomes_and_coverage(tmp_path):
    """(c) parseable, and coverage travels with the results."""
    root = _wiped_project(tmp_path)

    result = _run_cli("--project-root", str(root), "--json")

    payload = json.loads(result.stdout)
    project = payload["projects"][0]
    assert project["project_root"] == str(root)
    assert project["applied"] is False
    assert project["coverage"]["total_tasks"] == 1
    assert [o["task_id"] for o in project["outcomes"]] == [2464]
    assert project["counts"][REPAIR] == 1
    # Every disposition is present in the machine-readable counts too.
    assert set(project["counts"]) == set(ALL_DISPOSITIONS)


def test_main_json_carries_the_observable_subset_caveat(tmp_path):
    """The honesty caveat is not a human-only decoration — a JSON consumer
    must receive it too, or the machine path silently loses the disclaimer."""
    root = _wiped_project(tmp_path)

    payload = json.loads(_run_cli("--project-root", str(root), "--json").stdout)

    caveat = payload["projects"][0]["observable_subset_caveat"].lower()
    assert "observable subset" in caveat
    assert "neither clean nor damaged" in caveat


def test_main_exit_0_on_a_clean_project_and_still_prints_coverage(tmp_path):
    """(d) exit 0 = ran, nothing failed — including when there is nothing to do.
    The coverage block prints anyway."""
    root = _make_project(tmp_path, tasks=[{"id": 1, "metadata": {"files": ["a.py"]}}])

    result = _run_cli("--project-root", str(root))

    assert result.returncode == 0
    assert "COVERAGE" in result.stdout
    assert "OBSERVABLE SUBSET" in result.stdout


def test_main_exit_2_when_no_project_root_resolves(tmp_path):
    """(d) 2 = no project root resolved to a readable tasks.db. Reusing the
    audit's discover_project_roots, which already drops roots with none."""
    result = _run_cli("--project-root", str(tmp_path / "no-such-project"))

    assert result.returncode == EXIT_NO_ROOT
    assert "no project root" in result.stderr.lower()


def test_main_apply_is_the_only_way_to_write(tmp_path):
    """(b) --apply on an unreachable server must FAIL rather than quietly
    succeed: the dry-run path's inertness comes from not dialling at all, so
    an apply run that also never dialled would be indistinguishable from a
    successful repair.

    A DOWN SERVER IS A NAMED OUTCOME, NOT A TRACEBACK. `returncode != 0` is not
    good enough for a script whose exit codes are an advertised contract: an
    unhandled httpx.ConnectError also exits non-zero, and it exits with 1 —
    which this CLI's own epilog defines as "at least one candidate FAILED to
    write", sending an operator hunting for a rejected write that was never
    attempted. So the code AND the message are pinned.
    """
    root = _wiped_project(tmp_path)

    result = _run_cli(
        "--project-root", str(root), "--apply", "--server-url", _CLOSED_PORT_URL
    )

    assert result.returncode == EXIT_SERVER_UNREACHABLE, result.stderr
    assert "could not reach the fused-memory MCP server" in result.stderr
    assert _CLOSED_PORT_URL in result.stderr
    assert "NOTHING was written" in result.stderr
    assert "Traceback" not in result.stderr


def _unreadable_project(tmp_path, name="corrupt"):
    """A project whose tasks.db EXISTS (so discovery keeps it) but is not a
    sqlite database, so audit_project raises sqlite3.DatabaseError on it."""
    root = _wiped_project(tmp_path, name=name, task_id=99)
    (root / ".taskmaster" / "tasks" / "tasks.db").write_bytes(b"not a database at all")
    return root


def test_main_one_unreadable_root_does_not_abort_the_other_roots(tmp_path):
    """A single sqlite3.Error must not eat the whole run.

    Without a per-root guard the exception escapes main_async, the summary is
    NEVER PRINTED, and on --apply the record of the writes already applied to
    the earlier roots is lost — precisely the reporting-honesty failure this
    module's docstring claims to prevent. The sibling audit CLI already handles
    this case (audit_wiped_metadata_files.py:899-933); this asserts the repair
    inherits the resilience along with the exit-code philosophy.
    """
    bad = _unreadable_project(tmp_path)
    good = _wiped_project(tmp_path, name="good", task_id=11)

    result = _run_cli(
        "--project-root", str(bad), "--project-root", str(good), "--json"
    )

    assert result.returncode == EXIT_OK, result.stderr
    payload = json.loads(result.stdout)
    assert [p["project_root"] for p in payload["projects"]] == [str(good)]
    assert [o["task_id"] for o in payload["projects"][0]["outcomes"]] == [11]
    # The skipped root is warned about, never silently dropped.
    assert "skipping unreadable project" in result.stderr
    assert str(bad) in result.stderr
    assert "incomplete" in result.stderr


def _stub_project(tmp_path, name="stub"):
    """A project whose tasks.db EXISTS (so discovery keeps it) but is 0 bytes,
    the shape connect_ro refuses as an EMPTY_STUB."""
    root = _wiped_project(tmp_path, name=name, task_id=99)
    (root / ".taskmaster" / "tasks" / "tasks.db").write_bytes(b"")
    return root


def test_main_skips_a_stub_root_naming_connect_ros_reason(tmp_path):
    """The in-process audit refuses a stub with TaskDbUnreadable, not a
    sqlite3.Error, so the per-root guard must skip that too — with the
    refusal's remedy rather than sqlite's `no such table: tasks`."""
    stub = _stub_project(tmp_path)
    good = _wiped_project(tmp_path, name="good", task_id=11)

    result = _run_cli(
        "--project-root", str(stub), "--project-root", str(good), "--json"
    )

    assert result.returncode == EXIT_OK, result.stderr
    payload = json.loads(result.stdout)
    assert [p["project_root"] for p in payload["projects"]] == [str(good)]
    assert [o["task_id"] for o in payload["projects"][0]["outcomes"]] == [11]
    assert "skipping unreadable project" in result.stderr
    stub_db = stub / ".taskmaster" / "tasks" / "tasks.db"
    refusal = TaskDbUnreadable(stub_db.resolve(), TaskDbProblem.EMPTY_STUB)
    assert str(refusal) in result.stderr


def test_main_exit_3_when_every_resolved_root_is_unreadable(tmp_path):
    """NOTHING SCANNED IS NOT A CLEAN RUN — and it is not a failed write either.

    Exit 1 is the operator's signal that a write was attempted and rejected.
    Mapping an unreadable database onto it would make that signal ambiguous, so
    'roots resolved but every one failed' gets its own code, mirroring the
    audit's 3.
    """
    bad = _unreadable_project(tmp_path)

    result = _run_cli("--project-root", str(bad))

    assert result.returncode == EXIT_NOTHING_SCANNED, result.stdout
    assert "NOTHING was examined" in result.stderr
    assert "not a clean result" in result.stderr


# ---------------------------------------------------------------------------
# EXIT_LIVE_READ_FAILED — a mid-batch transport death must be VISIBLE in the
# exit code, not silently folded into exit 0.
#
# These run main_async IN-PROCESS with a monkeypatched _make_client, rather
# than through the _run_cli subprocess fixture above. The bug needs the
# handshake to SUCCEED and the server to die AFTER it; _run_cli's only
# unreachable-server lever is _CLOSED_PORT_URL, which fails AT the handshake
# and correctly yields EXIT_SERVER_UNREACHABLE (see
# test_main_apply_is_the_only_way_to_write above) — it can never reach the
# mid-batch state, and reproducing that in a subprocess would need a real stub
# HTTP server that answers `initialize` and then closes. Patching
# `_make_client` — the single, already-isolated construction seam that is
# built lazily and only on the apply path — is the cheapest honest
# reproduction. Do NOT "fix" this back into a subprocess test; it structurally
# cannot exercise this branch. The subprocess tests for codes 0/2/3/4 above
# are untouched.
# ---------------------------------------------------------------------------


@contextlib.asynccontextmanager
async def _client_context(client):
    """Async context manager stand-in for what `_make_client` normally
    returns, so `main_async`'s `AsyncExitStack.enter_async_context` has
    something to enter without dialling httpx at all. `__aenter__` hands back
    *client* directly; teardown is a no-op, same as a real client's."""
    yield client


class _ScriptedClient:
    """A `_ToolClient` whose replies are scripted ONE PER CALL, in order.

    `main_async` constructs exactly ONE client for a whole `--apply` run and
    shares it across every resolved root (the `for root in roots:` loop around
    the single `_make_client` call), so proving the write/unread PRECEDENCE
    needs one client that behaves differently call-to-call: a real write
    failure on the first root, a dead transport on the second. `_FakeClient`
    above only ever returns (or raises) the same thing on every call, which
    cannot express that.
    """

    def __init__(self, script):
        self.calls: list[tuple[str, dict]] = []
        self._script = list(script)

    async def call_tool(self, name: str, arguments: dict) -> dict:
        self.calls.append((name, arguments))
        action = self._script.pop(0)
        if isinstance(action, BaseException):
            raise action
        return action


def test_main_async_reports_a_mid_batch_transport_death_as_exit_live_read_failed(
    tmp_path, monkeypatch
):
    """(a) A server that dies mid-batch leaves one or more candidates
    unexamined, which is not a clean run — the CLI's own epilog defines exit
    0 as "ran, nothing failed", so this run must return a distinct,
    non-zero code instead.
    """
    root = _wiped_project(tmp_path)
    monkeypatch.setattr(
        "repair_wiped_metadata_files._make_client",
        lambda server_url, **_kwargs: _client_context(
            _FakeClient(raises=_ConnectError("Connection refused"))
        ),
    )
    args = _build_parser().parse_args(["--project-root", str(root), "--apply"])

    exit_code = asyncio.run(main_async(args))

    assert exit_code == EXIT_LIVE_READ_FAILED


def test_main_async_returns_exit_ok_when_the_only_outcome_is_skip_missing(
    tmp_path, monkeypatch
):
    """THE PRECEDENCE CASE THAT COULD REGRESS IF THE "task confirmed absent"
    PREDICATE WERE EVER WIDENED: a live re-read the server ANSWERED by
    confirming the task itself is gone is a benign, named skip, not an
    unread candidate. A run whose only outcome is SKIP_MISSING must still
    exit 0 — it must not be swept into EXIT_LIVE_READ_FAILED alongside the
    genuinely-unjudged cases above.
    """
    root = _wiped_project(tmp_path)
    monkeypatch.setattr(
        "repair_wiped_metadata_files._make_client",
        lambda server_url, **_kwargs: _client_context(
            _FakeClient(
                returns={
                    "error": "No tasks found for ID(s): 2464",
                    "error_type": "TaskNotFoundError",
                }
            )
        ),
    )
    args = _build_parser().parse_args(["--project-root", str(root), "--apply"])

    exit_code = asyncio.run(main_async(args))

    assert exit_code == EXIT_OK


def test_exit_live_read_failed_is_distinct_from_every_other_exit_code():
    """(b) 5 must not be a fold into 1, or into anything else. main()'s own
    docstring states EACH CODE DENOTES EXACTLY ONE OUTCOME, and 1 specifically
    means a WRITE was attempted and rejected — mapping an unread candidate
    onto it would send an operator hunting for a failed write that never
    happened, the same reasoning that made 3 and 4 separate codes.
    """
    codes = (
        EXIT_OK,
        EXIT_WRITE_FAILED,
        EXIT_NO_ROOT,
        EXIT_NOTHING_SCANNED,
        EXIT_SERVER_UNREACHABLE,
        EXIT_LIVE_READ_FAILED,
    )
    assert len(set(codes)) == len(codes), codes


def test_exit_write_failed_outranks_exit_live_read_failed(tmp_path, monkeypatch):
    """(c) PRECEDENCE: a rejected write is the more actionable signal, and 5's
    own meaning — "candidates were left unexamined" — does not describe a
    failed write. Root A produces a genuine FAILED write; root B's live
    re-read dies mid-batch. The run must report EXIT_WRITE_FAILED, not
    EXIT_LIVE_READ_FAILED, even though root B's candidate really was never
    judged (both counts are still fully summarised above the exit code —
    unchanged by this step).
    """
    root_a = _wiped_project(tmp_path, name="a", task_id=11)
    root_b = _wiped_project(tmp_path, name="b", task_id=22)
    client = _ScriptedClient(
        [
            {"id": "11", "status": "done", "metadata": {"files": []}},  # a: get_task
            {"error": "lock_charter_error: directory lock rejected"},  # a: update_task
            _ConnectError("Connection refused"),  # b: get_task dies
        ]
    )
    monkeypatch.setattr(
        "repair_wiped_metadata_files._make_client",
        lambda server_url, **_kwargs: _client_context(client),
    )
    args = _build_parser().parse_args(
        ["--project-root", str(root_a), "--project-root", str(root_b), "--apply"]
    )

    exit_code = asyncio.run(main_async(args))

    assert exit_code == EXIT_WRITE_FAILED
    assert exit_code != EXIT_LIVE_READ_FAILED


# ---------------------------------------------------------------------------
# Lockstep guard for the task-3817 decision that this script keeps its own
# EXIT_* ladder instead of adopting _task_db_scan.run_audit_cli — rationale in
# _task_db_scan.py's module docstring. The shared constants are IMPORTED below,
# never re-spelled as 0/1/2/3 literals, or the guard would drift exactly as the
# thing it guards against.
# ---------------------------------------------------------------------------


def test_exit_codes_stay_in_lockstep_with_the_shared_audit_ladder():
    """The four shared codes must keep the SAME integers as Tier 3's.

    Task 3817 decided repair_wiped_metadata_files.py keeps its own copy of the
    ladder that _task_db_scan.py's AUDIT_EXIT_* constants own. The two copies
    were kept numerically aligned BY CONVENTION — nothing in the repo reads an
    exit code from both tools today — and this test is what freezes that
    convention, since a hand-maintained alignment nothing checks agrees only by
    luck. Renumbering a copy deliberately is allowed; it must edit this test
    rather than drift past it unnoticed.
    """
    assert EXIT_OK == AUDIT_EXIT_OK
    assert EXIT_WRITE_FAILED == AUDIT_EXIT_FINDINGS
    assert EXIT_NO_ROOT == AUDIT_EXIT_NO_ROOT
    assert EXIT_NOTHING_SCANNED == AUDIT_EXIT_NOTHING_AUDITED


def test_exit_server_unreachable_is_this_scripts_own_extension():
    """4 is this script's own code, with no Tier-3 counterpart.

    Tier 3 has no fifth code, so EXIT_SERVER_UNREACHABLE cannot be checked for
    lockstep; pinning the literal records that the value is this script's to
    choose. Non-collision with the Tier-3 codes needs no assertion here — it is
    already implied: the lockstep test above proves the four AUDIT_EXIT_* values
    ARE this script's first four codes, and
    test_repair_exit_constants_are_pairwise_distinct proves 4 differs from all
    four of those.
    """
    assert EXIT_SERVER_UNREACHABLE == 4


def test_repair_exit_constants_are_pairwise_distinct():
    """Each code denotes EXACTLY ONE outcome — mirroring the shared module's own
    test_audit_exit_constants_are_pairwise_distinct in
    scripts/tests/test_task_db_scan.py.

    Collapsing any pair is the silent fail-soft docs/legibility/
    design-invariants.md forbids: folding 3 into 0 reports "examined nothing at
    all" as a clean sweep, and folding 4 into 1 sends an operator hunting for a
    rejected write that was never attempted.
    """
    codes = [
        EXIT_OK,
        EXIT_WRITE_FAILED,
        EXIT_NO_ROOT,
        EXIT_NOTHING_SCANNED,
        EXIT_SERVER_UNREACHABLE,
        EXIT_LIVE_READ_FAILED,
    ]
    assert len(set(codes)) == len(codes), codes


def test_make_client_is_attributable_to_this_repair_not_the_migration():
    """THE PROPERTY THE OVERRIDE EXISTS FOR: an attributable clientInfo.name.

    It is load-bearing, not cosmetic. fused-memory derives a write's
    ``agent_id`` from ``clientInfo.name``, so a client that keeps the parent's
    ``'migrate-metadata'`` files these repair writes under the MIGRATION's
    identity and the 36 backfills stop being traceable to task 3329.

    Asserted on the CONSTRUCTED CLIENT, not on anyone's source text. That
    matters for more than style: this test must survive DF 3437, which gives
    the parent a ``getattr(self, '_client_name', ...)`` seam and DELETES
    RepairFusedMemoryClient._initialize entirely. The ``_client_name``
    attribute is what carries the name through that change, so reading it here
    is exactly the invariant that should outlive the clone.

    ``_make_client`` only constructs — no connection is opened until a call is
    issued — so this costs no server and no network.
    """
    client = _make_client("http://127.0.0.1:9", repair_task_id=REPAIR_TASK_ID)

    assert client._client_name == CLIENT_NAME
    assert client._client_name != "migrate-metadata"


# ---------------------------------------------------------------------------
# The repair client INHERITS the parent's handshake rather than restating it.
#
# Task 3329 shipped RepairFusedMemoryClient with a full clone of
# FusedMemoryClient._initialize, because the parent baked clientInfo.name in as
# a literal and scripts/migrate_metadata_modules_to_files.py was outside 3329's
# lock scope. Task 3437 gave the parent a `_client_name` seam and deleted the
# clone; the two tests below are what keep it deleted.
#
# BOTH ASSERT ON CONSTRUCTED CLIENTS, NEVER ON ANYONE'S SOURCE TEXT. That
# distinction is not stylistic. 3329's first attempt at this guard scraped the
# parent's source for `protocolVersion` and was deleted at 57eb02b53f as a
# BLOCKING review fix (esc-3329-5) with three findings: it asserted on the
# source text of a file the task did not own; it guarded one leaf while reading
# as a whole-handshake guard; and — decisively — it went RED exactly when the
# clone was correctly removed. A guard that fires when the defect is fixed is
# worse than no guard.
# ---------------------------------------------------------------------------


def _record_handshake(client) -> list[dict]:
    """Run ``_initialize`` against a stubbed ``_post`` and return the payloads.

    NO SERVER, NO SOCKET, NO TRANSPORT. ``_initialize`` only ever calls
    ``self._post``, which is replaced here on the INSTANCE (an instance
    attribute shadows the class's method), so the real ``_post`` — and its
    ``assert self._client is not None`` — never runs. Clients are constructed
    directly, never via ``async with``, so ``__aenter__``, the only thing that
    builds an ``httpx.AsyncClient``, never fires either.

    Deliberately a twin of the helper in
    tests/scripts/test_migrate_metadata_modules_to_files.py rather than a shared
    import: importing one test module from another couples their collection, and
    a two-caller double does not belong in a conftest.py that 20 unrelated
    modules in this directory also load.

    THE COPIES NEVER STRADDLE A SINGLE ASSERTION, which is what makes the
    duplication safe rather than merely cheap. Every recording in this file goes
    through THIS copy — including both sides of
    ``test_repair_handshake_is_the_parents_with_only_the_name_substituted``,
    which records the repair client and the parent client through the same
    function and compares the results. So the two copies drifting apart cannot
    silently change what any test here means; at worst one file's tests keep
    passing while the other's recording is broken, which that file's own tests
    would show.
    """
    posts: list[dict] = []

    async def _fake_post(payload: dict) -> dict:
        posts.append(payload)
        return {}

    client._post = _fake_post
    asyncio.run(client._initialize())
    return posts


def test_repair_client_does_not_restate_the_parents_handshake():
    """THE STRUCTURAL GUARD: the subclass inherits ``_initialize``, not a copy.

    This is what makes drift IMPOSSIBLE rather than merely currently-absent. A
    payload comparison alone would go green again the moment someone
    reintroduced a clone that happened to be accurate on the day they wrote it;
    method identity cannot be satisfied by a copy at all, however faithful.

    The clone this replaces was a real silent-drift hazard, recorded as such in
    its own docstring: bump the parent's ``protocolVersion`` and the copy keeps
    handshaking with the stale one, with nothing going red.

    Asserted on ``type(client)``, i.e. on the class actually constructed by
    ``_make_client`` — not on a grep of the script that defines it.

    IT IS A PROHIBITION ON ANY OVERRIDE, INCLUDING A LEGITIMATE ONE. The
    behavioural guard below (payload equivalence) subsumes this one for accurate
    clones and only fires once a clone has actually drifted; this one refuses
    the copy up front. The cost is that a future override with a real reason —
    a repair-specific header, an extra initialize param — goes red with no
    defect present. The assertion message below says what to do about that, so
    nobody reaches for the one bad way out of the pair.
    """
    from migrate_metadata_modules_to_files import (
        FusedMemoryClient,
    )

    client = _make_client("http://127.0.0.1:9", repair_task_id=_RUN_TASK_ID)

    assert type(client)._initialize is FusedMemoryClient._initialize, (
        "RepairFusedMemoryClient has its own _initialize again. If that is "
        "deliberate and justified, DELETE THIS TEST in the same commit and say "
        "why in the message — do NOT satisfy it by copying the parent's "
        "handshake into the override, which is the exact silent-drift clone "
        "task 3437 removed. The payload-equivalence test below stays either "
        "way; it is what catches a clone that has drifted."
    )


def test_repair_handshake_is_the_parents_with_only_the_name_substituted():
    """THE BEHAVIOURAL GUARD: same handshake on the wire, different name.

    Covers what the deleted source-scraping guard aimed at but could not reach —
    BOTH JSON-RPC posts, the ``protocolVersion``, the capabilities block and the
    method names — by recording what each client actually posts and comparing
    the two lists once ``clientInfo.name`` is normalised out.

    It has NO FALSE-POSITIVE MODE, which is the property esc-3329-5 found the
    regex version lacked: a legitimate parent change (a ``protocolVersion`` bump,
    a new capability) moves BOTH sides together, so this stays green when it
    should. It goes red only for the defect it names — a repair client whose
    handshake stops being the parent's.

    The name itself is still checked directly on each side, so normalising it
    away cannot hide the attribution property that
    ``test_make_client_is_attributable_to_this_repair_not_the_migration`` exists
    for.
    """
    from migrate_metadata_modules_to_files import (
        FusedMemoryClient,
    )

    repair_posts = _record_handshake(
        _make_client("http://127.0.0.1:9", repair_task_id=REPAIR_TASK_ID)
    )
    parent_posts = _record_handshake(FusedMemoryClient("http://127.0.0.1:9"))

    assert repair_posts[0]["params"]["clientInfo"]["name"] == CLIENT_NAME
    assert parent_posts[0]["params"]["clientInfo"]["name"] == "migrate-metadata"

    def _name_normalised(posts: list[dict]) -> list[dict]:
        # Deep copy so the assertions above stay true of the recorded payloads.
        copied = json.loads(json.dumps(posts))
        copied[0]["params"]["clientInfo"]["name"] = "<normalised>"
        return copied

    assert _name_normalised(repair_posts) == _name_normalised(parent_posts)


# ---------------------------------------------------------------------------
# A later pass is attributable to ITS OWN task: --task-id reaches both the
# provenance stamp and the clientInfo.name fused-memory derives agent_id from.
# ---------------------------------------------------------------------------


def test_make_client_names_the_task_the_run_is_performed_for():
    posts = _record_handshake(_make_client("http://127.0.0.1:9", repair_task_id="3427"))

    assert posts[0]["params"]["clientInfo"]["name"] == "repair-wiped-metadata-files-3427"


def test_a_run_without_the_task_id_flag_handshakes_under_the_first_pass_name():
    args = _build_parser().parse_args(["--project-root", "x"])

    posts = _record_handshake(
        _make_client("http://127.0.0.1:9", repair_task_id=args.repair_task_id)
    )

    assert posts[0]["params"]["clientInfo"]["name"] == CLIENT_NAME


def test_task_id_flag_defaults_to_the_first_pass_and_accepts_a_later_task():
    parser = _build_parser()

    assert parser.parse_args(["--project-root", "x"]).repair_task_id == REPAIR_TASK_ID == "3329"
    assert (
        parser.parse_args(["--project-root", "x", "--task-id", "3427"]).repair_task_id
        == "3427"
    )


@pytest.mark.parametrize("value", ["", " 3427", "3427 ", "0", "03427", "-3427", "34a7", "\u0663"])
def test_task_id_flag_rejects_a_value_that_names_no_task(value, capsys):
    """The id is persisted on historical records by a write that cannot cheaply be
    undone, so a malformed one must stop the run before anything is dialled."""
    with pytest.raises(SystemExit) as excinfo:
        _build_parser().parse_args(["--project-root", "x", "--task-id", value])

    assert excinfo.value.code == 2
    assert repr(value) in capsys.readouterr().err


def test_main_async_attributes_an_applied_write_to_the_task_id_flag(
    tmp_path, monkeypatch
):
    root = _wiped_project(tmp_path)
    client = _ScriptedClient(
        [{"status": "done", "metadata": {"files": []}}, {"success": True}]
    )
    client_task_ids: list[str] = []

    def _fake_make_client(server_url, *, repair_task_id):
        client_task_ids.append(repair_task_id)
        return _client_context(client)

    monkeypatch.setattr("repair_wiped_metadata_files._make_client", _fake_make_client)
    args = _build_parser().parse_args(
        ["--project-root", str(root), "--task-id", "3427", "--apply"]
    )

    exit_code = asyncio.run(main_async(args))

    assert exit_code == EXIT_OK
    assert client_task_ids == ["3427"]
    [(_name, arguments)] = [call for call in client.calls if call[0] == "update_task"]
    assert json.loads(arguments["metadata"])[PROVENANCE_KEY]["task"] == "3427"


def test_main_project_root_is_repeatable(tmp_path):
    a = _wiped_project(tmp_path, name="a", task_id=11)
    b = _wiped_project(tmp_path, name="b", task_id=22)

    result = _run_cli(
        "--project-root", str(a), "--project-root", str(b), "--json"
    )

    payload = json.loads(result.stdout)
    assert [p["project_root"] for p in payload["projects"]] == [str(a), str(b)]


def test_main_does_not_repair_a_contradicted_candidate(tmp_path):
    """End-to-end proof of constraint 2 through the CLI: a task with both a
    null-sha row and a real merge sha lands in skip_contradicted, never in the
    repair list."""
    root = _make_project(
        tmp_path,
        tasks=[{"id": 3086, "status": "done", "metadata": {"files": []}}],
        plans=[("3086", {"task_id": 3086, "files": ["a.py"]})],
        events=[
            {
                "event_type": "merge_finalized",
                "task_id": 3086,
                "data": {"state": "blocked", "merge_sha": None},
            },
            {
                "event_type": "merge_finalized",
                "task_id": 3086,
                "data": {"state": "done", "merge_sha": "abc123"},
            },
        ],
    )

    payload = json.loads(_run_cli("--project-root", str(root), "--json").stdout)

    counts = payload["projects"][0]["counts"]
    assert counts[SKIP_CONTRADICTED] == 1
    assert counts[REPAIR] == 0


def test_classify_live_task_treats_a_non_dict_metadata_as_no_files():
    """metadata itself can be NULL or malformed in the store; that is 'no
    scope recorded', which is repairable, not a crash."""
    for meta in (None, "null", 3, []):
        live = {"status": "done", "metadata": meta}
        assert classify_live_task(live, _candidate(26)) == REPAIR, meta
