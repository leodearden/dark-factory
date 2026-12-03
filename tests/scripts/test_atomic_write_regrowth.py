"""Repo-level guard: the consolidated atomic-write pattern cannot silently regrow.

WHAT THIS IS.  An AST sweep over the first-party source trees named in
``_SRC_TREES`` — the ``src`` of every workspace member, plus the flat
``fused-memory/scripts`` and ``scripts`` operator trees — asserting that every
rename-into-place (the tmp+``os.replace`` shape task 3223 consolidated into
``shared.safe_io.atomic_write_text``) is a known, individually-reasoned
survivor rather than a fresh hand-rolled copy.

WHY IT LIVES HERE AND NOT IN A PACKAGE SUITE (task 3388).  ``CONTRIBUTING.md``
§2, "Where repo-wide gates live", places a gate by what it reads: one that walks
the shared ``first_party_tree`` parse lives in ``tests/repo_guards``, and a sweep
that brings its own reader lives here.  This guard brings its own reader, and
its ``_SRC_TREES`` is not ``tests/repo_guards/silent_fallthrough_scan.py::SCOPE_ROOTS``:
it adds ``fused-memory/scripts`` and scans the test directories inside
``scripts``, which ``iter_first_party_files`` excludes.  So it cannot share
that parse without changing what it detects.  It was born in
``shared/tests/test_safe_io.py``, beside safe_io's own unit suite, and left
because its allowlist couples it to sibling code — not hypothetically:
``orchestrator/src/orchestrator/digest.py::write_digest_entry`` is allowlisted
AND flagged there as a prime migration candidate, so migrating it turned
safe_io's unit suite red, at a site no orchestrator author would think to look.

THE PLACEMENT IS THE ESTABLISHED PATTERN, not a stray file.  ``tests/scripts/``
is a registered module config (``tests/scripts/orchestrator.yaml``) and already
holds this exact class of repo-wide structural sweep:

  * ``test_nonmember_ruff_config.py`` — sweeps every non-member directory for
    ruff rule-set parity with a live workspace member.
  * ``test_pytest_workspace_collection.py`` — cross-checks every member's
    pytest markers.
  * ``test_module_verify_budgets.py`` — cross-checks every module yaml's
    verify budget.

Being repo-level is also what makes this module's two HARD assertions correct:
``assert root.is_dir()`` in ``_read_tree`` (which backs ``_iter_source_files``)
and the stale-entry assertion in
``test_no_unapproved_renamers_in_source_trees``.  At the repo root every
tree this module reads is guaranteed present, so neither needs the
``pytest.skip`` / warning-downgrade fallback that a package-local guard would
have had to adopt.  Both carry a comment saying so at their site.

That covers the pointer-swept tests dirs too, which became correct only when
task 5261 fenced the ``src`` of every workspace member: each tests dir the
pointer sweep reads now belongs to a fenced package (enforced by
``test_every_fenced_package_tests_dir_is_a_required_pointer_tree``), so an
absent one is a real defect.  Before that, a soft warn-and-skip tier read the
tests dirs of UNfenced packages, because an absent optional package once
turned this guard red for a reason with nothing to do with atomic writes.  That
reason still binds: if a pointer-only tree for a package this guard does NOT
fence is ever added, it must not hard-fail the guard.

COLLECTED TWICE, DELIBERATELY.  ``tests/scripts/orchestrator.yaml`` collects
this directory, and so does ``scripts/orchestrator.yaml``
(``pytest tests/scripts/ scripts/tests/``) — so a diff touching ``scripts/``
runs the guard that scans ``scripts/``.  No yaml edit was needed to register
this file: all three commands there are directory-wide.

SCOPE LIMIT, stated because a green run here must not be over-read: relocating
this guard did NOT make ``shared/tests`` standalone-runnable, and was not meant
to.  The whole-tree source gates now live in ``tests/repo_guards``
(``CONTRIBUTING.md`` §2, "Where repo-wide gates live"), but other shared tests
still read outside their package.
"""
import ast
import functools
import re
import unicodedata
from collections.abc import Collection, Iterator
from pathlib import Path
from typing import NamedTuple

import pytest
from shared.testing_xdist_groups import single_xdist_group
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

# tests/scripts/<file>.py and shared/tests/<file>.py are both exactly two levels
# below the repo root, so this constant carried over verbatim from the guard's
# old home.  Shared by the relocated guard and by the boundary tests at the
# bottom of this module.
_REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Anti-regrowth guard (task 3223)
# ---------------------------------------------------------------------------
#
# Task 3223 consolidated ten hand-rolled tmp+rename writers into
# ``atomic_write_text`` above.  Nothing stops the eleventh from being written
# by hand next month — the pattern is short enough to look harmless, which is
# exactly how the first ten accumulated (two of them carried a docstring
# saying they were copied because "there is no atomic writer in shared/ to
# reuse").  These tests are the fence: a NEW rename-into-place inside ANY
# TREE IN ``_SRC_TREES`` BELOW fails loudly and points the author at this
# module.
#
# SCOPE LIMIT — the fence is narrower than "the repo", and saying so matters
# more than the fence looking complete.  Task 3388 widened ``_SRC_TREES`` from
# three trees to six: ``shared/src``, ``orchestrator/src``, ``escalation/src``,
# ``fused-memory/src``, ``fused-memory/scripts`` and ``scripts``.
# ``cockpit/src``, ``dashboard/src`` and ``sampler/src`` complete the set: the
# ``src`` of every workspace member is fenced.
#
# THE COUNT, CORRECTED BY MEASUREMENT.  Widening surfaced SEVENTEEN unmigrated
# hand-rolled writers, not the six this block used to enumerate — and not the
# six the follow-up ticket that tracked the widening enumerated either.  Both
# of those counts were arrived at by reading; the detector disagreed with both.
# So: trust ``_find_renamers`` over any prose count in this file, this sentence
# included, and re-run it rather than re-trusting the sentence.  A fence sized
# from stale prose is not a fence, which is the whole reason 3388 existed.
#
# STILL NOT SCANNED: ``skills``, the repo-root ``tests/``, and the tests dirs
# of the ``*/src`` packages.  Run ``_find_renamers`` over one to learn what it
# holds; no count is written here, for the reason given above.
#
# TEST DIRECTORIES.  ``fused-memory/scripts`` and ``scripts`` are scanned
# WHOLESALE, tests included, rather than through an exclusion mirroring the
# ``*/src`` convention: a flat operator directory has no ``src/`` boundary to
# mirror, and the one place a regrown production writer could hide is precisely
# a directory somebody decided not to look at.  So a renamer in
# ``scripts/tests`` needs an allowlist entry, as the ``_write_heartbeat``
# fixture has.  The general claim "test trees are clean" is FALSE: the tests
# dirs of the ``*/src`` packages, which sit OUTSIDE every scanned tree, have
# accumulated hand-rolled renamers, so an exclusion would not have stayed
# harmless.

_SRC_TREES = (
    'shared/src',
    'orchestrator/src',
    'escalation/src',
    'fused-memory/src',
    'fused-memory/scripts',
    'scripts',
    'cockpit/src',
    'dashboard/src',
    'sampler/src',
)

# Every (module, function) in the ``_SRC_TREES`` trees that renames a path
# into place, with the reason it is not calling atomic_write_text.  Adding an
# entry is a deliberate act that needs a reason; growing this set silently is
# the failure mode the guard exists to prevent.
_ALLOWED_RENAMERS = {
    ('shared/src/shared/safe_io.py', 'atomic_write_text'):
        'THE consolidated implementation — the one blessed home for this pattern.',
    ('shared/src/shared/safe_io.py', 'load_json_or_warn'):
        'Quarantine rename of a corrupt file (<name>.corrupt); not a write path.',
    ('orchestrator/src/orchestrator/fleet_files.py', 'atomic_write_text'):
        'DELIBERATE EXCEPTION to task 3223, not an oversight. fleet_files is '
        'imported at module scope by session_registry.py, which '
        'skills/spawn/spawn-claude.sh runs by absolute path under an '
        'interpreter with no venv/install/workspace packages; a module-scope '
        '`from shared import safe_io` once made session_registry unimportable '
        'there (ModuleNotFoundError) and silently broke the spawn hook. Pinned '
        'by test_session_registry.py::TestStdlibOnlySelfContainment. Whether to '
        'delegate to shared.safe_io stays open under ticket '
        'tkt_0RW29CREM5XVXNE710FGF4W5MA. Task 9778 (S19 theta-1) later moves '
        'this module, and this key, to shared/src/shared/session/fleet_files.py. '
        'Do not "finish" this migration here.',
    ('orchestrator/src/orchestrator/session_hooks.py', '_run_install'):
        'Out of task 3223 enumerated scope; left alone deliberately.',
    ('escalation/src/escalation/queue.py', 'EscalationQueue._atomic_write_path'):
        'Out of task 3223 enumerated scope. This is the helper 3223 was MODELLED '
        'on (its durable= flag became fsync=); a follow-up may migrate it.',
    ('escalation/src/escalation/queue.py', 'EscalationQueue._archive_resolved'):
        'Moves a resolved file into the dated archive dir; not a write path.',
    ('orchestrator/src/orchestrator/git_ops.py', 'GitOps._rename_unregistered'):
        'MOVES an existing worktree DIRECTORY into quarantine_base (task 4845): '
        'the dir git no longer lists as a worktree, so `git worktree move` '
        'refuses it. There is no content to write, only a tree to relink, and '
        'os.rename is chosen so a cross-device destination fails rather than '
        'copying a warm lane build tree.',
    ('orchestrator/src/orchestrator/rebase_recovery.py', '_move_aside'):
        'MOVES an interrupted rebase/merge/am state out of a git dir into a '
        'quarantine specimen (task 10991). There is no content to write, and a '
        'rename changes no ref, HEAD, index or working tree, which is why it '
        'is used instead of an abort.',
    ('orchestrator/src/orchestrator/pytest_temp_root.py', '_claim_if_stale'):
        'MOVES an existing stale pytest temp-root DIRECTORY to a unique '
        '.reaping-<uuid> sibling as an atomic CLAIM so exactly one concurrent '
        'leg removes it (task 12088). No content to write; the rename is the '
        'operation. Same class as EventQueue.replay_dead_letters / '
        'GitOps._rename_unregistered.',
    ('escalation/src/escalation/sweep.py', '_atomic_move'):
        'Out of task 3223 enumerated scope; moves an existing file, does not write.',
    ('orchestrator/src/orchestrator/digest.py', 'write_digest_entry'):
        'Out of task 3223 enumerated scope. Notable: b3_gate._save_state was '
        'originally documented as "modelled on digest.py" — this is where one '
        'of the ten copies came from, so it is a prime candidate for the '
        'follow-up migration.',
    ('orchestrator/src/orchestrator/evals/rereview.py', 'atomic_write_json'):
        'Out of task 3223 enumerated scope; left alone deliberately.',
    (
        'orchestrator/src/orchestrator/service_restart.py',
        'StaleServiceRestartCoordinator._persist_last_fire_wall',
    ):
        'Out of task 3223 enumerated scope; left alone deliberately.',
    ('orchestrator/src/orchestrator/agents/invoke.py', '_invoke_pi'):
        'Swaps .mcp.json with a backup and back again; renames existing files '
        'rather than writing new content, so atomic_write_text does not apply.',
    # --- Sites that landed on main AFTER this task branched. Both were triaged
    # on their merits when the branch was rebased; neither is "out of scope"
    # boilerplate, because each has a concrete semantic atomic_write_text
    # cannot express today. Stated here rather than migrated, because a
    # migration that quietly dropped one of these is exactly the silent
    # regression this task exists to avoid.
    ('shared/src/shared/transcript_archive.py', '_archive_one'):
        'COPIES an existing file rather than writing new text, so it is the '
        'same category as escalation sweep._atomic_move / queue._archive_resolved. '
        'Two specifics rule out atomic_write_text even as a rewrite: (1) the '
        'payload is a multi-MB agent-session JSONL moved with shutil.copyfile '
        'on the platform fast-copy path, so peak RSS stays flat regardless of '
        'transcript size, whereas atomic_write_text takes a str already fully '
        'in memory; (2) os.utime mirrors the SOURCE mtime onto the staging file '
        'BEFORE the replace, and atomic_write_text exposes no pre-replace seam '
        'for that — a now-stamped archive reads to gc_agent_transcripts as a '
        'reset retention age.',
    ('shared/src/shared/transcript_archive.py', 'restore_archived_transcript'):
        'The INVERSE of _archive_one above and in exactly its category: it '
        'COPIES an existing archived transcript back into a config dir rather '
        'than writing new text. The same two specifics rule out '
        'atomic_write_text: (1) the payload is a multi-MB agent-session JSONL '
        'moved with shutil.copyfile (or streamed through gzip.open + '
        'copyfileobj for the pre-3618 .jsonl.gz corpus) so peak RSS stays flat, '
        'whereas atomic_write_text takes a str already fully in memory; '
        '(2) os.utime mirrors the ARCHIVE mtime onto the staging file BEFORE '
        'the replace, and atomic_write_text exposes no pre-replace seam for '
        'that — a now-stamped restore reads to the next archival pass as newer '
        'than its own archive and is pointlessly re-archived over it. The '
        'staging+os.replace publish is load-bearing rather than decorative: the '
        'claude CLI PARSES the transcript rather than stat-ing it (a zero-byte '
        'file and a preamble-only file both yield `No conversation found with '
        'session ID`, measured on CLI 2.1.236), so a torn restore would arm '
        '--resume against a file the CLI then rejects. Added by task 3578.',
    ('shared/src/shared/transcript_archive.py', '_move_to_archive'):
        'MOVES an existing transcript rather than writing new text — the '
        'sibling of _archive_one above, and the same category as escalation '
        'sweep._atomic_move / queue._archive_resolved. atomic_write_text does '
        'not merely fit badly here, it has nothing to be handed: there is no '
        'content string, only an inode to relink. The os.rename IS the '
        'operation, not a rename-into-place finishing a write, so the '
        'structural detector that flags it is reading the shape correctly and '
        'the shape is correct. Added by task 3619, which made archival a '
        'precondition of config-dir deletion and needed the O(1) metadata move '
        'to keep that affordable inside a synchronous teardown. Two properties '
        'the copy path has to work for and this one gets from the rename '
        'itself: atomicity within a filesystem (no staging sibling, so a '
        'truncated transcript cannot appear at the canonical path) and mtime '
        'preservation via the surviving inode (a now-stamped archive would '
        'reset gc_agent_transcripts retention age and defeat the '
        'already-current skip). The EXDEV branch delegates to _archive_one '
        'when the rename is physically impossible, so the cross-device case '
        'is handled by the entry above rather than by a second writer here.',
    ('shared/src/shared/secret_redaction.py', 'redact_in_place'):
        'REWRITES an existing transcript in place by the 2026-10-11 redaction '
        'method (task 6820): a line-streaming redacting copy into a sibling temp, '
        'then os.replace. atomic_write_text cannot express it: (1) a transcript is '
        'streamed line by line (the corpus is ~58 GB), whereas atomic_write_text '
        'takes a str already fully in memory; (2) the original mode and atime/mtime '
        'are copied onto the temp and a stat stamp (ino, size, mtime_ns) is '
        're-checked BEFORE the replace, and atomic_write_text exposes no '
        'pre-replace seam for either.',
    # --- Sites surfaced by task 3388's widening of _SRC_TREES to six trees.
    # Each reason below was written from READING that site, not pattern-matched
    # from a neighbour: an entry whose reason came from the entry above it is
    # indistinguishable from a triaged decision and is worse than no entry.
    # Where an argument already exists above, it is CITED rather than re-argued.
    # NOTE: this file's OUTER ``CuratorEscalator._persist_state`` used to need an
    # entry here too — a "DETECTOR-NESTING ARTIFACT" line stating outright that
    # it had nothing to migrate and no semantic justification to offer.  It is
    # gone because the detector was fixed rather than the allowlist widened
    # (amendment to task 3388): _find_renamers now attributes a rename to its
    # INNERMOST enclosing function only, so the closure below is reported and
    # its enclosing method is not.  Recorded rather than silently deleted,
    # because an artifact entry is not free: an _ALLOWED_RENAMERS key also
    # silences test_atomic_write_text_helpers_only_delegate for that (file,
    # name) pair, so every artifact entry widened a real hole while diluting
    # the list's stated invariant that each entry is an individually-reasoned
    # survivor.
    (
        'fused-memory/src/fused_memory/middleware/curator_escalator.py',
        'CuratorEscalator._persist_state._write',
    ):
        'Out of task 3223 enumerated scope; left alone deliberately. This is '
        'the real writer, and a migration must preserve two properties '
        'atomic_write_text does not offer today: a per-writer temp name '
        '``<state>.{pid}.{id(payload)}.tmp`` (mirroring event_queue.py\'s '
        'disjoint-path discipline, so two writers can never share a temp path '
        'even if they bypass _persist_lock), and the asyncio.to_thread offload '
        'that keeps the blocking I/O off the event loop under burst load.',
    ('fused-memory/src/fused_memory/reconciliation/dead_letter_writer.py', 'DeadLetterWriter._rotate'):
        'MOVES existing files: cascade-rotates dead_letter.jsonl -> .1 -> .2 '
        '-> ... There is no content string, only os.replace(src, dst) per '
        'slot, so this is the same class as escalation sweep._atomic_move / '
        'queue._archive_resolved and atomic_write_text has nothing to be '
        'handed.',
    ('fused-memory/src/fused_memory/reconciliation/event_queue.py', 'EventQueue.replay_dead_letters'):
        'MOVES an existing file: os.replace snapshots each dead-letter file '
        'onto a ``.replaying`` sibling as an atomic CLAIM — race-safe against '
        'concurrent dead-letter writer appends and self-guarding against '
        're-replay, since a second call finds nothing left to snapshot. A '
        'claim, not a write; same class as escalation sweep._atomic_move / '
        'queue._archive_resolved.',
    ('fused-memory/scripts/bake_off_storage_shape.py', '_atomic_write_text'):
        'Out of task 3223 enumerated scope; left alone deliberately — but note '
        'what this entry COSTS, because leaving that implicit would hide a '
        'silenced assertion behind an allowlist line. '
        'test_atomic_write_text_helpers_only_delegate ``continue``s on '
        'anything in _ALLOWED_RENAMERS, so this entry also silences the '
        'delegate check for this name: a NON-delegating helper carrying the '
        'consolidated name — a full inlined mkstemp + os.replace body — '
        'survives here on purpose, in a one-off benchmark script. It is the '
        'single strongest candidate for the next migration, and it is the '
        'reason 3388 widened to fused-memory/scripts rather than stopping at '
        'fused-memory/src as its own ticket text proposed.',
    ('fused-memory/scripts/memory_eval_retrieval_probe.py', 'write_report_text'):
        'Out of task 3223 enumerated scope; left alone deliberately. Its '
        'docstring already argues the atomicity (the memory-eval leaves share '
        'one artifact root that the dashboard reads as plain files, so a '
        'truncated report beside a valid metrics artifact is the one state to '
        'exclude) and records that the mechanism is COPIED rather than '
        'imported because shared\'s own _atomic_write_text is module-private. '
        'That reason is retired by the PUBLIC safe_io.atomic_write_text, which '
        'is what makes this a migration candidate rather than an exception.',
    ('fused-memory/scripts/memory_eval_staleness_sweep.py', 'write_report_text'):
        'Out of task 3223 enumerated scope; left alone deliberately. The '
        'sibling of memory_eval_retrieval_probe.write_report_text above — its '
        'own docstring says the mechanism is copied \'(β does the same)\' — '
        'same shared artifact root, same mkstemp + os.replace, same candidacy. '
        'Migrate the two together or the copy-from-a-neighbour habit survives.',
    ('fused-memory/scripts/run_write_triage_population_arms.py', '_write_staged'):
        'MULTI-FILE STAGING, a semantic atomic_write_text (one path per call) '
        'cannot express: `publish` writes the population artifact and the '
        'pairs-to-rate file it pins by sha256, and stages BOTH bodies before '
        'replacing EITHER, so a body that cannot be written leaves the '
        'committed pair as it was rather than an artifact naming a pairs sha '
        'that does not match. Two sequential atomic_write_text calls would '
        're-open exactly that window. Pinned by test_run_write_triage_'
        'population_arms.py::TestThePublishCommand. Its fixed `<name>.tmp` '
        'temp name is not per-writer unique; harmless for a one-shot operator '
        'CLI with a single writer, and the gap to close if it ever gains a '
        'second one. Added by task 6151.',
    ('scripts/dashboard-watchdog.py', 'save_state'):
        'STDLIB-ONLY STANDALONE ENTRYPOINT — the same constraint already '
        'recorded above for fleet_files.atomic_write_text, so that '
        'argument is not restated. This is a ``#!/usr/bin/env python3`` '
        'systemd/cron oneshot; verified by reading its imports (contextlib, '
        'json, os, subprocess, sys, tempfile, time, urllib) that it pulls in '
        'nothing outside the stdlib, so a module-scope `from shared import '
        'safe_io` would need an install or a sys.path graft it does not have. '
        'This is NOT a blanket \'scripts/ cannot import shared\': '
        'scripts/legibility/census.py does exactly that, via a '
        '__file__-relative sys.path insert.',
    ('scripts/legibility/codebook.py', 'dump'):
        'Out of task 3223 enumerated scope; left alone deliberately. '
        'mkstemp(prefix=\'.codebook-\') + os.replace of a canonical '
        'block-style yaml document written behind a fixed HEADER comment. Sole '
        'writer of the legibility pipeline\'s canonical registry, and '
        'byte-stable given byte-stable input so a no-change night commits '
        'nothing — a migration must not perturb either property.',
    ('scripts/migrate_transcript_archive_gunzip.py', 'gunzip_one'):
        'PRE-REPLACE SEAM, and the same one already recorded above for shared '
        'transcript_archive._archive_one — cited rather than re-argued. It '
        'decompresses to a staging sibling, corroborates the read-back, then '
        'os.utime mirrors the SOURCE mtime onto staging BEFORE the replace, '
        'because that mtime is the retention age gc_agent_transcripts keys on '
        'and the source is gone by the end. atomic_write_text exposes no '
        'pre-replace seam, and the payload is decompressed bytes on disk '
        'rather than a str already in memory.',
    ('scripts/_watchdog_state.py', 'atomic_write_json'):
        'STDLIB-ONLY STANDALONE ENTRYPOINT — as dashboard-watchdog.save_state '
        'above, and fleet_files.atomic_write_text before it. A flat '
        'stdlib sibling that scripts/orchestrator-watchdog.py, a '
        '``#!/usr/bin/env python3`` systemd/cron oneshot, imports from its own '
        'directory; verified by reading both files\' imports that they are '
        'still stdlib-only, so ``from shared import safe_io`` has nothing to '
        'resolve against. Note this IS already a consolidation (task 3764 '
        'extracted it so the mkdir/mktemp/write/rename dance is defined once '
        'for every watchdog state file rather than per call site; task 6448 '
        'moved it into this sibling), so the duplication here is one deep, '
        'not per-writer.',
    ('scripts/sweep_toolcall_markup.py', 'write_repaired'):
        'PRE-REPLACE VERIFICATION SEAM. This entry USED to cite '
        'plan_tools._atomic_write_plan for that argument instead of making it. '
        'Task 3957 step-8 deleted that writer — its plan.json duty consolidated '
        'into orchestrator.artifacts.TaskArtifacts._write_json, which DELEGATES '
        'to atomic_write_text and is therefore correctly absent from this '
        'allowlist — and this function\'s docstring now names _write_json as '
        'the ordering it follows. So the argument is STATED here rather than '
        'cited: between reading and swapping it RE-READS the target and '
        'confirms it is still '
        'the bytes the repair was computed from, as late as possible before '
        'the os.replace, returning a WriteFailure (REASON_CHANGED_UNDER_US) '
        'rather than silently reverting somebody else\'s concurrent write. '
        'atomic_write_text has no pre-replace inspection hook.',
    # --- Sites that landed on main WHILE task 3388 was in flight, surfaced by
    # merging main back in.  Same policy as the "landed on main AFTER this task
    # branched" block above: each was triaged by READING it, none is "out of
    # scope" boilerplate, and none was migrated here — a source migration
    # folded into a merge resolution is an unreviewed change arriving on the
    # one path nobody diffs, which is the opposite of what this guard is for.
    ('scripts/render_systemd_unit.py', 'main'):
        'STDLIB-ONLY STANDALONE ENTRYPOINT — the class of dashboard-watchdog.'
        'save_state and _watchdog_state.atomic_write_json above, and of '
        'fleet_files.atomic_write_text before them, but under a HARDER '
        'constraint than any of them: setup-host.sh invokes it as bare '
        '``python3 <abs path>`` (never ``uv run``) while BOOTSTRAPPING the '
        'host, so at that moment there is no venv and no workspace install for '
        '``from shared import safe_io`` to resolve against. Verified by '
        'reading its imports rather than assumed: stdlib only, plus the '
        'sibling script systemd_unit_parity put on sys.path by hand. Its own '
        'docstring argues the atomicity — a render that fails part-way must '
        'leave this host\'s existing unit BYTE-UNCHANGED, because "stale but '
        'working" is recoverable and "no unit at all" is not. Note the '
        'destination-mode carry across the replace is NOT the barrier: '
        'atomic_write_text takes mode=. Importability is the whole barrier, so '
        'if bootstrap ever gains the workspace this becomes a migration '
        'candidate rather than an exception.',
    ('scripts/census_tagger_debris.py', '_atomic_write_text'):
        'Out of task 3223 enumerated scope — but note what this entry COSTS, '
        'in the same shape as bake_off_storage_shape._atomic_write_text above '
        'and for the same reason, because leaving it implicit would hide a '
        'second silenced assertion behind an allowlist line. This helper '
        'carries the CONSOLIDATED NAME over a fully inlined mkstemp + '
        'os.replace body, and test_atomic_write_text_helpers_only_delegate '
        '``continue``s on anything listed here, so this entry also silences '
        'the delegate check for this name — the SECOND such purchase against a '
        'check that only ever examined three names. It is not an independent '
        'reinvention either: its docstring says outright that it "Mirrors '
        'fused-memory/scripts/bake_off_storage_shape.py::_atomic_write_text", '
        'i.e. it is the copy-from-a-neighbour habit the memory_eval entries '
        'above flag, one generation on and now out of fused-memory/scripts '
        'into scripts/. Migrate it WITH bake_off, not separately, or the habit '
        'survives the migration that was supposed to end it.',
    ('scripts/tests/test_restart_all_orchestrators.py', '_write_heartbeat'):
        'TEST FIXTURE, and the FIRST test-file entry in this allowlist: '
        '``scripts/tests`` sits inside the ``scripts`` scan root, so 3388\'s '
        'widening made the guard reach test scaffolding as well as writers. '
        'This is not a regrown artifact writer — it SIMULATES AN EXTERNAL '
        'PRODUCER, deliberately mirroring the mktemp + ``mv -f`` idiom of the '
        'shell function under test (restart-all-orchestrators.sh::'
        'stamp_fleet_deploy_clock) so the fixture publishes the heartbeat the '
        'way production does. The atomicity is load-bearing to the test rather '
        'than decorative: the _rewrites_on_gate_polls watcher thread calls '
        'this WHILE the spawned script polls the same file, and '
        'drain_check._read_heartbeat turns the ValueError from a partially '
        'written file into "absent" — a verdict no rewrite asked for, i.e. a '
        'flake. Stated plainly: there is NO semantic here beyond '
        'atomic_write_text\'s reach, so this is a migration candidate, held '
        'back only because whether the fixture should keep mirroring the shell '
        'idiom is a test-design call for that follow-up and not for a merge '
        'resolution.',
    # --- task 7045
    ('shared/src/shared/_pytest_inject/_df_defect_plugin.py', '_write_atomically'):
        'STDLIB-ONLY INJECTED PLUGIN — the class of fleet_files.atomic_write_text, '
        'dashboard-watchdog.save_state and render_systemd_unit.main above, so '
        'that argument is not restated. verify loads this module into TARGET '
        'projects\' pytest runs via ``-p _df_defect_plugin``, merging only its '
        'own directory onto PYTHONPATH (orchestrator/src/orchestrator/'
        'verify_cmd.py::with_defect_plugin, verify.py::_target_subprocess_env). '
        'Those targets have no ``shared`` install, so the plugin may import '
        'stdlib and pytest only and ``shared.safe_io.atomic_write_text`` cannot '
        'resolve there (plans/defect-tests-prd.md decision 19). It writes the '
        '``<junit>.tests.json`` collection map and the ``--df-defect-outcomes`` '
        'file from one designated writer via mkstemp + os.replace, so a '
        'consumer (verify.py::_archive_junit_report, ζ1, client-feed) never '
        'reads a torn map. shared/tests/test_df_defect_plugin.py pins the '
        'stdlib-only import set: every run puts an unimportable ``shared`` '
        'ahead of the plugin directory on PYTHONPATH (TestTargetsWithoutShared). '
        'The name is not one '
        'test_atomic_write_text_helpers_only_delegate inspects, so this entry '
        'silences no delegate check. A migration candidate only if targets ever '
        'gain ``shared``. Added by task 7045.',
}


def _find_renamers(source: str) -> list[str]:
    """Return the qualified names of functions in *source* that rename a path.

    Covers all four spellings the repo actually uses, because a scan for any
    one of them leaves a hole big enough to hide a copy in:

    * ``os.replace(tmp, dest)`` — eight of the ten sites 3223 consolidated.
    * ``os.rename(tmp, dest)`` — ``escalation.queue._atomic_write_path``.
    * ``tmp.replace(dest)`` — ``evals.rereview``, ``service_restart``.
    * ``tmp.rename(dest)`` — ``digest.write_digest_entry``, which is the
      writer ``b3_gate._save_state`` was documented as modelled on.

    The two ``Path``-method forms are matched by arity: ``Path.replace`` and
    ``Path.rename`` take exactly one positional argument, while the far more
    common ``str.replace(old, new)`` takes two, so requiring exactly one
    positional arg and no keywords separates them without a type-inference
    pass.

    AST-based rather than a text grep on purpose: six of the migrated modules
    still *mention* ``os.replace`` in a docstring describing what
    ``atomic_write_text`` does for them, and a text scan would flag all six as
    false positives.

    Limitation, stated rather than papered over: this finds the rename, which
    is the half of the pattern that cannot be omitted.  A copy that factored
    its rename out into a helper would be attributed to that helper instead —
    including a helper NESTED inside it, since attribution stops at the
    innermost enclosing function (see :func:`_own_body`).  That is a deliberate
    narrowing, not a hole: the nested function gets its own qualname from
    ``visit`` below and its own allowlist entry, so the rename is still
    reported, just at one site instead of a chain of them.
    """
    return _find_renamers_in_tree(ast.parse(source))


def _own_body(fn: ast.AST) -> Iterator[ast.AST]:
    """Yield the nodes of *fn* that belong to *fn* rather than to a nested def.

    ``ast.walk`` descends into nested ``FunctionDef`` nodes, so a rename inside
    a closure used to be attributed to the closure AND to every function
    lexically enclosing it.  That is not free: each spurious qualname needs its
    own ``_ALLOWED_RENAMERS`` key, an allowlist key ALSO silences
    ``test_atomic_write_text_helpers_only_delegate`` for that (file, name)
    pair, and an entry whose only honest reason is "the detector did this"
    dilutes the list's invariant that every entry is a reasoned survivor.

    ``Lambda`` is deliberately NOT cut here, and the asymmetry with
    ``FunctionDef`` is the whole point: ``visit`` assigns qualnames to
    ``FunctionDef``/``AsyncFunctionDef``/``ClassDef`` only, so a nested def has
    a name of its own to carry the attribution while a lambda has none.
    Cutting lambdas too would attribute ``f = lambda p: p.replace(dest)`` to
    nothing at all — trading a duplicate report for a missed one.  A nested
    ``ClassDef`` body IS walked (its statements execute in this function's
    frame) while its methods are not (they get ``outer.Inner.method``).
    """
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        stack.extend(ast.iter_child_nodes(node))


def _find_renamers_in_tree(tree: ast.AST) -> list[str]:
    """The already-parsed half of :func:`_find_renamers`, whose docstring documents
    every detector semantic below.

    Split out so the batch scan can parse each file ONCE and hand the same tree
    to both AST tests — see :func:`_scan_source_trees` for why that matters.
    """
    found: list[str] = []

    def is_rename(sub) -> bool:
        if not (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)):
            return False
        if sub.func.attr not in ('replace', 'rename'):
            return False
        receiver = sub.func.value
        if isinstance(receiver, ast.Name) and receiver.id == 'os':
            return True
        # Path.replace(target) / Path.rename(target): exactly one positional
        # argument.  str.replace(old, new) takes two and is excluded here.
        return len(sub.args) == 1 and not sub.keywords

    def visit(node, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, f'{prefix}{child.name}.')
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                qualname = f'{prefix}{child.name}'
                if any(is_rename(sub) for sub in _own_body(child)):
                    found.append(qualname)
                visit(child, f'{qualname}.')
            else:
                visit(child, prefix)

    visit(tree, '')
    return found


def _find_write_helpers(source: str, tree: ast.AST) -> list[tuple[str, bool]]:
    """``(name, delegates)`` for every ``(_)atomic_write_text`` def in *tree*.

    The structural half of ``test_atomic_write_text_helpers_only_delegate``,
    split out for the same single-parse reason as
    :func:`_find_renamers_in_tree`.  Deliberately carries NO policy: the
    ``safe_io.py``-is-the-implementation skip and the ``_ALLOWED_RENAMERS``
    skip both stay in the test, where they can be read next to the invariant
    they qualify.
    """
    return [
        (node.name, 'safe_io.atomic_write_text(' in (ast.get_source_segment(source, node) or ''))
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name in ('_atomic_write_text', 'atomic_write_text')
    ]


@functools.cache
def _read_tree(tree: str) -> tuple[tuple[str, str], ...]:
    """Read every ``*.py`` under ONE tree — once per process, then cached.

    Cached PER TREE rather than per tuple-of-trees on purpose: ``_SRC_TREES``
    and the pointer sweep's tree list overlap, and a per-tuple cache would
    re-read every ``_SRC_TREES`` tree for the sweep.
    """
    root = _REPO_ROOT / tree
    # HARD assert for every tree this guard reads (scanned, or pointer-swept
    # for a fenced package — see _POINTER_EXTRA_TREES), kept rather than
    # downgraded to pytest.skip, and that is only correct BECAUSE this guard is
    # now repo-level (task 3388): at the repo root every scanned tree is
    # guaranteed present, so a missing one means the fence silently covers
    # less.  The skip fallback was the price of NOT relocating; having
    # relocated, do not also pay it.  Paired with
    # test_every_declared_tree_contributes_scanned_files below, which catches
    # the case this assert cannot: a tree that IS a directory and rglobs
    # nothing.
    assert root.is_dir(), (
        f'{tree} not found under {_REPO_ROOT} — this guard walks fixed tree '
        f'names, so a moved/renamed package must update its tree list rather '
        f'than let the guard silently scan nothing.'
    )
    return tuple(
        (py.relative_to(_REPO_ROOT).as_posix(), py.read_text(encoding='utf-8'))
        for py in sorted(root.rglob('*.py'))
    )


def _walk_trees(trees: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """``(relpath, source)`` for every ``*.py`` under *trees*, in tree order.

    Duplicates are NOT removed here — ``scripts/tests`` sits inside the
    ``scripts`` scan root — because only the pointer sweep spans overlapping
    trees and it dedupes by relpath itself.
    """
    return tuple(item for tree in trees for item in _read_tree(tree))


class _ScannedModule(NamedTuple):
    """The derived facts one scanned module contributes — never its AST."""

    relpath: str
    #: Qualnames that rename a path into place (:func:`_find_renamers`).
    renamers: tuple[str, ...]
    #: ``(name, delegates)`` per ``(_)atomic_write_text`` def.
    write_helpers: tuple[tuple[str, bool], ...]


# Sound: between a dot and an attribute name Python allows only whitespace, a line continuation,
# or (inside brackets) newlines and comments; the write-helper finder matches only (_)atomic_write_text defs.
# A comment runs to its newline, so the gap splits one way only and the search cannot backtrack exponentially.
_MAY_RENAME_OR_DEFINE_A_WRITER = re.compile(r'\.(?:\s|\\|#[^\n]*\n)*(?:replace|rename)\b|atomic_write_text')


def _scan_module(relpath: str, source: str) -> _ScannedModule:
    """The facts *source* contributes; it is parsed only when it could hold one.

    The source is read as the parser reads identifiers, under NFKC, as
    ``orchestrator/tests/_tree_scan.py::ParsedModule.may_name`` does.
    """
    names_text = source if source.isascii() else unicodedata.normalize('NFKC', source)
    if not _MAY_RENAME_OR_DEFINE_A_WRITER.search(names_text):
        return _ScannedModule(relpath, (), ())
    tree = ast.parse(source)
    return _ScannedModule(relpath, tuple(_find_renamers_in_tree(tree)), tuple(_find_write_helpers(source, tree)))


@functools.cache
def _scan_source_trees() -> tuple[_ScannedModule, ...]:
    """Scan every file in ``_SRC_TREES`` once and cache the derived facts.

    Parsing, not reading, dominates this guard's cost, so each file is parsed
    at most once for both AST tests, and a file that cannot hold a finding is
    not parsed at all (:func:`_scan_module`).  Under ``-n auto --dist
    loadgroup`` the cache is per worker, so the pass is shared only because
    both tests carry ``_SWEEP_GROUP_NAME``.

    It caches facts rather than trees: the parsed trees would stay resident
    for the rest of the pytest session, hundreds of MB on a box this suite
    shares with concurrent verify legs, while the facts are a few KB.
    """
    return tuple(_scan_module(relpath, source) for relpath, source in _walk_trees(_SRC_TREES))


_SWEEP_GROUP_NAME = 'atomic_write_regrowth_sweep'


def _unapproved_renamers_failure(unapproved: Collection[tuple[str, str]]) -> str:
    offenders = sorted(unapproved)
    this_file = Path(__file__).resolve().relative_to(_REPO_ROOT).as_posix()
    return '\n'.join([
        f'{len(offenders)} new hand-rolled rename-into-place site(s):',
        *(f'  {file}::{qualname}' for file, qualname in offenders),
        'Fix each site one of two ways:',
        '  1. Write through shared.safe_io.atomic_write_text (shared/src/shared/safe_io.py) instead of '
        'renaming a temp file into place by hand; nothing else to edit.',
        '  2. If the site cannot (it moves an existing file rather than writing one, say), add its key '
        f'and the reason to _ALLOWED_RENAMERS in {this_file}:',
        *(
            f"    {(file, qualname)!r}: '<why this site cannot use atomic_write_text>',"
            for file, qualname in offenders
        ),
    ])


def _iter_source_files():
    """Yield (repo-relative posix path, source text) for every tree in ``_SRC_TREES``.

    A thin view over the cached ``_read_tree``, which carries the hard
    ``assert root.is_dir()`` and the argument for keeping it hard.  Kept as a
    named function because the tests and comments below refer to it, and
    because "the set of files this guard scans" is a concept worth a name.
    """
    yield from _walk_trees(_SRC_TREES)


#: The one helper ``test_atomic_write_text_helpers_only_delegate`` must always
#: still be looking at.  Same role as ``_CONTROL_MODULES`` further down, for the
#: same reason: that test's skip condition is membership in
#: ``_ALLOWED_RENAMERS``, so every future allowlist entry silences one more
#: name, and a bare "did we find any?" check degrades one entry at a time until
#: it is checking nothing.  prompt_artifact is the strongest available control —
#: it is the helper ``test_prompt_artifact.py`` monkeypatches at five sites, so
#: it is load-bearing for another suite and cannot quietly disappear.  If it
#: genuinely moves, REPOINT this at another delegating helper rather than
#: deleting the assertion, which would restore the vacuity it exists to prevent.
_DELEGATE_CONTROL = 'shared/src/shared/prompt_artifact.py::_atomic_write_text'

_REGROWN = (
    'import json, os\n'
    'def _save_raw(self, state):\n'
    '    tmp = self._path.with_suffix(".json.tmp")\n'
    '    tmp.write_text(json.dumps(state), encoding="utf-8")\n'
    '    os.replace(str(tmp), str(self._path))\n'
)
_OS_RENAME_VARIANT = (
    'import os\n'
    'class S:\n'
    '    def _write(self, path, text):\n'
    '        os.rename(tmp, path)\n'
)
_PATH_METHOD_VARIANT = (
    'def _write(path, text):\n'
    '    tmp = path.with_suffix(".tmp")\n'
    '    tmp.write_text(text)\n'
    '    tmp.rename(path)\n'
)
_PATH_REPLACE_VARIANT = (
    'def _write(path, text):\n'
    '    tmp.replace(path)\n'
)
_NESTED = (
    'import os\n'
    'class S:\n'
    '    def _persist(self, payload):\n'
    '        def _write():\n'
    '            os.replace(tmp, self._path)\n'
    '        return _write\n'
)
_LAMBDA_BODY = (
    'def outer(dest):\n'
    '    f = lambda p: p.replace(dest)\n'
    '    return f\n'
)


class TestNoRegrownAtomicWriters:
    """The consolidated pattern cannot silently re-duplicate."""

    def test_detector_fires_on_a_regrown_copy(self):
        """The detector has teeth: it flags a re-inlined tmp+rename block.

        Without this, a detector that silently matched nothing would make
        every other test in this class pass vacuously.  The sample below is
        the exact shape task 3223 removed from five call sites.
        """
        assert _find_renamers(_REGROWN) == ['_save_raw']
        assert _find_renamers(_OS_RENAME_VARIANT) == ['S._write']

        # Path-method spellings: the hole that let digest.write_digest_entry,
        # rereview.atomic_write_json and service_restart sit unseen by an
        # os.replace-only scan.
        assert _find_renamers(_PATH_METHOD_VARIANT) == ['_write']
        assert _find_renamers(_PATH_REPLACE_VARIANT) == ['_write']

    def test_detector_attributes_a_rename_to_its_innermost_function(self):
        """A rename in a closure names the CLOSURE, not the chain enclosing it.

        The original detector used ``ast.walk``, which descends into nested
        defs, so a nested writer was reported once per enclosing function.
        Measured at the base this amendment was written against, that produced
        exactly one spurious qualname across all six trees
        (``curator_escalator.py::CuratorEscalator._persist_state``, whose only
        ``os.replace`` lives in its nested ``_write``) and it had to be bought
        off with an allowlist entry whose stated reason was that there was no
        reason — while ALSO silencing the delegate check for that name.

        The lambda case is the other half of the contract and the reason
        ``_own_body`` cuts at ``FunctionDef`` but not at ``Lambda``: a lambda
        gets no qualname of its own, so cutting there would report the rename
        NOWHERE.  A narrowing that loses a site is worse than the duplication
        it removes.
        """
        assert _find_renamers(_NESTED) == ['S._persist._write']
        assert _find_renamers(_LAMBDA_BODY) == ['outer']

        # A nested class's METHOD gets its own qualname; a rename in the class
        # BODY executes in the enclosing function's frame and stays there.
        nested_class = (
            'import os\n'
            'def outer():\n'
            '    class Inner:\n'
            '        os.replace(a, b)\n'
            '        def m(self):\n'
            '            os.replace(c, d)\n'
        )
        assert _find_renamers(nested_class) == ['outer', 'outer.Inner.m']

    def test_detector_ignores_str_replace(self):
        """``str.replace(old, new)`` is not a rename.

        The Path-method branch keys on arity, so this is the false positive
        that would fire on half the repo if the arity check regressed.
        """
        two_arg = (
            'def normalise(s):\n'
            '    return s.replace("-", "_").replace(" ", "")\n'
        )
        assert _find_renamers(two_arg) == []

    def test_detector_ignores_docstring_mentions(self):
        """A docstring describing the pattern is not an implementation of it.

        Six migrated modules still reference ``os.replace`` in prose; flagging
        those would make the guard unusable and train people to disable it.
        """
        prose_only = (
            'def _save_raw(self, state):\n'
            '    """Delegates to safe_io.atomic_write_text (tmp + os.replace)."""\n'
            '    safe_io.atomic_write_text(self._path, state)\n'
        )
        assert _find_renamers(prose_only) == []

    @pytest.mark.parametrize('source', [
        pytest.param(_REGROWN, id='regrown'),
        pytest.param(_OS_RENAME_VARIANT, id='os-rename'),
        pytest.param(_PATH_METHOD_VARIANT, id='path-rename'),
        pytest.param(_PATH_REPLACE_VARIANT, id='path-replace'),
        pytest.param(_NESTED, id='nested'),
        pytest.param(_LAMBDA_BODY, id='lambda-body'),
        pytest.param('import os\ndef w(a, b):\n    os . replace(a, b)\n', id='whitespace-around-the-dot'),
        pytest.param('import os\ndef w(a, b):\n    os.\\\n        replace(a, b)\n', id='line-continuation'),
        pytest.param('import os\ndef w(a, b):\n    (os.  # why\n     replace)(a, b)\n', id='comment-in-brackets'),
        pytest.param('import os\ndef w(a, b):\n    os.\uff52eplace(a, b)\n', id='nfkc-spelling'),
        pytest.param('def _atomic_write_text(path, text):\n    path.write_text(text)\n', id='write-helper'),
    ])
    def test_the_parse_prefilter_keeps_every_site_the_detector_finds(self, source):
        unfiltered = _ScannedModule(
            'x.py', tuple(_find_renamers(source)), tuple(_find_write_helpers(source, ast.parse(source))),
        )
        assert unfiltered.renamers or unfiltered.write_helpers
        assert _scan_module('x.py', source) == unfiltered

    def test_an_unapproved_renamer_failure_names_both_fixes(self):
        unapproved = {('orchestrator/src/orchestrator/x.py', 'C._write'), ('fused-memory/src/fused_memory/y.py', '_spool')}

        message = _unapproved_renamers_failure(unapproved)

        assert 'shared.safe_io.atomic_write_text' in message
        assert any(
            'tests/scripts/test_atomic_write_regrowth.py' in line and '_ALLOWED_RENAMERS' in line
            for line in message.splitlines()
        ), message
        entry_lines = [line.strip() for line in message.splitlines() if line.strip().startswith('(')]
        entries = ast.literal_eval('{' + ''.join(entry_lines) + '}')
        assert set(entries) == unapproved
        assert all(isinstance(reason, str) for reason in entries.values())

    @pytest.mark.xdist_group(_SWEEP_GROUP_NAME)
    def test_no_unapproved_renamers_in_source_trees(self):
        """Every rename-into-place in a ``_SRC_TREES`` tree is a known, reasoned survivor."""
        actual = {
            (module.relpath, qualname)
            for module in _scan_source_trees()
            for qualname in module.renamers
        }

        unapproved = actual - set(_ALLOWED_RENAMERS)
        assert not unapproved, _unapproved_renamers_failure(unapproved)

        # HARD assert on stale entries, kept rather than downgraded to a
        # warning, for the same reason as the is_dir assert above: repo-level,
        # every tree is present, so a stale entry means the site really is gone
        # or really stopped renaming.  When someone finally migrates the
        # allowlisted orchestrator digest.write_digest_entry this fires — and
        # the fix is the one-line allowlist deletion the message spells out, in
        # THIS repo-level module, not a red suite in a package that merely
        # happened to host the guard.
        stale = set(_ALLOWED_RENAMERS) - actual
        assert not stale, (
            'Stale _ALLOWED_RENAMERS entries (site is gone or no longer '
            f'renames): {sorted(stale)}. Remove them so the allowlist keeps '
            'describing reality.'
        )

    @pytest.mark.xdist_group(_SWEEP_GROUP_NAME)
    def test_atomic_write_text_helpers_only_delegate(self):
        """The surviving ``_atomic_write_text`` names must stay one-liners.

        Task 3223 kept these module-level names (test_prompt_artifact.py
        monkeypatches one at five sites) but emptied their bodies down to a
        delegation.  Re-inlining a real implementation under the old name is
        the most likely way the duplication comes back, because the name would
        still look consolidated from every call site.

        NO COUNT IS WRITTEN HERE, deliberately — this docstring said "the four
        surviving names" from before the widening to six trees and was wrong by
        the time anyone read it (task 3388).  For orientation only, measured at
        that widening: six such function names existed across ``_SRC_TREES``,
        of which this test actually checks THREE (shared/src/shared/
        {memory_eval_limits,memory_eval_metrics,prompt_artifact}.py).  The other
        three are skipped by construction rather than overlooked —
        shared/src/shared/safe_io.py::atomic_write_text is the blessed
        implementation (skipped by path), and fleet_files's and
        bake_off_storage_shape's copies are allowlisted exceptions (skipped by
        _ALLOWED_RENAMERS).  Merging main back in then added a SEVENTH name and
        a THIRD such exception, scripts/census_tagger_debris.py::
        _atomic_write_text — a site that arrived while this task was in flight,
        so the checked-to-skipped ratio moved the wrong way again without this
        test changing.  Re-run the test to learn today's numbers.

        THAT NARROWNESS IS THE REASON FOR THE FENCE BELOW.  Three of six is
        already thin, the widening to six trees added zero delegate coverage,
        and two allowlist entries (bake_off, then census_tagger_debris on the
        merge) each deliberately removed one — so the trend is downward,
        observed twice, and every future entry costs another name.  The
        docstring above USED to be the only thing recording that; it is now
        asserted, against a named control, so the drift reports itself.
        """
        offenders = []
        checked = []
        for module in _scan_source_trees():
            if module.relpath == 'shared/src/shared/safe_io.py':
                continue  # the blessed implementation lives here
            for name, delegates in module.write_helpers:
                if (module.relpath, name) in _ALLOWED_RENAMERS:
                    # Same documented exceptions as the sibling guard above.
                    # fleet_files in particular MUST keep an inlined body: it
                    # is stdlib-only so spawn-claude.sh can run session_registry
                    # (which imports it) with no venv, and importing shared
                    # made that unimportable there.
                    continue
                checked.append(f'{module.relpath}::{name}')
                if not delegates:
                    offenders.append(f'{module.relpath}::{name} does not delegate')

        # ANTI-VACUITY, in the same shape as `assert pointers` in the pointer
        # sweep below and `_CONTROL_MODULES` in the tree check.  This test was
        # the only one in the module without such a fence, and it is the one
        # that most needs it: its skip condition is membership in
        # _ALLOWED_RENAMERS, so every entry added there silences one more name,
        # silently and by design.  Without this it could iterate every
        # scanned file, collect nothing, and report green forever.
        assert checked, (
            'The delegate check examined no helpers. Real ones exist '
            f'({_DELEGATE_CONTROL}), so an empty result means the walk or the '
            'name filter regressed, not that the repo got clean.'
        )
        assert _DELEGATE_CONTROL in checked, (
            f'{_DELEGATE_CONTROL} is no longer being checked. Either it moved '
            '(repoint _DELEGATE_CONTROL at another delegating helper) or it '
            'was added to _ALLOWED_RENAMERS, which SILENCES this test for that '
            f'name — an allowlist entry buys off both guards at once. Checked: '
            f'{sorted(checked)}'
        )

        assert not offenders, (
            'These helpers stopped delegating to shared.safe_io.atomic_write_text '
            'and re-inlined their own implementation:\n  ' + '\n  '.join(offenders)
        )


def test_the_source_tree_sweeps_share_one_xdist_worker(request):
    sweeps = {
        TestNoRegrownAtomicWriters.test_no_unapproved_renamers_in_source_trees,
        TestNoRegrownAtomicWriters.test_atomic_write_text_helpers_only_delegate,
    }
    selected = [
        item for item in request.session.items if getattr(item, 'function', None) in sweeps
    ]
    if not selected:
        pytest.skip('no source-tree sweep is selected in this session')

    assert single_xdist_group(selected) == _SWEEP_GROUP_NAME


# ---------------------------------------------------------------------------
# Module boundary and anti-vacuity fences (task 3388)
# ---------------------------------------------------------------------------
#
# Two tests ABOUT the guard above rather than about the source trees: one keeps
# the guard out of the package suite it was relocated from, the other keeps it
# from reporting green while scanning nothing.

#: The ONE file this module's boundary test pins.  Deliberately a single file
#: rather than a walk of ``shared/tests/**/*.py`` — see the scope-limit block
#: in test_atomic_write_guard_does_not_scan_sibling_package_trees.
_GUARDED_FILE = 'shared/tests/test_safe_io.py'

#: Directory names of the packages ``shared`` does not own.  The boundary test
#: below flags any BARE PATH LITERAL rooted in one of these.
#:
#: WHY NOT EXACT MEMBERSHIP, which is what this used to be.  The predicate was
#: ``node.value in _SIBLING_SCAN_ROOTS`` against the five exact strings
#: ``orchestrator/src``, ``escalation/src``, ``fused-memory/src``,
#: ``fused-memory/scripts``, ``scripts`` — so a re-added cross-tree sweep only
#: had to SPELL ITS ROOT DIFFERENTLY to walk past the fence.  Both
#: ``'orchestrator/src/orchestrator'`` (a deeper literal) and
#: ``_REPO_ROOT / 'orchestrator/src' / 'orchestrator'`` (a longer join) are
#: exactly the coupling this fence exists to prevent, and both were green.
#: Keying on the leading SEGMENT instead of the whole string closes every
#: spelling that still writes the path down.
#:
#: PROSE SAFETY is what exact matching bought, and widening must not lose it: a
#: comment or docstring in the guarded file may legitimately DISCUSS another
#: package — the relocated guard's own scope block does, at length.  So
#: :func:`_is_sibling_path_literal` additionally requires the constant to be a
#: bare path with no whitespace anywhere in it.  A prose mention is a sentence;
#: a scan root is a path.  MEASURED: zero constants in the guarded file match
#: today, prose and all.
#:
#: ``tests`` is deliberately ABSENT from this set.  The repo-root ``tests/`` is
#: not a package, and a literal naming this guard's own home
#: (``tests/scripts/test_atomic_write_regrowth.py``) is a POINTER — the thing
#: ``test_allowlist_pointers_resolve_to_the_guard_module`` exists to keep
#: resolvable.  Flagging it here would put the module's two guards in direct
#: contradiction.
_SIBLING_PACKAGE_DIRS = frozenset({
    'orchestrator',
    'escalation',
    'fused-memory',
    'cockpit',
    'dashboard',
    'sampler',
    'scripts',
})


def _is_sibling_path_literal(value: str) -> bool:
    """True if *value* is a bare path rooted in a package ``shared`` does not own.

    RESIDUAL HOLE, stated rather than left for the next reader to find.  A root
    assembled at RUNTIME from individually-innocent segments still evades this:
    ``os.path.join('orchestrator', 'src')``, ``_REPO_ROOT / 'orchestrator' /
    'src'``, or ``_REPO_ROOT.parent``.  Closing that needs dataflow, not a
    constant sweep, and a lone ``'orchestrator'`` cannot be flagged on its own
    without firing on every ordinary use of the word.  The hole is narrower
    than what preceded it — an author now has to deliberately NOT write the
    path down — and the re-add this fence is really for is a copy-paste of an
    existing cross-tree gate, which has no cheap spelling left.
    """
    if '/' not in value or any(ch.isspace() for ch in value):
        return False
    return value.split('/', 1)[0] in _SIBLING_PACKAGE_DIRS

#: One real, long-lived module per declared tree.  ``_SRC_TREES`` yielding
#: *something* is not enough — a tree that rglobs only a stray ``__init__.py``
#: would satisfy a bare non-empty check while scanning nothing that matters.
_CONTROL_MODULES = {
    'shared/src': 'shared/src/shared/safe_io.py',
    'orchestrator/src': 'orchestrator/src/orchestrator/digest.py',
    'escalation/src': 'escalation/src/escalation/queue.py',
    'fused-memory/src': 'fused-memory/src/fused_memory/reconciliation/event_queue.py',
    'fused-memory/scripts': 'fused-memory/scripts/bake_off_storage_shape.py',
    'scripts': 'scripts/legibility/codebook.py',
    'cockpit/src': 'cockpit/src/cockpit/ui_config.py',
    'dashboard/src': 'dashboard/src/dashboard/app.py',
    'sampler/src': 'sampler/src/sampler/store.py',
}


def test_atomic_write_guard_does_not_scan_sibling_package_trees():
    """``shared/tests/test_safe_io.py`` declares no sibling package as a scan root.

    THE INVARIANT THIS DELIVERS, stated at its true width.  The atomic-write
    anti-regrowth guard must not be turnable red by a refactor in a package
    ``shared`` does not own.  Task 3388's worked example: the guard allowlists
    ``orchestrator/src/orchestrator/digest.py::write_digest_entry`` and flags it
    there as a prime migration candidate — so while the guard lived in
    ``shared/tests``, migrating or renaming that orchestrator function turned
    the SHARED suite red, at a site no orchestrator author would think to look.
    Relocating the guard to this repo-level directory (step 4) is what removes
    that coupling, and this test is what keeps it removed.

    SCOPE LIMIT — READ THIS BEFORE TRUSTING A GREEN RUN.  Two limits, and the
    second used to go unstated.

    (a) WITHIN the pinned file, the check is a CONSTANT sweep.  It used to be
    exact string equality against five scan roots, which a re-add evaded just
    by spelling its root differently — ``'orchestrator/src/orchestrator'``
    would have passed.  :func:`_is_sibling_path_literal` now keys on the
    leading path segment, which closes every spelling that writes the path
    down; a root assembled at runtime from innocent segments still evades it,
    and that residual is documented at the predicate rather than left implicit.

    (b) This test pins ONE file, not ``shared/tests`` as a whole.  It does NOT
    establish that shared's suite is standalone-runnable, and it is not meant
    to: the whole-tree source gates, which name sibling trees by design, live
    in ``tests/repo_guards`` (``CONTRIBUTING.md`` §2, "Where repo-wide gates
    live"), but other shared tests still read outside their package.

    WHY THE NARROW FORM.  A walk of ``shared/tests/**/*.py`` asserting the
    whole directory names no sibling tree would fence more than this guard's
    one home.  The fence's purpose is SPOT: the atomic-write
    guard has one home, this module, so ``test_safe_io.py`` must not fork a
    second sweep.
    """
    target = _REPO_ROOT / _GUARDED_FILE
    assert target.is_file(), (
        f'{_GUARDED_FILE} not found under {_REPO_ROOT}. This test pins one named '
        f'file, so a move or rename must update _GUARDED_FILE rather than let the '
        f'check silently pass over a file that is no longer there.'
    )

    offenders = [
        f'{_GUARDED_FILE}:{node.lineno}: {node.value!r}'
        for node in ast.walk(ast.parse(target.read_text(encoding='utf-8')))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _is_sibling_path_literal(node.value)
    ]

    assert not offenders, (
        f'{_GUARDED_FILE} names a bare path in a package shared does not own:\n  '
        + '\n  '.join(offenders)
        + '\nThe atomic-write anti-regrowth guard lives in '
        'tests/scripts/test_atomic_write_regrowth.py; extend it there rather than '
        'forking a second sweep into safe_io\'s unit suite. A new gate over the '
        'shared first_party_tree parse belongs beside that fixture in tests/repo_guards '
        '(CONTRIBUTING.md §2, "Where repo-wide gates live"). If the '
        'literal is genuinely PROSE rather than a scan root, write it as prose: '
        'the predicate only flags a bare path with no whitespace in it.'
    )


def test_sibling_path_literal_predicate_resists_respelling():
    """The boundary predicate is not evadable by re-spelling the same root.

    The four rows below are the spellings a real re-add would plausibly use,
    and every one of them was GREEN under the exact-membership predicate this
    replaced.  The negative rows are the prose-safety property that exact
    matching bought and which the widening had to preserve — note the second
    one, which STARTS with a sibling path and is still prose: that is the case
    the no-whitespace rule exists for, and the reason this is not a `startswith`
    check.
    """
    for value in (
        'orchestrator/src',                 # the original exact form
        'orchestrator/src/orchestrator',    # a deeper literal
        'fused-memory/scripts',
        'cockpit/src',
    ):
        assert _is_sibling_path_literal(value), value

    for value in (
        'shared/src',                       # shared owns this one
        'shared/tests/test_safe_io.py',
        'orchestrator/src is walked by the relocated guard, not by this one',
        'tests/scripts/test_atomic_write_regrowth.py',  # a pointer, not a root
        'orchestrator',                     # lone segment: the documented hole
        'safe_io.atomic_write_text(',
        '',
    ):
        assert not _is_sibling_path_literal(value), value


def test_every_declared_tree_contributes_scanned_files():
    """Every tree in ``_SRC_TREES`` actually contributes files to the scan.

    THE ANTI-VACUITY FENCE, and the load-bearing one of the two.  The guard's
    own ``assert root.is_dir()`` catches a DELETED tree.  It does not catch a
    tree that is present and rglobs nothing useful — which is exactly how a
    fence that was just WIDENED reports green while silently scanning less than
    it did before, and is the failure mode task 3388 exists to close.  So this
    asserts two things per tree: that it yields at least one scanned file, and
    that one named, long-lived control module from it is in the scanned set.
    """
    scanned = {relpath for relpath, _ in _iter_source_files()}

    # Annotated set[str] rather than the bare set() calls: pyright infers
    # set[Literal['shared/src', ...]] from the _SRC_TREES tuple and then
    # rejects `-` against set[str] (reportOperatorIssue).
    declared: set[str] = set(_SRC_TREES)
    controlled: set[str] = set(_CONTROL_MODULES)

    assert controlled == declared, (
        'Every declared tree needs a named control module, or the anti-vacuity '
        'check degrades to "the tree yielded something" for the unpaired one.\n'
        f'  declared but uncontrolled: {sorted(declared - controlled)}\n'
        f'  controlled but undeclared: {sorted(controlled - declared)}'
    )

    empty = [tree for tree in _SRC_TREES
             if not any(p.startswith(f'{tree}/') for p in scanned)]
    assert not empty, (
        f'Declared scan trees contributed NO files: {empty}. The tree exists (the '
        'is_dir assertion passed) but rglobbed nothing, so the guard is scanning '
        'less than its _SRC_TREES claims while still reporting green.'
    )

    missing = sorted(
        control for control in _CONTROL_MODULES.values() if control not in scanned
    )
    assert not missing, (
        f'Control modules absent from the scanned set: {missing}. Either the guard '
        'stopped reaching into that tree, or the module genuinely moved — in which '
        'case repoint _CONTROL_MODULES at another long-lived module in the same '
        'tree rather than deleting the entry, which would restore the vacuity this '
        'test exists to prevent.'
    )


def test_every_fenced_package_tests_dir_is_a_required_pointer_tree():
    """The tests dir of every package whose ``src`` this guard fences is swept, hard.

    ``_POINTER_EXTRA_TREES`` states the rule; this asserts it, so the next
    widening of ``_SRC_TREES`` cannot leave a fenced package's tests behind.
    Flat trees with no ``/src`` suffix have no sibling ``tests`` to derive.
    """
    required: set[str] = set(_POINTER_EXTRA_TREES)
    fenced_tests = sorted(
        f'{tree.removesuffix("/src")}/tests'
        for tree in _SRC_TREES
        if tree.endswith('/src')
        and (_REPO_ROOT / tree.removesuffix('/src') / 'tests').is_dir()
    )
    missing = [tests for tests in fenced_tests if tests not in required]
    assert not missing, (
        f'Tests dirs of fenced packages missing from _POINTER_EXTRA_TREES: {missing}. '
        'Rule: the tests dir of every package whose src tree this guard FENCES is '
        'a REQUIRED pointer tree, swept with a hard is_dir assertion.'
    )


# ---------------------------------------------------------------------------
# Pointer resolution (task 3388)
# ---------------------------------------------------------------------------

#: Prose of the form ``_ALLOWED_RENAMERS`` in ``<path>.py`` — i.e. the path a
#: comment CLAIMS is the symbol's home.  Keyed on that ADJACENCY, deliberately,
#: and NOT on the obvious looser form "the file mentions the symbol and also
#: names some .py path".  Measured: the loose form matches 30+ .py paths inside
#: this module alone, because every _ALLOWED_RENAMERS KEY is a .py path sitting
#: beside the symbol — so the check would fail on its own definition site.
#:
#: Backticks are optional and the gaps span newlines AND the ``#`` of a wrapped
#: comment: fleet_files.py wraps the phrase across a line break inside a
#: docstring (pure whitespace), while test_safe_io.py's pointer wraps inside a
#: ``#`` comment block.  A plain ``\s+`` matches the first and silently misses
#: the second — measured, when this module's own pointer went unseen — so a
#: pointer that merely got rewrapped would stop being checked without anything
#: reporting it.  A pointer written without RST markup is still a pointer.
_POINTER_RE = re.compile(r'_ALLOWED_RENAMERS`{0,2}[\s#]+in[\s#]+`{0,2}([\w./\-]+\.py)')

#: Trees swept for pointers IN ADDITION to _SRC_TREES.  A stale pointer is a
#: documentation defect, and documentation about this guard lives mostly in
#: test files — which _SRC_TREES only reaches for the two flat operator trees.
#: ``scripts/tests`` is already inside the ``scripts`` scan root and
#: ``tests/scripts`` inside ``tests``; the walk dedupes by path.
#:
#: REQUIRED (hard ``assert root.is_dir()``): the tests dir of every package
#: whose src tree this guard FENCES, plus the repo-root ``tests`` that hosts
#: this module.  If one of those is absent, either a fenced package or the
#: guard's own home is gone, and that is a real defect worth a red.  Since task
#: 5261 fenced every workspace member's src, that is every member's tests dir,
#: and test_every_fenced_package_tests_dir_is_a_required_pointer_tree enforces
#: the pairing.  A pointer-only tree for a package this guard does NOT fence
#: does not belong here — see the module docstring.
_POINTER_EXTRA_TREES = (
    'shared/tests',
    'orchestrator/tests',
    'escalation/tests',
    'fused-memory/tests',
    'cockpit/tests',
    'dashboard/tests',
    'sampler/tests',
    'tests',
)


def _iter_pointer_candidates():
    """Yield (repo-relative posix path, source) over _SRC_TREES + the tests trees.

    Deduped by relpath because the tree lists overlap by construction
    (``scripts/tests`` sits inside the ``scripts`` scan root, ``tests/scripts``
    inside ``tests``).  The reads are shared with the source-tree walk through
    ``_read_tree``'s per-tree cache, so sweeping a tree this module already
    scans costs nothing beyond the dedupe.
    """
    seen: set[str] = set()
    for relpath, source in _walk_trees(_SRC_TREES + _POINTER_EXTRA_TREES):
        if relpath in seen:
            continue
        seen.add(relpath)
        yield relpath, source


def test_allowlist_pointers_resolve_to_the_guard_module():
    """Every comment claiming to name the allowlist's home names a file that has it.

    A REFERENCE-RESOLUTION check, not a prose pin.  It asserts that a named path
    exists AND actually contains the assignment — nothing about wording — so it
    does not go stale when someone rewrites the surrounding sentence, and it is
    not satisfied by a file that still exists but no longer owns the symbol.
    That second half is the load-bearing one: it is exactly the state task 3388
    step 4 created by moving the guard out of ``shared/tests/test_safe_io.py``,
    a file that very much still exists.

    The guard module itself is excluded by identity — the file that DEFINES the
    symbol is the definition, not a pointer to it.  Belt-and-braces rather than
    load-bearing: the adjacency matcher self-matches 0 times here (verified),
    which is the whole reason it is keyed on adjacency.
    """
    guard_module = Path(__file__).resolve().relative_to(_REPO_ROOT).as_posix()

    pointers: list[str] = []
    broken: list[str] = []
    for relpath, source in _iter_pointer_candidates():
        if relpath == guard_module:
            continue
        for match in _POINTER_RE.finditer(source):
            claimed = match.group(1)
            site = f'{relpath}:{source.count(chr(10), 0, match.start()) + 1}'
            pointers.append(site)
            target = _REPO_ROOT / claimed
            if not target.is_file():
                broken.append(f'{site} names {claimed}, which does not exist')
            elif '_ALLOWED_RENAMERS = ' not in target.read_text(encoding='utf-8'):
                broken.append(
                    f'{site} names {claimed}, which exists but no longer defines '
                    f'the allowlist'
                )

    # Non-vacuity: pointers to this guard DO exist in the repo, so finding none
    # means the matcher regressed, not that the docs got tidy.
    assert pointers, (
        'The pointer sweep matched nothing. Real pointers exist (orchestrator '
        'fleet_files.py and test_fleet_files.py both carry one), so '
        'an empty result means _POINTER_RE stopped matching or '
        '_iter_pointer_candidates stopped walking — not that the repo is clean.'
    )

    assert not broken, (
        'Stale pointers to the atomic-write allowlist:\n  '
        + '\n  '.join(broken)
        + f'\nThe allowlist lives in {guard_module}. Repoint the path and leave '
        'the surrounding paragraph alone; the rationale it records is unchanged.'
    )
