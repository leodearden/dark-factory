"""Tests for scripts/audit_delivered_checks.py — the READ-ONLY, STATUS-AWARE
retroactive sweep over checked-in ``delivered_checks`` (task 3500, SCOPE item 5).

Mirrors test_audit_combine_gate_marker_loss.py: pure functions get direct
pytest coverage; ``main()`` gets subprocess coverage.

NO TEST HERE ASSERTS A COUNT OR TASK ID DERIVED FROM THE LIVE DATABASES.
tasks.db is mutated continuously by the running orchestrator, so a test
pinning "the live DB yields N findings" would be a guessed threshold that goes
red the moment another task lands. Every assertion runs against synthetic temp
databases and synthetic temp git repos whose contents the test controls
exactly — the same discipline that file's docstring requires.

WHY STATUS IS THE AXIS. Evaluating a descriptor against MAIN TODAY yields a bit, not a verdict: the
same "``expect: present`` and it matches" observation is the SUCCESS state of a
landed producer and a never-fires vacuous gate on a live one. Measured over the
checked-in corpus, a status-blind rule flags 313/548 (57%) of descriptors —
overwhelmingly correctly delivered work. The producer's STATUS is what turns
the bit into a disposition, and status lives in tasks.db, which is why this is
a script and not a test.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from _task_db_scan import decode_metadata
from audit_delivered_checks import (
    _TASK_IN_SUBJECT_RE,
    DISPOSITION_BROKEN,
    DISPOSITION_DELIVERED,
    DISPOSITION_HEALTHY,
    DISPOSITION_INERT,
    DISPOSITION_NO_TASK,
    DISPOSITION_SUPERSEDED,
    DISPOSITION_UNEVALUABLE,
    DISPOSITION_UNWIRED_LIVE_GATE,
    DISPOSITION_VACUOUS_LIVE_GATE,
    AuditCoverage,
    DescriptorRow,
    Finding,
    ProjectAudit,
    audit_project,
    classify_descriptor,
    evaluate_row,
    format_report,
    load_manifest_checks,
    load_open_dependents,
    load_task_index,
    stale_path_findings,
    stale_path_is_actionable,
    structural_findings,
)
from shared.delivered_check_polarity import CheckOutcome
from shared.tasks_db_readonly import TaskDbProblem, TaskDbUnreadable
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

# ---------------------------------------------------------------------------
# classify_descriptor — the pure core, and the whole point of the script.
#
# The three inputs are the descriptor's OUTCOME against main today, the
# producer's STATUS, and (only for a would-be defect) the id of a later task
# that reintroduced the pattern. Nothing else: no history, no heuristics.
# ---------------------------------------------------------------------------


def _row(**overrides):
    """A minimal DescriptorRow; every test overrides only what it asserts on."""
    fields = {
        'task_id': 42,
        'tag': 'master',
        'status': 'done',
        'name': 'cap-one',
        'kind': 'grep',
        'pattern': 'SomeSymbol',
        'expect': 'present',
        'paths': ('src/',),
        'source': 'metadata',
        'manifest': None,
        'task_label': None,
    }
    fields.update(overrides)
    return DescriptorRow(**fields)


class TestClassifyDescriptor:
    def test_done_and_expect_present_with_no_match_is_broken(self):
        """(a) The mode-2/mode-3 defect class: the producer closed, and the
        capability its check asserts is nowhere on main. Whatever the check was
        supposed to gate was never gated."""
        assert classify_descriptor(CheckOutcome.FAIL, status='done', stamped=True) == DISPOSITION_BROKEN

    def test_done_and_expect_absent_still_matching_is_broken(self):
        """(b) The same defect from the other polarity. FAIL already encodes
        the polarity — interpret_grep_rc inverts on `expect` — so the
        classifier never re-derives it and the two cells collapse to one rule."""
        assert classify_descriptor(CheckOutcome.FAIL, status='done', stamped=True) == DISPOSITION_BROKEN

    @pytest.mark.parametrize('status', ['pending', 'blocked', 'in-progress', 'deferred'])
    def test_non_terminal_and_already_passing_is_a_vacuous_live_gate(self, status):
        """(c) THE DISPOSITION THAT JUSTIFIES THE WHOLE SWEEP. A live task
        whose check ALREADY passes on main is gating nothing: landing the
        producer cannot change the verdict, so any dependent is either released
        for the wrong reason or held for one that will never clear."""
        assert (
            classify_descriptor(CheckOutcome.PASS, status=status, stamped=True)
            == DISPOSITION_VACUOUS_LIVE_GATE
        )

    @pytest.mark.parametrize('status', ['pending', 'blocked', 'in-progress', 'deferred'])
    def test_non_terminal_and_failing_is_healthy(self, status):
        """(d) The normal majority: a forward-looking check on unbuilt work.
        This cell MUST stay silent or the report is unreadable."""
        assert classify_descriptor(CheckOutcome.FAIL, status=status, stamped=True) == DISPOSITION_HEALTHY

    def test_done_and_passing_is_delivered(self):
        """(e) The success state, and the one a status-blind sweep misreads as
        vacuity for 57% of the corpus."""
        assert classify_descriptor(CheckOutcome.PASS, status='done', stamped=True) == DISPOSITION_DELIVERED

    def test_supersession_outranks_broken(self):
        """(f) SUPERSESSION IS NOT A DEFECT. The measured case: task 3618's
        `expect: absent` gzip checks fail on main today only because task 3578
        deliberately RESTORED gzip reading afterwards. The descriptor was
        correct, delivered, and then legitimately undone by later work — so it
        must never be counted as an authoring defect."""
        assert (
            classify_descriptor(CheckOutcome.FAIL, status='done', stamped=True, superseded_by='3578')
            == DISPOSITION_SUPERSEDED
        )

    def test_supersession_does_not_rewrite_a_healthy_verdict(self):
        # A supersession signal only ever explains away a would-be DEFECT.
        # Letting it relabel a delivered or healthy row would launder a real
        # disposition into a footnote.
        assert (
            classify_descriptor(CheckOutcome.PASS, status='done', stamped=True, superseded_by='3578')
            == DISPOSITION_DELIVERED
        )
        assert (
            classify_descriptor(CheckOutcome.FAIL, status='pending', stamped=True, superseded_by='3578')
            == DISPOSITION_HEALTHY
        )

    def test_cancelled_producer_is_inert_never_broken(self):
        # A cancelled task promised nothing and gates nothing. Reporting its
        # failing check as `broken` would be a false positive on abandoned
        # work; reporting it as a live gate would be false too.
        assert classify_descriptor(CheckOutcome.FAIL, status='cancelled', stamped=True) == DISPOSITION_INERT
        assert classify_descriptor(CheckOutcome.PASS, status='cancelled', stamped=True) == DISPOSITION_INERT

    def test_unevaluable_is_its_own_disposition(self):
        # ERRORED is not FAIL. git being unable to answer must never be
        # rendered as "the capability was never delivered" — that is the
        # no-silent-fail-soft invariant, and it is the exact confusion the
        # runtime gate's own rc>=2 -> ERRORED boundary exists to prevent.
        for status in ('done', 'pending', 'cancelled', None):
            assert (
                classify_descriptor(CheckOutcome.ERRORED, status=status, stamped=True)
                == DISPOSITION_UNEVALUABLE
            )

    def test_descriptor_reaching_no_task_is_reported_not_dropped(self):
        """(g) COVERAGE, never silence. A sidecar capability whose task_id
        resolves to no row in tasks.db cannot be classified — but dropping it
        would present a partial sweep as a complete one."""
        assert classify_descriptor(CheckOutcome.PASS, status=None, stamped=True) == DISPOSITION_NO_TASK
        assert classify_descriptor(CheckOutcome.FAIL, status=None, stamped=True) == DISPOSITION_NO_TASK

    @pytest.mark.parametrize('status', ['pending', 'in-progress', 'deferred', 'blocked'])
    def test_live_failing_check_never_stamped_is_an_unwired_live_gate(self, status):
        """A sound forward-looking descriptor its live producer never
        received: the runtime gate cannot see it, so its dependents dispatch
        ungated. It must not read as the ordinary 'healthy' majority."""
        assert (
            classify_descriptor(CheckOutcome.FAIL, status=status, stamped=False)
            == DISPOSITION_UNWIRED_LIVE_GATE
        )

    @pytest.mark.parametrize('status', ['pending', 'in-progress', 'deferred', 'blocked'])
    def test_live_failing_check_that_is_stamped_stays_healthy(self, status):
        assert (
            classify_descriptor(CheckOutcome.FAIL, status=status, stamped=True)
            == DISPOSITION_HEALTHY
        )

    def test_stamped_must_be_stated_by_every_caller(self):
        # A default of True would let a caller that forgot the argument read
        # an unwired gate as healthy — the silent under-report this
        # disposition exists to remove.
        with pytest.raises(TypeError):
            classify_descriptor(CheckOutcome.FAIL, status='pending')  # pyright: ignore[reportCallIssue]

    def test_stamping_matters_in_no_other_cell(self):
        # Every other cell is already decided by polarity or status: an
        # unstamped vacuous or broken descriptor is still that defect.
        cases = [
            (CheckOutcome.PASS, 'pending', DISPOSITION_VACUOUS_LIVE_GATE),
            (CheckOutcome.PASS, 'done', DISPOSITION_DELIVERED),
            (CheckOutcome.FAIL, 'done', DISPOSITION_BROKEN),
            (CheckOutcome.FAIL, 'cancelled', DISPOSITION_INERT),
            (CheckOutcome.PASS, 'cancelled', DISPOSITION_INERT),
            (CheckOutcome.FAIL, None, DISPOSITION_NO_TASK),
            (CheckOutcome.ERRORED, 'pending', DISPOSITION_UNEVALUABLE),
        ]
        for outcome, status, expected in cases:
            for stamped in (True, False):
                assert (
                    classify_descriptor(outcome, status=status, stamped=stamped)
                    == expected
                )


# ---------------------------------------------------------------------------
# load_task_index — tasks.db -> statuses and stamped checks, read-only.
# ---------------------------------------------------------------------------


class TestLoadTaskIndex:
    def test_reads_grep_descriptors_with_the_producer_status(self, make_tasks_db):
        db = make_tasks_db([
            {
                'id': 10,
                'status': 'done',
                'metadata': {
                    'delivered_checks': [
                        {
                            'name': 'cap-one',
                            'kind': 'grep',
                            'pattern': 'SomeSymbol',
                            'expect': 'present',
                            'paths': ['src/'],
                        }
                    ]
                },
            },
        ])

        rows = load_task_index(str(db)).metadata_rows

        assert len(rows) == 1
        row = rows[0]
        assert (row.task_id, row.status, row.name) == (10, 'done', 'cap-one')
        assert (row.pattern, row.expect, row.paths) == ('SomeSymbol', 'present', ('src/',))
        assert row.source == 'metadata'

    def test_script_and_manual_kinds_are_stamped_but_not_swept(self, make_tasks_db):
        # The sweep is a statement about grep POLARITY against a tree. A script
        # check has no pattern to evaluate and belongs to the script-target
        # guard in shared/tests/test_capability_manifest.py instead. It is
        # still STAMPED, so it still dedupes a same-named sidecar capability.
        db = make_tasks_db([
            {
                'id': 11,
                'status': 'done',
                'metadata': {
                    'delivered_checks': [
                        {'name': 'c', 'kind': 'script', 'script': 'scripts/x.py'},
                    ]
                },
            },
        ])

        index = load_task_index(str(db))

        assert index.metadata_rows == ()
        assert index.stamped_names == {(11, 'c')}

    def test_path_descriptors_are_loaded_for_the_stale_path_sweep(self, make_tasks_db):
        db = make_tasks_db([
            {
                'id': 16,
                'status': 'pending',
                'metadata': {
                    'delivered_checks': [
                        {'name': 'p', 'kind': 'path', 'expect': 'present',
                         'paths': ['src/b.py']},
                    ]
                },
            },
        ])

        rows = load_task_index(str(db)).metadata_rows

        assert [(r.task_id, r.name, r.kind, r.pattern, r.paths) for r in rows] == [
            (16, 'p', 'path', None, ('src/b.py',)),
        ]

    @pytest.mark.parametrize('paths', [None, [], [42, None]])
    def test_a_path_descriptor_without_usable_paths_is_skipped(self, make_tasks_db, paths):
        db = make_tasks_db([
            {
                'id': 17,
                'status': 'pending',
                'metadata': {
                    'delivered_checks': [
                        {'name': 'p', 'kind': 'path', 'expect': 'present', 'paths': paths},
                    ]
                },
            },
        ])

        index = load_task_index(str(db))

        assert index.metadata_rows == ()
        assert index.stamped_names == {(17, 'p')}

    def test_malformed_metadata_is_skipped_not_raised(self, make_tasks_db):
        # A single undecodable row must not abort a whole-project sweep.
        db = make_tasks_db([
            {'id': 12, 'status': 'done', 'metadata': '{not json'},
            {'id': 13, 'status': 'pending', 'metadata': None},
            {
                'id': 14,
                'status': 'done',
                'metadata': {
                    'delivered_checks': [
                        {'name': 'ok', 'kind': 'grep', 'pattern': 'X', 'expect': 'present'}
                    ]
                },
            },
        ])

        index = load_task_index(str(db))

        assert [r.task_id for r in index.metadata_rows] == [14]
        assert index.stamped_names == {(14, 'ok')}
        assert set(index.statuses) == {12, 13, 14}

    def test_metadata_is_decoded_as_the_sibling_audits_decode_it(self, make_tasks_db):
        # A BLOB-typed metadata column is still metadata: the decoder every
        # audit script shares accepts bytes, so this one must too.
        db = make_tasks_db([{'id': 18, 'status': 'done'}])
        blob = json.dumps({
            'delivered_checks': [
                {'name': 'blob', 'kind': 'grep', 'pattern': 'X', 'expect': 'present'}
            ]
        }).encode()
        conn = sqlite3.connect(db)
        try:
            conn.execute('UPDATE tasks SET metadata = ? WHERE id = 18', (blob,))
            conn.commit()
        finally:
            conn.close()

        index = load_task_index(str(db))

        assert [(r.task_id, r.name) for r in index.metadata_rows] == [(18, 'blob')]
        assert index.stamped_names == {(18, 'blob')}
        assert 'delivered_checks' in decode_metadata(blob)

    def test_connection_is_read_only(self, make_tasks_db):
        # READ-ONLY/REPORT-ONLY is a structural guarantee, not a convention:
        # the URI mode makes writing impossible rather than merely unwritten.
        db = make_tasks_db([{'id': 15, 'status': 'done'}])
        conn = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
        try:
            with pytest.raises(sqlite3.OperationalError):
                conn.execute("UPDATE tasks SET status = 'cancelled'")
        finally:
            conn.close()


def test_load_open_dependents_refuses_a_stub_instead_of_reading_nobody_blocked(tmp_path):
    """Its `no such table` swallow is for a store lacking only the
    dependencies table; a 0-byte stub has no tables at all."""
    stub = tmp_path / 'tasks.db'
    stub.write_bytes(b'')

    with pytest.raises(TaskDbUnreadable) as refused:
        load_open_dependents(str(stub))

    assert refused.value.reason is TaskDbProblem.EMPTY_STUB


# ---------------------------------------------------------------------------
# evaluate_row — the SAME primitive the runtime gate runs.
# ---------------------------------------------------------------------------


def _init_repo(root, files):
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'init', '-b', 'main', str(root)], check=True, capture_output=True)
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
    subprocess.run(['git', '-C', str(root), 'add', '-A'], check=True, capture_output=True)
    subprocess.run(
        ['git', '-C', str(root), '-c', 'user.email=t@e', '-c', 'user.name=t',
         'commit', '-m', 'seed'],
        check=True, capture_output=True,
    )
    return root


class TestEvaluateRow:
    def test_present_pattern_that_matches_the_tree_passes(self, tmp_path):
        root = _init_repo(tmp_path / 'repo', {'src/a.py': 'class SomeSymbol:\n    pass\n'})
        row = _row(pattern='SomeSymbol', expect='present', paths=('src/',))
        assert evaluate_row(row, repo_root=str(root)) is CheckOutcome.PASS

    def test_present_pattern_with_no_match_fails(self, tmp_path):
        root = _init_repo(tmp_path / 'repo', {'src/a.py': 'pass\n'})
        row = _row(pattern='SomeSymbol', expect='present', paths=('src/',))
        assert evaluate_row(row, repo_root=str(root)) is CheckOutcome.FAIL

    def test_non_repo_root_is_errored_never_a_verdict(self, tmp_path):
        plain = tmp_path / 'not-a-repo'
        plain.mkdir()
        assert evaluate_row(_row(), repo_root=str(plain)) is CheckOutcome.ERRORED

    def test_a_path_row_is_evaluated_as_existence(self, tmp_path):
        # An EMPTY file exists but holds no line for a grep to match: only an
        # existence check reads it as present.
        root = _init_repo(tmp_path / 'repo', {'src/a.py': 'pass\n', 'src/empty.py': ''})

        def outcome(path, expect='present'):
            row = _row(kind='path', pattern=None, paths=(path,), expect=expect)
            return evaluate_row(row, repo_root=str(root))

        assert outcome('src/a.py') is CheckOutcome.PASS
        assert outcome('src/empty.py') is CheckOutcome.PASS
        assert outcome('src/b.py') is CheckOutcome.FAIL
        assert outcome('src/b.py', expect='absent') is CheckOutcome.PASS

    def test_a_kind_with_no_probe_is_refused_by_name(self, tmp_path):
        root = _init_repo(tmp_path / 'repo', {'src/a.py': 'pass\n'})

        with pytest.raises(ValueError, match="kind 'script'"):
            evaluate_row(_row(kind='script', pattern=None), repo_root=str(root))


# ---------------------------------------------------------------------------
# audit_project — the three-source join, and the report's sections.
# ---------------------------------------------------------------------------


class TestAuditProject:
    def test_joins_status_from_tasks_db_with_evaluation_against_the_tree(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        root = _init_repo(tmp_path / 'proj', {'src/a.py': 'class Landed:\n    pass\n'})
        # The fixture first: it creates <root>/.taskmaster/tasks/ (and an empty
        # file there, which make_tasks_db then opens and schemas). Reversed,
        # make_tasks_db has no directory to write into.
        project_root_with_tasks_db(root)
        make_tasks_db(
            [
                # done + matches -> delivered
                {'id': 20, 'status': 'done', 'metadata': {'delivered_checks': [
                    {'name': 'landed', 'kind': 'grep', 'pattern': 'Landed',
                     'expect': 'present', 'paths': ['src/']}]}},
                # done + no match -> broken
                {'id': 21, 'status': 'done', 'metadata': {'delivered_checks': [
                    {'name': 'never-built', 'kind': 'grep', 'pattern': 'NeverBuilt',
                     'expect': 'present', 'paths': ['src/']}]}},
                # pending + already matches -> vacuous_live_gate
                {'id': 22, 'status': 'pending', 'metadata': {'delivered_checks': [
                    {'name': 'already-green', 'kind': 'grep', 'pattern': 'Landed',
                     'expect': 'present', 'paths': ['src/']}]}},
                # pending + no match -> healthy
                {'id': 23, 'status': 'pending', 'metadata': {'delivered_checks': [
                    {'name': 'forward', 'kind': 'grep', 'pattern': 'NotYet',
                     'expect': 'present', 'paths': ['src/']}]}},
            ],
            directory=root / '.taskmaster' / 'tasks',
        )

        audit = audit_project(str(root))
        by_task = {f.row.task_id: f.disposition for f in audit.findings}

        assert by_task[20] == DISPOSITION_DELIVERED
        assert by_task[21] == DISPOSITION_BROKEN
        assert by_task[22] == DISPOSITION_VACUOUS_LIVE_GATE
        assert by_task[23] == DISPOSITION_HEALTHY

    def test_manifest_capability_with_no_task_row_lands_in_coverage(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """(g) again, end to end: a sidecar naming a task that is not in this
        project's tasks.db is REPORTED, never dropped."""
        root = _init_repo(
            tmp_path / 'proj',
            {
                'src/a.py': 'pass\n',
                'plans/x-prd.capability-manifest.yaml': (
                    'prd: plans/x-prd.md\n'
                    'schema_version: 1\n'
                    'tasks:\n'
                    '  - label: α\n'
                    '    task_id: 999\n'
                    '    capabilities:\n'
                    '      - name: orphan\n'
                    '        binding: b\n'
                    '        verdict: PASS\n'
                    '        delivered_check:\n'
                    '          kind: grep\n'
                    '          pattern: Orphaned\n'
                    '          expect: present\n'
                ),
            },
        )
        project_root_with_tasks_db(root)
        make_tasks_db([{'id': 20, 'status': 'done'}],
                      directory=root / '.taskmaster' / 'tasks')

        audit = audit_project(str(root))

        orphans = [f for f in audit.findings if f.disposition == DISPOSITION_NO_TASK]
        assert [f.row.task_id for f in orphans] == [999]
        assert audit.coverage.descriptors_without_task == 1

    def test_sidecar_copy_is_a_phantom_when_metadata_carries_the_name_in_any_kind(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """The metadata copy is the one the runtime gate evaluates, so a
        sidecar capability whose (task_id, name) is already stamped is a
        phantom WHATEVER kind the stamped copy has. The measured shape: a
        producer's metadata carries the check as kind=path while its sidecar
        still spells it as a grep.

        The unstamped sibling cap-y is the positive control: it proves the
        sidecar was loaded and swept, so cap-x's absence is the dedupe and
        not a sidecar that silently failed to load."""
        root = _init_repo(
            tmp_path / 'proj',
            {
                'src/a.py': 'pass\n',
                'plans/x-prd.capability-manifest.yaml': (
                    'prd: plans/x-prd.md\n'
                    'schema_version: 1\n'
                    'tasks:\n'
                    '  - label: α\n'
                    '    task_id: 20\n'
                    '    capabilities:\n'
                    '      - name: cap-x\n'
                    '        binding: b\n'
                    '        verdict: FAIL\n'
                    '        delivered_check:\n'
                    '          kind: grep\n'
                    '          pattern: NotYetBuilt\n'
                    '          expect: present\n'
                    '          paths: [src/]\n'
                    '      - name: cap-y\n'
                    '        binding: b\n'
                    '        verdict: FAIL\n'
                    '        delivered_check:\n'
                    '          kind: grep\n'
                    '          pattern: AlsoNotYetBuilt\n'
                    '          expect: present\n'
                    '          paths: [src/]\n'
                ),
            },
        )
        project_root_with_tasks_db(root)
        make_tasks_db(
            [{'id': 20, 'status': 'pending', 'metadata': {'delivered_checks': [
                {'name': 'cap-x', 'kind': 'path', 'expect': 'present',
                 'paths': ['src/b.py']}]}}],
            directory=root / '.taskmaster' / 'tasks',
        )

        audit = audit_project(str(root))

        from_sidecar = {
            f.row.name: f.disposition for f in audit.findings if f.row.source == 'manifest'
        }
        assert audit.coverage.sidecars_unloadable == 0
        assert from_sidecar == {'cap-y': DISPOSITION_UNWIRED_LIVE_GATE}

    def test_path_descriptors_get_a_polarity_disposition(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """A path check carries an ``expect`` like a grep check, so the same
        status-by-outcome table classifies it."""
        def path_check(path):
            return {'delivered_checks': [
                {'name': 'p', 'kind': 'path', 'expect': 'present', 'paths': [path]}]}

        root = _init_repo(tmp_path / 'proj', {'src/a.py': 'pass\n'})
        project_root_with_tasks_db(root)
        make_tasks_db(
            [
                {'id': 30, 'status': 'done', 'metadata': path_check('src/a.py')},
                {'id': 31, 'status': 'done', 'metadata': path_check('src/never.py')},
                {'id': 32, 'status': 'pending', 'metadata': path_check('src/a.py')},
                {'id': 33, 'status': 'pending', 'metadata': path_check('src/never.py')},
                {'id': 34, 'status': 'cancelled', 'metadata': path_check('src/never.py')},
            ],
            directory=root / '.taskmaster' / 'tasks',
        )

        audit = audit_project(str(root))
        by_task = {f.row.task_id: f.disposition for f in audit.findings}

        assert by_task == {
            30: DISPOSITION_DELIVERED,
            31: DISPOSITION_BROKEN,
            32: DISPOSITION_VACUOUS_LIVE_GATE,
            33: DISPOSITION_HEALTHY,
            34: DISPOSITION_INERT,
        }
        assert audit.coverage.descriptors_total == len(audit.findings) == 5

    def test_a_grep_row_beside_path_rows_is_still_classified(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        root = _init_repo(tmp_path / 'proj', {'src/a.py': 'pass\n'})
        project_root_with_tasks_db(root)
        make_tasks_db(
            [{'id': 31, 'status': 'done', 'metadata': {'delivered_checks': [
                {'name': 'p', 'kind': 'path', 'expect': 'present', 'paths': ['src/b.py']},
                {'name': 'g', 'kind': 'grep', 'pattern': 'NeverBuilt',
                 'expect': 'present', 'paths': ['src/']},
            ]}}],
            directory=root / '.taskmaster' / 'tasks',
        )

        audit = audit_project(str(root))

        assert sorted((f.row.name, f.disposition) for f in audit.findings) == [
            ('g', DISPOSITION_BROKEN),
            ('p', DISPOSITION_BROKEN),
        ]
        assert audit.coverage.descriptors_total == 2

    def test_report_renders_supersession_in_its_own_section(self):
        # A superseded row must not sit in the DEFECTS section: it is a
        # correctly-authored descriptor that later work legitimately undid, and
        # filing it beside real defects is what makes a report get ignored.
        audit = ProjectAudit(
            project_root='/synthetic',
            findings=[
                Finding(row=_row(task_id=3618, name='gzip-gone'),
                        disposition=DISPOSITION_SUPERSEDED, superseded_by='3578'),
                Finding(row=_row(task_id=21, name='never-built'),
                        disposition=DISPOSITION_BROKEN),
            ],
            coverage=AuditCoverage(
                descriptors_total=2,
                descriptors_without_task=0,
                unevaluable=0,
                sidecars_unloadable=0,
            ),
        )

        report = format_report([audit])
        superseded_at = report.index('SUPERSEDED')
        broken_at = report.index('BROKEN')

        # Both rows are rendered, each under its OWN heading — the superseded
        # one carries the later task that explains it.
        assert 'gzip-gone' in report and 'never-built' in report
        assert '3578' in report
        assert superseded_at != broken_at
        assert 'COVERAGE' in report


def test_load_manifest_checks_carries_sidecar_path_capabilities(tmp_path):
    root = _init_repo(
        tmp_path / 'proj',
        {
            'src/a.py': 'pass\n',
            'plans/x-prd.capability-manifest.yaml': (
                'prd: plans/x-prd.md\n'
                'schema_version: 1\n'
                'tasks:\n'
                '  - label: α\n'
                '    task_id: 40\n'
                '    capabilities:\n'
                '      - name: file-lands\n'
                '        binding: b\n'
                '        verdict: FAIL\n'
                '        delivered_check:\n'
                '          kind: path\n'
                '          paths: [src/b.py]\n'
                '          expect: present\n'
            ),
        },
    )

    rows, unloadable = load_manifest_checks(str(root), {40: ('master', 'pending')})

    assert unloadable == 0
    assert [(r.task_id, r.name, r.kind, r.pattern, r.paths, r.source) for r in rows] == [
        (40, 'file-lands', 'path', None, ('src/b.py',), 'manifest'),
    ]


# ---------------------------------------------------------------------------
# main() — exercised as a REAL PROCESS, the way an operator runs it.
#
# Subprocess rather than in-process for the same reason the exemplar
# (scripts/tests/test_audit_combine_gate_marker_loss.py::_run_cli) does it: the flat-sibling
# `from _task_db_scan import ...` contract and the `_SHARED_SRC` sys.path bind
# are only genuinely exercised when sys.path[0] is scripts/ because the
# interpreter put it there, not because a conftest did.
# ---------------------------------------------------------------------------

_SCRIPT = str(Path(__file__).parent.parent / 'audit_delivered_checks.py')


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, _SCRIPT, *args], capture_output=True, text=True
    )


def _commit(root, message, files):
    """Add *files* — and ONLY *files* — and commit them under *message*.

    Staged by explicit pathspec rather than `git add -A`, which is not a style
    preference: by the time a test calls this, _make_project has already
    written .taskmaster/tasks/tasks.db into the tree, and that database
    contains each descriptor's pattern verbatim inside its metadata JSON. An
    `add -A` commits it, and every pattern then appears to have been
    reintroduced by whatever this commit's subject names — which silently
    fakes the supersession signal the tests below exist to check.
    """
    for rel, text in files.items():
        target = Path(root) / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding='utf-8')
    subprocess.run(['git', '-C', str(root), 'add', '--', *files],
                   check=True, capture_output=True)
    subprocess.run(
        ['git', '-C', str(root), '-c', 'user.email=t@e', '-c', 'user.name=t',
         'commit', '-m', message],
        check=True, capture_output=True,
    )
    return root


def _make_project(tmp_path, make_tasks_db, project_root_with_tasks_db, *,
                  tasks, files=None, name='proj'):
    """A synthetic project root: a real git repo plus a real tasks.db.

    Fixture ORDER matters and is the same trap conftest's
    project_root_with_tasks_db docstring records — that fixture must run
    first (it creates .taskmaster/tasks/ and an empty placeholder) and
    make_tasks_db second, or the seeded rows get blanked.
    """
    root = _init_repo(tmp_path / name, files or {'src/a.py': 'pass\n'})
    project_root_with_tasks_db(root)
    make_tasks_db(tasks, directory=root / '.taskmaster' / 'tasks')
    return root


def _checks(*entries):
    return {'delivered_checks': list(entries)}


def _seed_dependencies(root, edges):
    """Add a `dependencies` table to the project's tasks.db and seed *edges*.

    Seeded HERE rather than in conftest's `make_tasks_db` because that fixture
    is shared with three other sweep-script suites and is not in this task's
    file scope. The shape mirrors the live store exactly (tag/task_id/depends_on,
    where task_id is the DEPENDENT and depends_on the PRODUCER), which is also
    why the script under test must tolerate the table being ABSENT: every root
    built by the unmodified fixture has no such table, and a raised
    OperationalError there would be caught by sweep_project_roots as an
    "unreadable project" and turn a healthy sweep into a false exit 3.
    """
    db = Path(root) / '.taskmaster' / 'tasks' / 'tasks.db'
    conn = sqlite3.connect(db)
    try:
        conn.execute(
            'CREATE TABLE IF NOT EXISTS dependencies ('
            "  tag TEXT NOT NULL DEFAULT 'master',"
            '  task_id INTEGER NOT NULL,'
            '  depends_on INTEGER NOT NULL,'
            '  PRIMARY KEY (tag, task_id, depends_on))'
        )
        conn.executemany(
            'INSERT INTO dependencies (tag, task_id, depends_on) VALUES (?, ?, ?)',
            [('master', dependent, producer) for dependent, producer in edges],
        )
        conn.commit()
    finally:
        conn.close()


def _grep(name, pattern, expect='present', paths=('src/',)):
    return {'name': name, 'kind': 'grep', 'pattern': pattern,
            'expect': expect, 'paths': list(paths)}


class TestParserContract:
    def test_project_root_is_repeatable_and_bound_to_the_shared_dest(self):
        """(a) THE TIER-3 PARSER CONTRACT, checked rather than assumed.

        _task_db_scan.run_audit_cli reads `args.project_roots` straight off the
        Namespace and documents that the dest is "a convention the two sides
        must agree on rather than something the shared code guarantees" — a
        script spelling dest='roots' gets an AttributeError from inside shared
        code. This is what keeps this adopter honest.
        """
        from audit_delivered_checks import _build_parser

        args = _build_parser().parse_args(
            ['--project-root', '/a', '--project-root', '/b', '--json']
        )

        assert args.project_roots == ['/a', '/b']
        assert args.json is True

    def test_defaults_leave_root_resolution_to_the_shared_layer(self):
        from audit_delivered_checks import _build_parser

        args = _build_parser().parse_args([])

        # None, never [] — resolve_project_roots' precedence chain treats an
        # empty list as "the operator asked for no roots" and a None as "fall
        # through to the env / default root".
        assert args.project_roots is None
        assert args.json is False


class TestExitConstants:
    def test_exit_constants_alias_the_shared_tier_3_codes(self):
        """(b) The per-script EXIT_* names must BE the shared values, not
        copies. Since the returns live in _task_db_scan.run_audit_cli, nothing
        else stops this script redefining EXIT_OK = 9 while its epilog keeps
        promising 0 — the exact drift the exemplar's
        test_exit_constants_alias_the_shared_tier_3_codes exists to prevent."""
        from _task_db_scan import (
            AUDIT_EXIT_FINDINGS,
            AUDIT_EXIT_NO_ROOT,
            AUDIT_EXIT_NOTHING_AUDITED,
            AUDIT_EXIT_OK,
        )
        from audit_delivered_checks import (
            EXIT_DEFECTS,
            EXIT_NO_ROOT,
            EXIT_NOTHING_AUDITED,
            EXIT_OK,
        )

        assert EXIT_OK == AUDIT_EXIT_OK
        assert EXIT_DEFECTS == AUDIT_EXIT_FINDINGS
        assert EXIT_NO_ROOT == AUDIT_EXIT_NO_ROOT
        assert EXIT_NOTHING_AUDITED == AUDIT_EXIT_NOTHING_AUDITED


class TestMainExitCodes:
    def test_clean_root_exits_ok(self, tmp_path, make_tasks_db,
                                 project_root_with_tasks_db):
        """(c) The steady state: a landed producer whose check passes and a
        live one whose check is still forward-looking. Neither is actionable,
        so the sweep must exit 0 or it would be permanently red and ignored."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={'src/a.py': 'class Landed:\n    pass\n'},
            tasks=[
                {'id': 20, 'status': 'done',
                 'metadata': _checks(_grep('landed', 'Landed'))},
                {'id': 23, 'status': 'pending',
                 'metadata': _checks(_grep('forward', 'NotYetBuilt'))},
            ],
        )

        result = _run_cli('--project-root', str(root))

        assert result.returncode == 0
        assert 'COVERAGE' in result.stdout

    def test_broken_descriptor_exits_with_the_findings_code(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """(c) A done producer whose capability is nowhere on main today — the
        mode-2/mode-3 defect class — is ACTIONABLE and must drive exit 1."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            tasks=[{'id': 21, 'status': 'done',
                    'metadata': _checks(_grep('never-built', 'NeverBuilt'))}],
        )

        result = _run_cli('--project-root', str(root))

        assert result.returncode == 1
        assert 'never-built' in result.stdout

    def test_vacuous_live_gate_exits_with_the_findings_code(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """The disposition that justifies the sweep: a LIVE task whose check
        already passes is gating nothing, so it is actionable today."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={'src/a.py': 'class Landed:\n    pass\n'},
            tasks=[{'id': 22, 'status': 'pending',
                    'metadata': _checks(_grep('already-green', 'Landed'))}],
        )

        result = _run_cli('--project-root', str(root))

        assert result.returncode == 1
        assert 'already-green' in result.stdout

    def test_live_defects_are_ranked_above_terminal_rows(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """(c) RANKING IS THE TRIAGE SIGNAL. A vacuous gate on a LIVE producer
        is wedging dependents right now; a broken check on a closed one is
        historical debt. Printing the historical rows first is how a report
        stops being read."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={'src/a.py': 'class Landed:\n    pass\n'},
            tasks=[
                {'id': 21, 'status': 'done',
                 'metadata': _checks(_grep('terminal-defect', 'NeverBuilt'))},
                {'id': 22, 'status': 'pending',
                 'metadata': _checks(_grep('live-defect', 'Landed'))},
            ],
        )

        result = _run_cli('--project-root', str(root))

        assert result.returncode == 1
        assert result.stdout.index('live-defect') < result.stdout.index('terminal-defect')

    def test_open_dependents_are_named_beside_every_defect(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """THE ACTUAL ASK OF SCOPE ITEM 5. A report that names the broken
        descriptor without naming WHO IS STUCK behind it does not let an
        operator triage: the whole complaint is that a dependent sits blocked
        on a capability that can never be delivered."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            tasks=[
                {'id': 21, 'status': 'done',
                 'metadata': _checks(_grep('never-built', 'NeverBuilt'))},
                {'id': 77, 'status': 'blocked'},
                {'id': 78, 'status': 'done'},
            ],
        )
        _seed_dependencies(root, [(77, 21), (78, 21)])

        result = _run_cli('--project-root', str(root))

        assert result.returncode == 1
        # 77 is still open behind the defect; 78 already closed and is not.
        assert '77' in result.stdout
        assert 'open_dependents' in result.stdout

    def test_unwired_live_gate_is_actionable_and_names_its_dependents(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """A sidecar capability its open producer never received in
        metadata.delivered_checks is invisible to the runtime gate, so the
        producer's dependents dispatch ungated. Reported as 'healthy' it
        would never be printed; it must be a named, actionable section."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={
                'src/a.py': 'pass\n',
                'plans/x-prd.capability-manifest.yaml': (
                    'prd: plans/x-prd.md\n'
                    'schema_version: 1\n'
                    'tasks:\n'
                    '  - label: α\n'
                    '    task_id: 20\n'
                    '    capabilities:\n'
                    '      - name: wired\n'
                    '        binding: b\n'
                    '        verdict: FAIL\n'
                    '        delivered_check:\n'
                    '          kind: grep\n'
                    '          pattern: WiredYet\n'
                    '          expect: present\n'
                    '          paths: [src/]\n'
                    '      - name: unwired\n'
                    '        binding: b\n'
                    '        verdict: FAIL\n'
                    '        delivered_check:\n'
                    '          kind: grep\n'
                    '          pattern: UnwiredYet\n'
                    '          expect: present\n'
                    '          paths: [src/]\n'
                ),
            },
            tasks=[
                {'id': 20, 'status': 'pending',
                 'metadata': _checks(_grep('wired', 'WiredYet'))},
                {'id': 30, 'status': 'pending'},
            ],
        )
        _seed_dependencies(root, [(30, 20)])

        result = _run_cli('--project-root', str(root))
        payload = json.loads(_run_cli('--project-root', str(root), '--json').stdout)

        assert result.returncode == 1, result.stdout + result.stderr
        assert 'UNWIRED LIVE GATES (1)' in result.stdout
        # The next header is the first TERMINAL section: live ones come first.
        section = result.stdout.split('UNWIRED LIVE GATES (1)', 1)[1].split('  BROKEN (', 1)[0]
        [row_line] = [line for line in section.splitlines() if 'name=' in line]
        assert 'name=unwired' in row_line
        assert 'source=manifest' in row_line
        assert 'manifest=plans/x-prd.capability-manifest.yaml' in row_line
        assert 'open_dependents=30' in row_line
        finding = next(
            f for f in payload['projects'][0]['findings'] if f['name'] == 'unwired'
        )
        assert finding['disposition'] == DISPOSITION_UNWIRED_LIVE_GATE
        assert finding['reason']

    def test_superseded_rows_never_drive_the_exit_code(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """(d) SUPERSESSION IS REPORTED, NOT ACTIONED. The measured case: task
        3618's `expect: absent` gzip checks fail on main today only because
        task 3578 deliberately restored gzip reading afterwards. Exiting 1 on
        that would ask an operator to 'fix' correctly-superseded work."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={'src/a.py': 'pass\n'},
            tasks=[{'id': 3618, 'status': 'done',
                    'updated_at': '2020-01-01T00:00:00+00:00',
                    'metadata': _checks(
                        _grep('gzip-gone', 'GzipReader', expect='absent'))}],
        )
        _commit(root, 'fix(task-3578): restore gzip reading',
                {'src/a.py': 'class GzipReader:\n    pass\n'})

        result = _run_cli('--project-root', str(root))

        assert result.returncode == 0          # reported, never actionable
        assert 'SUPERSEDED' in result.stdout
        assert 'gzip-gone' in result.stdout
        assert '3578' in result.stdout


_SHIM_BODY = 'import sys\n\nfrom src import new_mod as target\n\nsys.modules[__name__] = target\n'

#: main carries a sys.modules shim, a live module, and (after _stale_project's
#: delete commit) no longer src/gone.py.
_STALE_TREE = {
    'src/new_mod.py': 'def real():\n    return 1\n',
    'src/old_mod.py': _SHIM_BODY,
    'src/gone.py': 'def legacy():\n    return 0\n',
}


def _delete(root, message, rel):
    """Commit the deletion of *rel* (a file or a directory) alone; the
    untracked tasks.db stays out."""
    subprocess.run(
        ['git', '-C', str(root), 'rm', '-q', '-r', rel], check=True, capture_output=True
    )
    subprocess.run(
        ['git', '-C', str(root), '-c', 'user.email=t@e', '-c', 'user.name=t',
         'commit', '-q', '-m', message],
        check=True, capture_output=True,
    )


def _stale_project(tmp_path, make_tasks_db, project_root_with_tasks_db, *, tasks,
                   files=None):
    root = _make_project(
        tmp_path, make_tasks_db, project_root_with_tasks_db,
        tasks=tasks, files={**_STALE_TREE, **(files or {})},
    )
    _delete(root, 'retire the gone module', 'src/gone.py')
    return root


def _shim_grep(name, pattern='BrandNewSymbol'):
    return _grep(name, pattern, paths=('src/old_mod.py',))


def _section(stdout, header, next_header):
    return stdout.split(header, 1)[1].split(next_header, 1)[0]


class TestStalePaths:
    """The STALE PATHS sweep: an expect=present check whose `paths` name a
    sys.modules shim or a mainline-removed path can never go green."""

    @pytest.mark.parametrize(
        ('removed', 'gone'),
        [('src/gone.py', 'src/gone.py'), ('src/olddir', 'src/olddir/')],
        ids=['file', 'directory-with-trailing-slash'],
    )
    def test_sweep_flags_shim_and_removed_paths_only(self, tmp_path, removed, gone):
        root = _init_repo(
            tmp_path / 'repo', {**_STALE_TREE, 'src/olddir/legacy.py': 'pass\n'}
        )
        _delete(root, 'retire the gone module', removed)
        rows = [
            _row(task_id=1, name='grep-shim', paths=('src/old_mod.py',)),
            _row(task_id=2, name='grep-gone', paths=(gone,)),
            _row(task_id=3, name='path-gone', kind='path', pattern=None, paths=(gone,)),
            _row(task_id=4, name='grep-new', paths=('src/never_created.py',)),
            _row(task_id=5, name='absent-shim', expect='absent', paths=('src/old_mod.py',)),
            _row(task_id=6, name='absent-gone', expect='absent', paths=(gone,)),
            _row(task_id=7, name='path-shim', kind='path', pattern=None,
                 paths=('src/old_mod.py',)),
            _row(task_id=8, name='grep-live', paths=('src/new_mod.py',)),
        ]

        sweep = stale_path_findings(rows, repo_root=str(root), ref='main')

        assert {(f.row.task_id, f.row.name, f.scope.path, f.code) for f in sweep.findings} == {
            (1, 'grep-shim', 'src/old_mod.py', 'shim_path'),
            (2, 'grep-gone', gone, 'removed_path'),
            (3, 'path-gone', gone, 'removed_path'),
        }
        removed = [f for f in sweep.findings if f.code == 'removed_path']
        assert all(
            f.scope.removed_in and 'retire the gone module' in f.scope.removed_in
            for f in removed
        )
        assert sweep.paths_unclassified == 0

    def test_a_row_yields_one_finding_per_stale_path_in_its_paths_order(self, tmp_path):
        root = _init_repo(tmp_path / 'repo', _STALE_TREE)
        _delete(root, 'retire the gone module', 'src/gone.py')
        row = _row(paths=('src/old_mod.py', 'src/new_mod.py', 'src/gone.py'))

        sweep = stale_path_findings([row], repo_root=str(root), ref='main')

        assert [(f.scope.path, f.code) for f in sweep.findings] == [
            ('src/old_mod.py', 'shim_path'),
            ('src/gone.py', 'removed_path'),
        ]

    def test_glob_entries_are_neither_classified_nor_counted_unclassified(self, tmp_path):
        root = _init_repo(tmp_path / 'repo', _STALE_TREE)
        row = _row(paths=('src/*.py', ':(glob)src/**', 'src/old_mod.py'))

        sweep = stale_path_findings([row], repo_root=str(root), ref='main')

        assert [(f.scope.path, f.code) for f in sweep.findings] == [
            ('src/old_mod.py', 'shim_path'),
        ]
        assert sweep.paths_unclassified == 0

    @pytest.mark.parametrize(
        ('status', 'open_dependents', 'actionable'),
        [
            ('pending', (), True),
            ('in-progress', (), True),
            ('blocked', (), True),
            ('deferred', (), True),
            ('done', (), False),
            ('done', (77,), True),
            ('cancelled', (77,), False),
            (None, (77,), False),
        ],
    )
    def test_actionability_follows_who_is_held(self, status, open_dependents, actionable):
        assert stale_path_is_actionable(status, open_dependents) is actionable

    def test_live_producer_with_a_shim_scoped_check_exits_1(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        root = _stale_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            tasks=[{'id': 50, 'status': 'pending', 'metadata': _checks(_shim_grep('cap'))}],
        )

        result = _run_cli('--project-root', str(root))

        assert result.returncode == 1, result.stdout + result.stderr
        assert 'STALE PATHS (1)' in result.stdout
        section = _section(result.stdout, 'STALE PATHS (1)', '  BROKEN (')
        lines = section.splitlines()
        [row_at] = [i for i, line in enumerate(lines) if 'task_id=' in line]
        row_line = lines[row_at]
        assert 'task_id=50' in row_line
        assert 'path=src/old_mod.py' in row_line
        assert 'code=shim_path' in row_line
        assert 'open_dependents=' in row_line
        assert lines[row_at + 1].strip().startswith('reason:')

    def test_done_producer_without_open_dependents_is_report_only(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        root = _stale_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            tasks=[{'id': 51, 'status': 'done',
                    'metadata': _checks(_shim_grep('cap', pattern='sys.modules'))}],
        )

        result = _run_cli('--project-root', str(root))

        assert result.returncode == 0, result.stdout + result.stderr
        assert 'STALE PATHS (0)' in result.stdout
        assert 'STALE PATHS, report-only (1)' in result.stdout
        report_only = result.stdout.split('STALE PATHS, report-only (1)', 1)[1]
        assert 'task_id=51' in report_only

    def test_cancelled_producer_is_report_only_even_with_an_open_dependent(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        root = _stale_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            tasks=[
                {'id': 56, 'status': 'cancelled', 'metadata': _checks(_shim_grep('cap'))},
                {'id': 79, 'status': 'blocked'},
            ],
        )
        _seed_dependencies(root, [(79, 56)])

        result = _run_cli('--project-root', str(root))

        assert result.returncode == 0, result.stdout + result.stderr
        assert 'STALE PATHS (0)' in result.stdout
        report_only = result.stdout.split('STALE PATHS, report-only (1)', 1)[1]
        assert 'task_id=56' in report_only
        assert 'status=cancelled' in report_only

    def test_done_producer_with_an_open_dependent_exits_1(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        root = _stale_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            tasks=[
                {'id': 51, 'status': 'done',
                 'metadata': _checks(_shim_grep('cap', pattern='sys.modules'))},
                {'id': 77, 'status': 'blocked'},
            ],
        )
        _seed_dependencies(root, [(77, 51)])

        result = _run_cli('--project-root', str(root))

        assert result.returncode == 1, result.stdout + result.stderr
        section = _section(result.stdout, 'STALE PATHS (1)', '  BROKEN (')
        assert 'open_dependents=77' in section

    def test_both_halves_are_swept_without_dedupe(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """A stale sidecar is re-stamped over a repaired record on
        re-decompose, so each half is its own artifact to repair."""
        sidecar = (
            'prd: plans/x-prd.md\n'
            'schema_version: 1\n'
            'tasks:\n'
            '  - label: α\n'
            '    task_id: 52\n'
            '    capabilities:\n'
            '      - name: cap\n'
            '        binding: b\n'
            '        verdict: FAIL\n'
            '        delivered_check:\n'
            '          kind: grep\n'
            '          pattern: BrandNewSymbol\n'
            '          expect: present\n'
            '          paths: [src/old_mod.py]\n'
        )
        root = _stale_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={'plans/x-prd.capability-manifest.yaml': sidecar},
            tasks=[{'id': 52, 'status': 'pending', 'metadata': _checks(_shim_grep('cap'))}],
        )

        audit = audit_project(str(root))

        assert sorted((f.row.source, f.row.name, f.code) for f in audit.stale_paths) == [
            ('manifest', 'cap', 'shim_path'),
            ('metadata', 'cap', 'shim_path'),
        ]

    @pytest.mark.parametrize(
        ('gone', 'removed_by'),
        [('src/gone.py', 'retire the gone module'),
         ('src/olddir/', 'retire the old package')],
        ids=['file', 'directory-with-trailing-slash'],
    )
    def test_json_carries_stale_paths_and_their_coverage(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db, gone, removed_by
    ):
        root = _stale_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={'src/olddir/legacy.py': 'pass\n'},
            tasks=[
                {'id': 53, 'status': 'pending', 'metadata': _checks(
                    _grep('gone', 'BrandNewSymbol', paths=(gone,)))},
                {'id': 78, 'status': 'pending'},
            ],
        )
        _delete(root, 'retire the old package', 'src/olddir')
        _seed_dependencies(root, [(78, 53)])

        result = _run_cli('--project-root', str(root), '--json')
        project = json.loads(result.stdout)['projects'][0]

        [entry] = project['stale_paths']
        assert entry['task_id'] == 53
        assert entry['path'] == gone
        assert entry['code'] == 'removed_path'
        assert removed_by in entry['removed_in']
        assert entry['actionable'] is True
        assert entry['open_dependents'] == [78]
        assert project['coverage']['scope_paths_unclassified'] == 0

    def test_an_unanswerable_classifier_is_counted_never_read_as_clean(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        root = _stale_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            tasks=[{'id': 54, 'status': 'pending', 'metadata': _checks(
                _shim_grep('shim'),
                _grep('gone', 'BrandNewSymbol', paths=('src/gone.py', 'src/old_mod.py')),
            )}],
        )

        audit = audit_project(str(root), ref='nope')

        assert audit.stale_paths == ()
        assert audit.coverage.scope_paths_unclassified == 2


class TestReportShape:
    def test_a_path_row_is_rendered_by_its_paths(self):
        row = _row(kind='path', pattern=None, paths=('src/gone.py',), status='done')
        audit = ProjectAudit(
            project_root='/synthetic',
            findings=[Finding(row=row, disposition=DISPOSITION_BROKEN)],
            coverage=AuditCoverage(
                descriptors_total=1, descriptors_without_task=0, unevaluable=0,
                sidecars_unloadable=0,
            ),
        )

        report = format_report([audit])

        assert 'paths=src/gone.py' in report
        assert 'pattern=None' not in report

    def test_json_is_an_object_carrying_coverage(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """(e) An OBJECT, never a bare array. A top-level array has nowhere to
        put COVERAGE, so a consumer parsing it could not distinguish a complete
        sweep from a partial one — the no-silent-fail-soft invariant."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            tasks=[{'id': 21, 'status': 'done',
                    'metadata': _checks(_grep('never-built', 'NeverBuilt'))}],
        )

        result = _run_cli('--project-root', str(root), '--json')
        payload = json.loads(result.stdout)

        assert isinstance(payload, dict)
        project = payload['projects'][0]
        assert set(project['coverage']) >= {
            'descriptors_total', 'descriptors_without_task',
            'unevaluable', 'sidecars_unloadable',
        }
        finding = next(f for f in project['findings'] if f['name'] == 'never-built')
        assert finding['disposition'] == DISPOSITION_BROKEN
        assert 'open_dependents' in finding

    def test_text_report_always_names_descriptors_that_reached_no_task(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """(e) The COVERAGE block is unconditional. Emitting it only when
        non-empty would let a partial sweep render byte-identically to a
        complete one."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={
                'src/a.py': 'pass\n',
                'plans/x-prd.capability-manifest.yaml': (
                    'prd: plans/x-prd.md\n'
                    'schema_version: 1\n'
                    'tasks:\n'
                    '  - label: α\n'
                    '    task_id: 999\n'
                    '    capabilities:\n'
                    '      - name: orphan\n'
                    '        binding: b\n'
                    '        verdict: PASS\n'
                    '        delivered_check:\n'
                    '          kind: grep\n'
                    '          pattern: Orphaned\n'
                    '          expect: present\n'
                ),
            },
            tasks=[{'id': 20, 'status': 'done'}],
        )

        result = _run_cli('--project-root', str(root))

        assert 'COVERAGE' in result.stdout
        assert 'no task row' in result.stdout
        # The orphan is COUNTED, not dropped.
        assert '999' in result.stdout

    def test_every_defect_row_carries_a_reason(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """A disposition name alone is a verdict without an argument. The
        indented `reason:` is what lets a reader decide whether to act without
        re-deriving the classification from the code."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            tasks=[{'id': 21, 'status': 'done',
                    'metadata': _checks(_grep('never-built', 'NeverBuilt'))}],
        )

        result = _run_cli('--project-root', str(root))

        assert 'reason:' in result.stdout


class TestStructuralSection:
    def test_structural_codes_are_listed_and_never_gate(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """A sidecar descriptor whose only match is a comment is REPORTED under
        its structural code, and a run carrying nothing else still exits 0:
        a structural code is a measurement of today's tree, which drifts."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={
                'src/a.py': '# ArchiveHook is described here, never defined\n',
                'plans/x-prd.capability-manifest.yaml': (
                    'prd: plans/x-prd.md\n'
                    'schema_version: 1\n'
                    'tasks:\n'
                    '  - label: α\n'
                    '    task_id: 20\n'
                    '    capabilities:\n'
                    '      - name: hook-wired\n'
                    '        binding: b\n'
                    '        verdict: PASS\n'
                    '        delivered_check:\n'
                    '          kind: grep\n'
                    '          pattern: ArchiveHook\n'
                    '          expect: present\n'
                    '          paths: [src/]\n'
                ),
            },
            tasks=[{'id': 20, 'status': 'done'}],
        )

        text = _run_cli('--project-root', str(root))
        payload = json.loads(_run_cli('--project-root', str(root), '--json').stdout)

        assert text.returncode == 0, text.stdout + text.stderr
        assert 'STRUCTURAL, report-only (1)' in text.stdout
        assert [(s['name'], s['code']) for s in payload['projects'][0]['structural']] == [
            ('hook-wired', 'vacuous_present_comment_only')
        ]

    def test_a_path_row_yields_no_structural_code(self, tmp_path):
        root = _init_repo(tmp_path / 'repo', {'src/a.py': 'pass\n'})
        row = _row(kind='path', pattern=None, paths=('src/a.py',), source='manifest',
                   manifest='plans/x.capability-manifest.yaml')

        assert structural_findings([row], repo_root=str(root)) == ()


class TestReadOnly:
    def test_main_run_is_strictly_read_only(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """(f) THE READ-ONLY CLAIM, CHECKED. Every input — the task database,
        the checked-in sidecar, and the git refs the sweep evaluates against —
        is fingerprinted by mtime AND sha256 before and after a full run."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={
                'src/a.py': 'class Landed:\n    pass\n',
                'plans/x-prd.capability-manifest.yaml': (
                    'prd: plans/x-prd.md\n'
                    'schema_version: 1\n'
                    'tasks:\n'
                    '  - label: α\n'
                    '    task_id: 21\n'
                    '    capabilities:\n'
                    '      - name: sidecar-cap\n'
                    '        binding: b\n'
                    '        verdict: PASS\n'
                    '        delivered_check:\n'
                    '          kind: grep\n'
                    '          pattern: NeverBuilt\n'
                    '          expect: present\n'
                ),
            },
            tasks=[{'id': 21, 'status': 'done',
                    'metadata': _checks(_grep('never-built', 'NeverBuilt'))}],
        )
        inputs = [
            root / '.taskmaster' / 'tasks' / 'tasks.db',
            root / 'plans' / 'x-prd.capability-manifest.yaml',
            root / '.git' / 'HEAD',
            root / '.git' / 'refs' / 'heads' / 'main',
        ]

        def fingerprint():
            return {
                str(p): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                for p in inputs
            }

        before = fingerprint()
        _run_cli('--project-root', str(root))

        assert fingerprint() == before


class TestSupersessionAttribution:
    """The supersession probe's two measured failure modes, pinned.

    Both were found by running the finished sweep against the REAL corpus and
    seeing the module docstring's own exemplar — task 3618's gzip checks,
    undone by task 3578 — come out as `broken`. A disposition that is
    unreachable for the case it was written for is worse than absent: the
    report asserts a defect the docstring promises it will not assert.
    """

    def test_a_regex_pattern_is_pickaxed_as_a_regex_not_a_literal(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """`git log -S` is a LITERAL pickaxe by default, but every pattern here
        is the POSIX ERE `git grep -E` evaluates. Without --pickaxe-regex the
        probe searches for the characters `^import gzip` instead of the line
        they describe, finds nothing, and reports the measured 3618/3578 case
        as an authoring defect."""
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={'src/a.py': 'pass\n'},
            tasks=[{'id': 3618, 'status': 'done',
                    'updated_at': '2020-01-01T00:00:00+00:00',
                    'metadata': _checks(
                        _grep('writer-emits-plain-jsonl', '^import gzip',
                              expect='absent'))}],
        )
        _commit(root, 'Merge task/3578 into main',
                {'src/a.py': 'import gzip\n'})

        audit = audit_project(str(root))
        finding = audit.findings[0]

        assert finding.disposition == DISPOSITION_SUPERSEDED
        assert finding.superseded_by == '3578'

    def test_a_manifest_quoting_its_own_pattern_never_attributes_supersession(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        """A sidecar quotes its descriptor's pattern VERBATIM, so the commit
        that ADDED the manifest changes the pickaxe count for that pattern. A
        false positive here silently downgrades a real defect to a footnote —
        the expensive direction — so the sidecars are excluded from the probe.
        """
        root = _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files={'src/a.py': 'class NeverBuilt:\n    pass\n'},
            tasks=[{'id': 21, 'status': 'done',
                    'updated_at': '2020-01-01T00:00:00+00:00',
                    'metadata': _checks(
                        _grep('gone', 'NeverBuilt', expect='absent', paths=()))}],
        )
        # The ONLY post-stamp commit that touches this pattern is the manifest
        # declaring it — which is evidence about nothing.
        _commit(root, 'Merge task/9999 into main', {
            'plans/y-prd.capability-manifest.yaml': (
                'prd: plans/y-prd.md\n'
                'schema_version: 1\n'
                'tasks:\n'
                '  - label: α\n'
                '    task_id: 21\n'
                '    capabilities:\n'
                '      - name: gone\n'
                '        binding: b\n'
                '        verdict: PASS\n'
                '        delivered_check:\n'
                '          kind: grep\n'
                '          pattern: NeverBuilt\n'
                '          expect: absent\n'
            ),
        })

        audit = audit_project(str(root))
        finding = next(f for f in audit.findings if f.row.name == 'gone')

        assert finding.superseded_by is None
        assert finding.disposition == DISPOSITION_BROKEN

    def _path_project(self, tmp_path, make_tasks_db, project_root_with_tasks_db, *,
                      task_id, expect, paths, files=None):
        return _make_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            files=files,
            tasks=[{'id': task_id, 'status': 'done',
                    'updated_at': '2020-01-01T00:00:00+00:00',
                    'metadata': _checks({'name': f'{task_id}-lands', 'kind': 'path',
                                         'expect': expect, 'paths': list(paths)})}],
        )

    def test_a_deleted_path_is_attributed_to_the_task_that_deleted_it(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        root = self._path_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            task_id=3700, expect='present', paths=('src/gone.py',),
            files={'src/a.py': 'pass\n', 'src/gone.py': 'def f():\n    pass\n'},
        )
        _delete(root, 'Merge task/3701 into main', 'src/gone.py')

        finding = audit_project(str(root)).findings[0]

        assert finding.disposition == DISPOSITION_SUPERSEDED
        assert finding.superseded_by == '3701'

    def test_a_recreated_path_is_attributed_to_the_task_that_recreated_it(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        root = self._path_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            task_id=3702, expect='absent', paths=('src/back.py',),
        )
        _commit(root, 'feat: restore the module (task 3703)', {'src/back.py': 'pass\n'})

        finding = audit_project(str(root)).findings[0]

        assert finding.disposition == DISPOSITION_SUPERSEDED
        assert finding.superseded_by == '3703'

    def test_a_path_never_created_is_broken_not_superseded(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        root = self._path_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            task_id=3704, expect='present', paths=('src/never.py',),
        )

        finding = audit_project(str(root)).findings[0]

        assert finding.disposition == DISPOSITION_BROKEN
        assert finding.superseded_by is None

    def test_the_producers_own_commit_never_supersedes_it(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        root = self._path_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            task_id=3705, expect='absent', paths=('src/own.py',),
        )
        _commit(root, 'Merge task/3705 into main', {'src/own.py': 'pass\n'})

        finding = audit_project(str(root)).findings[0]

        assert finding.disposition == DISPOSITION_BROKEN
        assert finding.superseded_by is None

    def test_a_commit_that_only_modified_the_path_never_supersedes_it(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        # The path was never deleted, so editing it undid nothing.
        root = self._path_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            task_id=3706, expect='absent', paths=('src/kept.py',),
            files={'src/a.py': 'pass\n', 'src/kept.py': 'pass\n'},
        )
        _commit(root, 'fix: tweak (task 3707)', {'src/kept.py': 'changed\n'})

        finding = audit_project(str(root)).findings[0]

        assert finding.disposition == DISPOSITION_BROKEN
        assert finding.superseded_by is None

    def test_a_file_added_beneath_a_directory_entry_never_supersedes_it(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        # The directory was never removed, so an unrelated file landing in it
        # undid nothing.
        root = self._path_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            task_id=3708, expect='absent', paths=('src/pkg',),
            files={'src/a.py': 'pass\n', 'src/pkg/a.py': 'pass\n'},
        )
        _commit(root, 'feat: a neighbour (task 3709)', {'src/pkg/b.py': 'pass\n'})

        finding = audit_project(str(root)).findings[0]

        assert finding.disposition == DISPOSITION_BROKEN
        assert finding.superseded_by is None

    def test_a_glob_character_in_a_path_is_read_literally(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        # ls-tree reads 'src/x*.py' as that one file; a commit adding
        # src/xy.py touches a different path.
        root = self._path_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            task_id=3710, expect='absent', paths=('src/x*.py',),
            files={'src/a.py': 'pass\n', 'src/x*.py': 'pass\n'},
        )
        _commit(root, 'feat: another module (task 3711)', {'src/xy.py': 'pass\n'})

        finding = audit_project(str(root)).findings[0]

        assert finding.disposition == DISPOSITION_BROKEN
        assert finding.superseded_by is None

    def test_a_commit_creating_one_listed_path_never_supersedes_a_present_check(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        # Creating x moved the conjunctive check toward passing; y is still
        # missing, so nothing was undone.
        root = self._path_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            task_id=3712, expect='present', paths=('src/x.py', 'src/y.py'),
        )
        _commit(root, 'feat: add x (task 3713)', {'src/x.py': 'pass\n'})

        finding = audit_project(str(root)).findings[0]

        assert finding.disposition == DISPOSITION_BROKEN
        assert finding.superseded_by is None

    def test_a_commit_deleting_one_listed_path_never_supersedes_an_absent_check(
        self, tmp_path, make_tasks_db, project_root_with_tasks_db
    ):
        # Deleting p moved the conjunctive check toward passing; q still
        # exists, so nothing was undone.
        root = self._path_project(
            tmp_path, make_tasks_db, project_root_with_tasks_db,
            task_id=3714, expect='absent', paths=('src/p.py', 'src/q.py'),
            files={'src/a.py': 'pass\n', 'src/p.py': 'pass\n', 'src/q.py': 'pass\n'},
        )
        _delete(root, 'refactor: drop p (task 3715)', 'src/p.py')

        finding = audit_project(str(root)).findings[0]

        assert finding.disposition == DISPOSITION_BROKEN
        assert finding.superseded_by is None

    @pytest.mark.parametrize('subject, expected', [
        ('Merge task/3578 into main', '3578'),
        ('feat(shared): GREEN — restore the gzip corpus (task 3578)', '3578'),
        ('chore: retire the marker for task-3578', '3578'),
    ])
    def test_attributing_subject_conventions(self, subject, expected):
        match = _TASK_IN_SUBJECT_RE.search(subject)
        assert match is not None, f'no task id attributed from {subject!r}'
        assert match.group(1) == expected

    @pytest.mark.parametrize('subject', [
        # A PRD/manifest commit naming a RANGE of tasks attributes to none of
        # them: it declares the descriptors, it does not undo them.
        'plans: capability manifest for the seam PRD (tasks 3618-3621)',
        # In-lane commits are the producer's OWN pre-merge work, not a later
        # undoing; they reach the probe through their merge commit instead.
        'impl(3540): GREEN — sanitize the granted_files fold',
        'amend(4776): close the capture_file race',
    ])
    def test_non_attributing_subject_conventions(self, subject):
        assert _TASK_IN_SUBJECT_RE.search(subject) is None
