"""Tests for audit_found_on_main_provenance.py.

Loaded via importlib so the script (not on PYTHONPATH) can be tested without
sys.path pollution — mirrors the pattern in test_audit_duplicate_tasks.py /
test_audit_duplicate_memories.py.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import types
from pathlib import Path

import pytest
from _fm_helpers import (
    load_script_module,
    make_populated_task_store,
    make_zero_byte_task_store,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

from fused_memory.utils.target_store_preflight import TargetStoreUnpopulated

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / 'audit_found_on_main_provenance.py'


_mod = load_script_module(SCRIPT_PATH, mod_name='audit_found_on_main_provenance')
TaskProvenanceAudit = _mod.TaskProvenanceAudit
CITATION_PATTERN = _mod.CITATION_PATTERN
select_found_on_main_tasks = _mod.select_found_on_main_tasks
extract_cited_task_ids = _mod.extract_cited_task_ids
classify = _mod.classify
GitFacts = _mod.GitFacts
build_audit_report = _mod.build_audit_report
apply_audit_annotations = _mod.apply_audit_annotations
_has_flagged_findings = _mod._has_flagged_findings
_git_show_files = _mod._git_show_files
_git_is_ancestor = _mod._git_is_ancestor
_git_find_revert = _mod._git_find_revert
_git_files_missing_on_ref = _mod._git_files_missing_on_ref
_git_commit_message = _mod._git_commit_message
_git_second_parent_commits = _mod._git_second_parent_commits


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

def _task(
    id: str,
    title: str = 'Some task',
    *,
    done_provenance: dict | None = None,
    files: list[str] | None = None,
    metadata: dict | str | None = None,
    status: str = 'done',
) -> dict:
    """Build a synthetic task dict carrying a found_on_main-shaped metadata blob.

    Either pass ``metadata`` directly (a dict OR a JSON string — exercises
    parse_metadata's dual-shape handling), or let this helper assemble one
    from ``done_provenance``/``files`` for the common case.
    """
    if metadata is not None:
        meta: dict | str = metadata
    else:
        built: dict[str, object] = {}
        if done_provenance is not None:
            built['done_provenance'] = done_provenance
        if files is not None:
            built['files'] = files
        meta = built
    return {'id': id, 'title': title, 'status': status, 'metadata': meta}


def _audit(
    task_id: str = '50',
    title: str = 'Some task',
    commit: str = 'a' * 40,
    note: str | None = 'found on main',
    declared_files: list[str] | None = None,
    *,
    is_ancestor: bool = True,
    commit_subject: str = '',
    commit_message: str = '',
    commit_files: list[str] | None = None,
    second_parent_commits: list[tuple[str, str]] | None = None,
    revert_commit: str | None = None,
    declared_files_missing_on_main: list[str] | None = None,
    declared_files_inconclusive: list[str] | None = None,
):
    """Build a TaskProvenanceAudit with sensible defaults for classify() tests."""
    return TaskProvenanceAudit(
        task_id=task_id,
        title=title,
        commit=commit,
        note=note,
        declared_files=list(declared_files) if declared_files is not None else [],
        is_ancestor=is_ancestor,
        commit_subject=commit_subject,
        commit_message=commit_message,
        commit_files=list(commit_files) if commit_files is not None else [],
        second_parent_commits=(
            list(second_parent_commits) if second_parent_commits is not None else []
        ),
        revert_commit=revert_commit,
        declared_files_missing_on_main=(
            list(declared_files_missing_on_main)
            if declared_files_missing_on_main is not None else []
        ),
        declared_files_inconclusive=(
            list(declared_files_inconclusive)
            if declared_files_inconclusive is not None else []
        ),
    )


# ===========================================================================
# Step-1: select_found_on_main_tasks
# ===========================================================================

class TestSelectFoundOnMainTasksBasics:
    """Core filtering: only kind=='found_on_main' tasks are selected."""

    def test_selects_found_on_main_task_and_extracts_facts(self):
        """A found_on_main task's commit/note/files are pulled onto the audit."""
        task = _task(
            '50', 'Fix the thing',
            done_provenance={
                'kind': 'found_on_main', 'commit': 'a' * 40, 'note': 'already on main',
            },
            files=['src/thing.py'],
        )
        result = select_found_on_main_tasks([task])
        assert len(result) == 1
        audit = result[0]
        assert audit.task_id == '50'
        assert audit.title == 'Fix the thing'
        assert audit.commit == 'a' * 40
        assert audit.note == 'already on main'
        assert audit.declared_files == ['src/thing.py']

    def test_skips_merged_kind(self):
        """kind=='merged' tasks are not found_on_main — excluded."""
        task = _task('51', 'Merged task', done_provenance={'kind': 'merged', 'commit': 'b' * 40})
        assert select_found_on_main_tasks([task]) == []

    def test_skips_deterministic_deploy_kind(self):
        """kind=='deterministic-deploy' tasks are excluded."""
        task = _task(
            '52', 'Deploy task',
            done_provenance={'kind': 'deterministic-deploy'},
        )
        assert select_found_on_main_tasks([task]) == []

    def test_skips_task_with_absent_done_provenance(self):
        """A task with a metadata blob but no done_provenance key is skipped."""
        task = _task('53', 'No provenance', files=['x.py'])
        assert select_found_on_main_tasks([task]) == []

    def test_skips_task_with_no_metadata_key_at_all(self):
        """A task dict with no 'metadata' key at all is skipped, not an error."""
        task = {'id': '54', 'title': 'No metadata at all', 'status': 'done'}
        assert select_found_on_main_tasks([task]) == []

    def test_mixed_list_selects_only_found_on_main(self):
        """Over a mixed list, only the found_on_main member is selected."""
        tasks = [
            _task('60', 'Found on main', done_provenance={
                'kind': 'found_on_main', 'commit': 'e' * 40, 'note': 'n',
            }),
            _task('61', 'Merged', done_provenance={'kind': 'merged', 'commit': 'f' * 40}),
            _task('62', 'No provenance'),
        ]
        result = select_found_on_main_tasks(tasks)
        assert [a.task_id for a in result] == ['60']


class TestSelectFoundOnMainTasksMetadataShapes:
    """parse_metadata tolerates both dict and JSON-string metadata blobs."""

    def test_tolerates_metadata_as_json_string(self):
        """A JSON-string metadata blob is parsed the same as a dict."""
        blob = json.dumps({
            'done_provenance': {
                'kind': 'found_on_main', 'commit': 'c' * 40, 'note': 'string blob',
            },
            'files': ['a.py', 'b.py'],
        })
        task = _task('55', 'String metadata', metadata=blob)
        result = select_found_on_main_tasks([task])
        assert len(result) == 1
        assert result[0].commit == 'c' * 40
        assert result[0].declared_files == ['a.py', 'b.py']

    def test_tolerates_metadata_as_dict(self):
        """A dict metadata blob (the common in-process shape) works directly."""
        task = _task(
            '56', 'Dict metadata',
            done_provenance={'kind': 'found_on_main', 'commit': 'd' * 40, 'note': 'dict blob'},
        )
        result = select_found_on_main_tasks([task])
        assert len(result) == 1
        assert result[0].commit == 'd' * 40

    def test_malformed_metadata_blob_does_not_raise_and_is_omitted(self):
        """Unparseable-JSON metadata hits parse_metadata's warn path — no raise, just omitted."""
        task = _task('57', 'Malformed metadata', metadata='{not valid json')
        result = select_found_on_main_tasks([task])  # must not raise
        assert result == []


class TestSelectFoundOnMainTasksOrdering:
    """select_found_on_main_tasks returns results in deterministic int(task_id) order."""

    def test_deterministic_ordering_by_int_task_id(self):
        """Results are sorted by numeric task id, regardless of input order."""
        def _prov(c: str) -> dict:
            return {'kind': 'found_on_main', 'commit': c * 40, 'note': 'n'}

        tasks = [
            _task('300', 'C', done_provenance=_prov('a')),
            _task('100', 'A', done_provenance=_prov('b')),
            _task('200', 'B', done_provenance=_prov('c')),
        ]
        result = select_found_on_main_tasks(tasks)
        assert [a.task_id for a in result] == ['100', '200', '300']


# ===========================================================================
# Step-3: extract_cited_task_ids / commit_cites_task
# ===========================================================================

class TestExtractCitedTaskIdsConventions:
    """The three citation conventions mirrored from DEFAULT_COMMIT_CITATION_PATTERN."""

    def test_merge_subject_convention(self):
        """The canonical no-ff merge subject cites the task id."""
        assert extract_cited_task_ids('Merge task/50 into main') == {'50'}

    def test_conventional_commit_convention(self):
        """Conventional-commit `type(id):` subjects cite the task id."""
        assert extract_cited_task_ids('impl(50): add X') == {'50'}

    def test_task_branch_mention_convention(self):
        """A bare `task/{id}` mention anywhere in the message cites the id."""
        assert extract_cited_task_ids('fix: touch task/50 handler') == {'50'}

    @pytest.mark.parametrize('commit_type', ['config', 'perf', 'revert', 'pre', 'prereq'])
    def test_less_common_conventional_types_cite_the_task_id(self, commit_type):
        """Each of these types heads real `type(N):` self-citations on main; task
        4517's `config(4456): ...` lost its only citation once the bare-paren
        alternative was retired (task 4705)."""
        subject = f'{commit_type}(4456): set verify_admission_pytest_n: "8" (interim)'
        assert extract_cited_task_ids(subject) == {'4456'}

    def test_unlisted_type_word_does_not_cite(self):
        """The type vocabulary is a closed list: a word outside it does not cite,
        even in `type(N):` shape."""
        assert extract_cited_task_ids('misc(4456): stray subject') == set()

    def test_no_citation_returns_empty_set(self):
        """A message with no citation of any kind yields an empty set."""
        assert extract_cited_task_ids('chore: general cleanup, no ticket') == set()

    def test_empty_message_returns_empty_set(self):
        """An empty message string does not raise and yields an empty set."""
        assert extract_cited_task_ids('') == set()


class TestExtractCitedTaskIdsParenForms:
    """Additional paren-citation forms: `(#N)` and `(task N)`."""

    def test_hash_paren_form(self):
        """A `(#N)` citation anywhere in the message cites the id."""
        assert extract_cited_task_ids('drop stale entry (#2870)') == {'2870'}

    def test_bare_paren_form_is_not_a_citation(self):
        """A bare `(N)` citation used to cite the id, but task 4705 retired
        that form: it matched any parenthesized integer, not just genuine
        citations, so it no longer counts as one."""
        assert extract_cited_task_ids('cleanup pass (2870)') == set()

    def test_task_word_paren_form(self):
        """A `(task N)` citation anywhere in the message cites the id."""
        assert extract_cited_task_ids('align with (task 2870)') == {'2870'}

    def test_coexists_and_dedupes_with_conventional_commit_form(self):
        """The new paren forms coexist with the conventional-commit form and
        dedupe into a single set."""
        assert extract_cited_task_ids('impl(2870): body cites (#123)') == {'2870', '123'}

    def test_bare_paren_incidental_numbers_are_not_citations(self):
        """Recorded history of a now-reversed tradeoff (see plan.json's
        "False-positive tradeoff" section for task 2872): unlike `(#N)` and
        `(task N)`, the bare `(N)` form used to match ANY parenthesized
        integer — a step reference, a year, a count — not just genuine task
        citations. That was intentional, not a bug, at the time: see
        TestClassifyMisattributed for the classify-level consequence and the
        rationale for having accepted it.

        Task 4705 reversed the tradeoff: once a downstream consumer
        (check_found_on_main_spurious_rate.py) wrapped this audit in a
        binary exit-code gate with no human in the loop to filter false
        positives, a bounded false-positive rate became a hard blocker. The
        bare `(N)` form is retired; only `(#N)` and `(task N)` still cite."""
        assert extract_cited_task_ids('see step (3) and year (2024)') == set()


class TestExtractCitedTaskIdsBareParenRegressions:
    """Real bare-paren shapes (task 4705) that must NOT be read as citations.

    Consolidated to one parametrized test (review remediation, task 4705
    amendment pass): every case pins the same fact already established
    above by test_bare_paren_form_is_not_a_citation and
    test_bare_paren_incidental_numbers_are_not_citations — a parenthesized
    integer in prose is not a citation — so what each case adds is its
    real-world grounding, not new behavior. Only `task_3869_lock_row_prose`
    is a VERBATIM quote (from commit a20fbae0286a7da2419625bd8dc92b33e1a11e53);
    the other three are paraphrased illustrations of shapes that were
    observed misclassifying found_on_main tasks before the bare `(N)` form
    was retired. `task_3924_enumerated_review_findings`'s paraphrase
    intentionally cites only `(1)` and `(8)` (omitting a third incidental
    number) so it reproduces exactly the {'1', '8'} set the module comment
    records as measured for that commit, rather than a different set.
    """

    @pytest.mark.parametrize('message', [
        pytest.param(
            'amend: guard the zero case\n\nThe count is (0) when the queue drains.',
            id='task_4265_literal_zero',
        ),
        pytest.param(
            'amend: review remediation\n\n'
            'Addressed findings (1) and (8) from the review.',
            id='task_3924_enumerated_review_findings',
        ),
        pytest.param(
            "...a skip at 1450 in the gap between run-a's last lock row (1400) "
            "and run-b's first (1500) must leave the truncated span at 100.0s.",
            id='task_3869_lock_row_prose',
        ),
        pytest.param(
            'impl: retune the poll loop\n\n'
            'Budget went (20) -> (40) with a (180) second ceiling.',
            id='task_3977_timeout_and_count_values',
        ),
    ])
    def test_bare_paren_shape_is_not_a_citation(self, message):
        assert extract_cited_task_ids(message) == set()


class TestExtractCitedTaskIdsWordBoundary:
    r"""`\b` word-boundary guard: no substring overlap between numeric ids."""

    def test_task_339_does_not_match_as_3399(self):
        """Citing task/339 must not also register as a citation of '3399'."""
        ids = extract_cited_task_ids('Merge task/339 into main')
        assert '3399' not in ids
        assert ids == {'339'}

    def test_task_3399_does_not_match_as_339(self):
        """Citing task/3399 must not also register as a citation of '339' (reverse case)."""
        ids = extract_cited_task_ids('Merge task/3399 into main')
        assert '339' not in ids
        assert ids == {'3399'}


class TestExtractCitedTaskIdsMultipleCitations:
    """A message can cite more than one task id — all are captured."""

    def test_multiple_ids_all_captured(self):
        """Both a merge-subject id and a body-mention id are captured together."""
        message = 'Merge task/50 into main\n\nAlso relates to task/77.'
        assert extract_cited_task_ids(message) == {'50', '77'}


# ===========================================================================
# Step-5/6: classify — commit_not_on_main (highest precedence)
# ===========================================================================

class TestClassifyCommitNotOnMain:
    """commit_not_on_main wins whenever is_ancestor is False, regardless of other facts."""

    def test_not_ancestor_yields_commit_not_on_main(self):
        """A cited commit unreachable from the audited ref is the strongest bogus signal."""
        audit = _audit(is_ancestor=False)
        verdict, reasons = classify(audit)
        assert verdict == 'commit_not_on_main'
        assert reasons
        assert any('ancestor' in r or 'not reachable' in r for r in reasons)

    def test_wins_over_every_other_signal(self):
        """Even with misattribution/revert/deliverable-absent facts also present,
        commit_not_on_main takes precedence over all of them.
        """
        audit = _audit(
            is_ancestor=False,
            commit_message='Merge task/999 into main',  # would-be misattribution
            revert_commit='f' * 40,  # would-be reverted
            declared_files=['a.py'],
            commit_files=[],  # would-be deliverable_absent
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'commit_not_on_main'


# ===========================================================================
# Step-7/8: classify — misattributed
# ===========================================================================
#
# The negative cases below intentionally assert `verdict != 'misattributed'`
# rather than a concrete fallback verdict: at step 8's GREEN, everything past
# the misattributed check is still an interim placeholder (the
# deliverable_absent/unverifiable distinction isn't implemented until step
# 12), so pinning an exact fallback value here would make this test flip
# once step 12 lands. "Does not flag misattributed" is the actual claim.

class TestClassifyMisattributed:
    """misattributed: cited commit is on-ref, but its message cites a different task."""

    def test_message_cites_only_a_different_task(self):
        """Task 50's provenance points at a commit whose subject cites task 77."""
        audit = _audit(task_id='50', is_ancestor=True, commit_message='Merge task/77 into main')
        verdict, reasons = classify(audit)
        assert verdict == 'misattributed'
        assert reasons
        assert any('77' in r for r in reasons)

    def test_hash_paren_citation_of_a_different_task_is_misattributed(self):
        """A `(#N)` citation of a different task is also caught as misattribution
        (documents the motivation for widening CITATION_PATTERN to paren forms)."""
        audit = _audit(task_id='50', is_ancestor=True, commit_message='cleanup pass (#77)')
        verdict, reasons = classify(audit)
        assert verdict == 'misattributed'
        assert reasons
        assert any('77' in r for r in reasons)

    def test_bare_paren_incidental_number_is_no_longer_misattributed(self):
        """Task 4705 reversed this: the bare `(N)` form no longer cites, so
        this case no longer flags misattributed. Recorded history follows,
        verbatim, for why it USED to be an accepted false positive
        (plan.json's "False-positive tradeoff" section for task 2872): a
        found_on_main task correctly attributed via its recorded commit
        SHA, whose message never cites task 50 by number but happens to
        contain an unrelated parenthesized number (e.g. a retry-count
        reference), was flagged misattributed by the bare `(N)` form even
        though the attribution was actually correct. Accepted because the
        misattribution guard only fires when the audited task_id is absent
        from the cited set (a real self-citation still short-circuits it),
        `--apply` never reopens a task, and the net effect was fewer missed
        true-positive citations like
        test_hash_paren_citation_of_a_different_task_is_misattributed above
        — not because that case was desired.

        Post-4705 caveat (review remediation): "a real self-citation still
        short-circuits it" is now only true for the three surviving forms
        (hash-paren, task-word-paren, conventional-commit/task-branch) — a
        self-citation written ONLY in bare-paren form no longer short-
        circuits anything, since it is no longer part of `cited` at all.
        See test_self_citation_only_in_bare_paren_form_now_flags_misattributed
        below for the resulting (accepted) new edge case.
        """
        audit = _audit(
            task_id='50', is_ancestor=True,
            commit_message='Add rate limiter with default retry budget (3)',
        )
        verdict, reasons = classify(audit)
        assert verdict != 'misattributed'
        assert extract_cited_task_ids(audit.commit_message) == set()

    def test_self_citation_only_in_bare_paren_form_now_flags_misattributed(self):
        """New edge case from retiring the bare `(N)` form (review
        remediation, task 4705 amendment pass): the form used to double as
        a self-citation SUPPRESSION path, not just an other-task DETECTION
        path. A message citing the audited task ONLY via bare-paren, while
        citing a *different* task in one of the three surviving forms, used
        to have its own id land in `cited` too (via the bare-paren match)
        — enough to short-circuit the misattribution guard. Now the bare-
        paren self-citation is invisible to `cited`, so the other task's
        citation alone is enough to flag this task misattributed, even
        though the message also (bare-paren) cites this task.

        Accepted as rare for this corpus rather than fixed: self-citation
        is overwhelmingly written in the conventional-commit subject form
        (`impl(<id>): ...`), so relying SOLELY on a bare-paren self-
        citation was already an unusual shape before this task retired
        the form.
        """
        audit = _audit(
            task_id='50', is_ancestor=True,
            commit_message='impl(77): backfill\n\nAlso closes (50).',
        )
        verdict, reasons = classify(audit)
        assert verdict == 'misattributed'
        assert any('77' in r for r in reasons)

    def test_mixed_citation_does_not_flag_misattributed(self):
        """A message citing BOTH this task and another task is not misattribution."""
        audit = _audit(
            task_id='50', is_ancestor=True,
            commit_message='Merge task/50 into main\n\nAlso relates to task/77.',
        )
        verdict, _reasons = classify(audit)
        assert verdict != 'misattributed'

    def test_no_citation_at_all_does_not_flag_misattributed(self):
        """No citation at all means nothing to compare — not misattribution
        (falls through to a later verdict in the ladder).
        """
        audit = _audit(task_id='50', is_ancestor=True, commit_message='chore: general cleanup')
        verdict, _reasons = classify(audit)
        assert verdict != 'misattributed'


class TestCitationGatePositiveArmStampChoice:
    """Task 4924: why the CITING sha, not the branch tip, is the right `commit`.

    On the landed-sha ladder's citation-gate positive arm the shared runbook
    (`skills/_shared/deriving-landed-sha.md`) used to prescribe stamping the
    branch tip (`git rev-parse task/<TASK_ID>`). These two cases record the
    measured basis for replacing it with the citing sha: this auditor
    DISCRIMINATES the two, flagging the tip stamp `misattributed` (which gates
    `check_found_on_main_spurious_rate.py`) while the citing sha short-circuits
    the guard by construction.
    """

    def test_branch_tip_stamp_on_a_sibling_covered_branch_is_misattributed(self):
        """The tip of a branch that never advanced is main's own old base commit.

        Its subject is some *other* task's landing, so a tip stamp cites 4700
        rather than the audited task 4924 and earns `misattributed`.
        """
        audit = _audit(
            task_id='4924', is_ancestor=True, commit_message='Merge task/4700 into main',
        )
        verdict, reasons = classify(audit)
        assert verdict == 'misattributed'
        assert reasons
        assert any('4700' in r for r in reasons)

    def test_citing_sha_stamp_is_ok_because_it_cites_the_audited_task_by_construction(self):
        """The sha the gate actually discovered cites the audited task, so it is safe.

        The `(#N)` hash-paren form is used deliberately rather than bare `(N)`:
        task 4705 narrowed this script's CITATION_PATTERN so bare `(N)` no
        longer cites (see TestExtractCitedTaskIdsBareParenRegressions above),
        while `orchestrator/git_ops.py::DEFAULT_COMMIT_CITATION_PATTERN` still
        accepts it — the two are documented as allowed to diverge. `(#N)` is
        the form BOTH accept, so this pins their agreement, not the divergence.
        Do not "tidy" it to the bare-paren form.
        """
        audit = _audit(
            task_id='4924', is_ancestor=True,
            commit_message='impl(4701): sweep provenance (#4924)',
        )
        assert '4924' in extract_cited_task_ids(audit.commit_message)
        verdict, _reasons = classify(audit)
        # The concrete verdict, not the class-file's usual `!= 'misattributed'`:
        # that weaker convention exists for the pre-step-12 interim verdicts (see
        # the TestClassifyMisattributed banner) and does not apply here. The claim
        # being made is "the citing-sha stamp audits CLEAN", so a regression that
        # started returning `unverifiable` — or `deliverable_absent`, which
        # `check_found_on_main_spurious_rate.py::_SPURIOUS_VERDICTS` gates on
        # exactly like `misattributed` — must fail here rather than pass.
        assert verdict == 'ok'

    def test_sibling_covered_citing_sha_still_audits_deliverable_absent(self):
        """The residual exposure the fix does NOT close, pinned so it stays visible.

        On a SIBLING-covered landing the citing commit is the sibling's, and its
        diff need not touch this task's declared files. Misattribution is gone
        (the subject cites 4924 by construction), but `deliverable_absent` is
        reachable — and `check_found_on_main_spurious_rate.py::_SPURIOUS_VERDICTS`
        counts it as spurious just like `misattributed`, so the fix trades one
        spurious verdict for a narrower one rather than eliminating both.

        This is why `skills/_shared/deriving-landed-sha.md`'s citation gate tells
        the agent to prefer, among subject-citing rows, one whose diff touches the
        task's declared files, and to say so in the `note` when none does.
        """
        audit = _audit(
            task_id='4924', is_ancestor=True,
            commit_message='impl(4701): sweep provenance (#4924)',
            declared_files=['skills/_shared/deriving-landed-sha.md'],
            commit_files=['skills/merge-queue/SKILL.md'],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'deliverable_absent'
        assert any('deriving-landed-sha.md' in r for r in reasons)

    def test_citing_sha_whose_diff_touches_a_declared_file_audits_ok(self):
        """The row the runbook tells the agent to PREFER audits clean.

        Same sibling-covered shape as above, except the selected citing row's
        diff does touch a declared file — which is the whole content of the
        gate's "prefer a row whose diff touches the declared files" advice.
        """
        audit = _audit(
            task_id='4924', is_ancestor=True,
            commit_message='impl(4701): sweep provenance (#4924)',
            declared_files=['skills/_shared/deriving-landed-sha.md'],
            commit_files=['skills/_shared/deriving-landed-sha.md', 'skills/unblock/SKILL.md'],
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'ok'


class TestClassifyCoalescedMerge:
    """The coalesce clearance: a cited merge's second parent can clear a
    misattribution when the audited task cites itself somewhere in what
    the merge actually brought in (see plan.json's "THE FIX" for task
    4706). All pure classify() tests, no git."""

    # -- Clearance --------------------------------------------------------

    def test_self_citation_under_second_parent_is_not_misattributed(self):
        """Merge subject cites only task 77; the second parent carries a
        commit citing task 50 — the audited task's own work was coalesced
        into someone else's merge, so this is not misattribution."""
        audit = _audit(
            commit_message='Merge task/77 into main',
            second_parent_commits=[('b' * 40, 'impl(50): the audited task step')],
            declared_files=['src/f.py'], commit_files=['src/f.py'],
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'ok'

    def test_reason_records_why_it_was_cleared(self):
        """A human sees WHY it was cleared: the clearing commit's sha and
        the audited task id both appear in the reasons (task 4706's
        requirement 3)."""
        clearing_sha = 'b' * 40
        audit = _audit(
            commit_message='Merge task/77 into main',
            second_parent_commits=[(clearing_sha, 'impl(50): the audited task step')],
            declared_files=['src/f.py'], commit_files=['src/f.py'],
        )
        _verdict, reasons = classify(audit)
        joined = ' '.join(reasons)
        assert clearing_sha in joined
        assert '50' in joined

    def test_reason_wording_when_cited_merge_subject_names_no_task_at_all(self):
        """When the cited merge's own subject cites no task at all (`cited`
        is empty) but a second-parent commit still self-cites, the reason
        must not claim the subject "names another task" — that claim would
        be false. Issue 2 of the task-4706 amendment pass: this reason
        string is persisted via apply_audit_annotations and read by a
        human triaging correct_found_on_main_backlog.py's output, so a
        contradicted claim there is user-facing, not just cosmetic."""
        clearing_sha = 'b' * 40
        audit = _audit(
            commit_message='chore: routine maintenance sweep',
            second_parent_commits=[(clearing_sha, 'impl(50): the audited task step')],
            declared_files=['src/f.py'], commit_files=['src/f.py'],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'ok'
        joined = ' '.join(reasons)
        assert clearing_sha in joined
        assert 'names another task' not in joined

    def test_task_slash_form_under_second_parent_clears(self):
        """The task/50 slash form is the ONLY one of the four real records
        this mechanism actually clears — task 3103 / c7dcc4f9d4, see
        esc-4706-1 — so it's pinned here by name as the load-bearing case."""
        audit = _audit(
            commit_message='Merge task/77 into main',
            second_parent_commits=[('c' * 40, 'resolve: merge conflicts for task/50')],
            declared_files=['src/f.py'], commit_files=['src/f.py'],
        )
        verdict, _reasons = classify(audit)
        assert verdict != 'misattributed'

    def test_clearance_still_yields_reverted_when_the_commit_was_reverted(self):
        """Clearance never changes which verdict wins the ladder — a
        reverted commit still resolves to reverted, with the clearance
        reason present alongside the revert reason."""
        clearing_sha = 'b' * 40
        audit = _audit(
            commit_message='Merge task/77 into main',
            second_parent_commits=[(clearing_sha, 'impl(50): the audited task step')],
            revert_commit='f' * 40,
        )
        verdict, reasons = classify(audit)
        assert verdict == 'reverted'
        joined = ' '.join(reasons)
        assert 'revert' in joined.lower()
        assert clearing_sha in joined

    def test_clearance_still_yields_deliverable_absent_when_no_declared_file_landed(self):
        """Clearance tightens on content lineage without loosening
        deliverable_absent — a cleared task whose declared file never
        landed is still deliverable_absent, with the clearance reason
        present alongside."""
        clearing_sha = 'b' * 40
        audit = _audit(
            commit_message='Merge task/77 into main',
            second_parent_commits=[(clearing_sha, 'impl(50): the audited task step')],
            declared_files=['src/f.py'], commit_files=['other.py'],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'deliverable_absent'
        assert clearing_sha in ' '.join(reasons)

    # -- Negative controls (do not omit) -----------------------------------

    def test_second_parent_citing_only_other_tasks_is_still_misattributed(self):
        """Synthetic reproduction of the PRD's two proven fabrications —
        task 2394 / b045a72de2 (12 commits under ^2, 0 self-citing) and
        task 2531 / b929f4441d (16 commits under ^2, 0 self-citing) — both
        stay misattributed after this fix: nothing under the second parent
        cites the audited task at all."""
        audit = _audit(
            commit_message='Merge task/77 into main',
            second_parent_commits=[
                ('b' * 40, 'impl(77): step one'),
                ('c' * 40, 'test(77): step two'),
            ],
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'misattributed'

    def test_empty_second_parent_commits_is_still_misattributed(self):
        """`[]` covers non-merge, git failure, timeout, and missing binary
        alike — a git failure must not change the verdict, at the
        classifier level too."""
        audit = _audit(
            commit_message='Merge task/77 into main', second_parent_commits=[],
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'misattributed'

    def test_bare_paren_self_citation_under_second_parent_does_not_clear(self):
        """Task 4705 retired the bare-paren citation form, and this walk
        reuses the SAME extract_cited_task_ids — so a bare-paren self-
        citation under the second parent does not clear either, keeping
        the two siblings consistent."""
        audit = _audit(
            commit_message='Merge task/77 into main',
            second_parent_commits=[('b' * 40, 'chore: sweep (50)')],
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'misattributed'

    def test_body_only_self_citation_under_second_parent_does_not_clear(self):
        """The clearance scans only the SUBJECT line of each second-parent
        commit, never the full body — closing the fail-open the module's
        own header documents for the `task/{id}` form (body prose like
        "rebased on top of task/50" would otherwise manufacture a false
        CLEARANCE, which no human filters). A self-citation confined to
        the body must still flag misattributed. Issue 1 of the task-4706
        amendment pass."""
        audit = _audit(
            commit_message='Merge task/77 into main',
            second_parent_commits=[
                ('b' * 40, 'fix(77): patch a leak\n\nrebased on top of task/50'),
            ],
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'misattributed'

    # -- Real non-clearing shapes (measured limit, esc-4706-1) --------------

    @pytest.mark.parametrize('message', [
        pytest.param(
            'feat(orchestrator): allowlist-gate terminal-subject sweep (task 50 step-8)',
            id='task_2724_shape',
        ),
        pytest.param(
            'amend: tighten the predicate\n\nAddresses the review pass on task 50.',
            id='task_2949_shape',
        ),
        pytest.param(
            'amend: repair assertions\n\nrestoring the pre-50 cost of two scans',
            id='task_3610_shape',
        ),
    ])
    def test_real_shapes_that_do_not_clear(self, message):
        """Measured limit (esc-4706-1): these three real found_on_main
        records — tasks 2724, 2949 and 3610 — are NOT cleared by this
        change, correcting the task description's Details line. Recorded
        as a measured fact, not an aspiration: each message mentions task
        50 only as a raw substring, never in a form
        extract_cited_task_ids accepts."""
        audit = _audit(
            commit_message='Merge task/77 into main',
            second_parent_commits=[('b' * 40, message)],
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'misattributed'

    # -- Unverifiable arm ----------------------------------------------------

    def test_clearance_with_no_declared_files_is_ok_not_unverifiable(self):
        """Clearance and 'no declared files' both answer the same question
        ('did this task's work actually ride in?') — answering differently
        would emit a reasons list contradicting itself."""
        audit = _audit(
            commit_message='Merge task/77 into main',
            second_parent_commits=[('b' * 40, 'impl(50): the audited task step')],
            declared_files=[],
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'ok'
    def test_no_clearance_and_no_declared_files_is_still_unverifiable(self):
        """No citation anywhere (not even of another task) and no
        clearance — unverifiable stays unchanged."""
        audit = _audit(
            commit_message='chore: general cleanup', second_parent_commits=[],
            declared_files=[],
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'unverifiable'

    # -- First-match determinism ----------------------------------------------

    def test_first_matching_commit_in_walk_order_is_reported(self):
        """When two commits under ^2 both cite 50, the reason names the
        FIRST one in the given walk order, not the second."""
        first_sha = 'b' * 40
        second_sha = 'c' * 40
        audit = _audit(
            commit_message='Merge task/77 into main',
            second_parent_commits=[
                (first_sha, 'impl(50): first matching commit'),
                (second_sha, 'impl(50): second matching commit'),
            ],
            declared_files=['src/f.py'], commit_files=['src/f.py'],
        )
        _verdict, reasons = classify(audit)
        joined = ' '.join(reasons)
        assert first_sha in joined
        assert second_sha not in joined


# ===========================================================================
# Step-9/10: classify — reverted (post-hoc-revert blind spot)
# ===========================================================================

class TestClassifyReverted:
    """reverted: a correctly-attributed, on-ref commit was later undone."""

    def test_revert_commit_set_yields_reverted(self):
        """A `This reverts commit <sha>` marker found on the ref flags reverted."""
        audit = _audit(
            is_ancestor=True,
            commit_message='Merge task/50 into main',
            revert_commit='f' * 40,
        )
        verdict, reasons = classify(audit)
        assert verdict == 'reverted'
        assert reasons
        assert any('revert' in r.lower() for r in reasons)

    def test_declared_files_missing_on_main_yields_reverted(self):
        """A declared deliverable file absent from the ref HEAD flags reverted."""
        audit = _audit(
            is_ancestor=True,
            commit_message='Merge task/50 into main',
            declared_files=['src/thing.py'],
            declared_files_missing_on_main=['src/thing.py'],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'reverted'
        assert reasons
        assert any('missing' in r.lower() for r in reasons)

    def test_reason_distinguishes_the_two_subsignals(self):
        """When both signals are present, the reasons mention both distinctly."""
        audit = _audit(
            is_ancestor=True,
            commit_message='Merge task/50 into main',
            revert_commit='f' * 40,
            declared_files=['src/thing.py'],
            declared_files_missing_on_main=['src/thing.py'],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'reverted'
        joined = ' '.join(reasons).lower()
        assert 'revert' in joined
        assert 'missing' in joined


# ===========================================================================
# Step-11/12: classify — deliverable_absent / unverifiable / ok + precedence
# ===========================================================================

class TestClassifyDeliverableAbsent:
    """deliverable_absent: declared files exist but none appear in the commit diff."""

    def test_no_declared_file_in_commit_diff_yields_deliverable_absent(self):
        audit = _audit(
            is_ancestor=True,
            commit_message='Merge task/50 into main',
            declared_files=['src/thing.py'],
            commit_files=['README.md'],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'deliverable_absent'
        assert reasons


class TestClassifyUnverifiable:
    """unverifiable: nothing to check against — no declared files and no self-citation."""

    def test_no_declared_files_and_no_self_citation_yields_unverifiable(self):
        audit = _audit(
            is_ancestor=True,
            commit_message='chore: general cleanup',
            declared_files=[],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'unverifiable'
        assert reasons


class TestClassifyOk:
    """ok: every check passes — self-cited (or declared files present), no revert/missing."""

    def test_self_cited_with_no_declared_files_is_ok(self):
        """Self-citation alone (no declared files to check) is sufficient for ok."""
        audit = _audit(
            task_id='50', is_ancestor=True,
            commit_message='Merge task/50 into main',
            declared_files=[],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'ok'
        assert reasons == []

    def test_revert_subject_attributes_the_commit_to_its_task(self):
        """A `revert(N):` commit is task N's own in-branch step, so it self-cites
        and outranks a foreign citation in the body."""
        audit = _audit(
            task_id='50', is_ancestor=True,
            commit_message='revert(50): roll back the step-3 filter\n\nSupersedes (task 77).',
            declared_files=[],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'ok'
        assert reasons == []

    def test_revert_subject_does_not_vouch_for_the_deliverable(self):
        """Self-citation is attribution only: a `revert(N):` commit whose diff
        misses every declared file still reads deliverable_absent."""
        audit = _audit(
            task_id='50', is_ancestor=True,
            commit_message='revert(50): roll back the step-3 filter',
            declared_files=['src/thing.py'],
            commit_files=['src/other.py'],
        )
        verdict, _ = classify(audit)
        assert verdict == 'deliverable_absent'

    def test_declared_files_present_in_commit_is_ok(self):
        """Declared files present in the commit diff are sufficient, even with no citation."""
        audit = _audit(
            is_ancestor=True,
            commit_message='chore: unrelated subject',
            declared_files=['src/thing.py'],
            commit_files=['src/thing.py', 'README.md'],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'ok'
        assert reasons == []


class TestClassifyPrecedence:
    """Earlier rungs of the ladder win over later ones when multiple facts apply."""

    def test_not_on_main_wins_over_deliverable_absent(self):
        """A not-on-main + deliverable-absent audit resolves to commit_not_on_main,
        not deliverable_absent.
        """
        audit = _audit(
            is_ancestor=False,
            commit_message='Merge task/50 into main',
            declared_files=['src/thing.py'],
            commit_files=[],
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'commit_not_on_main'

    def test_reverted_wins_over_deliverable_absent(self):
        """A revert + deliverable-absent audit resolves to reverted, not deliverable_absent."""
        audit = _audit(
            is_ancestor=True,
            commit_message='Merge task/50 into main',
            revert_commit='f' * 40,
            declared_files=['src/thing.py'],
            commit_files=[],
        )
        verdict, _reasons = classify(audit)
        assert verdict == 'reverted'


# ===========================================================================
# Amendment: declared_files_inconclusive is advisory-only — an infra hiccup
# during the declared-files-on-ref check must never masquerade as a verdict
# earned by confirmed facts (see _git_files_missing_on_ref below).
# ===========================================================================

class TestClassifyInconclusive:
    """A non-empty declared_files_inconclusive never changes the verdict —
    it is surfaced as an extra advisory reason only."""

    def test_inconclusive_files_do_not_change_an_ok_verdict(self):
        audit = _audit(
            task_id='50', is_ancestor=True,
            commit_message='Merge task/50 into main',
            declared_files=[],
            declared_files_inconclusive=['src/thing.py'],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'ok'
        assert any('inconclusive' in r.lower() for r in reasons)

    def test_inconclusive_files_are_appended_alongside_a_reverted_verdict(self):
        """Even when a real verdict already fires, the inconclusive note is
        additional context, not a replacement reason."""
        audit = _audit(
            is_ancestor=True,
            commit_message='Merge task/50 into main',
            revert_commit='f' * 40,
            declared_files_inconclusive=['src/other.py'],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'reverted'
        joined = ' '.join(reasons).lower()
        assert 'revert' in joined
        assert 'inconclusive' in joined

    def test_no_inconclusive_files_adds_no_extra_reason(self):
        """The advisory note is opt-in: an empty list changes nothing."""
        audit = _audit(
            task_id='50', is_ancestor=True,
            commit_message='Merge task/50 into main',
            declared_files=[],
        )
        verdict, reasons = classify(audit)
        assert verdict == 'ok'
        assert reasons == []


# ===========================================================================
# Step-13/14: build_audit_report (async orchestrator)
# ===========================================================================

class FakeGitFacts:
    """Test double for GitFacts — returns canned facts per commit sha, and
    records every ``gather`` call so tests can assert which commits were
    actually inspected (i.e. that non-found_on_main tasks are never touched).
    """

    def __init__(self, facts_by_commit: dict[str, dict] | None = None):
        self.facts_by_commit = facts_by_commit or {}
        self.calls: list[tuple[str, str, list[str]]] = []

    async def gather(self, commit, ref, declared_files):
        self.calls.append((commit, ref, list(declared_files)))
        return self.facts_by_commit.get(commit, {})


def _facts(
    *,
    is_ancestor: bool = True,
    commit_subject: str = '',
    commit_message: str = '',
    commit_files: list[str] | None = None,
    second_parent_commits: list | None = None,
    revert_commit: str | None = None,
    declared_files_missing_on_main: list[str] | None = None,
) -> dict:
    """Build a canned git-facts dict, shaped like GitFacts.gather()'s return value."""
    return {
        'is_ancestor': is_ancestor,
        'commit_subject': commit_subject,
        'commit_message': commit_message,
        'commit_files': commit_files or [],
        'second_parent_commits': second_parent_commits or [],
        'revert_commit': revert_commit,
        'declared_files_missing_on_main': declared_files_missing_on_main or [],
    }


def _fom_task(task_id: str, commit: str, files: list[str] | None = None) -> dict:
    """A found_on_main task dict, terse for build_audit_report fixtures."""
    return _task(
        task_id, f'Task {task_id}',
        done_provenance={'kind': 'found_on_main', 'commit': commit, 'note': 'n'},
        files=files,
    )


@pytest.mark.asyncio
class TestBuildAuditReportSelection:
    """Only found_on_main tasks are audited; git facts are gathered per audited task."""

    @staticmethod
    def _mixed_tasks():
        return [
            _fom_task('10', 'a' * 40, files=['src/a.py']),
            _fom_task('20', 'b' * 40, files=['src/b.py']),
            _task('99', 'Merged, not found_on_main',
                  done_provenance={'kind': 'merged', 'commit': 'z' * 40}),
        ]

    async def test_only_found_on_main_tasks_are_audited(self):
        tasks = self._mixed_tasks()
        git = FakeGitFacts({
            'a' * 40: _facts(commit_message='Merge task/10 into main', commit_files=['src/a.py']),
            'b' * 40: _facts(commit_message='Merge task/20 into main', commit_files=['src/b.py']),
        })
        report = await build_audit_report(tasks, git, ref='main')
        assert report['total'] == 2
        assert [t['task_id'] for t in report['tasks']] == ['10', '20']
        # task 99 (kind='merged') was never gathered — only found_on_main commits are inspected.
        gathered_commits = {c for c, _ref, _files in git.calls}
        assert gathered_commits == {'a' * 40, 'b' * 40}
        assert all(_ref == 'main' for _c, _ref, _files in git.calls)

    async def test_declared_files_threaded_into_gather_call(self):
        """Each task's declared_files are passed through to git.gather()."""
        tasks = [_fom_task('10', 'a' * 40, files=['src/a.py', 'src/other.py'])]
        git = FakeGitFacts({'a' * 40: _facts(commit_message='Merge task/10 into main')})
        await build_audit_report(tasks, git, ref='main')
        [(_commit, _ref, declared_files)] = git.calls
        assert declared_files == ['src/a.py', 'src/other.py']

    async def test_git_facts_gathered_and_classify_run_per_task(self):
        """Each audited task's canned facts flow through classify() into its verdict."""
        tasks = self._mixed_tasks()
        git = FakeGitFacts({
            'a' * 40: _facts(commit_message='Merge task/10 into main', commit_files=['src/a.py']),
            'b' * 40: _facts(commit_message='Merge task/20 into main', commit_files=['src/b.py']),
        })
        report = await build_audit_report(tasks, git, ref='main')
        by_id = {t['task_id']: t for t in report['tasks']}
        assert by_id['10']['verdict'] == 'ok'
        assert by_id['20']['verdict'] == 'ok'
        assert by_id['10']['commit'] == 'a' * 40
        assert by_id['10']['reasons'] == []


@pytest.mark.asyncio
class TestBuildAuditReportShape:
    """The report dict's structural fields: verdict_counts, tasks, total, ref, dry_run."""

    async def test_clean_set_yields_all_ok_and_zeroed_other_counts(self):
        tasks = [
            _fom_task('10', 'a' * 40, files=['src/a.py']),
            _fom_task('20', 'b' * 40, files=['src/b.py']),
        ]
        git = FakeGitFacts({
            'a' * 40: _facts(commit_message='Merge task/10 into main', commit_files=['src/a.py']),
            'b' * 40: _facts(commit_message='Merge task/20 into main', commit_files=['src/b.py']),
        })
        report = await build_audit_report(tasks, git, ref='main')
        assert report['verdict_counts'] == {
            'commit_not_on_main': 0, 'misattributed': 0, 'reverted': 0,
            'deliverable_absent': 0, 'unverifiable': 0, 'ok': 2,
        }
        assert report['total'] == 2
        assert report['ref'] == 'main'
        assert report['dry_run'] is True

    async def test_per_task_detail_shape(self):
        tasks = [_fom_task('10', 'a' * 40, files=['src/a.py'])]
        git = FakeGitFacts({
            'a' * 40: _facts(commit_message='Merge task/10 into main', commit_files=['src/a.py']),
        })
        report = await build_audit_report(tasks, git, ref='main')
        assert report['tasks'] == [{
            'task_id': '10', 'verdict': 'ok', 'commit': 'a' * 40,
            'commit_subject': '', 'reasons': [],
        }]

    async def test_per_task_detail_carries_commit_subject_for_triage(self):
        """commit_subject is surfaced on the per-task detail (e.g. for a
        misattributed verdict, a human can see the offending subject line
        without a separate git lookup)."""
        tasks = [_fom_task('30', 'c' * 40)]
        git = FakeGitFacts({
            'c' * 40: _facts(
                commit_subject='Merge task/999 into main',
                commit_message='Merge task/999 into main',
            ),
        })
        report = await build_audit_report(tasks, git, ref='main')
        assert report['tasks'][0]['verdict'] == 'misattributed'
        assert report['tasks'][0]['commit_subject'] == 'Merge task/999 into main'

    async def test_deterministic_ordering_by_int_task_id(self):
        """Per-task detail is ordered by numeric task id regardless of input order."""
        tasks = [
            _fom_task('300', 'c' * 40),
            _fom_task('100', 'a' * 40),
            _fom_task('200', 'b' * 40),
        ]
        git = FakeGitFacts({
            'a' * 40: _facts(commit_message='Merge task/100 into main'),
            'b' * 40: _facts(commit_message='Merge task/200 into main'),
            'c' * 40: _facts(commit_message='Merge task/300 into main'),
        })
        report = await build_audit_report(tasks, git, ref='main')
        assert [t['task_id'] for t in report['tasks']] == ['100', '200', '300']

    async def test_custom_ref_is_echoed_back(self):
        tasks = [_fom_task('10', 'a' * 40)]
        git = FakeGitFacts({'a' * 40: _facts(commit_message='Merge task/10 into main')})
        report = await build_audit_report(tasks, git, ref='origin/main')
        assert report['ref'] == 'origin/main'

    async def test_planted_misattributed_and_reverted_tasks_get_right_verdicts(self):
        """A clean task plus a planted misattributed task and a planted reverted task."""
        tasks = [
            _fom_task('10', 'a' * 40, files=['src/a.py']),
            _fom_task('30', 'c' * 40),  # misattributed: cites a different task
            _fom_task('40', 'd' * 40, files=['src/d.py']),  # reverted: revert marker present
        ]
        git = FakeGitFacts({
            'a' * 40: _facts(commit_message='Merge task/10 into main', commit_files=['src/a.py']),
            'c' * 40: _facts(commit_message='Merge task/999 into main'),
            'd' * 40: _facts(
                commit_message='Merge task/40 into main', commit_files=['src/d.py'],
                revert_commit='e' * 40,
            ),
        })
        report = await build_audit_report(tasks, git, ref='main')
        by_id = {t['task_id']: t for t in report['tasks']}
        assert by_id['10']['verdict'] == 'ok'
        assert by_id['30']['verdict'] == 'misattributed'
        assert by_id['40']['verdict'] == 'reverted'
        assert report['verdict_counts'] == {
            'commit_not_on_main': 0, 'misattributed': 1, 'reverted': 1,
            'deliverable_absent': 0, 'unverifiable': 0, 'ok': 1,
        }
        assert report['total'] == 3

    async def test_second_parent_commits_fact_is_copied_onto_the_audit(self):
        """A canned second_parent_commits carrying a self-citation clears a
        task whose merge subject cites a different task — proves the fact
        reaches classify() through build_audit_report's orchestration, not
        just through GitFacts.gather() directly."""
        clearing_sha = 'e' * 40
        tasks = [_fom_task('50', 'a' * 40, files=['src/f.py'])]
        git = FakeGitFacts({
            'a' * 40: _facts(
                commit_message='Merge task/77 into main',
                commit_files=['src/f.py'],
                second_parent_commits=[(clearing_sha, 'impl(50): the audited task step')],
            ),
        })
        report = await build_audit_report(tasks, git, ref='main')
        detail = report['tasks'][0]
        assert detail['verdict'] == 'ok'
        assert clearing_sha in ' '.join(detail['reasons'])


@pytest.mark.asyncio
class TestBuildAuditReportMissingFactsDefaultSafe:
    """A facts provider that omits keys entirely (unlike GitFacts, which
    always supplies them) must fail safe: is_ancestor defaults to False —
    the loud commit_not_on_main outcome — never a silent True."""

    async def test_empty_facts_dict_yields_commit_not_on_main(self):
        tasks = [_fom_task('10', 'a' * 40, files=['src/a.py'])]
        git = FakeGitFacts({'a' * 40: {}})  # omits every key, including is_ancestor
        report = await build_audit_report(tasks, git, ref='main')
        assert report['tasks'][0]['verdict'] == 'commit_not_on_main'
        assert report['verdict_counts']['commit_not_on_main'] == 1

    async def test_missing_second_parent_commits_key_defaults_to_empty(self):
        """An alternate facts provider that omits second_parent_commits
        entirely must reproduce the pre-change verdict (misattributed),
        never silently clear a task — mirrors the conservative-default
        policy this class already pins for is_ancestor."""
        tasks = [_fom_task('50', 'a' * 40)]
        git = FakeGitFacts({'a' * 40: {
            'is_ancestor': True,
            'commit_message': 'Merge task/77 into main',
            # second_parent_commits omitted entirely.
        }})
        report = await build_audit_report(tasks, git, ref='main')
        assert report['tasks'][0]['verdict'] == 'misattributed'


# ===========================================================================
# Step-15/16: real git I/O wrappers (_git_show_files, _git_is_ancestor,
# _git_find_revert, _git_files_missing_on_ref) against a real tmp_path repo.
# ===========================================================================

def _git(root: Path, *args: str) -> str:
    """Run a git command synchronously in *root*; return stripped stdout.

    Raises ``CalledProcessError`` on failure — fixture setup should fail
    loudly, unlike the script's own wrappers under test (which degrade to
    safe defaults).
    """
    result = subprocess.run(
        ['git', *args], cwd=root, capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


def _write(root: Path, rel_path: str, content: str) -> None:
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _build_test_repo(root: Path) -> dict[str, str]:
    """Build a small git repo exercising every wrapper under test.

    Mirrors the ``_setup_repo`` convention in
    ``orchestrator/tests/test_git_ops.py`` (``git init -b main`` + local
    user.email/user.name config). Commit graph on ``main``, oldest first:

      1. ``c_init``        — adds README.md.
      2. ``c_keep_drop``   — adds src/keep.py + src/drop.py together (the
         "commit under test" for _git_show_files / _git_files_missing_on_ref).
      3. ``c_drop_removed``— deletes src/drop.py (now missing on main HEAD).
      4. ``c_revert_target`` — adds src/revert_target.py.
      5. ``c_revert``      — ``git revert`` of c_revert_target; its message
         carries the canonical "This reverts commit <full-sha>" trailer.
      6. ``c_merge``       — a no-ff merge of a ``feature`` branch (holding
         one commit, ``c_feature``, adding src/feature.py) into main. The
         "commit under test" for _git_show_files' merge-commit regression:
         plain ``git show --name-only`` reports NOTHING for a merge commit.
      7. ``c_coalesce_merge`` — a no-ff merge of a ``coalesced`` branch (three
         commits: ``c_coalesced_other`` citing only task 77, ``c_coalesced_self``
         citing task 50 in conventional-commit form with a body line, and
         ``c_coalesced_slash`` citing task 50 via the ``task/50`` slash form —
         reproducing task 3103's real clearing shape) into main, itself
         subjected ``Merge task/77 into main`` — i.e. the merge SUBJECT cites
         only the *owning* task 77, while its second parent secretly carries
         a commit citing the *audited* task 50.
      8. ``c_fabrication_merge`` — a no-ff merge of a ``fabricated`` branch
         (two commits, ``c_fabricated_one``/``c_fabricated_two``, both citing
         ONLY task 77) into main, also subjected ``Merge task/77 into main``.
         The negative control: nothing under its second parent cites task 50
         at all, synthesizing the PRD's two proven fabrications (tasks 2394 /
         2531).
      9. ``c_prose_merge`` — a no-ff merge of a ``prose_cited`` branch (three
         commits reproducing the real non-clearing shapes measured for tasks
         2724, 2949 and 3610 — see esc-4706-1) into main, also subjected
         ``Merge task/77 into main``. Each commit mentions task 50 as a raw
         substring but not in a form ``extract_cited_task_ids`` accepts, so
         the walk must not clear it either.

    Plus a sibling branch (``sidebranch``, off ``c_init``) holding one commit
    (``c_side``) that is never merged into ``main`` — not an ancestor of it.
    """
    _git(root, 'init', '-b', 'main')
    _git(root, 'config', 'user.email', 'test@test.com')
    _git(root, 'config', 'user.name', 'Test')
    # Defensive: don't let a global gpgsign=true / commit hooks make a
    # throwaway test repo's commits hang or fail (fused-memory precedent —
    # see test_main_checkout_resolver.py's _init_repo).
    _git(root, 'config', 'commit.gpgsign', 'false')

    _write(root, 'README.md', '# Test\n')
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '--no-verify', '-m', 'chore: init')
    c_init = _git(root, 'rev-parse', 'HEAD')

    _write(root, 'src/keep.py', 'keep = 1\n')
    _write(root, 'src/drop.py', 'drop = 1\n')
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '--no-verify', '-m', 'feat: add keep and drop')
    c_keep_drop = _git(root, 'rev-parse', 'HEAD')

    (root / 'src' / 'drop.py').unlink()
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '--no-verify', '-m', 'chore: remove drop')
    c_drop_removed = _git(root, 'rev-parse', 'HEAD')

    _write(root, 'src/revert_target.py', 'target = 1\n')
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '--no-verify', '-m', 'feat: add revert target')
    c_revert_target = _git(root, 'rev-parse', 'HEAD')

    _git(root, 'revert', '--no-edit', c_revert_target)
    c_revert = _git(root, 'rev-parse', 'HEAD')

    # Side branch off the initial commit — never merged into main.
    _git(root, 'checkout', '-q', '-b', 'sidebranch', c_init)
    _write(root, 'side.py', 'side = 1\n')
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '--no-verify', '-m', 'feat: side-only work')
    c_side = _git(root, 'rev-parse', 'HEAD')
    _git(root, 'checkout', '-q', 'main')

    # Feature branch merged into main via a real no-ff merge commit.
    _git(root, 'checkout', '-q', '-b', 'feature', c_init)
    _write(root, 'src/feature.py', 'feature = 1\n')
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '--no-verify', '-m', 'feat: add feature')
    c_feature = _git(root, 'rev-parse', 'HEAD')
    _git(root, 'checkout', '-q', 'main')
    _git(root, 'merge', '--no-ff', '--no-verify', '-q', '-m', 'Merge feature into main', 'feature')
    c_merge = _git(root, 'rev-parse', 'HEAD')

    # --- Coalesce shape: merge subject cites only the owning task (77), but
    # the second parent secretly carries a commit citing the audited task
    # (50) — this is the real shape task 4706 exists to clear. Reproduces
    # task 3103's real clearing form via the task/50 slash-citation commit.
    _git(root, 'checkout', '-q', '-b', 'coalesced', 'main')
    _write(root, 'src/coalesced_other.py', 'other = 1\n')
    _git(root, 'add', '-A')
    _git(
        root, 'commit', '-q', '--no-verify', '-m',
        'impl(77): unrelated step on the owning branch',
    )
    c_coalesced_other = _git(root, 'rev-parse', 'HEAD')

    _write(root, 'src/coalesced_self.py', 'self_step = 1\n')
    _git(root, 'add', '-A')
    _git(
        root, 'commit', '-q', '--no-verify', '-m',
        "impl(50): the audited task's own step commit\n\n"
        'Brings in the deliverable this task actually shipped.',
    )
    c_coalesced_self = _git(root, 'rev-parse', 'HEAD')

    _write(root, 'src/coalesced_slash.py', 'slash = 1\n')
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '--no-verify', '-m', 'resolve: merge conflicts for task/50')
    c_coalesced_slash = _git(root, 'rev-parse', 'HEAD')

    _git(root, 'checkout', '-q', 'main')
    _git(root, 'merge', '--no-ff', '--no-verify', '-q', '-m', 'Merge task/77 into main', 'coalesced')
    c_coalesce_merge = _git(root, 'rev-parse', 'HEAD')

    # --- Fabrication shape (negative control): merge subject cites only 77,
    # and NOTHING under the second parent cites 50 in any form — synthesizes
    # the PRD's two proven fabrications (tasks 2394 / 2531). Must stay
    # misattributed after this task's fix.
    _git(root, 'checkout', '-q', '-b', 'fabricated', 'main')
    _write(root, 'src/fabricated_one.py', 'one = 1\n')
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '--no-verify', '-m', 'impl(77): step one')
    c_fabricated_one = _git(root, 'rev-parse', 'HEAD')

    _write(root, 'src/fabricated_two.py', 'two = 1\n')
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '--no-verify', '-m', 'test(77): step two')
    c_fabricated_two = _git(root, 'rev-parse', 'HEAD')

    _git(root, 'checkout', '-q', 'main')
    _git(
        root, 'merge', '--no-ff', '--no-verify', '-q', '-m', 'Merge task/77 into main',
        'fabricated',
    )
    c_fabrication_merge = _git(root, 'rev-parse', 'HEAD')

    # --- Real non-clearing shapes (esc-4706-1): each commit mentions task 50
    # as a raw substring, in exactly the forms measured on tasks 2724, 2949
    # and 3610 — none of which extract_cited_task_ids accepts as a citation,
    # so the walk must not clear these either.
    _git(root, 'checkout', '-q', '-b', 'prose_cited', 'main')
    _write(root, 'src/prose_2724.py', 'a = 1\n')
    _git(root, 'add', '-A')
    _git(
        root, 'commit', '-q', '--no-verify', '-m',
        'feat(orchestrator): allowlist-gate terminal-subject sweep (task 50 step-8)',
    )
    c_prose_2724 = _git(root, 'rev-parse', 'HEAD')

    _write(root, 'src/prose_2949.py', 'b = 1\n')
    _git(root, 'add', '-A')
    _git(
        root, 'commit', '-q', '--no-verify', '-m',
        'amend: tighten the predicate\n\nAddresses the review pass on task 50.',
    )
    c_prose_2949 = _git(root, 'rev-parse', 'HEAD')

    _write(root, 'src/prose_3610.py', 'c = 1\n')
    _git(root, 'add', '-A')
    _git(
        root, 'commit', '-q', '--no-verify', '-m',
        'amend: repair three assertions\n\nrestoring the pre-50 cost of two scans',
    )
    c_prose_3610 = _git(root, 'rev-parse', 'HEAD')

    _git(root, 'checkout', '-q', 'main')
    _git(
        root, 'merge', '--no-ff', '--no-verify', '-q', '-m', 'Merge task/77 into main',
        'prose_cited',
    )
    c_prose_merge = _git(root, 'rev-parse', 'HEAD')

    return {
        'c_init': c_init,
        'c_keep_drop': c_keep_drop,
        'c_drop_removed': c_drop_removed,
        'c_revert_target': c_revert_target,
        'c_revert': c_revert,
        'c_side': c_side,
        'c_feature': c_feature,
        'c_merge': c_merge,
        'c_coalesced_other': c_coalesced_other,
        'c_coalesced_self': c_coalesced_self,
        'c_coalesced_slash': c_coalesced_slash,
        'c_coalesce_merge': c_coalesce_merge,
        'c_fabricated_one': c_fabricated_one,
        'c_fabricated_two': c_fabricated_two,
        'c_fabrication_merge': c_fabrication_merge,
        'c_prose_2724': c_prose_2724,
        'c_prose_2949': c_prose_2949,
        'c_prose_3610': c_prose_3610,
        'c_prose_merge': c_prose_merge,
    }


@pytest.fixture
def repo_facts(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A real git repo (in tmp_path) plus a dict of named commit shas.

    See :func:`_build_test_repo` for the commit-graph shape.
    """
    root = tmp_path / 'repo'
    root.mkdir()
    shas = _build_test_repo(root)
    return root, shas


@pytest.mark.asyncio
class TestGitShowFiles:
    """_git_show_files returns the changed paths for a real commit."""

    async def test_returns_changed_paths(self, repo_facts):
        root, shas = repo_facts
        files = await _git_show_files(str(root), shas['c_keep_drop'])
        assert sorted(files) == ['src/drop.py', 'src/keep.py']

    async def test_merge_commit_reports_first_parent_diff(self, repo_facts):
        """A no-ff merge commit's brought-in files must be visible. Plain
        `git show --name-only` on a merge commit reports NOTHING (verified
        empirically) — the wrapper must pass --first-parent -m to see what
        the merge actually brought in, since found_on_main provenance is
        expected to cite exactly this kind of merge/landing commit.
        """
        root, shas = repo_facts
        files = await _git_show_files(str(root), shas['c_merge'])
        assert files == ['src/feature.py']


@pytest.mark.asyncio
class TestGitIsAncestor:
    """_git_is_ancestor reflects real reachability from the audited ref."""

    async def test_true_for_ancestor(self, repo_facts):
        root, shas = repo_facts
        assert await _git_is_ancestor(str(root), shas['c_keep_drop'], 'main') is True

    async def test_false_for_branch_only_commit(self, repo_facts):
        """A commit that only exists on a sibling branch is not an ancestor of main."""
        root, shas = repo_facts
        assert await _git_is_ancestor(str(root), shas['c_side'], 'main') is False


@pytest.mark.asyncio
class TestGitFindRevert:
    """_git_find_revert locates the `git revert` commit that undid a commit."""

    async def test_returns_reverting_commit_sha(self, repo_facts):
        root, shas = repo_facts
        result = await _git_find_revert(str(root), shas['c_revert_target'], 'main')
        assert result == shas['c_revert']

    async def test_none_when_never_reverted(self, repo_facts):
        root, shas = repo_facts
        result = await _git_find_revert(str(root), shas['c_keep_drop'], 'main')
        assert result is None


@pytest.mark.asyncio
class TestGitFilesMissingOnRef:
    """_git_files_missing_on_ref distinguishes confirmed-missing declared
    files from a merely inconclusive (failed) existence check — see the
    module docstring on the function for why the distinction matters."""

    async def test_deleted_file_confirmed_missing_present_file_is_not(self, repo_facts):
        root, _shas = repo_facts
        missing, inconclusive = await _git_files_missing_on_ref(
            str(root), ['src/keep.py', 'src/drop.py'], 'main',
        )
        assert missing == ['src/drop.py']
        assert inconclusive == []

    async def test_git_failure_reports_inconclusive_not_confirmed_missing(self, repo_facts):
        """An unresolvable ref makes `git ls-tree` fail (rc != 0) — every
        declared file must come back *inconclusive*, none confirmed missing,
        so an audit-time infra flake can never masquerade as a genuine
        revert. The timeout and missing-git-binary failure branches share
        this exact ``return [], list(files)`` statement in production code.
        """
        root, _shas = repo_facts
        missing, inconclusive = await _git_files_missing_on_ref(
            str(root), ['src/keep.py', 'src/drop.py'], 'does-not-exist-ref',
        )
        assert missing == []
        assert sorted(inconclusive) == ['src/drop.py', 'src/keep.py']

    async def test_single_subprocess_call_regardless_of_declared_file_count(
        self, repo_facts, monkeypatch,
    ):
        """Batches the existence check into ONE git invocation covering every
        declared file, rather than spawning one `cat-file -e` subprocess per
        file (the prior implementation's O(files) subprocess pattern)."""
        root, _shas = repo_facts
        calls: list[tuple] = []
        real_exec = asyncio.create_subprocess_exec

        async def _spy_exec(*args, **kwargs):
            calls.append(args)
            return await real_exec(*args, **kwargs)

        monkeypatch.setattr(_mod.asyncio, 'create_subprocess_exec', _spy_exec)
        missing, inconclusive = await _git_files_missing_on_ref(
            str(root), ['src/keep.py', 'src/drop.py', 'README.md'], 'main',
        )
        assert len(calls) == 1
        assert missing == ['src/drop.py']
        assert inconclusive == []


@pytest.mark.asyncio
class TestGitSecondParentCommits:
    """_git_second_parent_commits walks the commits a cited merge's second
    parent brought in — the new git fact task 4706 adds so the classifier
    can tell a coalesced merge from a genuine misattribution.

    Bound at module top-level (``_git_second_parent_commits`` above)
    alongside the other ``_git_*`` module-level bindings at the top of
    this file, now that the helper exists and the RED phase that used to
    justify reaching through ``_mod.`` instead is over.
    """

    async def test_merge_returns_sha_message_pairs_for_second_parent(self, repo_facts):
        """Covers exactly the three commits the coalesced branch brought
        in — and, by being an exact-set match, implicitly excludes every
        first-parent-side commit (main's own history, including c_merge)."""
        root, shas = repo_facts
        pairs = await _git_second_parent_commits(str(root), shas['c_coalesce_merge'])
        result_shas = {sha for sha, _message in pairs}
        assert result_shas == {
            shas['c_coalesced_other'], shas['c_coalesced_self'], shas['c_coalesced_slash'],
        }
        # Full body, not just the subject line.
        self_message = next(msg for sha, msg in pairs if sha == shas['c_coalesced_self'])
        assert 'Brings in the deliverable this task actually shipped.' in self_message

    async def test_single_parent_commit_returns_empty(self, repo_facts):
        """`git log <sha>^1..<sha>^2` on a single-parent commit is
        unresolvable — verified empirically: git exits 128 with `fatal:
        ambiguous argument`, which the wrapper's `rc != 0` branch swallows
        to the safe `[]` default rather than raising."""
        root, shas = repo_facts
        pairs = await _git_second_parent_commits(str(root), shas['c_keep_drop'])
        assert pairs == []

    async def test_bogus_sha_returns_empty(self, repo_facts):
        root, _shas = repo_facts
        pairs = await _git_second_parent_commits(str(root), 'f' * 40)
        assert pairs == []

    async def test_nonexistent_project_root_returns_empty(self, tmp_path):
        """The never-raises contract the task demands: 'Never let a git
        failure flip a verdict.'"""
        pairs = await _git_second_parent_commits(
            str(tmp_path / 'does-not-exist'), 'f' * 40,
        )
        assert pairs == []

    async def test_walk_is_capped(self, repo_facts, monkeypatch):
        """Pins that the cap is read at call time and actually passed to
        git, not merely declared — c_coalesce_merge's second parent has
        three commits; capping at two must yield exactly two pairs."""
        root, shas = repo_facts
        monkeypatch.setattr(_mod, '_SECOND_PARENT_WALK_CAP', 2)
        pairs = await _git_second_parent_commits(str(root), shas['c_coalesce_merge'])
        assert len(pairs) == 2


@pytest.mark.asyncio
class TestGitFactsGather:
    """GitFacts.gather() aggregates the four _git_* wrappers per commit, and
    short-circuits all of them when the commit is not on the ref at all."""

    async def test_ancestor_commit_aggregates_all_facts(self, repo_facts):
        root, shas = repo_facts
        git = GitFacts(str(root))
        facts = await git.gather(shas['c_keep_drop'], 'main', ['src/keep.py', 'src/drop.py'])
        assert facts['is_ancestor'] is True
        assert sorted(facts['commit_files']) == ['src/drop.py', 'src/keep.py']
        assert facts['revert_commit'] is None
        assert facts['declared_files_missing_on_main'] == ['src/drop.py']
        assert facts['declared_files_inconclusive'] == []
        assert facts['commit_subject']  # non-empty: first line of the commit message
        assert facts['commit_message']

    async def test_merge_commit_aggregates_first_parent_diff(self, repo_facts):
        """GitFacts.gather() surfaces the merge-commit fix end-to-end: the
        merged-in file is visible in commit_files, not silently empty."""
        root, shas = repo_facts
        git = GitFacts(str(root))
        facts = await git.gather(shas['c_merge'], 'main', [])
        assert facts['is_ancestor'] is True
        assert facts['commit_files'] == ['src/feature.py']

    async def test_merge_commit_gathers_second_parent_commits(self, repo_facts):
        """The new git fact task 4706 adds: gather() surfaces what a cited
        merge's second parent brought in, end to end through the real
        GitFacts facade."""
        root, shas = repo_facts
        git = GitFacts(str(root))
        facts = await git.gather(shas['c_coalesce_merge'], 'main', [])
        result_shas = {sha for sha, _message in facts['second_parent_commits']}
        assert result_shas == {
            shas['c_coalesced_other'], shas['c_coalesced_self'], shas['c_coalesced_slash'],
        }

    async def test_non_merge_gathers_empty_second_parent_commits(self, repo_facts):
        root, shas = repo_facts
        git = GitFacts(str(root))
        facts = await git.gather(shas['c_keep_drop'], 'main', [])
        assert facts['second_parent_commits'] == []

    async def test_non_ancestor_short_circuits_remaining_git_calls(self, repo_facts, monkeypatch):
        """When is_ancestor is False, none of the other five subprocesses run
        — classify() would ignore their facts anyway (commit_not_on_main wins
        at the very first precedence check), so gathering them is pure waste.
        """
        root, shas = repo_facts
        calls: list[str] = []

        async def _spy_commit_message(project_root, commit):
            calls.append('commit_message')
            return 'should not be called'

        async def _spy_show_files(project_root, commit):
            calls.append('show_files')
            return ['should-not-be-called.py']

        async def _spy_find_revert(project_root, commit, ref):
            calls.append('find_revert')
            return 'f' * 40

        async def _spy_files_missing(project_root, files, ref):
            calls.append('files_missing')
            return list(files), []

        async def _spy_second_parent(project_root, commit):
            calls.append('second_parent')
            return [('should-not-be-called' * 3, 'should not be called')]

        monkeypatch.setattr(_mod, '_git_commit_message', _spy_commit_message)
        monkeypatch.setattr(_mod, '_git_show_files', _spy_show_files)
        monkeypatch.setattr(_mod, '_git_find_revert', _spy_find_revert)
        monkeypatch.setattr(_mod, '_git_files_missing_on_ref', _spy_files_missing)
        monkeypatch.setattr(_mod, '_git_second_parent_commits', _spy_second_parent)

        git = GitFacts(str(root))
        facts = await git.gather(shas['c_side'], 'main', ['src/keep.py'])

        assert facts == {
            'is_ancestor': False,
            'commit_subject': '',
            'commit_message': '',
            'commit_files': [],
            'second_parent_commits': [],
            'revert_commit': None,
            'declared_files_missing_on_main': [],
            'declared_files_inconclusive': [],
        }
        assert calls == []  # none of the other five wrappers ran


@pytest.mark.asyncio
class TestCoalescedMergeEndToEnd:
    """End-to-end pins through the REAL git wrappers (no canned facts) — the
    pin that would have caught the original defect, since mocking
    subprocess hides it entirely."""

    async def test_coalesced_merge_task_is_ok_end_to_end(self, repo_facts):
        """task 50's merge subject cites only task 77, but its own step
        commit rode in under the merge's second parent — must clear to ok,
        not misattributed."""
        root, shas = repo_facts
        task = _fom_task('50', shas['c_coalesce_merge'], files=['src/coalesced_self.py'])
        report = await build_audit_report([task], GitFacts(str(root)), ref='main')
        assert report['tasks'][0]['verdict'] == 'ok'
        assert report['verdict_counts']['misattributed'] == 0

    async def test_fabricated_merge_task_is_still_misattributed_end_to_end(self, repo_facts):
        """THE critical negative control, run through real git rather than
        canned facts: nothing under the fabricated branch cites task 50 at
        all, synthesizing the PRD's proven fabrications (tasks 2394/2531) —
        must stay misattributed."""
        root, shas = repo_facts
        task = _fom_task('50', shas['c_fabrication_merge'])
        report = await build_audit_report([task], GitFacts(str(root)), ref='main')
        assert report['tasks'][0]['verdict'] == 'misattributed'

    async def test_prose_only_merge_is_still_misattributed_end_to_end(self, repo_facts):
        """Documents the measured real-world outcome for tasks 2724, 2949
        and 3610 (see esc-4706-1): task 50 appears only as a raw substring
        under the second parent, never in a form extract_cited_task_ids
        accepts, so this stays misattributed too. NOT a defect in this
        change — a measured, accepted limit."""
        root, shas = repo_facts
        task = _fom_task('50', shas['c_prose_merge'])
        report = await build_audit_report([task], GitFacts(str(root)), ref='main')
        assert report['tasks'][0]['verdict'] == 'misattributed'


# ===========================================================================
# Step-17/18: apply_audit_annotations (non-destructive apply layer)
# ===========================================================================

def _flagged_report(extra_ok: bool = True) -> dict:
    """A report with one task per flagged verdict, plus (by default) an
    ``ok`` and an ``unverifiable`` task that must be left untouched.
    """
    tasks = [
        {'task_id': '10', 'verdict': 'commit_not_on_main', 'commit': 'a' * 40,
         'reasons': ['cited commit is not an ancestor of the audited ref']},
        {'task_id': '20', 'verdict': 'misattributed', 'commit': 'b' * 40,
         'reasons': ['commit message cites task(s) 77, not task 20']},
        {'task_id': '30', 'verdict': 'reverted', 'commit': 'c' * 40,
         'reasons': [f'commit was later reverted by {"d" * 40}']},
        {'task_id': '40', 'verdict': 'deliverable_absent', 'commit': 'e' * 40,
         'reasons': ["none of the declared file(s) ['x.py'] appear in the diff"]},
    ]
    if extra_ok:
        tasks.append({'task_id': '50', 'verdict': 'ok', 'commit': 'f' * 40, 'reasons': []})
        tasks.append({
            'task_id': '60', 'verdict': 'unverifiable', 'commit': 'g' * 40,
            'reasons': ['no declared files and the commit message does not cite this task'],
        })
    counts = dict.fromkeys(
        ('commit_not_on_main', 'misattributed', 'reverted', 'deliverable_absent',
         'unverifiable', 'ok'), 0,
    )
    for t in tasks:
        counts[t['verdict']] += 1
    return {
        'ref': 'main', 'dry_run': True, 'total': len(tasks),
        'verdict_counts': counts, 'tasks': tasks,
    }


class FakeAuditBackend:
    """Test double recording ``update_task``/``set_task_status`` calls.

    ``fail_for`` names task ids whose ``update_task`` call raises, to
    exercise :func:`apply_audit_annotations`' per-task error isolation.
    """

    def __init__(self, fail_for: set[str] | None = None):
        self.fail_for = fail_for or set()
        self.update_calls: list[dict] = []
        self.status_calls: list[tuple] = []

    async def update_task(self, task_id, project_root, metadata=None, tag=None, **kwargs):
        if task_id in self.fail_for:
            raise RuntimeError(f'simulated update_task failure for {task_id}')
        self.update_calls.append({
            'task_id': task_id, 'project_root': project_root,
            'metadata': metadata, 'tag': tag,
        })
        return {'success': True}

    async def set_task_status(self, *args, **kwargs):
        self.status_calls.append((args, kwargs))


@pytest.mark.asyncio
class TestApplyAuditAnnotationsFlaggedVerdicts:
    """Only flagged verdicts get an update_task call annotating x_provenance_audit."""

    async def test_flagged_verdicts_are_annotated(self):
        report = _flagged_report()
        backend = FakeAuditBackend()
        await apply_audit_annotations(backend, '/proj', report)
        annotated_ids = {c['task_id'] for c in backend.update_calls}
        assert annotated_ids == {'10', '20', '30', '40'}

    async def test_annotation_contains_verdict_reasons_and_ref(self):
        report = _flagged_report(extra_ok=False)
        backend = FakeAuditBackend()
        await apply_audit_annotations(backend, '/proj', report)
        by_id = {c['task_id']: c for c in backend.update_calls}
        call = by_id['20']
        metadata = call['metadata']
        parsed = json.loads(metadata) if isinstance(metadata, str) else metadata
        annotation = parsed['x_provenance_audit']
        assert annotation['verdict'] == 'misattributed'
        assert annotation['reasons'] == report['tasks'][1]['reasons']
        assert annotation['ref'] == 'main'

    async def test_ok_and_unverifiable_left_untouched(self):
        report = _flagged_report()
        backend = FakeAuditBackend()
        await apply_audit_annotations(backend, '/proj', report)
        annotated_ids = {c['task_id'] for c in backend.update_calls}
        assert '50' not in annotated_ids
        assert '60' not in annotated_ids

    async def test_all_ok_report_makes_no_update_calls(self):
        report = _flagged_report(extra_ok=False)
        report['tasks'] = [{'task_id': '99', 'verdict': 'ok', 'commit': 'a' * 40, 'reasons': []}]
        backend = FakeAuditBackend()
        result = await apply_audit_annotations(backend, '/proj', report)
        assert backend.update_calls == []
        assert result['annotated'] == 0


@pytest.mark.asyncio
class TestApplyAuditAnnotationsSummaryAndErrors:
    """The returned summary counts successes/errors and never aborts the batch."""

    async def test_returned_summary_counts_annotated_and_errors(self):
        report = _flagged_report()
        backend = FakeAuditBackend(fail_for={'20'})
        result = await apply_audit_annotations(backend, '/proj', report)
        assert result['annotated'] == 3
        assert result['errors'] == 1

    async def test_per_task_failure_does_not_abort_batch(self):
        """A failure on the FIRST flagged task must not prevent later ones
        from being processed."""
        report = _flagged_report()
        backend = FakeAuditBackend(fail_for={'10'})
        await apply_audit_annotations(backend, '/proj', report)
        annotated_ids = {c['task_id'] for c in backend.update_calls}
        assert annotated_ids == {'20', '30', '40'}


@pytest.mark.asyncio
class TestApplyAuditAnnotationsNeverReopens:
    """apply_audit_annotations never calls set_task_status — reopening a
    done task back to pending is a human decision (see design_decisions)."""

    async def test_no_set_task_status_call_is_made(self):
        report = _flagged_report()
        backend = FakeAuditBackend()
        await apply_audit_annotations(backend, '/proj', report)
        assert backend.status_calls == []


@pytest.mark.asyncio
class TestApplyAuditAnnotationsNeedsHumanReview:
    """needs_human_review lists every flagged task id, regardless of whether
    its annotation write succeeded — a human still needs to disposition it."""

    async def test_needs_human_review_lists_all_flagged_ids(self):
        report = _flagged_report()
        backend = FakeAuditBackend(fail_for={'20'})
        result = await apply_audit_annotations(backend, '/proj', report)
        assert set(result['needs_human_review']) == {'10', '20', '30', '40'}


# ===========================================================================
# _has_flagged_findings — pure helper backing the CLI's --fail-on-findings
# ===========================================================================

def _counts(**overrides: int) -> dict:
    """A verdict_counts dict, all-zero except for *overrides*."""
    counts: dict[str, int] = dict.fromkeys(
        ('commit_not_on_main', 'misattributed', 'reverted', 'deliverable_absent',
         'unverifiable', 'ok'), 0,
    )
    counts.update(overrides)
    return counts


class TestHasFlaggedFindings:
    """True iff verdict_counts shows any flagged verdict; ok/unverifiable
    counts never trigger it on their own."""

    def test_false_when_all_ok(self):
        report = {'verdict_counts': _counts(ok=5)}
        assert _has_flagged_findings(report) is False

    def test_false_when_only_unverifiable(self):
        report = {'verdict_counts': _counts(unverifiable=3, ok=2)}
        assert _has_flagged_findings(report) is False

    def test_true_when_misattributed_present(self):
        report = {'verdict_counts': _counts(misattributed=1, ok=4)}
        assert _has_flagged_findings(report) is True

    def test_true_when_reverted_present(self):
        report = {'verdict_counts': _counts(reverted=1)}
        assert _has_flagged_findings(report) is True

    def test_true_when_commit_not_on_main_present(self):
        report = {'verdict_counts': _counts(commit_not_on_main=1)}
        assert _has_flagged_findings(report) is True

    def test_true_when_deliverable_absent_present(self):
        report = {'verdict_counts': _counts(deliverable_absent=1)}
        assert _has_flagged_findings(report) is True

    def test_missing_verdict_counts_key_defaults_false(self):
        """A malformed/absent verdict_counts key is treated as 'nothing
        flagged' rather than raising — this is a defensive CLI-exit-code
        helper, not a data-integrity check."""
        assert _has_flagged_findings({}) is False


# ---------------------------------------------------------------------------
# TestRunTargetStorePreflight
# ---------------------------------------------------------------------------

class _RecordingBackendFactory:
    """Stand-in for SqliteTaskBackend that RECORDS every construction.

    Doubles as the "guard fired before the backend existed" probe: reaching
    ``get_tasks`` is precisely what auto-creates the empty tasks.db, so a
    refusal that happens after construction has already lost.
    """

    def __init__(self):
        self.constructions: list[object] = []

    def __call__(self, taskmaster_config=None, **kwargs):
        self.constructions.append(taskmaster_config)
        return _FakeRunBackend()


class _FakeRunBackend(FakeAuditBackend):
    """Extends FakeAuditBackend with the start/close/get_tasks surface
    ``_run()`` drives directly."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.started = False
        self.closed = False
        self.get_tasks_calls: list[str] = []

    async def start(self):
        self.started = True

    async def close(self):
        self.closed = True

    async def get_tasks(self, project_root):
        self.get_tasks_calls.append(project_root)
        return {'tasks': []}


class _FakeFusedMemoryConfigWithTaskmaster:
    """Fake FusedMemoryConfig() whose .taskmaster is configured (non-None),
    so ``_run()`` proceeds past its early-return guard.  ``_run()`` only ever
    checks ``config.taskmaster is None``, never inspects its fields."""

    def __init__(self, *args, **kwargs):
        self.taskmaster = object()


def _run_args(
    project_root: Path, *, apply: bool = False, fail_on_findings: bool = False,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        project='dark_factory',
        project_root=str(project_root),
        config=None,
        ref='main',
        apply=apply,
        fail_on_findings=fail_on_findings,
    )


@pytest.mark.asyncio
class TestRunTargetStorePreflight:
    """The target-store refusal (task 4319) — the first ``_run()`` tests here.

    ``SqliteTaskBackend.get_tasks`` auto-creates ``.taskmaster/tasks/tasks.db``
    and returns ``{"tasks": []}`` for ANY ``--project-root``, never raising.
    ``.taskmaster/`` is neither present in nor tracked by a task worktree, so
    without this guard a worktree path yields an empty task tree, a clean
    report and exit 0 — a false all-clear.

    ``_run()`` imports the backend and config FUNCTION-LOCALLY, so these
    monkeypatch the SOURCE module paths; patching an attribute on the script
    module would have no effect.
    """

    def _patch(self, monkeypatch) -> _RecordingBackendFactory:
        factory = _RecordingBackendFactory()
        monkeypatch.setattr(
            'fused_memory.config.schema.FusedMemoryConfig',
            _FakeFusedMemoryConfigWithTaskmaster,
        )
        monkeypatch.setattr(
            'fused_memory.backends.sqlite_task_backend.SqliteTaskBackend', factory,
        )
        return factory

    @pytest.mark.parametrize('apply', [False, True])
    async def test_refuses_a_missing_task_store(self, tmp_path, monkeypatch, apply):
        factory = self._patch(monkeypatch)

        with pytest.raises(TargetStoreUnpopulated):
            await _mod._run(_run_args(tmp_path, apply=apply))

        assert factory.constructions == []

    async def test_refusal_leaves_the_db_absent(self, tmp_path, monkeypatch):
        self._patch(monkeypatch)

        with pytest.raises(TargetStoreUnpopulated):
            await _mod._run(_run_args(tmp_path))

        assert not (tmp_path / '.taskmaster').exists()

    async def test_refuses_a_zero_byte_task_store(self, tmp_path, monkeypatch):
        """A zero-byte tasks.db is refused before any backend is built (task 5468).

        The predicate is pinned in test_target_store_preflight.py::TestTaskStoreArm.
        """
        make_zero_byte_task_store(tmp_path)
        factory = self._patch(monkeypatch)

        with pytest.raises(TargetStoreUnpopulated):
            await _mod._run(_run_args(tmp_path))

        assert factory.constructions == []

    @pytest.mark.parametrize('fail_on_findings', [False, True])
    async def test_refusal_is_not_one_of_the_fail_on_findings_exit_codes(
        self, tmp_path, monkeypatch, fail_on_findings,
    ):
        """A refusal is an exception, never 0 / 1 / 2.

        ``--fail-on-findings`` exists so a clean exit only ever means "nothing
        flagged". ``scripts/check_found_on_main_spurious_rate.py`` reuses this
        module's ``build_audit_report`` but not its exit-code ladder, and maps
        its own store refusal onto a reserved exit 3. The guard must not be
        confusable with "clean report" (0) or "findings present" (2) on THIS
        script's ladder.
        """
        self._patch(monkeypatch)

        with pytest.raises(TargetStoreUnpopulated):
            await _mod._run(
                _run_args(tmp_path, fail_on_findings=fail_on_findings),
            )

    async def test_proceeds_when_the_db_holds_tasks(self, tmp_path, monkeypatch):
        make_populated_task_store(tmp_path)
        factory = self._patch(monkeypatch)

        exit_code = await _mod._run(_run_args(tmp_path))

        assert exit_code == 0
        assert len(factory.constructions) == 1
