"""Tests for the reviewer-verdict misattribution guard (task 4980).

A reviewer verdict produced for ANOTHER task's change can land in this
task's ``reviews/<role>.json`` slot (cross-task verdict misattachment, as
seen on reify task 5784).  Every existing guard compares a reviewer NAME
against a role NAME, so none can see it.  The guard decides from content
alone: a verdict whose findings cite no file the change under review
touches cannot be about that change.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable

import pytest

from orchestrator.review_payload import Verdict, normalize_review
from orchestrator.reviewer_failure import ReviewerFailure, ReviewerFailureKind


def _attr():
    from orchestrator import review_attribution
    return review_attribution


_MODIFY = """\
diff --git a/src/mine.py b/src/mine.py
index 1111111..2222222 100644
--- a/src/mine.py
+++ b/src/mine.py
@@ -1,3 +1,4 @@
 a = 1
+b = 2
 c = 3
 d = 4
"""

_NEW_FILE = """\
diff --git a/src/new.py b/src/new.py
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/new.py
@@ -0,0 +1,2 @@
+x = 1
+y = 2
"""

_DELETE = """\
diff --git a/src/gone.py b/src/gone.py
deleted file mode 100644
index 4444444..0000000
--- a/src/gone.py
+++ /dev/null
@@ -1,2 +0,0 @@
-x = 1
-y = 2
"""

_RENAME_WITH_EDIT = """\
diff --git a/old.py b/new.py
similarity index 80%
rename from old.py
rename to new.py
index 5555555..6666666 100644
--- a/old.py
+++ b/new.py
@@ -1,2 +1,2 @@
-x = 1
+x = 2
 y = 2
"""

_PURE_RENAME = """\
diff --git a/old.py b/new.py
similarity index 100%
rename from old.py
rename to new.py
"""

_NO_PREFIX = """\
diff --git src/x.py src/x.py
index 7777777..8888888 100644
--- src/x.py
+++ src/x.py
@@ -1 +1 @@
-x = 1
+x = 2
"""


class TestChangedFilesFromDiff:
    """changed_files_from_diff(diff_text) — every path the change touches."""

    def test_empty_diff(self):
        """(a) an empty diff touches nothing."""
        assert _attr().changed_files_from_diff('') == frozenset()

    def test_modified_file(self):
        """(b) a modified file is changed."""
        assert _attr().changed_files_from_diff(_MODIFY) == {'src/mine.py'}

    def test_new_file(self):
        """(c) an added file is changed."""
        assert 'src/new.py' in _attr().changed_files_from_diff(_NEW_FILE)

    def test_deleted_file(self):
        """(d) a deleted file is changed, though it has no new side."""
        assert 'src/gone.py' in _attr().changed_files_from_diff(_DELETE)

    def test_rename_with_content_change(self):
        """(e) a rename with an edit changes both its old and new path."""
        changed = _attr().changed_files_from_diff(_RENAME_WITH_EDIT)
        assert {'old.py', 'new.py'} <= changed

    def test_pure_rename(self):
        """(f) a pure rename has no ``+++ b/`` line yet changes both paths."""
        changed = _attr().changed_files_from_diff(_PURE_RENAME)
        assert {'old.py', 'new.py'} <= changed

    def test_multi_file_diff(self):
        """(g) every file of a multi-file diff is present, as a frozenset."""
        changed = _attr().changed_files_from_diff(
            _MODIFY + _NEW_FILE + _DELETE + _PURE_RENAME,
        )
        assert isinstance(changed, frozenset)
        assert {
            'src/mine.py', 'src/new.py', 'src/gone.py', 'old.py', 'new.py',
        } <= changed

    def test_unprefixed_diff_yields_no_basis(self):
        """(h) a ``diff.noprefix`` diff yields NO basis rather than a wrong one."""
        assert _attr().changed_files_from_diff(_NO_PREFIX) == frozenset()


_ABSENT = object()

_FOREIGN = (
    'crates/reify-ast/src/scan.rs:12',
    'crates/reify-audit/src/lib.rs:99',
    'gui/src-tauri/src/engine.rs:40',
)
_FOREIGN_FILES = frozenset({
    'crates/reify-ast/src/scan.rs',
    'crates/reify-audit/src/lib.rs',
    'gui/src-tauri/src/engine.rs',
})
_MINE = frozenset({'src/mine.py'})


def _issue(location: object, *, severity: str = 'blocking') -> dict:
    """One issue; ``_ABSENT`` omits the ``location`` key entirely."""
    issue: dict = {
        'severity': severity,
        'category': 'bug',
        'description': 'd',
        'suggested_fix': 'f',
    }
    if location is not _ABSENT:
        issue['location'] = location
    return issue


def _review_of(issues: list[dict], verdict: str = 'ISSUES_FOUND'):
    return normalize_review({
        'reviewer': 'reviewer_comprehensive',
        'verdict': verdict,
        'issues': issues,
        'summary': 's',
    })


def _payload(*locations: object, verdict: str = 'ISSUES_FOUND'):
    return _review_of([_issue(loc) for loc in locations], verdict)


def _mixed(*pairs: tuple[object, str]):
    """A payload of one issue per ``(location, severity)`` pair."""
    return _review_of([_issue(loc, severity=severity) for loc, severity in pairs])


def _check(*locations: object, changed: Iterable[str] = _MINE, **kwargs):
    return _attr().check_review_attribution(_payload(*locations), changed, **kwargs)


class TestCheckReviewAttribution:
    """check_review_attribution(payload, changed_files, *, min_cited_files)."""

    def test_findings_on_the_change_are_attributed(self):
        """(a) POSITIVE CONTROL — every cited file is changed → not suspect."""
        check = _check('src/mine.py:1', 'src/mine.py:9', 'src/other.py:2',
                       changed={'src/mine.py', 'src/other.py'})
        assert check.suspect is False
        assert check.reason == ''

    def test_findings_on_no_changed_file_are_suspect(self):
        """(b) THE DEFECT — three foreign files, none changed → suspect."""
        check = _check(*_FOREIGN)
        assert check.suspect is True
        assert check.cited_files == _FOREIGN_FILES
        assert 'crates/reify-ast/src/scan.rs' in check.reason
        assert 'src/mine.py' in check.reason

    def test_no_changed_files_is_no_basis(self):
        """(c) NO BASIS — an empty changed set never convicts."""
        assert _check(*_FOREIGN, changed=frozenset()).suspect is False

    @pytest.mark.parametrize('locations', [
        (),
        ('', '   ', ':42'),
        (_ABSENT, _ABSENT),
        (None, 123),
    ], ids=['no-issues', 'blank-locations', 'no-location-key', 'non-str'])
    def test_nothing_cited_is_not_suspect(self, locations):
        """(d) NOTHING CITED — no usable location never convicts, never raises."""
        assert _check(*locations).suspect is False

    def test_pass_without_issues_is_not_suspect(self):
        """(d) a PASS payload carrying no issues cites nothing."""
        payload = _payload(verdict='PASS')
        check = _attr().check_review_attribution(payload, _MINE)
        assert check.suspect is False

    def test_one_foreign_file_is_below_threshold(self):
        """(e) BELOW THRESHOLD — one distinct foreign file → not suspect."""
        assert _check('crates/x/src/lib.rs:3').suspect is False

    def test_one_file_cited_thrice_is_still_one_file(self):
        """(e2) the threshold counts DISTINCT files, not issues."""
        check = _check('crates/x/src/lib.rs:3', 'crates/x/src/lib.rs:7',
                       'crates/x/src/lib.rs:9')
        assert check.suspect is False

    def test_any_overlap_is_not_suspect(self):
        """(f) PARTIAL OVERLAP — one of three cited files changed → not suspect."""
        assert _check(*_FOREIGN[:2], 'src/mine.py:5').suspect is False

    @pytest.mark.parametrize('mine', ['src/mine.py::helper', 'src/mine.py:12-20'])
    def test_symbol_and_range_locations_cite_their_file(self, mine):
        """(g) LOCATION FORMS — ``path::symbol`` and ``path:a-b`` cite ``path``."""
        assert _check(mine, 'crates/x/src/lib.rs:3').suspect is False

    def test_absolute_and_dot_prefixed_paths_match_by_suffix(self):
        """(h) SUFFIX NORMALIZATION — absolute and ``./`` paths still match."""
        assert _check('/tmp/wt/src/mine.py:3', './src/other.py:9').suspect is False

    def test_bare_basename_matches_a_changed_path(self):
        """(h2) a bare ``mine.py`` is a component-aligned suffix of ``src/mine.py``."""
        assert _check('mine.py:3', 'other.py:1').suspect is False

    def test_shared_basename_in_another_directory_is_not_a_match(self):
        """(i) NOT BASENAME MATCHING — same basename, different directory."""
        check = _check('crates/a/engine.rs:1', 'crates/b/lib.rs:2',
                       changed={'gui/src-tauri/src/engine.rs'})
        assert check.suspect is True

    def test_threshold_is_tunable(self):
        """(j) case (e) convicts once ``min_cited_files=1``."""
        assert _check('crates/x/src/lib.rs:3', min_cited_files=1).suspect is True

    def test_parenthetical_citation_matches_its_changed_file(self):
        """(l) ``path (symbol)`` cites ``path``, so a genuine review is not suspect."""
        assert _check('src/mine.py (helper)', _FOREIGN[0]).suspect is False

    def test_annotations_on_one_file_cite_one_file(self):
        """(m) three annotations of one path are ONE distinct cited file."""
        check = _check('src/x.py (alpha)', 'src/x.py (beta)', 'src/x.py (Gamma.delta)')
        assert check.cited_files == frozenset({'src/x.py'})
        assert check.suspect is False

    def test_suggestion_only_verdict_is_not_suspect(self):
        """(n) SUGGESTION-ONLY — a verdict that gates nothing is never discarded."""
        payload = _mixed(*((loc, 'suggestion') for loc in _FOREIGN))
        check = _attr().check_review_attribution(payload, _MINE)
        assert check.suspect is False
        assert check.reason == ''

    def test_one_blocking_issue_arms_the_guard_and_all_issues_are_cited(self):
        """(o) ONE BLOCKING — suspect, and cited files are counted over ALL issues."""
        payload = _mixed(
            (_FOREIGN[0], 'blocking'),
            (_FOREIGN[1], 'suggestion'),
            (_FOREIGN[2], 'suggestion'),
        )
        check = _attr().check_review_attribution(payload, _MINE)
        assert check.suspect is True
        assert check.cited_files == _FOREIGN_FILES

    def test_archived_2358_shape_is_attributed(self):
        """(p) THE ARCHIVED 2358 SHAPE — annotated citations of the changed file."""
        flake = 'orchestrator/src/orchestrator/chronic_flake.py'
        payload = _mixed(
            (f'{flake} (_has_open_dedup_match)', 'blocking'),
            (f'{flake} (FilingLedger.should_file)', 'suggestion'),
            (f'{flake} (compute_chronic_flakes / read_flaky_ledger)', 'suggestion'),
        )
        check = _attr().check_review_attribution(payload, {flake})
        assert check.suspect is False

    def test_a_listed_citation_cites_its_first_file(self):
        """(q) ``a, b`` cites ``a``, so a separator never hides a changed file."""
        assert _check('src/mine.py, gui/x.rs', 'src/mine.py; y', _FOREIGN[0]).suspect is False

    @pytest.mark.parametrize(
        'field_name', ['suspect', 'cited_files', 'changed_files', 'reason'],
    )
    def test_check_is_frozen_with_frozenset_fields(self, field_name):
        """(k) the result is immutable and its file sets are frozensets."""
        check = _check(*_FOREIGN)
        assert isinstance(check.cited_files, frozenset)
        assert isinstance(check.changed_files, frozenset)
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(check, field_name, None)


def _discarded(payload) -> dict:
    check = _attr().check_review_attribution(payload, _MINE)
    assert check.suspect
    return _attr().misattributed_review('reviewer_comprehensive', payload, check)


def _described(location: str, description: str, severity: str = 'blocking') -> dict:
    return {**_issue(location, severity=severity), 'description': description}


class TestMisattributedReview:
    """misattributed_review(role_name, payload, check) — the ERROR review substituted."""

    def test_is_a_typed_error_review_carrying_the_evidence(self):
        payload = _payload(*_FOREIGN)
        check = _attr().check_review_attribution(payload, _MINE)
        review = _attr().misattributed_review('reviewer_comprehensive', payload, check)
        assert review['verdict'] == 'ERROR'
        assert review['issues'] == []
        assert review['reviewer'] == 'reviewer_comprehensive'
        assert review['summary']
        failure = ReviewerFailure.from_review(review)
        assert failure.kind is ReviewerFailureKind.MISATTRIBUTED
        assert failure.detail.startswith(check.reason)

    def test_is_a_well_formed_review_the_aggregator_accepts(self):
        review = _discarded(_payload(*_FOREIGN))
        assert normalize_review(review).verdict is Verdict.ERROR

    def test_detail_excerpts_every_discarded_blocking_finding(self):
        """The block's escalation shows what the reviewer said, so a steward can overrule it."""
        payload = _review_of([
            _described(_FOREIGN[0], 'unbounded\nretry loop'),
            _described(_FOREIGN[1], 'missing lock'),
            _described(_FOREIGN[2], 'a style nit', severity='suggestion'),
        ])
        detail = ReviewerFailure.from_review(_discarded(payload)).detail
        assert 'discarded 2 blocking finding(s)' in detail
        assert f'{_FOREIGN[0]}: unbounded retry loop' in detail
        assert f'{_FOREIGN[1]}: missing lock' in detail
        assert 'a style nit' not in detail
        assert '\n' not in detail

    def test_detail_bounds_each_excerpt_and_the_finding_count(self):
        payload = _review_of(
            [_described(_FOREIGN[0], 'x' * 1000)]
            + [_described(_FOREIGN[1], f'finding {n}') for n in range(6)],
        )
        detail = ReviewerFailure.from_review(_discarded(payload)).detail
        assert 'x' * 199 + '…' in detail
        assert 'x' * 200 not in detail
        assert 'finding 3' in detail
        assert 'finding 4' not in detail
        assert '(+2 more)' in detail
