"""What a repeated verify failure proves (``orchestrator.verify_repeat_guard``).

The ``(category, normalised cause_hint)`` signature both verify-repeat guards
key on, and when a run of identical signatures falsifies a classified
infra-transient label.
"""

from __future__ import annotations

import pytest
from _verify_infra_retry_helpers import HOST_REPORT_HINTS
from shared.task_metadata import RetryLedger

from orchestrator.verify import VerifyResult
from orchestrator.verify_categories import FailureCategory
from orchestrator.verify_repeat_guard import (
    failure_signature,
    hint_reports_its_own_label,
    repeat_falsifies_transient_label,
)

LINT_HINT = 'error: unused variable: `x` (-D warnings)'
DISK_FULL_HINT = next(h for c, h in HOST_REPORT_HINTS if c == FailureCategory.DISK_FULL)


def _failed(category: str, cause_hint: str) -> VerifyResult:
    return VerifyResult(
        passed=False, test_output='', lint_output='', type_output='',
        summary='s', category=category, cause_hint=cause_hint,
    )


class TestFailureSignature:

    def test_signature_is_category_and_normalised_hint(self):
        hint = 'FAILED tests/test_x.py:12'
        assert failure_signature(_failed('test_failure', hint)) == (
            'test_failure', RetryLedger.normalize_cause_hint(hint),
        )

    @pytest.mark.parametrize(
        ('hint_a', 'hint_b'),
        [
            ('FAILED tests/test_x.py:12 boom', 'FAILED tests/test_x.py:99 boom'),
            ('\x1b[31mFAILED\x1b[0m boom', 'FAILED boom'),
            ('FAILED   boom\n', 'FAILED boom'),
        ],
        ids=['file-line-tail', 'ansi', 'whitespace'],
    )
    def test_superficial_hint_variation_yields_equal_signatures(self, hint_a, hint_b):
        assert failure_signature(_failed('test_failure', hint_a)) == failure_signature(
            _failed('test_failure', hint_b),
        )

    def test_empty_category_and_hint_yield_empty_signature(self):
        assert failure_signature(_failed('', '')) == ('', '')

    def test_enum_member_and_plain_string_category_are_equal(self):
        assert failure_signature(
            _failed(FailureCategory.SEMAPHORE_TIMEOUT, 'stall'),
        ) == failure_signature(_failed('semaphore_timeout', 'stall'))


class TestHintReportsItsOwnLabel:

    @pytest.mark.parametrize(('category', 'hint'), HOST_REPORT_HINTS)
    def test_a_host_report_carries_its_own_label(self, category, hint):
        assert hint_reports_its_own_label(_failed(category, hint))

    def test_plain_string_category_matches_like_the_enum_member(self):
        assert hint_reports_its_own_label(_failed('disk_full', DISK_FULL_HINT))

    def test_a_branch_diagnostic_does_not_carry_an_infra_label(self):
        assert not hint_reports_its_own_label(_failed('semaphore_timeout', LINT_HINT))

    def test_a_host_report_of_another_condition_does_not_carry_this_label(self):
        assert not hint_reports_its_own_label(_failed('semaphore_timeout', DISK_FULL_HINT))

    @pytest.mark.parametrize('hint', ['', '   '])
    def test_an_empty_hint_carries_no_label(self, hint):
        assert not hint_reports_its_own_label(_failed('semaphore_timeout', hint))


def _run(*results: VerifyResult) -> list[tuple[str, str]]:
    return [failure_signature(r) for r in results]


class TestRepeatFalsifiesTransientLabel:

    def test_identical_branch_diagnostics_falsify(self):
        latest = _failed('semaphore_timeout', LINT_HINT)
        assert repeat_falsifies_transient_label(_run(latest, latest), latest, repeat=2)

    def test_a_run_shorter_than_repeat_does_not_falsify(self):
        latest = _failed('semaphore_timeout', LINT_HINT)
        assert not repeat_falsifies_transient_label(_run(latest), latest, repeat=2)

    def test_only_the_trailing_repeat_signatures_count(self):
        earlier = _failed('semaphore_timeout', 'stall #0')
        latest = _failed('semaphore_timeout', LINT_HINT)
        assert repeat_falsifies_transient_label(
            _run(earlier, latest, latest), latest, repeat=2,
        )

    def test_a_differing_previous_attempt_does_not_falsify(self):
        previous = _failed('semaphore_timeout', 'stall #0')
        latest = _failed('semaphore_timeout', LINT_HINT)
        assert not repeat_falsifies_transient_label(
            _run(latest, previous, latest), latest, repeat=2,
        )

    def test_a_verdict_indeterminate_label_is_never_falsified(self):
        latest = _failed(FailureCategory.INFRA_KILL, '')
        assert not repeat_falsifies_transient_label(_run(latest, latest), latest, repeat=2)

    @pytest.mark.parametrize(('category', 'hint'), HOST_REPORT_HINTS)
    def test_a_repeated_host_report_is_never_falsified(self, category, hint):
        latest = _failed(category, hint)
        assert not repeat_falsifies_transient_label(
            _run(latest, latest, latest), latest, repeat=2,
        )
