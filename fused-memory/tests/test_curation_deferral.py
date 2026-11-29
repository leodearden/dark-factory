"""The deferral vocabulary and policy for a submission the curator could not judge."""

from datetime import UTC, datetime, timedelta, timezone

import pytest
from shared.cli_invoke import AllAccountsCappedException
from shared.invocation_outcome import scrub_credentials
from shared.usage_gate import PoolFrozen

from fused_memory.config.schema import CuratorConfig
from fused_memory.middleware.curation_deferral import (
    DEDUPE_SKIPPED_KEY,
    POOL_UNAVAILABLE_ERRORS,
    BacklogKind,
    CurationRetryPolicy,
    DeferReason,
    backlog_remediation,
    backlog_severity,
    dedupe_skipped_marker,
    masked_prefix,
    pool_defer_reason,
    scrub_defer_error,
)

NOW = datetime(2026, 10, 18, 12, 0, 0, tzinfo=UTC)


def _policy(base: float = 60.0, max_backoff: float = 1800.0) -> CurationRetryPolicy:
    return CurationRetryPolicy(backoff_base_seconds=base, backoff_max_seconds=max_backoff)


class TestCurationRetryPolicy:
    def test_first_retry_waits_the_base(self):
        assert _policy().next_attempt_at(attempts=1, now=NOW) == NOW + timedelta(seconds=60)

    def test_retries_double_up_to_the_max(self):
        policy = _policy(base=60.0, max_backoff=300.0)

        delays = [
            (policy.next_attempt_at(attempts=n, now=NOW) - NOW).total_seconds()
            for n in range(1, 8)
        ]

        assert delays == [60.0, 120.0, 240.0, 300.0, 300.0, 300.0, 300.0]

    def test_a_huge_attempt_count_waits_the_max(self):
        policy = _policy(base=60.0, max_backoff=300.0)

        assert policy.next_attempt_at(attempts=5000, now=NOW) == NOW + timedelta(seconds=300)

    def test_retries_continue_at_the_max_however_long_the_deferral(self):
        policy = _policy(base=60.0, max_backoff=1800.0)
        days_later = NOW + timedelta(days=3)

        assert policy.next_attempt_at(attempts=200, now=days_later) == (
            days_later + timedelta(seconds=1800)
        )

    def test_attempts_counts_the_deferral_being_recorded(self):
        with pytest.raises(ValueError, match='attempts'):
            _policy().next_attempt_at(attempts=0, now=NOW)

    def test_naive_datetimes_are_rejected(self):
        with pytest.raises(ValueError, match='timezone'):
            _policy().next_attempt_at(attempts=1, now=datetime(2026, 10, 18, 12, 0, 0))

    @pytest.mark.parametrize(
        ('base', 'max_backoff', 'named'),
        [
            (0.0, 1800.0, ('0.0',)),
            (60.0, -1.0, ('-1.0',)),
            (float('nan'), 1800.0, ('nan',)),
            (120.0, 90.0, ('120.0', '90.0')),
        ],
        ids=['zero-base', 'negative-max', 'nan-base', 'max-below-base'],
    )
    def test_non_positive_or_inverted_bounds_are_rejected(self, base, max_backoff, named):
        with pytest.raises(ValueError) as excinfo:
            _policy(base=base, max_backoff=max_backoff)

        for value in named:
            assert value in str(excinfo.value)

    def test_from_config_reads_the_curator_knobs(self):
        curator = CuratorConfig(deferral_backoff_base_seconds=7.0, deferral_backoff_max_seconds=70.0)

        assert CurationRetryPolicy.from_config(curator) == _policy(base=7.0, max_backoff=70.0)


def _frozen(*, capped=(), auth_failed=(), scope=None) -> PoolFrozen:
    return PoolFrozen(
        account_count=max(len(capped) + len(auth_failed), 1),
        capped_account_names=tuple(capped),
        auth_failed_account_names=tuple(auth_failed),
        scope=scope,
    )


class TestPoolDeferReason:
    def test_pool_unavailable_errors_are_the_real_classes(self):
        assert set(POOL_UNAVAILABLE_ERRORS) == {AllAccountsCappedException, PoolFrozen}

    def test_all_accounts_capped_exception_is_capped(self):
        exc = AllAccountsCappedException(retries=4, elapsed_secs=121.0, label='curator')

        assert pool_defer_reason(exc) is DeferReason.ALL_ACCOUNTS_CAPPED

    def test_frozen_pool_with_a_capped_account_is_capped(self):
        exc = _frozen(capped=('max-a',), auth_failed=('max-b',))

        assert pool_defer_reason(exc) is DeferReason.ALL_ACCOUNTS_CAPPED

    def test_frozen_pool_of_only_auth_failed_accounts(self):
        exc = _frozen(auth_failed=('max-a', 'max-b'))

        assert pool_defer_reason(exc) is DeferReason.ACCOUNTS_AUTH_FAILED

    def test_scope_exhausted_freeze_is_capped(self):
        exc = _frozen(auth_failed=('max-a',), scope='sonnet')

        assert pool_defer_reason(exc) is DeferReason.ALL_ACCOUNTS_CAPPED

    def test_reason_values_are_the_wire_strings(self):
        assert [reason.value for reason in DeferReason] == [
            'all-accounts-capped',
            'accounts-auth-failed',
            'llm-failed',
            'corpus-failed',
            'zero-output-breaker-open',
            'curator-raised',
        ]


_NOTHING_CURATED_SEVERITY = {
    DeferReason.ALL_ACCOUNTS_CAPPED: 'info',
    DeferReason.ACCOUNTS_AUTH_FAILED: 'blocking',
    DeferReason.LLM_FAILED: 'blocking',
    DeferReason.CORPUS_FAILED: 'blocking',
    DeferReason.ZERO_OUTPUT_BREAKER_OPEN: 'info',
    DeferReason.CURATOR_RAISED: 'blocking',
}


class TestBacklogSeverity:
    @pytest.mark.parametrize(
        ('reason', 'severity'),
        list(_NOTHING_CURATED_SEVERITY.items()),
        ids=[
            'capped-heals-at-reset',
            'auth-failed-never-self-heals',
            'llm-outage-not-known-to-heal',
            'corpus-outage-not-known-to-heal',
            'breaker-closes-after-cooldown',
            'curator-raised-is-a-defect',
        ],
    )
    def test_a_backlog_nothing_curated_beside_keeps_its_reasons_severity(self, reason, severity):
        assert backlog_severity(reason, BacklogKind.NOTHING_CURATED) == severity

    def test_the_table_covers_every_reason(self):
        assert set(_NOTHING_CURATED_SEVERITY) == set(DeferReason)

    @pytest.mark.parametrize('reason', list(DeferReason))
    def test_a_backlog_failing_while_others_curated_is_info_for_every_reason(self, reason):
        assert backlog_severity(reason, BacklogKind.OTHERS_CURATED) == 'info'


class TestBacklogKind:
    def test_kind_values_are_the_wire_strings(self):
        assert [kind.value for kind in BacklogKind] == ['nothing-curated', 'others-curated']


_OTHERS_CURATED_OFFERS_CANCEL = {
    DeferReason.ALL_ACCOUNTS_CAPPED: False,
    DeferReason.ACCOUNTS_AUTH_FAILED: False,
    DeferReason.LLM_FAILED: True,
    DeferReason.CORPUS_FAILED: True,
    DeferReason.ZERO_OUTPUT_BREAKER_OPEN: False,
    DeferReason.CURATOR_RAISED: True,
}
_DEFERRALS_CARRYING_AN_ERROR = set(DeferReason) - {DeferReason.ZERO_OUTPUT_BREAKER_OPEN}


class TestBacklogRemediation:
    @pytest.mark.parametrize('kind', list(BacklogKind))
    @pytest.mark.parametrize('reason', list(DeferReason))
    def test_every_reason_and_kind_has_a_remediation(self, reason, kind):
        remediation = backlog_remediation(reason, kind)

        assert isinstance(remediation, str)
        assert remediation

    @pytest.mark.parametrize(
        'reason', [reason for reason in DeferReason if reason in _DEFERRALS_CARRYING_AN_ERROR],
    )
    def test_others_curated_points_at_last_error_where_the_deferral_carries_one(self, reason):
        assert 'last_error' in backlog_remediation(reason, BacklogKind.OTHERS_CURATED)

    @pytest.mark.parametrize(
        ('reason', 'offers_cancel'),
        list(_OTHERS_CURATED_OFFERS_CANCEL.items()),
        ids=[
            'capped-is-pool-wide',
            'auth-failed-is-pool-wide',
            'llm-failure-can-be-the-submissions',
            'corpus-failure-can-be-the-submissions',
            'breaker-is-curator-wide',
            'curator-raised-can-be-the-submissions',
        ],
    )
    def test_others_curated_offers_cancel_ticket_only_where_the_failure_can_be_the_submissions(
        self, reason, offers_cancel,
    ):
        remediation = backlog_remediation(reason, BacklogKind.OTHERS_CURATED)

        assert ('cancel_ticket' in remediation) is offers_cancel

    def test_the_cancel_table_covers_every_reason(self):
        assert set(_OTHERS_CURATED_OFFERS_CANCEL) == set(DeferReason)

    def test_corpus_failed_points_at_last_error(self):
        remediation = backlog_remediation(DeferReason.CORPUS_FAILED, BacklogKind.NOTHING_CURATED)

        assert 'last_error' in remediation


_QUERY_URL_ERROR = (
    'HTTPStatusError: Client error for url '
    'https://api.example.invalid/v1/embeddings?api-key=SECRET123&x=1'
)
_KEY_ERROR = 'AuthenticationError: key sk-ant-api03-abcdefghijklmnop was rejected'


class TestMaskedPrefix:
    def test_a_key_the_cut_would_slice_is_masked_before_it(self):
        straddling = 'x' * 10 + ' sk-ant-api03-SECRETSECRETSECRET'

        assert masked_prefix(straddling, 20) == ('x' * 10 + ' [REDACTED]')[:20]

    def test_text_without_credentials_is_only_cut(self):
        assert masked_prefix('RuntimeError: boom', 7) == 'Runtime'


class TestScrubDeferError:
    def test_none_stays_none(self):
        assert scrub_defer_error(None) is None

    @pytest.mark.parametrize('text', ['', '   ', '\n \t\n'])
    def test_text_with_no_content_is_none(self, text):
        assert scrub_defer_error(text) is None

    def test_keeps_only_the_first_non_empty_line_whitespace_collapsed(self):
        text = '\n  \nRuntimeError:   boom\tnow  \n  Traceback (most recent call last):\n'

        assert scrub_defer_error(text) == 'RuntimeError: boom now'

    def test_a_url_query_string_is_stripped_but_the_url_kept(self):
        scrubbed = scrub_defer_error(_QUERY_URL_ERROR)

        assert scrubbed is not None
        assert 'SECRET123' not in scrubbed
        assert 'x=1' not in scrubbed
        assert scrubbed == (
            'HTTPStatusError: Client error for url '
            'https://api.example.invalid/v1/embeddings?<redacted>'
        )

    def test_a_url_fragment_goes_with_its_query(self):
        scrubbed = scrub_defer_error('Error at http://host.invalid/p?token=abc#frag next')

        assert scrubbed == 'Error at http://host.invalid/p?<redacted> next'

    def test_a_credential_is_masked_as_scrub_credentials_masks_it(self):
        scrubbed = scrub_defer_error(_KEY_ERROR)

        assert scrubbed == scrub_credentials(_KEY_ERROR)
        assert scrubbed is not None
        assert 'sk-ant-api03' not in scrubbed

    def test_a_long_line_is_cut_to_the_bound(self):
        scrubbed = scrub_defer_error('y' * 2000)

        assert scrubbed == 'y' * 500

    def test_the_scrub_runs_before_the_cut(self):
        straddling_key = 'x' * 490 + ' sk-ant-api03-abcdefghijklmnop'
        straddling_query = 'x' * 470 + ' https://h.invalid/p?api-key=SECRET123'

        for text in (straddling_key, straddling_query):
            scrubbed = scrub_defer_error(text)

            assert scrubbed is not None
            assert len(scrubbed) == 500
            assert 'sk-ant' not in scrubbed
            assert 'SECRET' not in scrubbed

    @pytest.mark.parametrize(
        'text',
        [
            _QUERY_URL_ERROR,
            _KEY_ERROR,
            'y' * 2000,
            'RuntimeError: boom\nsecond line',
            'x' * 490 + ' sk-ant-api03-abcdefghijklmnop',
        ],
    )
    def test_scrubbing_is_idempotent(self, text):
        once = scrub_defer_error(text)

        assert scrub_defer_error(once) == once


class TestDedupeSkippedMarker:
    def test_marker_shape_and_utc_at(self):
        at = datetime(2026, 10, 18, 14, 30, 0, tzinfo=timezone(timedelta(hours=2)))

        marker = dedupe_skipped_marker('create: llm-failed: TimeoutError', at=at)

        assert marker == {
            DEDUPE_SKIPPED_KEY: {
                'reason': 'create: llm-failed: TimeoutError',
                'at': '2026-10-18T12:30:00+00:00',
            },
        }
        assert DEDUPE_SKIPPED_KEY == 'dedupe_skipped'

    def test_reason_truncated_to_500(self):
        marker = dedupe_skipped_marker('x' * 501, at=NOW)

        assert marker[DEDUPE_SKIPPED_KEY]['reason'] == 'x' * 500

    def test_naive_at_rejected(self):
        with pytest.raises(ValueError, match='timezone'):
            dedupe_skipped_marker('r', at=datetime(2026, 10, 18, 12, 0, 0))
