"""What a repeated verify failure proves.

Two guards in ``workflow.py`` act on a run of identical verify failures: the
debugfix loop's ``max_failure_signature_repeat`` cap and the infra-retry
window's ``verify_infra_retry_max_signature_repeat`` falsification (task 3678).
Both key on :func:`failure_signature`.
"""

from __future__ import annotations

from collections.abc import Sequence

from shared.task_metadata import RetryLedger

from orchestrator.verify import VerifyResult
from orchestrator.verify_categories import INDETERMINATE_VERDICT_CATEGORIES
from orchestrator.verify_classify import classify_failure
from orchestrator.verify_cmd import ToolKind

FailureSignature = tuple[str, str]


def failure_signature(result: VerifyResult) -> FailureSignature:
    """The ``(category, normalised cause_hint)`` pair a repeat is judged on."""
    return (result.category or '', RetryLedger.normalize_cause_hint(result.cause_hint))


def hint_reports_its_own_label(result: VerifyResult) -> bool:
    """Does the cause hint, read alone, classify as the result's own category?

    True for the host's own report of the labelled condition, such as a
    slot-acquire timeout line or an ENOSPC error, which a persistent condition
    repeats verbatim on every attempt.
    """
    hint = result.cause_hint or ''
    if not hint.strip():
        return False
    return classify_failure(ToolKind.OPAQUE, rc=1, output=hint, timed_out=False) == result.category


def repeat_falsifies_transient_label(
    signatures: Sequence[FailureSignature], result: VerifyResult, repeat: int,
) -> bool:
    """Do the last *repeat* attempts falsify *result*'s infra-transient label?

    *signatures* is the run of consecutive attempts' signatures, *result*'s
    last. A branch-deterministic failure repeats identically, so an identical
    run falsifies the label. Two kinds of label survive any run: a
    verdict-indeterminate one, which is structural evidence
    (``verify_categories.py::CategoryPolicy``), and one whose hint is the
    host's report of the labelled condition (:func:`hint_reports_its_own_label`).
    """
    latest = failure_signature(result)
    if len(signatures) < repeat or any(s != latest for s in signatures[-repeat:]):
        return False
    if (result.category or '') in INDETERMINATE_VERDICT_CATEGORIES:
        return False
    return not hint_reports_its_own_label(result)
