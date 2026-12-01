"""The executor's scripted adjudicator for the auto-consolidation tests (task 10607).

Not collected (no ``test_`` prefix); imported as
``from _auto_consolidation_wiring import ...``. It sits apart from
``_auto_consolidation_fakes`` so that module stays loadable by file path alone
(``scripts/tests/test_migrate_open_consolidation_gates.py`` does so), without
its sibling ``_adjudicator_doubles`` on the path.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from _adjudicator_doubles import (
    RESOLVED_MODEL,
    Answer,
    EvalAnswerKey,
    ScriptedResponses,
    UnidentifiedCase,
    verdict_reply,
)

from fused_memory.config.schema import ConsolidationAutoConfig
from fused_memory.llm.openai_responses import ResponsesReply
from fused_memory.reconciliation.consolidation_adjudicator import (
    INPUT_TEMPLATE,
    AdjudicatorSettings,
    Decision,
    adjudicator_identity,
)
from fused_memory.reconciliation.consolidation_adjudicator_calibration import (
    BOUNDS,
    EVAL_SET_PATH,
    BoundFigure,
    CalibrationRecord,
    CalibrationState,
    RunFigures,
    evaluate,
)
from fused_memory.reconciliation.consolidation_auto_adjudication import AdjudicatorWiring
from fused_memory.reconciliation.recon_ledger import ReconLedgerStore


def settings_for(config: ConsolidationAutoConfig) -> AdjudicatorSettings:
    """The adjudicator settings *config*'s K7 leaves name, at the SDK's default endpoint."""
    return AdjudicatorSettings(
        model=config.adjudicator_model,
        reasoning_effort=config.adjudicator_reasoning_effort,
        endpoint_host=None,
        timeout_seconds=config.adjudicator_timeout_seconds,
        field_chars=config.adjudicator_field_chars,
        member_max=config.adjudicator_member_max,
        member_min=config.member_min,
    )


def shown_member_ids(request: Mapping[str, Any]) -> list[str]:
    """The ids of the members a rendered request shows, in its order (excluded ones are not)."""
    header = INPUT_TEMPLATE.member_header.format(id='')
    return [
        line.removeprefix(header)
        for line in request['user_content'].splitlines()
        if line.startswith(header)
    ]


def keep_shown_reply(request: Mapping[str, Any]) -> ResponsesReply:
    """A ``proceed`` keeping every member the request shows."""
    return verdict_reply(Decision.proceed, shown_member_ids(request))


def answer_eval_cases(key: EvalAnswerKey) -> Callable[[Mapping[str, Any]], ResponsesReply | BaseException]:
    """Calibration requests through *key*; any other request through :func:`keep_shown_reply`."""

    def answer(request: Mapping[str, Any]) -> ResponsesReply | BaseException:
        try:
            return key(request)
        except UnidentifiedCase:
            return keep_shown_reply(request)

    return answer


def scripted_wiring(
    answer: Answer | None = None,
    *,
    config: ConsolidationAutoConfig,
    eval_set_path: Path = EVAL_SET_PATH,
) -> AdjudicatorWiring:
    """The executor's adjudicator over a :class:`ScriptedResponses` answering from *answer*.

    By default every call proceeds keeping every shown member. Transport
    retries do not wait.
    """
    return AdjudicatorWiring(
        settings=settings_for(config),
        model_call=ScriptedResponses(answer if answer is not None else keep_shown_reply),
        eval_set_path=eval_set_path,
        calibration_retry_delay_s=0,
    )


def requests_of(wiring: AdjudicatorWiring) -> list[dict[str, Any]]:
    """Every request a :func:`scripted_wiring` has answered."""
    assert isinstance(wiring.model_call, ScriptedResponses), 'not a scripted wiring'
    return wiring.model_call.requests


async def seed_passed_calibration(
    ledger: ReconLedgerStore,
    settings: AdjudicatorSettings,
    *,
    now: datetime,
    resolved_models: Sequence[str] = (RESOLVED_MODEL,),
) -> CalibrationRecord:
    """Write the ``pass`` calibration row of *settings*' identity, every bound held at its limit."""
    figures = RunFigures(tuple(
        BoundFigure(name=bound.name, numerator=bound.numerator, denominator=bound.denominator, holds=True)
        for bound in BOUNDS
    ))
    assert evaluate(figures) == ()
    record = CalibrationRecord(
        identity=adjudicator_identity(settings),
        state=CalibrationState.PASS,
        attempt=1,
        started_at=now,
        model=settings.model,
        endpoint_host=settings.endpoint_host,
        figures=figures,
        resolved_models=tuple(resolved_models),
    )
    await ledger.upsert(record.to_ledger_record(now=now))
    return record
