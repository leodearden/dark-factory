"""Test helpers shared by the TaskCurator test modules and the tests that inject a curator.

A plain module rather than conftest.py, for the reason ``_fm_helpers.py`` gives.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn
from unittest.mock import AsyncMock, MagicMock

import pytest
from _fm_helpers import make_insufficient_quota_error
from qdrant_client import AsyncQdrantClient
from shared.cli_invoke import AgentResult

from fused_memory.backends.task_backend_protocol import TaskBackendProtocol
from fused_memory.backends.task_backend_types import MetadataLookupResult
from fused_memory.config.schema import CuratorConfig, FusedMemoryConfig
from fused_memory.middleware import curator_types
from fused_memory.middleware.curator_types import (
    EMBEDDING_INPUT_CLIPPED_EVENT,
    CandidateTask,
    CuratorDecision,
    PoolEntry,
    PoolWithheld,
    PreparedCandidate,
    empty_pool_sizes,
    is_combine_eligible_status,
)
from fused_memory.middleware.task_curator import CorpusEmbedder, TaskCurator
from fused_memory.middleware.task_interceptor import TaskInterceptor


def capture_embedding_cuts(caplog: pytest.LogCaptureFixture) -> None:
    """Make *caplog* capture the curator_types INFO line clip_for_embedding emits per cut input."""
    caplog.set_level(logging.INFO, logger=curator_types.logger.name)


def embedding_cuts(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """Every captured embedding-input cut fact, in emission order."""
    return [
        record
        for record in caplog.records
        if record.name == curator_types.logger.name
        and record.getMessage().startswith(EMBEDDING_INPUT_CLIPPED_EVENT)
    ]


def embedding_cut_subjects(caplog: pytest.LogCaptureFixture) -> list[str | None]:
    """The subject each captured embedding-input cut fact names, in emission order."""
    return [record.__dict__['subject'] for record in embedding_cuts(caplog)]


def make_config() -> FusedMemoryConfig:
    cfg = FusedMemoryConfig()
    cfg.curator = CuratorConfig()
    return cfg


def agent_result(structured: dict | None = None, output: str = '') -> AgentResult:
    """A successful LLM call whose structured verdict is *structured*."""
    return AgentResult(
        success=True,
        output=output,
        structured_output=structured,
        cost_usd=0.01,
    )


def pool_with_ids(*pairs: tuple[str, str]) -> list[PoolEntry]:
    """Build a pool with the given (task_id, status) pairs."""
    return [
        PoolEntry(
            task_id=tid,
            title='t',
            description='',
            details='',
            files_to_modify=[],
            module_keys=[],
            status=status,
            priority='medium',
            source='module',
            combine_eligible=is_combine_eligible_status(status),
        )
        for tid, status in pairs
    ]


def prepared(
    title: str,
    pool: Iterable[PoolEntry] = (),
    corpus_error: str | None = None,
    *,
    candidate: CandidateTask | None = None,
    withheld: PoolWithheld | None = None,
) -> PreparedCandidate:
    """A prepared bundle for *title* over *pool*; *corpus_error* marks a failed assembly.

    *candidate* replaces the title-only candidate when a test needs every
    field, and *withheld* is the census of what the caps kept out of *pool*.
    """
    entries = list(pool)
    return PreparedCandidate(
        candidate=candidate if candidate is not None else CandidateTask(title=title),
        pool=entries,
        pool_sizes={**empty_pool_sizes(), 'module': len(entries)},
        prompt_tokens=0,
        withheld=withheld,
        corpus_error=corpus_error,
    )


def batch_create_result(n: int) -> AgentResult:
    """A successful batch verdict that creates each of *n* candidates."""
    return agent_result({
        'decisions': [
            {'candidate_index': i, 'action': 'create', 'justification': f'c{i}'}
            for i in range(n)
        ],
    })


_BATCH_CANDIDATE_HEADING = '# Candidate batch_index='


def candidates_in(prompt: str) -> int:
    """How many candidates a batch *prompt* carries; 0 for a single-candidate prompt."""
    return prompt.count(_BATCH_CANDIDATE_HEADING)


def candidate_titles(prompt: str) -> list[str]:
    """The titles of the candidates a curator *prompt* asks about, in prompt order.

    Reads the line after each candidate heading, at either spec.
    """
    lines = prompt.splitlines()
    return [
        following.removeprefix('  title: ')
        for heading, following in zip(lines, lines[1:], strict=False)
        if heading.startswith('# Candidate ')
    ]


_POOL_ENTRY_HEADER = re.compile(r'^\[Task (?P<task_id>\S+)\] status=\S+ priority=\S+ source=(?P<stream>\S+) ')


def pooled_task_ids(prompt: str) -> dict[str, str]:
    """Each task id a curator *prompt* pools, mapped to the stream that pooled it.

    Reads the header line ``curator_types.PoolEntry.render`` writes for each pool entry.
    """
    return {
        found['task_id']: found['stream']
        for found in map(_POOL_ENTRY_HEADER.match, prompt.splitlines())
        if found is not None
    }


InvokeArm = AgentResult | BaseException | Callable[[dict[str, Any]], AgentResult]


def tripwire(reason: str) -> Callable[..., NoReturn]:
    """An invoke arm, or a side effect, that fails the test outright when reached.

    The pipeline decides every ``Exception`` its invoker raises, so an
    ``AssertionError`` there becomes a deferral the test may never notice.
    ``pytest.fail`` raises a ``BaseException``, which no ``except Exception``
    arm absorbs.
    """
    def fail(*_args: Any, **_kwargs: Any) -> NoReturn:
        pytest.fail(reason)

    return fail


def _answer(arm: InvokeArm, kwargs: dict[str, Any]) -> AgentResult:
    if isinstance(arm, BaseException):
        raise arm
    if isinstance(arm, AgentResult):
        return arm
    return arm(kwargs)


def invoke_by_role(*, single: InvokeArm, batch: InvokeArm) -> AsyncMock:
    """An ``invoke_with_cap_retry`` stand-in that answers each curator call by its ledger role.

    A ``'task_curator'`` call is answered by *single* and a
    ``'task_curator_batch'`` call by *batch*. An arm is returned when it is an
    ``AgentResult``, raised when it is an exception, and otherwise called with
    the call's keyword arguments, so a :func:`tripwire` arm fails the test.
    Any other role fails the test too.
    """
    arms = {'task_curator': single, 'task_curator_batch': batch}

    async def invoke(**kwargs: Any) -> AgentResult:
        role = kwargs.get('role')
        if role not in arms:
            pytest.fail(f'unexpected curator invocation role {role!r}')
        return _answer(arms[role], kwargs)

    return AsyncMock(side_effect=invoke)


@dataclass
class CuratorLlm:
    """The curator's scripted LLM boundary: every curator stage before the call runs for real.

    ``single`` holds single-call verdicts and ``batch`` batch verdicts (``{'decisions': [...]}``),
    each consumed first in, first out. An empty ``single`` answers create, and an empty ``batch``
    creates every candidate the call carries. ``invoke`` is the ``invoke_with_cap_retry`` stand-in
    to inject, and it records every call it answers.
    """

    single: list[dict[str, Any]] = field(default_factory=list)
    batch: list[dict[str, Any]] = field(default_factory=list)
    invoke: AsyncMock = field(init=False)

    def __post_init__(self) -> None:
        self.invoke = invoke_by_role(single=self._single_verdict, batch=self._batch_verdict)

    def _single_verdict(self, _call: dict[str, Any]) -> AgentResult:
        if self.single:
            return agent_result(self.single.pop(0))
        return agent_result({'action': 'create', 'justification': 'CuratorLlm default: create'})

    def _batch_verdict(self, call: dict[str, Any]) -> AgentResult:
        if self.batch:
            return agent_result(self.batch.pop(0))
        return batch_create_result(candidates_in(call['prompt']))

    def prompts(self, role: str) -> list[str]:
        """The prompt of every recorded call of ledger *role*, in call order."""
        return [call.kwargs['prompt'] for call in self.invoke.call_args_list if call.kwargs.get('role') == role]


def combine_audit_records() -> list[dict[str, Any]]:
    """Every record of the combine audit, oldest first; none when no combine has been audited.

    Reads where ``TaskInterceptor`` appends it: ``combine_audit.jsonl`` under
    ``DARK_FACTORY_DATA_DIR``, which ``conftest.py`` pins under each test's tmp_path.
    """
    path = Path(os.environ['DARK_FACTORY_DATA_DIR']) / 'combine_audit.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def must_not_invoke() -> AsyncMock:
    """An ``invoke_with_cap_retry`` stand-in for paths that must never reach the LLM."""
    return AsyncMock(side_effect=tripwire('the curator must not call the LLM'))


class ExhaustibleEmbedder:
    """A corpus embedder that embeds every input to one unit vector until :meth:`exhaust`.

    After that each call raises the credits-exhausted ``openai.RateLimitError``
    of :func:`_fm_helpers.make_insufficient_quota_error`.
    """

    def __init__(self, dimensions: int) -> None:
        self._vector = [1.0] + [0.0] * (dimensions - 1)
        self._exhausted = False

    def exhaust(self) -> None:
        self._exhausted = True

    async def create(self, input_data: str) -> list[float]:
        if self._exhausted:
            raise make_insufficient_quota_error()
        return self._vector


def exhaustible_embedder() -> ExhaustibleEmbedder:
    """An :class:`ExhaustibleEmbedder` sized to :func:`make_config`'s embedder."""
    return ExhaustibleEmbedder(make_config().embedder.dimensions)


def in_memory_corpus_curator(
    embedder: CorpusEmbedder,
    config: FusedMemoryConfig | None = None,
    *,
    taskmaster: TaskBackendProtocol | None = None,
    qdrant_client: AsyncQdrantClient | None = None,
    invoke: AsyncMock | None = None,
    cwd: Path | None = None,
) -> TaskCurator:
    """A real TaskCurator over an in-memory Qdrant corpus embedded by *embedder*.

    Its corpus also reads *taskmaster*'s store when one is given. *invoke* is
    its LLM boundary, :func:`must_not_invoke` by default. *qdrant_client*
    replaces the fresh in-memory client, for a test that records or refuses
    corpus writes. *cwd* is the root its guard registries and premise probes
    resolve against. The caller awaits ``curator.close()``, or enters
    :func:`closing_curator`.
    """
    return TaskCurator(
        config=config or make_config(),
        taskmaster=taskmaster,
        cwd=cwd,
        invoke=must_not_invoke() if invoke is None else invoke,
        embedder=embedder,
        qdrant_client=(
            AsyncQdrantClient(location=':memory:') if qdrant_client is None else qdrant_client
        ),
    )


@contextlib.asynccontextmanager
async def closing_curator(curator: TaskCurator) -> AsyncIterator[TaskCurator]:
    """Yield *curator*, then await its ``close()`` whether or not the body raised."""
    try:
        yield curator
    finally:
        await curator.close()


def zot_agent_result() -> AgentResult:
    """An LLM call that hung with zero output until its timeout killed it."""
    return AgentResult(
        success=False, output='', subtype='error_empty_output',
        timed_out=True, turns=0, cost_usd=0.0, duration_ms=181_000,
    )


async def empty_corpus(*_args, **_kwargs) -> tuple[list[PoolEntry], dict[str, int], PoolWithheld]:
    """A ``TaskCurator._build_corpus`` stand-in that assembles an empty pool."""
    return [], empty_pool_sizes(), PoolWithheld()


def escalator_double() -> AsyncMock:
    """A curator escalator whose failure and degraded-streak reports file nothing."""
    escalator = AsyncMock()
    escalator.report_failure = AsyncMock(return_value=None)
    escalator.report_consecutive_degraded = AsyncMock(return_value=None)
    return escalator


def answer_each_with(
    curator: Any, verdict: Callable[[CandidateTask], Awaitable[CuratorDecision]],
) -> None:
    """Make *curator* judge each candidate the ticket worker sends it with *verdict*.

    ``prepare_candidate`` returns a bundle over an empty pool, and
    ``curate_prepared`` answers each bundle, in order, with
    ``await verdict(candidate)`` — the surface the worker drives.
    """
    async def prepare(candidate: CandidateTask, *_args: Any) -> PreparedCandidate:
        return prepared(candidate.title, candidate=candidate)

    async def curate_prepared(
        bundles: Sequence[PreparedCandidate], *_args: Any,
    ) -> list[CuratorDecision]:
        return [await verdict(bundle.candidate) for bundle in bundles]

    curator.prepare_candidate = AsyncMock(side_effect=prepare)
    curator.curate_prepared = AsyncMock(side_effect=curate_prepared)


def curator_double() -> MagicMock:
    """An inert curator double for ``TaskInterceptor(curator=...)``; no verdict is wired.

    Its post-create, re-embed, evict and close calls do nothing. ``close`` is
    awaitable because ``TaskInterceptor.close()`` awaits it.
    """
    curator = MagicMock()
    curator.note_created = MagicMock()
    curator.record_task = AsyncMock(return_value=None)
    curator.reembed_task = AsyncMock(return_value=None)
    curator.evict_task = AsyncMock(return_value=None)
    curator.close = AsyncMock(return_value=None)
    return curator


def curator_judging(
    verdict: Callable[[CandidateTask], Awaitable[CuratorDecision]],
) -> MagicMock:
    """A curator double for ``TaskInterceptor(curator=...)`` that judges each candidate with *verdict*.

    Its ``curate`` AsyncMock wraps *verdict* and is the per-candidate verdict,
    so a test can count the candidates judged.
    """
    curator = curator_double()
    curator.curate = AsyncMock(side_effect=verdict)
    answer_each_with(curator, curator.curate)
    return curator


def curator_always(decision: CuratorDecision) -> MagicMock:
    """A :func:`curator_judging` double that answers every candidate with *decision*."""
    async def always(_candidate: CandidateTask) -> CuratorDecision:
        return decision

    return curator_judging(always)


def curator_returning(*decisions: CuratorDecision) -> MagicMock:
    """A curator double for ``TaskInterceptor(curator=...)``.

    Its ``curate_prepared`` hands out *decisions* in order, one per bundle.
    """
    curator = curator_double()
    answers = iter(decisions)

    async def next_decision(_candidate: CandidateTask) -> CuratorDecision:
        return next(answers)

    answer_each_with(curator, next_decision)
    return curator


def serve_existing_task(taskmaster: AsyncMock, task: Mapping[str, Any]) -> None:
    """Make *taskmaster* hold *task* as the one match of every metadata lookup.

    Its ``find_tasks_by_metadata`` answers with a one-row page for *task*, and
    its ``get_task`` returns *task*: the two reads the R4 idempotency check
    makes.
    """
    page: MetadataLookupResult = {
        'results': [{
            'task_id': int(task['id']),
            'title': task['title'],
            'status': task['status'],
            'priority': task.get('priority', 'medium'),
            'updated_at': '',
        }],
        'total': 1,
        'tasks_with_key': 1,
        'malformed_metadata_ids': [],
    }
    taskmaster.find_tasks_by_metadata = AsyncMock(return_value=page)
    taskmaster.get_task = AsyncMock(return_value=dict(task))


def hold_first_prepare(curator: Any) -> asyncio.Event:
    """Make *curator*'s next ``prepare_candidate`` call wait for the returned event.

    Every later call delegates straight to the original.
    """
    original = curator.prepare_candidate
    release = asyncio.Event()
    held = True

    async def prepare_candidate(*args: Any, **kwargs: Any) -> Any:
        nonlocal held
        if held:
            held = False
            await release.wait()
        return await original(*args, **kwargs)

    curator.prepare_candidate = prepare_candidate
    return release


SubmitStep = Callable[[Mapping[str, Any]], Awaitable[Mapping[str, Any]]]


async def file_as_one_batch(
    curator: Any, submissions: Sequence[Mapping[str, Any]], submit: SubmitStep,
) -> list[str]:
    """File every entry of *submissions* through *submit* so *curator*'s worker judges them in one batch.

    *submit* files one submission and returns the submit_task answer. The
    worker drains its queue only after the first ticket's prepare step
    returns, and that step is held until every submission is queued. The
    first submission must therefore carry a title, so that its prepare step
    reaches ``curator.prepare_candidate``. Returns the ticket ids in
    submission order.
    """
    release = hold_first_prepare(curator)
    ticket_ids: list[str] = []
    try:
        for submission in submissions:
            response = await submit(submission)
            assert 'ticket' in response, f'submit_task returned no ticket: {response!r}'
            ticket_ids.append(response['ticket'])
    finally:
        release.set()
    return ticket_ids


async def submit_as_one_batch(
    interceptor: TaskInterceptor,
    curator: Any,
    submissions: Sequence[Mapping[str, Any]],
    *,
    project_root: str = '/project',
) -> list[str]:
    """:func:`file_as_one_batch` through ``interceptor.submit_task`` at *project_root*."""
    return await file_as_one_batch(
        curator, submissions, lambda submission: interceptor.submit_task(project_root, **submission),
    )
