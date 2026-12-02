"""The PRD view's task population: every task's status, composed from the
lineage read, the snapshot unit and one confirmation read.

The one place that population is composed (ruling esc-9310-2, task 9310). Its
three sources differ in age, and the composition takes each where it is
freshest:

* the lineage read carries every task's status as of that read, which may be
  up to ``task_lineage.LINEAGE_TTL_SECONDS`` old;
* the snapshot unit carries the statuses it measured seconds ago
  (``task_snapshot.known_statuses``);
* one confirmation read asks the store about the ids lineage recorded as
  still open that the unit does not carry. Only those can have moved since
  the lineage read: a terminal status does not move back.

``prd_view`` and ``prd_contention`` receive the resulting ``Datum``; neither
imports this module. No clock read: *now* is the caller's.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType

import httpx
from shared.task_statuses import TERMINAL

from dashboard.config import DashboardConfig
from dashboard.data.datum import Datum, DatumState, aged_at, unknown_datum
from dashboard.data.task_lineage import TaskLineage
from dashboard.data.task_snapshot import PER_CALL_TIMEOUT, TaskSnapshot, known_statuses
from dashboard.data.tasks import fetch_statuses

logger = logging.getLogger(__name__)

CONFIRMATION_READ_TIMEOUT = PER_CALL_TIMEOUT
"""Bound of the confirmation read, per request and for the whole read.

Bound by reference to the snapshot unit's per-operation budget: it is one more
bounded operation of the same kind, and ``api/prds.py::PRDS_BUDGET`` counts it
as one stage after the unit's.
"""


def ids_to_confirm(
    lineage_statuses: Mapping[int, str], known: Mapping[int, str],
) -> frozenset[int]:
    """The ids lineage records as not terminal that *known* does not carry.

    A status outside the vocabulary, fused-memory's ``'unknown'`` for a NULL
    status included, is not terminal, so it is asked about too.
    """
    return frozenset(
        task_id for task_id, status in lineage_statuses.items()
        if status not in TERMINAL and task_id not in known
    )


def compose_population(
    lineage_statuses: Mapping[int, str],
    known: Mapping[int, str],
    *,
    asked: frozenset[int],
    confirmed: Mapping[int, str] | None,
) -> Mapping[int, str]:
    """Lineage, corrected by the confirmation answer, then overlaid by *known*.

    An *asked* id the answer omits was deleted since the lineage read and is
    dropped. ``confirmed=None`` means the confirmation read failed, so the
    asked ids keep their lineage status. A task in *known* but absent from
    lineage was filed since the lineage read and is added.
    """
    population = dict(lineage_statuses)
    if confirmed is not None:
        for task_id in asked:
            if task_id in confirmed:
                population[task_id] = confirmed[task_id]
            else:
                population.pop(task_id, None)
    population.update(known)
    return MappingProxyType(population)


async def acquire_population(
    client: httpx.AsyncClient,
    config: DashboardConfig,
    project_root: str | os.PathLike[str],
    *,
    lineage: Datum[TaskLineage],
    snapshot: TaskSnapshot,
    now: datetime,
) -> Datum[Mapping[int, str]]:
    """*project_root*'s PRD population at *now*, with the provenance of its oldest part.

    Its ``as_of`` and freshness bound are those of the older of lineage and
    rows; it is ``stale`` when either is, or when the confirmation read
    failed, and its reason names each such part verbatim. A failed
    confirmation still serves the unconfirmed composition, so the PRD tab
    stays drawn. It is ``unknown``, with no read issued, only when lineage
    or rows has no value.
    """
    lineage = aged_at(lineage, now)
    rows = aged_at(snapshot.rows, now)
    known = known_statuses(snapshot)
    if lineage.value is None or known is None or lineage.as_of is None or rows.as_of is None:
        return unknown_datum(
            '; '.join(_named_reasons(lineage, rows)),
            max(lineage.freshness_bound_seconds, rows.freshness_bound_seconds),
        )

    asked = ids_to_confirm(lineage.value.statuses, known)
    confirmed, failure = await _confirm(client, config, project_root, asked)
    population = compose_population(
        lineage.value.statuses, known, asked=asked, confirmed=confirmed,
    )
    reasons = [*_named_reasons(lineage, rows), *([failure] if failure else [])]
    older = lineage if lineage.as_of <= rows.as_of else rows
    return Datum(
        value=population,
        as_of=older.as_of,
        state=DatumState.STALE if reasons else DatumState.FRESH,
        reason='; '.join(reasons) if reasons else None,
        freshness_bound_seconds=older.freshness_bound_seconds,
    )


def _named_reasons(lineage: Datum[TaskLineage], rows: Datum[list[dict]]) -> list[str]:
    """Each non-fresh input's own reason, labelled with the input it belongs to."""
    return [
        f'{name}: {datum.reason}'
        for name, datum in (('lineage index', lineage), ('active rows', rows))
        if datum.state is not DatumState.FRESH
    ]


async def _confirm(
    client: httpx.AsyncClient,
    config: DashboardConfig,
    project_root: str | os.PathLike[str],
    asked: frozenset[int],
) -> tuple[Mapping[int, str] | None, str | None]:
    """The store's statuses for *asked*, or ``None`` and why the read gave none."""
    if not asked:
        return {}, None
    timeout = CONFIRMATION_READ_TIMEOUT
    try:
        answer = await asyncio.wait_for(
            fetch_statuses(client, config, project_root, ids=asked, timeout=timeout),
            timeout,
        )
    except TimeoutError:
        return None, f'population confirmation read exceeded its {timeout}s budget'
    except Exception as exc:
        logger.warning(
            'project %s: unexpected error from the PRD population confirmation read, '
            'served unconfirmed; this is a BUG, not an outage',
            project_root, exc_info=True,
        )
        return None, f'population confirmation read raised {type(exc).__name__}: {exc}'
    if isinstance(answer, dict) and answer.get('offline'):
        return None, f'population confirmation read failed: {answer.get("error")}'
    return answer, None
