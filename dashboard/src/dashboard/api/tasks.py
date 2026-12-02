"""`/api/v2/dashboard/tasks` — the per-project task snapshot (census and rows).

The default render fans out over every known project root, reporting five
distinct failure facts separately (offline / degraded / count-unknown /
count-stale / no root measured) rather than collapsing them into one "empty"
— see the handler docstring for why each is its own signal. A ``?terminal=<project>``
request reads that one root instead.
"""

from __future__ import annotations

import enum
import logging
from dataclasses import replace
from datetime import datetime
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from dashboard.api.clock import Clock, app_clock
from dashboard.config import DashboardConfig
from dashboard.data.active_tasks import (
    collect_census_snapshots,
    collect_tasks_with_counts,
    shape_terminal_rows,
)
from dashboard.data.datum import (
    Datum,
    DatumContractError,
    DatumState,
    unknown_datum,
    validate_datum,
)
from dashboard.data.task_snapshot import (
    FRESHNESS_BOUND_SECONDS,
    SnapshotFailure,
    SnapshotHealth,
    TaskSnapshot,
    acquire_snapshot,
    acquire_terminal_window,
    as_served,
    classify,
    measured_terminal_total,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _unknown_after_contract_break(what: str, broken: DatumContractError) -> Datum[Any]:
    """The UNKNOWN stand-in for *what*, a datum this handler cannot emit as built.

    THE one fallback for both kinds of datum this handler emits, a root's
    snapshot and the ``?terminal=`` window, so a break is logged and explained
    the same way wherever it happens. The producer validates what it builds,
    so reaching this means a datum crossed a seam it should not have.
    Degrading that one fact, and logging it with its traceback, keeps one bug
    from 500-ing the response: a broken root leaves every other root's facts
    standing, and a broken window still answers its key, as an explained
    unknown carrying its receipt. The reason names the invariant, so a reader
    is not left guessing which one broke.
    """
    logger.warning(
        '%s breaks the %s datum invariant and is served as UNKNOWN for this '
        'render; this is a BUG, not an outage',
        what, broken.invariant.value, exc_info=broken,
    )
    return Datum(
        None, None, DatumState.UNKNOWN,
        f'{what} broke the {broken.invariant.value} invariant: {broken}',
        FRESHNESS_BOUND_SECONDS,
    )


def _unknown_after_unexpected_error(what: str) -> Datum[Any]:
    """The UNKNOWN stand-in for *what*, whose read raised instead of degrading.

    Call it only inside an ``except`` clause: the WARNING carries that
    exception's traceback. Every I/O failure is already a degraded half by
    the time it reaches this layer (``task_snapshot._bounded``), so an
    exception here is our own code raising. It is logged, with the same
    sentence, as the fan-out's catch-all in
    ``dashboard/src/dashboard/data/active_tasks.py::_serve_roots_within_budget``
    logs one.
    """
    logger.warning(
        'unexpected error while reading %s, which is served as UNKNOWN for '
        'this render; this is a BUG, not an outage',
        what, exc_info=True,
    )
    return unknown_datum(
        f'unexpected error while reading {what} (see the WARNING and its traceback)',
        FRESHNESS_BOUND_SECONDS,
    )


def _validated(
    label: str, snapshot: TaskSnapshot, served_at: datetime,
) -> TaskSnapshot:
    """*snapshot*, or a stand-in unknown on both halves if it breaks the envelope contract.

    Degrading THAT ROOT applies the rule ``collect_tasks_with_counts._one``
    already enforces one layer down, and routes it the same way: one bad root
    must never blank the whole tab, and this is the layer where the break
    would otherwise 500 the entire fan-out.

    Unknown on both halves rather than a partial copy, because the break is in
    the envelope itself and no half of it can be trusted. The halves are built
    here from nothing, not by ``unmeasured_snapshot``. That function falls
    back to the root's last good census, and a unit that broke its own
    contract must borrow no value. It is also keyed by root, and this layer
    holds only the label.
    """
    try:
        validate_datum(snapshot.census, served_at)
        validate_datum(snapshot.rows, served_at)
    except DatumContractError as broken:
        unknown = _unknown_after_contract_break(
            f'the task snapshot of project {label}', broken,
        )
        return replace(
            snapshot, census=unknown, rows=unknown,
            in_progress_live=None, in_progress_stranded=None, skew_seconds=None,
            failure=SnapshotFailure.UNREACHABLE,
        )
    return snapshot


async def _terminal_window(
    client: httpx.AsyncClient,
    config: DashboardConfig,
    label: str,
    *,
    now: datetime,
) -> Datum[list[dict]]:
    """The terminal rows ``?terminal=<label>`` asked for, as one ``Datum``.

    THE ONLY read the default render does not make, spent here because the
    client that wants terminal rows is the only one that should pay for them.
    ``task_snapshot.acquire_terminal_window`` owns what the window bounds and
    why its answer is a ``LOWER_BOUND``; this resolves the label the request
    names, positions the window from that ONE root's cached unit, and hands
    the rows to the shaper every other task row goes through.

    An unresolvable *label* is ANSWERED as unknown, never raised on and never
    answered with an empty list: an empty success reads as "this project has
    no terminal tasks", which is a measurement nobody made.
    """
    root = config.project_labels.root_for(label)
    if root is None:
        return Datum(
            None, None, DatumState.UNKNOWN,
            f'no configured project root is labelled {label!r}',
            FRESHNESS_BOUND_SECONDS,
        )
    # The unit every render shares, under the same str(root) key the
    # collectors use, so inside one TTL this walks no status map of its own.
    unit = await acquire_snapshot(client, config, root, now=now)
    window = await acquire_terminal_window(
        client, config, root, now=now,
        # None when this root's census is not fresh, which is exactly what
        # makes the window unpositionable: the count the offset is computed
        # from IS the census's, so the two facts cannot disagree.
        terminal_total=measured_terminal_total(unit),
    )
    if window.value is None:
        return window
    return replace(
        window, value=shape_terminal_rows(label, window.value, now=now),
    )


async def _terminal_answer(
    client: httpx.AsyncClient, config: DashboardConfig, label: str, clock: Clock,
) -> dict[str, object]:
    """The whole ``?terminal=<label>`` answer: the window under its key, and ``served_at``.

    Its two instants are ordered as ``api_tasks`` orders them, for the reason given there.
    A bug anywhere under the window read costs this one key, as an explained
    unknown, and never the response.
    """
    what = f'the terminal window for {label}'
    render_at = clock()
    try:
        window = await _terminal_window(client, config, label, now=render_at)
    except Exception:
        window = _unknown_after_unexpected_error(what)
    served_at = clock()
    try:
        validate_datum(window, served_at)
    except DatumContractError as broken:
        window = _unknown_after_contract_break(what, broken)
    return {_terminal_key(label): window.to_wire(), 'served_at': served_at.isoformat()}


def _terminal_key(project: str) -> str:
    """The payload key the ``?terminal=<project>`` window answers under.

    The other half of this contract is ``data.js::ON_DEMAND_KEYS.terminal.key``:
    the client reads the body under the key it built itself and stores the
    value under that same name. A body that lacks the key is still reported
    ``applied``, so a mismatch is silent. The two halves are guarded together by
    ``test_tasks_terminal_answer.py::TestTerminalWindow::test_the_real_client_applies_the_window_this_endpoint_serves``,
    which runs the real client over this endpoint's real body.
    """
    return f'TASKS_TERMINAL:{project}'


class TasksProjection(enum.StrEnum):
    """Which part of every root's snapshot ``GET /api/v2/dashboard/tasks`` serves.

    A validated query parameter rather than a free string, so an unknown value
    is FastAPI's 422 instead of silently falling through to the full render.
    """

    FULL = 'full'
    CENSUS = 'census'


async def _collect_snapshots(
    projection: TasksProjection,
    client: httpx.AsyncClient,
    config: DashboardConfig,
    *,
    now: datetime,
) -> dict[str, TaskSnapshot]:
    """Every root's unit, through the collector *projection* names."""
    if projection is TasksProjection.CENSUS:
        return await collect_census_snapshots(client, config, now=now)
    return await collect_tasks_with_counts(
        client, config, resolve_external=True, now=now,
    )


@router.get('/api/v2/dashboard/tasks')
async def api_tasks(
    request: Request, projection: TasksProjection = TasksProjection.FULL,
) -> JSONResponse:
    """TASKS_SNAPSHOT per project root (lock state surfaced via the scheduler endpoint — see /api/v2/dashboard/scheduler).

    The rows travel only as ``TASKS_SNAPSHOT[p].rows``, a ``Datum`` per root;
    there is no flat row list on the wire. Each row includes a ``meta_files``
    field (taskmaster ``metadata.files``) that is retained on the wire for
    debugging and tooling. No frontend UI reads it directly — lock display
    routes through D.SCHEDULER.

    **Five distinct failure facts (plus a denominator), deliberately not
    collapsed:**

    - ``TASKS_OFFLINE`` — NO root was measured this render and at least one
      root DEMONSTRABLY failed. One fused-memory URL serves every root, so that
      is the observable proxy for "fused-memory itself is unreachable", and it
      is the only state the global banner's copy ("fused-memory offline — task
      data unavailable") actually describes. Rows served from a root's LAST
      GOOD do not count as measured. They are an earlier render's evidence,
      and each carries a stale ``rows`` Datum, so an outage banner over a
      table of them is the honest picture.

      The demonstrably-failed conjunct is what keeps a pure budget expiry
      (every root merely degraded, nothing proven down) from claiming an
      outage. The no-root-measured conjunct is why the test is *not* the
      tighter ``len(offline) == total_roots``: the handler's own budget caps
      how many roots can even reach the offline state. In the hang case each
      root burns up to ``TASKS_PER_PROJECT_BUDGET`` before ``wait_for`` cuts
      it, and a cut root lands in ``degraded``, not ``offline`` — so with
      ``_TASKS_TOTAL_BUDGET / TASKS_PER_PROJECT_BUDGET`` under three, at most
      a couple of roots per render can ever be marked offline. Requiring ALL
      of them to be would have made this flag unreachable on a nine-root
      config for the most likely total outage, leaving the payload to say
      "unavailable for 2 of 9" plus "timed out for 7 of 9" and never the
      thing that was actually true.
    - ``TASKS_OFFLINE_PROJECTS`` — the roots whose fetch DEMONSTRABLY failed.
      Non-empty with ``TASKS_OFFLINE`` false is the normal partial case.
    - ``TASKS_COUNT_UNKNOWN_PROJECTS`` — roots whose ACTIVE rows loaded fine
      but whose census has NO value to show: the compact status map did not
      load and there is no last good one, so the census is UNKNOWN. Neither
      offline nor degraded: without a list of their own they would render as a
      healthy project with a confident "0 done".
    - ``TASKS_COUNT_STALE_PROJECTS`` — roots whose row read did not fail and
      whose census is served as its last measured value at its own ``as_of``, which
      every census surface renders with an age badge. Named apart from an
      unknown count because calling that count unknown would contradict the
      value those surfaces show. It claims nothing about the rows: a cached
      unit served past its freshness bound lands here with both halves aged.
    - ``TASKS_DEGRADED_PROJECTS`` — roots the handler ran out of budget for
      (see ``collect_tasks_with_counts``). Their state is UNKNOWN, not bad:
      nothing was proven unreachable, so degradation ALONE never raises the
      offline flag, not even when every root degrades. It can only ever fail
      to VETO the flag, alongside a root that did demonstrably fail.
    - ``TASKS_PROJECT_COUNT`` — N: how many roots were fanned out over. The
      banner's "k of N" phrasing needs a denominator drawn from the SAME
      population as its numerator, and the client's only other candidate
      (``PROJECTS``, from /api/v2/dashboard/orchestrators) is a different one —
      a root with no orchestrator, or an orchestrator with no task root, makes
      the two diverge and the notice understate the outage. The handler must
      compute this anyway to decide ``TASKS_OFFLINE``, so emitting it costs
      nothing and removes a client-side re-derivation that could drift.

    ``TASKS_OFFLINE`` used to be ``bool(offline_projects)``. That is what made
    the banner claim a total outage over eight healthy projects' rows carried
    in the very same payload — one unreachable root out of nine was enough.
    Collapsing any of these five into the others reintroduces that lie.

    **All four lists are DERIVED, in one pass, from the per-root units.** The
    collector returns a ``TaskSnapshot`` per root and ``task_snapshot.classify``
    routes each to exactly one banner from its STRUCTURED failure kind and its
    census's state — never from ``Datum.reason``, which is by contract the
    producer's verbatim failure text, so keying on it would be an ad-hoc parser
    over a meaningful string and one reworded fan-out message would silently
    move a project between banners. Because the lists and ``TASKS_SNAPSHOT``
    are read off the same records, a project cannot be named offline beside an
    entry claiming its census was measured.

    ``DONE_COUNTS`` is GONE, replaced by ``TASKS_SNAPSHOT[p].census`` — a
    ``Datum`` that says when the count was measured and, when it was not, why.
    The key is ABSENT rather than empty: ``data.js::applyKey`` returns early on
    a missing key, so each client surface keeps its seeded default, whereas
    ``{}`` would read as a measured "no project has any done tasks".

    **``?terminal=<project>`` — terminal rows, on request only.** The default
    render stopped fetching them, so its cost no longer grows with the terminal
    tree at all; a client that wants them asks, and the answer is ONE
    ``Datum`` in the ``lower_bound`` state under the flat top-level key
    ``TASKS_TERMINAL:<project>`` (``_terminal_key``), plus ``served_at``, and
    nothing else: no ``TASKS_SNAPSHOT`` and no banner lists, because the
    client applies exactly that one key (``data.js::startOnDemand``). It reads
    only that root: its cached unit, for the count the window is positioned
    from, and the window itself. ``?projection=`` does not apply to it. The
    key is flat because the client registry applies body keys VERBATIM: the
    name it reads from the body is the name it stores under, so a per-project
    key cannot be nested inside a ``TASKS_TERMINAL`` map. Absent the parameter
    no terminal key is present at all, for the same reason ``DONE_COUNTS`` is
    absent.

    That ``lower_bound`` state IS the disclosure PRD decision 5 substitutes for
    the retired live-PRD terminal-member exemption. Task 4416 asked how a tab
    showing only a window of terminal rows can honour "all live members of a
    live PRD are shown"; the answer adopted is option (a) — live members inside
    the fetched window — with the under-count DISCLOSED rather than sanctioned
    silently. The exemption machinery that used to widen the window per-PRD is
    gone with it: its own constant comment recorded that it could only ever
    exempt rows that were FETCHED, so it never met that contract either. The
    client half is ``tab_tasks.jsx``: it requests the window and renders the
    ``lower_bound`` disclosure.

    **``?projection=census`` — the census without the rows.** The dashboard
    chrome (the rail badges and the topbar) reads only each root's census, on
    every tab, so it polls this projection instead of the multi-MB full render.
    It is a projection of THIS endpoint rather than an endpoint of its own
    because PRD decision 2 (``plans/dashboard-one-datum-one-path-prd.md``) puts
    the census inside ``/tasks`` as one snapshot unit and rejects a second
    wire copy. It reads the same unit as the full render and
    ``/api/v2/dashboard/scheduler``, through the same budgets and the same
    classification loop below, so the census and the banner lists cannot
    differ between projections. What it skips is the runtime probe, row
    shaping and the external-dep read. Each measured rows half is WITHHELD as
    an ``unknown`` ``Datum`` naming the projection, never omitted, so the
    five-key shape holds and a rows tab can say why it has none yet.
    ``?projection=full`` is the default.
    """
    config = request.app.state.config
    http_client = request.app.state.http_client
    clock = app_clock(request.app)
    # A PRESENT parameter, even an empty one, selects the terminal answer.
    # Absent is not the same as empty: no parameter is the default render,
    # with no terminal read and no terminal key.
    terminal = request.query_params.get('terminal')
    if terminal is not None:
        return JSONResponse(await _terminal_answer(http_client, config, terminal, clock))
    # TWO instants, in this order. render_at is the producer's: it stamps what
    # this render measures and ages its rows, one clock read for all of them.
    # served_at is resolved only AFTER the fan-out returns, and every Datum on
    # the payload is validated against it.
    #
    # The order is what makes validate_datum's refusal of a NEGATIVE age hold
    # by construction. The unit cache is shared with every other render and
    # with the scheduler route, and a unit another request refreshed carries
    # THAT request's instant, which can be later than this render's own
    # render_at. But any unit this render read was stored before it read it,
    # and so stamped before served_at. Validating against render_at instead
    # made a healthy root read as a contract break: _validated swapped it for
    # an unknown unit and classify listed it in TASKS_OFFLINE_PROJECTS.
    #
    # The fan-out spends the unit's two stages per project
    # (task_snapshot.UNIT_MCP_STAGES): a `statuses`-narrowed active fetch beside
    # one get_status_counts, then one ids-filtered get_statuses for the tasks
    # those rows reference, all under one TTL. The last stage in
    # task_snapshot.PER_PROJECT_MCP_STAGES is the terminal window, which only
    # the `?terminal=` request spends.
    render_at = clock()
    snapshots = await _collect_snapshots(
        projection, http_client, config, now=render_at,
    )
    served_at = clock()
    offline_projects: list[str] = []
    degraded_projects: list[str] = []
    count_unknown_projects: list[str] = []
    count_stale_projects: list[str] = []
    wire_snapshots: dict[str, dict] = {}
    banners = {
        SnapshotHealth.OFFLINE: offline_projects,
        SnapshotHealth.DEGRADED: degraded_projects,
        SnapshotHealth.COUNT_UNKNOWN: count_unknown_projects,
        SnapshotHealth.COUNT_STALE: count_stale_projects,
    }
    for label, acquired in snapshots.items():
        snapshot = _validated(label, as_served(acquired, served_at), served_at)
        wire_snapshots[label] = snapshot.to_wire()
        # SnapshotHealth.OK routes nowhere, which is the whole point: a healthy
        # root is named in no banner list.
        banner = banners.get(classify(snapshot))
        if banner is not None:
            banner.append(label)
    # Same enumerator the collector walks, so N here is the same N it fanned
    # out over. ``bool(total_roots)`` guards the degenerate no-roots config:
    # 0 == 0 would otherwise declare an outage with nothing configured to fail.
    total_roots = len(config.all_project_roots)
    # The loop above routes each root to at most one banner, so a root in
    # neither of these two lists had its rows read this render, with or
    # without a count, and either case vetoes the flag. An offline root's
    # last-good rows do not veto it, although they are served, aged. A set,
    # not a sum, so a duplicate label can only ever UNDERcount and fail safe
    # (flag stays False).
    no_root_measured = (
        len(set(offline_projects) | set(degraded_projects)) == total_roots
    )
    # ...and the same N goes on the wire as TASKS_PROJECT_COUNT, so the banner
    # denominates over the population its numerator is drawn from.
    return JSONResponse(
        {
            'TASKS_SNAPSHOT': wire_snapshots,
            'TASKS_OFFLINE': (
                bool(total_roots) and bool(offline_projects) and no_root_measured
            ),
            'TASKS_OFFLINE_PROJECTS': offline_projects,
            'TASKS_DEGRADED_PROJECTS': degraded_projects,
            'TASKS_COUNT_UNKNOWN_PROJECTS': count_unknown_projects,
            'TASKS_COUNT_STALE_PROJECTS': count_stale_projects,
            'TASKS_PROJECT_COUNT': total_roots,
            'served_at': served_at.isoformat(),
        }
    )
