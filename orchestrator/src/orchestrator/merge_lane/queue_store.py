"""Durable journal for the SpeculativeMergeWorker's owned merge requests (task 1772).

Persists a worker-owned subset of in-flight MergeRequests so they can be
recovered after an orchestrator restart (crash / redeploy / watchdog kill).

Design highlights
-----------------
* Only ``MergeRequest`` (not ``GroupMergeRequest``) is journaled — train merges
  carry live scheduler callbacks that cannot be serialized.
* Atomic file I/O via ``shared.safe_io.atomic_write_text`` (task 3223).
* Fail-open reads: missing file → empty list (benign, silent); empty / corrupt
  file → empty list **plus** ``journal_corrupt=True`` and a deduped WARNING
  (empty files are treated as corrupt because _save_raw never writes an empty
  string, so an empty file is an anomaly, not a legitimate fresh state).
* Forward-compatible reads (task 5063): an entry carrying an UNKNOWN field is
  loaded from its known keys with a WARNING naming the dropped ones, rather
  than being skipped wholesale.  Read the DIRECTION of that protection
  precisely, because it is easy to overclaim: the tolerance lives in the
  READER, so it covers THIS binary and later ones reading a journal written
  by a NEWER orchestrator.  It does NOT retroactively make a rollback PAST
  this commit safe — a pre-task-5063 binary reading a journal that carries
  ``module_prefixes`` still hits ``PersistedMergeRequest(**entry)`` ->
  ``TypeError`` and still skips every such entry, exactly as before.
  What bounds THAT case is separate and weaker: ``load()`` never mutates
  ``_cache``, so a skipped entry stays in the mirror and is written back
  verbatim by the next ``_save_raw``.  The in-flight merges it names are
  STALLED for the duration of the rollback (nothing re-enqueues them), not
  erased — they become recoverable again the moment a tolerant binary reads
  the journal.  Deliberately one-directional: an entry MISSING a required
  field is still skipped.
* Per-entry ENTRY-SHAPE validation (task 5063): a journal whose top level is a
  JSON object but whose value for one key is not a mapping loses only THAT
  key — never the whole recovery pass.  ``_load_raw``'s ``isinstance`` check
  inspects only the top level, so such a value reaches ``load()`` intact, and
  ``merge_lane/queue_store.py::recover_pending_merges`` calls ``load()`` unguarded:
  one exception raised there drops every in-flight merge request in the
  journal, not just the malformed one.
* Keyed by ``request_id`` so ``record()`` is idempotent on redispatch (updates
  in place) and ``remove()`` is O(1) on terminal.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from shared import safe_io
from shared.safe_io import load_json_or_warn

from orchestrator.event_store import EventType
from orchestrator.merge_lane.intake import normalize_lane
from orchestrator.merge_lane.types import (
    GroupMergeRequest,
    InFlightMergeRegistry,
    MergeOutcome,
    MergeRequest,
    QueuedBranch,
    TerminalOutcomeRecord,
    WaiterRecord,
)
from orchestrator.module_charter import derive_modules

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from orchestrator.config import ModuleConfig, OrchestratorConfig
    from orchestrator.merge_lane.landed_outbox import LandedRow

logger = logging.getLogger('orchestrator.merge_lane')


# ---------------------------------------------------------------------------
# Persisted data model
# ---------------------------------------------------------------------------


@dataclass
class PersistedMergeRequest:
    """Serializable identity subset of a MergeRequest.

    All fields are JSON-safe primitives or None.  The non-serializable fields
    (result Future, config) are excluded — they are re-injected at recovery
    time.  ``module_configs`` is a middle case: the ``ModuleConfig`` OBJECTS
    are not persistable (they hold live command strings, timeouts and env
    dicts sourced from each subproject's ``orchestrator.yaml``, which go stale
    the moment an operator edits one), but their PREFIXES are — so the
    prefixes are journaled here and the objects are re-resolved against the
    LIVE config at reconstruction by
    :func:`_reconstruct_module_configs` (task 5063).

    New fields MUST be added last and defaulted: :meth:`MergeQueueStore.load`
    builds records with ``PersistedMergeRequest(**entry)``, so an older entry
    lacking the key must still construct.
    """

    request_id: str
    task_id: str
    branch: str
    worktree: str          # stored as str; Path on reconstruction
    pre_rebased: bool
    task_files: list[str] | None
    snapshot_tip: str | None
    generation: int
    lane: str
    enqueued_at: float
    module_prefixes: list[str] | None = None
    """Prefixes of the request's ``module_configs`` (task 5063).

    ``None`` and ``[]`` are NOT interchangeable, and
    :func:`_reconstruct_module_configs` branches on the difference:

    * ``None`` — this record was written before the field existed; the module
      set is UNKNOWN and must be re-derived (from ``task_files``).
    * ``[]``  — the task genuinely had NO assigned modules; the empty set is
      correct and is deliberately not widened.
    """


_PERSISTED_FIELDS = frozenset(f.name for f in fields(PersistedMergeRequest))
"""Field names :meth:`MergeQueueStore.load` will accept from a journal entry.

Derived from the dataclass rather than written out, so the unknown-key filter
can never drift from the schema it is filtering against.
"""


def _is_prefix_list(value: Any) -> bool:
    """True when *value* is a well-formed ``module_prefixes`` payload.

    :meth:`MergeQueueStore.load` applies NO type checking to field VALUES — it
    hands whatever JSON held straight to the dataclass — so a hand-edited or
    foreign journal can put any type here.  Both failure modes are silent and
    misleading rather than loud (task 5063 amendment):

    * a bare ``str`` iterates as CHARACTERS in :func:`_resolve_prefixes`,
      producing a diagnostic that lists single letters, and
    * a non-str element reaches ``config.for_module(123)`` ->
      ``123.strip('/')`` -> ``AttributeError``, which is NOT in ``load()``'s
      ``except (TypeError, KeyError)`` and so escapes
      :func:`reconstruct_merge_request` entirely.

    This is the value-level sibling of ``load()``'s ``isinstance(entry, dict)``
    ENTRY-shape guard: same class of defect, one level further down.  A
    malformed value is treated as UNKNOWN (``None``) by every caller, so the
    ``task_files`` re-derivation still runs rather than the request silently
    degrading to the file-scoped gate.
    """
    return isinstance(value, list) and all(isinstance(p, str) for p in value)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class MergeQueueStore:
    """Durable journal for owned merge requests.

    Backed by an atomic JSON file at *path*, keyed by ``request_id``.

    All writes are fail-open for the caller: if a write fails the journal may
    be stale, but the merge pipeline is never blocked.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        # Set journal_corrupt BEFORE _load_raw so the attribute always exists
        # even if _load_raw raises unexpectedly (it shouldn't, but defensive).
        self.journal_corrupt: bool = False
        # In-memory mirror of the on-disk journal, warmed at construction time.
        # All mutations go through this dict so record()/remove() never re-read
        # the file — they just update the cache and write it out atomically.
        # This keeps blocking I/O off the hot merge-drain path (suggestion 3).
        self._cache: dict[str, Any] = self._load_raw()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record(self, req: MergeRequest) -> None:  # type: ignore[type-arg]
        """Persist *req*'s serializable identity.

        Silently skips ``GroupMergeRequest`` (train merges are not journaled).
        Re-recording the same ``request_id`` overwrites the previous entry
        (idempotent on redispatch).
        """
        if isinstance(req, GroupMergeRequest):
            return

        # Persist the bare canonical shape (task 2037 fix 2 / task ν): the
        # journal only ever holds ONE canonical shape (the bare id), regardless
        # of what shape the caller submitted.  branch is now a typed
        # QueuedBranch, so .bare_id is the byte-identical successor to the old
        # removeprefix(branch_prefix) strip.
        persisted = PersistedMergeRequest(
            request_id=req.request_id,
            task_id=req.task_id,
            branch=req.branch.bare_id,
            worktree=str(req.worktree),
            pre_rebased=req.pre_rebased,
            task_files=req.task_files,
            snapshot_tip=req.snapshot_tip,
            generation=req.generation,
            lane=req.lane,
            enqueued_at=req.enqueued_at,
            # Persist the module PREFIXES, not the ModuleConfig objects: a
            # prefix is stable identity, re-resolvable against the live config
            # at reconstruction (task 5063).  `req` is the LIVE MergeRequest,
            # whose module_configs WorkflowRunner._resolve_module_configs has
            # already populated, so no new plumbing is needed here.
            module_prefixes=self._prefixes_to_persist(req),
        )

        # Update in-memory mirror first; then flush atomically without re-reading.
        self._cache[req.request_id] = asdict(persisted)
        self._save_raw(self._cache)

    def _prefixes_to_persist(self, req: MergeRequest) -> list[str] | None:  # type: ignore[type-arg]
        """The ``module_prefixes`` value to journal for *req*.

        Normally just ``[mc.prefix for mc in req.module_configs]``.  The one
        exception preserves the UNKNOWN encoding across a re-record (task 5063
        amendment):

        A legacy record whose module set could not be recovered reconstructs
        to ``[]`` with the loud "unrecoverable" WARNING from
        :func:`_reconstruct_module_configs`.  That recovered request is then
        re-journaled by ``merge_lane/intake_buffers.py::MergeIntake.
        buffer_owned_request``.  Writing a plain ``[]`` there would rewrite an
        UNKNOWN module set as an AUTHORITATIVE EMPTY one — collapsing the very
        ``None``-vs-``[]`` distinction this design rests on — so on the NEXT
        crash+recovery the ``prefixes == []`` early-return would fire and the
        request would go on verifying narrower than its original in complete
        SILENCE.  A degradation that is loud once and mute from the second
        restart onward is worse than one that is loud every time.

        So an EMPTY live set does not overwrite an UNKNOWN journaled one: the
        marker is read back out of the journal itself (key absent OR explicitly
        ``null``, both meaning UNKNOWN) rather than held in process memory, so
        it survives the restart it exists to describe.  A NON-empty live set
        always wins — the module set is known again, and a later ``[]`` from a
        genuinely zero-module request that was already journaled as ``[]``
        stays ``[]``, since ``[] is not None``.
        """
        prefixes = [mc.prefix for mc in req.module_configs]
        if prefixes:
            return prefixes
        previous = self._cache.get(req.request_id)
        if isinstance(previous, dict) and not _is_prefix_list(
            previous.get('module_prefixes')
        ):
            # Absent, explicitly null, or malformed — every shape
            # `_reconstruct_module_configs` reads as UNKNOWN reads as UNKNOWN
            # here too, so the two never disagree about what was journaled.
            return None
        return prefixes

    def remove(self, request_id: str) -> None:
        """Remove *request_id* from the journal.

        No-op if the id is not present (idempotent terminal cleanup).
        """
        if request_id in self._cache:
            del self._cache[request_id]
            self._save_raw(self._cache)

    def load(self) -> list[PersistedMergeRequest]:
        """Return all journaled records as ``PersistedMergeRequest`` objects.

        Reads from the in-memory mirror (warmed at construction; kept in sync
        by record/remove).  Returns ``[]`` if the journal is empty or was
        corrupt at startup (fail-open).

        UNKNOWN keys are tolerated (task 5063): an entry carrying a field this
        binary does not know is constructed from its KNOWN keys alone, and the
        dropped ones are named in one WARNING.  This is the forward direction
        of schema evolution — THIS binary and later ones can read a journal
        written by a NEWER orchestrator.  It does not reach backwards: a
        binary that predates this tolerance still skips such an entry, and the
        module docstring records what does and does not bound that case.

        The relaxation is one-directional: an entry MISSING a required field
        still raises and is still skipped with the message below.

        ENTRY SHAPE is validated per-entry too (task 5063): a value that is
        not a JSON object is skipped by its journal KEY — the only id such an
        entry has — rather than dereferenced.  ``recover_pending_merges``
        calls this method unguarded, so a raise here would cost the whole
        recovery pass, not just the malformed entry.
        """
        result: list[PersistedMergeRequest] = []
        for request_id, entry in self._cache.items():
            # Shape guard FIRST: everything below dereferences `entry` as a
            # mapping, and a non-mapping value must cost only ITSELF.  Named
            # by journal key because a non-dict entry has no `request_id`
            # field to read defensively from.
            if not isinstance(entry, dict):
                logger.warning(
                    'merge_queue_store: skipping malformed entry %s'
                    ' (not a JSON object, got %s)',
                    request_id,
                    type(entry).__name__,
                )
                continue
            known = {k: v for k, v in entry.items() if k in _PERSISTED_FIELDS}
            unknown = sorted(set(entry) - _PERSISTED_FIELDS)
            if unknown:
                logger.warning(
                    'merge_queue_store: entry %s carries unknown field(s) %s;'
                    ' ignoring them and loading its known fields (a journal'
                    ' written by a newer orchestrator)',
                    entry.get('request_id', '<no request_id>'),
                    unknown,
                )
            try:
                result.append(PersistedMergeRequest(**known))
            except (TypeError, KeyError) as exc:
                logger.warning('merge_queue_store: skipping malformed entry: %s', exc)
        return result

    # ------------------------------------------------------------------
    # Internal I/O (mirrors b3_gate._save_state / _load_state)
    # ------------------------------------------------------------------

    def _load_raw(self) -> dict[str, Any]:
        """Load the JSON map from disk; return {} on any error.

        Missing file → {} (benign, silent, journal_corrupt stays False).
        Empty / corrupt file → {} + journal_corrupt=True + deduped WARNING.
        Non-dict but valid JSON → {} + journal_corrupt=True + WARNING.
        Non-FileNotFoundError OSErrors propagate (unexpected environment failure).
        """
        data, ok = load_json_or_warn(self._path, default={}, on_corrupt='warn')
        if not ok:
            self.journal_corrupt = True
            return {}
        if not isinstance(data, dict):
            self.journal_corrupt = True
            logger.warning(
                'merge_queue_store: journal at %s is not a JSON object (got %s);'
                ' treating as corrupt',
                self._path,
                type(data).__name__,
            )
            return {}
        return data

    def _save_raw(self, state: dict[str, Any]) -> None:
        """Atomically write *state* to disk.

        ``mode`` is deliberately left at the helper's umask default rather than
        narrowed: this journal is read by other processes.

        Fail-open, and that policy stays HERE rather than in the helper (which
        always propagates): a failure to journal must never take down the merge
        worker, so any OSError is logged at WARNING and swallowed.
        """
        try:
            safe_io.atomic_write_text(
                self._path,
                json.dumps(state),
                encoding='utf-8',
                mkdir=True,
            )
        except OSError as exc:
            logger.warning('merge_queue_store: failed to save journal: %s', exc)


# ---------------------------------------------------------------------------
# Reconstruction helper
# ---------------------------------------------------------------------------


def _reconstruct_module_configs(
    persisted: PersistedMergeRequest,
    config: OrchestratorConfig,
) -> list[ModuleConfig]:
    """Re-resolve *persisted*'s module set against the LIVE config (task 5063).

    Branch precedence — ``None`` and ``[]`` are NOT interchangeable, and this
    is the one place the difference is decided:

    * ``module_prefixes == []`` (explicitly persisted empty) -> ``[]``.
      The task genuinely had no assigned modules, so the global-fallback path
      is the correct gate and
      ``orchestrator.merge_lane.post_merge_verify::merge_boundary_module_configs``' deliberate
      no-widen policy is preserved.  Deliberately NOT widened to the registry.
    * ``module_prefixes`` non-empty -> one ``ModuleConfig`` per prefix via
      ``orchestrator.config::OrchestratorConfig.for_module`` (a longest-prefix
      inward walk, so a de-registered deep prefix degrades to its parent
      rather than vanishing), deduped by ``mc.prefix`` preserving first-seen
      order — mirroring
      ``orchestrator.workflow::TaskWorkflow._resolve_module_configs``, the
      function that produced the ORIGINAL request's ``module_configs``.
      Reproducing its grouping is what makes the reconstructed set equal the
      original's by construction rather than by coincidence.
    * ``module_prefixes is None`` (a record written before the field existed,
      or one whose value failed the :func:`_is_prefix_list` shape check above)
      -> the module set is UNKNOWN, so it is re-derived from the preserved
      ``task_files`` by :func:`_modules_from_task_files`.  ``None`` therefore
      does the OPPOSITE of ``[]`` here, which is why the two encodings must
      stay distinct — and why
      :meth:`MergeQueueStore._prefixes_to_persist` refuses to overwrite a
      journaled UNKNOWN with an authoritative ``[]`` on re-record.
    * a non-empty ``module_prefixes`` that resolves to ZERO ModuleConfigs
      (every prefix de-registered) -> re-derive from ``task_files`` too, after
      a WARNING naming the unresolved prefixes.  A non-empty list is positive
      evidence the task HAD modules, so degrading it silently to ``[]`` would
      reintroduce the narrow gate this whole path exists to close.
    * nothing recoverable at all (unknown set, no re-derivable ``task_files``)
      -> ``[]`` plus one WARNING naming the ``request_id``.  Widening to the
      whole registry instead would put every genuinely docs-only legacy record
      onto a per-module full-suite gate, and would break the ``[]``-is-never-
      widened policy the zero-module control pins.  The exposure is bounded
      and transient: the journal holds only in-flight requests, so it turns
      over completely on the first restart after this lands.

    Prefixes are re-resolved rather than persisted as objects because a
    ``ModuleConfig`` holds live command strings, timeouts and env dicts from
    each subproject's ``orchestrator.yaml`` — persisting those would freeze a
    snapshot that goes stale on the next operator edit or hot reload, while
    ``reconstruct_merge_request``'s standing contract is that the CURRENT
    config is always correct.
    """
    prefixes = persisted.module_prefixes

    # VALUE-shape guard, before the [] / truthiness branches below both of
    # which would misread a malformed payload (a bare str is truthy and
    # iterates as characters; `'' == []` is False and `if ''` is falsy, so an
    # empty string would silently take the re-derive path for the wrong
    # reason).  Demoting to the UNKNOWN sentinel keeps the task_files
    # re-derivation available rather than degrading to the file-scoped gate.
    if prefixes is not None and not _is_prefix_list(prefixes):
        logger.warning(
            'merge_queue_store: %s: persisted module_prefixes is not a list of'
            ' strings (got %s: %r); treating the module set as UNKNOWN and'
            ' re-deriving it from task_files',
            persisted.request_id,
            type(prefixes).__name__,
            prefixes,
        )
        prefixes = None

    if prefixes == []:
        return []

    if prefixes:
        resolved = _resolve_prefixes(prefixes, config)
        if resolved:
            return resolved
        logger.warning(
            'merge_queue_store: %s: none of the persisted module prefixes %s'
            ' resolve against the current config; re-deriving from task_files',
            persisted.request_id,
            sorted(prefixes),
        )

    rederived = _modules_from_task_files(persisted.task_files, config)
    if not rederived:
        logger.warning(
            'merge_queue_store: %s: module set is unrecoverable (no persisted'
            ' prefixes resolved, nothing re-derivable from task_files=%r);'
            ' this recovered request will verify file-scoped, narrower than'
            ' its original',
            persisted.request_id,
            persisted.task_files,
        )
    return rederived


def _resolve_prefixes(
    prefixes: list[str],
    config: OrchestratorConfig,
) -> list[ModuleConfig]:
    """Map *prefixes* onto live ModuleConfigs, deduped by ``mc.prefix``.

    Mirrors ``orchestrator.workflow::TaskWorkflow._resolve_module_configs``'
    ``seen`` dict keyed by ``mc.prefix``: several prefixes can resolve to the
    same config (``for_module`` walks inward), and first-seen order is what
    that function — the producer of the ORIGINAL request's ``module_configs``
    — preserves.  A prefix that resolves to nothing is dropped here; the
    caller decides what an all-dropped list means.
    """
    seen: dict[str, ModuleConfig] = {}
    for prefix in prefixes:
        mc = config.for_module(prefix)
        if mc is not None:
            seen[mc.prefix] = mc
    return list(seen.values())


def _modules_from_task_files(
    task_files: list[str] | None,
    config: OrchestratorConfig,
) -> list[ModuleConfig]:
    """Re-derive ModuleConfigs from *task_files* — the legacy-record path.

    Routes through ``orchestrator.module_charter::derive_modules`` (the single
    composition of the Contract-1 α-strip -> depth-coarsen pipeline, which
    exists precisely because divergent inline copies had accumulated) rather
    than calling ``shared.locking.files_to_modules`` directly, then through
    the same ``for_module`` + dedupe stage as
    :func:`_resolve_prefixes`.  That is the identical pipeline
    ``TaskWorkflow._resolve_module_configs`` ran to build the original set,
    so the re-derivation reproduces it rather than approximating it.

    Returns ``[]`` when *task_files* is empty/None or nothing resolves — a
    docs-only task genuinely has no modules and must keep its global-fallback
    gate.
    """
    if not task_files:
        return []
    return _resolve_prefixes(derive_modules(task_files, config.lock_depth), config)


def reconstruct_merge_request(
    persisted: PersistedMergeRequest,
    config: OrchestratorConfig,
) -> MergeRequest:
    """Build a live ``MergeRequest`` from a persisted record.

    The returned request has:
    * A fresh unresolved ``asyncio.Future`` (the original died with the crash).
    * Preserved ``request_id`` and all identity fields.
    * ``module_configs`` re-resolved from the persisted prefixes against the
      LIVE config by :func:`_reconstruct_module_configs` (task 5063).
    * ``pre_rebased=False`` — ensures the worker rebases before merging.
    * ``config`` from the live harness (current config is always correct).
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[Any] = loop.create_future()

    # module_configs (task 5063).  This block previously asserted that leaving
    # the set EMPTY was "intentionally conservative" because "[] means all
    # configured modules", and so "errs on the side of verifying more than the
    # original, never less".  Both claims were FALSE, and the real behaviour is
    # the exact inverse: `merge_queue::_merge_boundary_module_configs`
    # deliberately never widens an empty set (task 3787 γ), so the empty set
    # reached `verify_plan::derive_verify_plan`'s fallback branch and the
    # recovered merge was verified FILE-SCOPED — narrower than its original, and
    # silently so, since a file-scoped verify does run and does pass.
    #
    # The module PREFIXES are now persisted (`PersistedMergeRequest.
    # module_prefixes`) and re-resolved here against the live registry, so a
    # recovered request plans the same merge-role module set its original would
    # have.  An EXPLICITLY empty set still reconstructs empty: that means the
    # task genuinely had no assigned modules, for which the global-fallback
    # gate is correct.  See `_reconstruct_module_configs` for the full branch
    # precedence, including why `None` and `[]` are not interchangeable.
    return MergeRequest(
        task_id=persisted.task_id,
        branch=QueuedBranch.parse(persisted.branch, config.git.branch_prefix),
        worktree=Path(persisted.worktree),
        pre_rebased=False,
        task_files=persisted.task_files,
        module_configs=_reconstruct_module_configs(persisted, config),
        config=config,
        result=future,
        request_id=persisted.request_id,
        snapshot_tip=persisted.snapshot_tip,
        generation=persisted.generation,
        lane=persisted.lane,  # type: ignore[arg-type]
        enqueued_at=persisted.enqueued_at,
    )


# ---------------------------------------------------------------------------
# Recovery entry-point
# ---------------------------------------------------------------------------


def _finalized_done(event_store: Any, request_id: str) -> bool:
    """Whether any run already wrote a 'done' ``merge_finalized`` for *request_id*.

    A failed read raises rather than reading as a miss, so the caller declines.
    """
    latest = event_store.latest_merge_finalized(
        request_id=request_id, cross_run=True, fire_safe=False,
    )
    return latest is not None and latest['state'] == 'done'


async def _finalize_dropped_landing(
    record: PersistedMergeRequest,
    branch: QueuedBranch,
    git_ops: Any,
    event_store: Any,
    landed_lookup: Callable[[str], LandedRow | None] | None,
    main_branch: str,
) -> bool:
    """Emit ``merge_finalized`` 'done' for a dropped request whose landing is proven.

    A SIGTERM between a landing's advance and its resolve leaves the request
    journaled and never finalized (task 7810).  Its write-ahead
    :class:`~orchestrator.merge_lane.landed_outbox.LandedRow` proves that this
    request's own merge commit reached main only when the row names the same
    ``request_id`` and its ``advanced_sha`` is on *main_branch*; a successor
    stacked on that commit may have carried it there, which is still the
    'done' the live path would have resolved.  Any other already-on-main drop
    (a train, a coalesced landing, a manual merge, a stale row of an earlier
    request of the task) emits nothing, and so does a request some run already
    finalized 'done' (its live resolve wrote the row but the journal removal
    failed), which would otherwise count one landing twice.  Fail-open: an
    error, a failed read of the earlier rows included, is logged and reads as
    not emitted.  Returns whether the row was emitted.
    """
    if event_store is None or landed_lookup is None:
        return False
    try:
        row = landed_lookup(record.task_id)
        if row is None or row.request_id != record.request_id:
            return False
        if not await git_ops.is_ancestor(row.advanced_sha, main_branch):
            return False
        if _finalized_done(event_store, record.request_id):
            return False
        outcome = MergeOutcome('done', merge_sha=row.advanced_sha).attributed(row.attribution)
        finalized = TerminalOutcomeRecord.of_outcome(
            request_id=record.request_id,
            task_id=record.task_id,
            branch=branch.bare_id,
            snapshot_tip=record.snapshot_tip,
            generation=record.generation,
            outcome=outcome,
            lane=normalize_lane(record.lane),
        )
        event_store.emit(
            EventType.merge_finalized,
            task_id=record.task_id,
            phase='merge',
            data=finalized.merge_finalized_data(
                absorbed_request_ids=[], queue_to_land_secs=None,
            ),
        )
    except Exception:
        logger.warning(
            'merge_queue_store: could not finalize the landing of dropped %s',
            record.request_id,
            exc_info=True,
        )
        return False
    return True


async def recover_pending_merges(
    store: MergeQueueStore,
    queue: asyncio.Queue,  # type: ignore[type-arg]
    git_ops: Any,
    config: OrchestratorConfig,
    event_store: Any = None,
    *,
    main_branch: str,
    branch_prefix: str,
    retention: Any = None,
    registry: InFlightMergeRegistry | None = None,
    enqueue_merge_request: Callable[..., Awaitable[None]],
    select_recovery_winner: Callable[..., Awaitable[tuple[int, bool]]],
    landed_lookup: Callable[[str], LandedRow | None] | None = None,
) -> dict[str, Any]:
    """Re-enqueue surviving merge requests from the durable journal.

    For each journaled record:
    * Builds ``full_branch = QueuedBranch.parse(record.branch,
      branch_prefix).full_name`` — shape-tolerant so a legacy journal entry that was
      already persisted in the prefixed shape (e.g. ``'task/4959'``, from a
      journal written before the step-4 enqueue normalization) is not
      double-prefixed into an unresolvable ``'task/task/4959'``.
    * Drops the record (and removes it from the store) if:
        - ``git_ops.resolve_branch_sha(full_branch)`` is ``None``
          (branch was deleted after the crash), OR
        - ``git_ops.is_ancestor(full_branch, main_branch)`` is ``True``
          (branch already landed on main — idempotency guard; when the
          request's landed-outbox row read through *landed_lookup* proves
          this request's own merge commit reached main, the drop also emits
          its ``merge_finalized`` 'done', see :func:`_finalize_dropped_landing`), OR
        - The persisted worktree path no longer exists on disk
          (pruned by crash cleanup / redeploy — drop so the scheduler can
          rediscover and re-dispatch through normal channels).
    * Otherwise the record SURVIVES (Phase 1).  Surviving records are then
      reconstructed into live ``MergeRequest``s and enqueued via
      ``enqueue_merge_request`` so ``_on_finalized`` re-arms the durable
      ``merge_finalized`` event for any polling caller (Phase 2).

    Registry-gated per-branch collapse (task 2926, C3 γ)
    ----------------------------------------------------
    When *registry* (the shared :class:`InFlightMergeRegistry`) is supplied,
    Phase 2 collapses per-branch duplicates through it BEFORE enqueue so a
    branch with two surviving journal entries (e.g. the 2026-07-22 task/5326
    double-rehydrate) never dispatches two concurrent verifies of one work
    item.  Survivors are grouped by ``QueuedBranch.bare_id`` (first-seen order);
    for each group the descendant-most snapshot tip is chosen as the WINNER via
    :func:`orchestrator.merge_lane.tip_relation.select_recovery_winner`, which routes the
    pairwise ancestry decision through δ's shared
    ``decide_c3_submit_action(verifying=False)`` (SAME/SUBSET keep the winner,
    SUPERSET replaces it, a DIVERGENT force-push folds through
    ``resolve_divergent`` and logs a D2 WARNING).  The winner acquires the
    registry slot (``source='recovery'``) and is enqueued exactly once; every
    loser is attached as a peer :class:`WaiterRecord` so BOTH requesters resolve
    via the registry's primary→peer future-mirror (the coalesce attach is
    observed, not inferred), then dropped from the journal.  Losers are absent
    from ``report['requests']`` so their worktrees are cleaned by the existing
    ``_reap_orphaned_merge_worktrees`` pass (γ does not call the C1 primitive).

    When *registry* is None (default) Phase 2 preserves the pre-γ behaviour
    exactly — every survivor is reconstructed and enqueued directly — so every
    existing caller/test is unaffected.

    *enqueue_merge_request* and *select_recovery_winner* are the lane's
    functions of those names (``merge_lane/intake.py`` and
    ``merge_lane/tip_relation.py``), injected by the caller.

    Errors on individual records / branch groups are logged and skipped
    (fail-open) so one bad entry never aborts the whole recovery pass.

    Returns a dict with ``recovered``, ``dropped`` and ``coalesced`` counts,
    the enqueued ``requests``, and the ``journal_corrupt`` flag.
    """
    # Detect and loudly surface a corrupt journal so pending merges are NOT
    # silently dropped — operators must see the distinction between a corrupt
    # journal (possible data loss) and a fresh/empty one (nothing to recover).
    if store.journal_corrupt:
        logger.warning(
            'merge_queue_store: journal was corrupt at startup — pending merges'
            ' may have been lost and cannot be recovered from the journal;'
            ' scheduler will rediscover/redispatch affected tasks'
        )

    records = store.load()
    recovered = 0
    dropped = 0
    coalesced = 0
    recovered_requests: list[MergeRequest] = []

    # ── Phase 1: per-record survival checks (unchanged drop semantics) ──────
    # Collect survivors as (record, QueuedBranch) in journal order.  Errors on
    # a single record are logged and that record skipped (fail-open) so one bad
    # entry never aborts the whole pass.
    survivors: list[tuple[PersistedMergeRequest, QueuedBranch]] = []
    for record in records:
        # Shape-tolerant: QueuedBranch.parse prepends branch_prefix unless
        # record.branch is already prefixed (legacy on-disk journals may
        # predate the enqueue normalization).  .full_name is the exact git ref
        # the existence checks resolve against (byte-identical to the old
        # canonical_queued_branch_name result).
        qb = QueuedBranch.parse(record.branch, branch_prefix)
        full_branch = qb.full_name
        try:
            sha = await git_ops.resolve_branch_sha(full_branch)
            if sha is None:
                # Branch gone — drop without re-enqueuing.
                store.remove(record.request_id)
                dropped += 1
                logger.info(
                    'merge_queue_store: dropping %s (branch %s gone)',
                    record.request_id,
                    full_branch,
                )
                continue

            already_merged = await git_ops.is_ancestor(full_branch, main_branch)
            if already_merged:
                store.remove(record.request_id)
                dropped += 1
                finalized = await _finalize_dropped_landing(
                    record, qb, git_ops, event_store, landed_lookup, main_branch,
                )
                logger.info(
                    'merge_queue_store: dropping %s (branch %s already on %s;'
                    ' merge_finalized emitted: %s)',
                    record.request_id,
                    full_branch,
                    main_branch,
                    finalized,
                )
                continue

            # Worktree-existence check (suggestion 5):
            # A crash or redeploy may have pruned the worktree directory.  If
            # the worktree is gone the worker cannot rebase/merge and would
            # produce an 'error' outcome that (without this guard) would be
            # re-enqueued on every subsequent restart — an indefinite retry loop.
            # Drop the record so the next scheduler pass can rediscover and
            # re-dispatch the task through normal channels.
            worktree_path = Path(record.worktree)
            if not worktree_path.exists():
                store.remove(record.request_id)
                dropped += 1
                logger.info(
                    'merge_queue_store: dropping %s (worktree %s gone)',
                    record.request_id,
                    record.worktree,
                )
                continue

            # Branch exists, is not yet merged, and worktree is present.
            survivors.append((record, qb))
        except Exception as exc:
            logger.warning(
                'merge_queue_store: error recovering %s: %s',
                record.request_id,
                exc,
                exc_info=True,
            )

    # ── Phase 2a: no registry → back-compat direct enqueue per survivor ─────
    # Preserves the pre-γ behaviour exactly so every existing caller/test that
    # does not pass a registry is unaffected.
    if registry is None:
        for record, qb in survivors:
            try:
                req = reconstruct_merge_request(record, config)
                await enqueue_merge_request(
                    queue, req, event_store, retention=retention,
                )
                recovered_requests.append(req)
                recovered += 1
                logger.info(
                    'merge_queue_store: recovered %s (branch %s)',
                    record.request_id,
                    qb.full_name,
                )
            except Exception as exc:
                logger.warning(
                    'merge_queue_store: error recovering %s: %s',
                    record.request_id,
                    exc,
                    exc_info=True,
                )
        return {
            'recovered': recovered,
            'dropped': dropped,
            'coalesced': coalesced,
            'requests': recovered_requests,
            'journal_corrupt': store.journal_corrupt,
        }

    # ── Phase 2b: registry-gated per-branch collapse (task 2926, C3 γ) ──────
    # Group survivors by bare branch id (dict preserves first-seen order), then
    # enqueue exactly ONE winner per branch and attach the rest as peers.
    groups: dict[str, list[tuple[PersistedMergeRequest, QueuedBranch]]] = {}
    for record, qb in survivors:
        groups.setdefault(qb.bare_id, []).append((record, qb))

    for bare_id, group in groups.items():
        try:
            # Pick the descendant-most snapshot tip as the single enqueued
            # winner (order-independent) via the SHARED C3 disposition table;
            # nothing is verifying at recovery so REJECT is unreachable.
            winner_idx, divergence_seen = await select_recovery_winner(
                [rec.snapshot_tip for rec, _ in group], git_ops,
            )
            winner_record, winner_qb = group[winner_idx]
            winner_req = reconstruct_merge_request(winner_record, config)

            # Acquire the winner's slot ONCE, then enqueue behind a slot-leak
            # release-on-fail guard (mirrors coalesce_or_enqueue_merge_request).
            if registry.acquire(
                bare_id,
                winner_req.task_id,
                winner_req.result,
                request_id=winner_req.request_id,
                source='recovery',
                snapshot_tip=winner_record.snapshot_tip,
            ):
                try:
                    await enqueue_merge_request(
                        queue, winner_req, event_store, retention=retention,
                        registry=registry,
                    )
                except BaseException:
                    # Slot-leak guard: release the freshly-claimed slot if the
                    # enqueue fails before the worker can ever resolve the future.
                    registry.release(bare_id)
                    raise
                recovered_requests.append(winner_req)
                recovered += 1
                # The enqueued winner IS the in-flight primary; every loser
                # aliases onto its request_id (below).
                primary_request_id: str | None = winner_req.request_id
                logger.info(
                    'merge_queue_store: recovered %s (branch %s)',
                    winner_record.request_id,
                    winner_qb.full_name,
                )
            else:
                # The registry is EMPTY at startup so acquire almost always
                # succeeds; a concurrent live merge_request could theoretically
                # hold the slot first.  Attach the recovered winner as a peer so
                # its future still resolves with the in-flight outcome — never a
                # second work item — and count it as coalesced.  Here the winner
                # is NOT the primary: the pre-existing in-flight entry is.
                existing = registry.entry(bare_id)
                primary_request_id = (
                    existing.request_id if existing is not None else None
                )
                registry.attach(bare_id, WaiterRecord(
                    request_id=winner_req.request_id,
                    future=winner_req.result,
                    source='recovery',
                    submitted_tip=winner_record.snapshot_tip,
                ))
                # The winner itself coalesced onto the pre-existing primary, so
                # alias IT onto that primary too (mirrors
                # coalesce_or_enqueue_merge_request) — otherwise a durable poll
                # on the winner's id would dangle.  Losers below alias onto the
                # SAME real primary, never onto the non-primary winner.  In
                # production retention is None on the recovery path (the harness
                # does not thread it — see the module docstring), so this is
                # correct-by-construction rather than currently exercised.
                if retention is not None and primary_request_id:
                    retention.record_alias(
                        winner_req.request_id, primary_request_id,
                    )
                store.remove(winner_record.request_id)
                coalesced += 1
                logger.warning(
                    'merge_queue_store: branch %s already in-flight at recovery; '
                    'coalescing recovered winner %s onto the existing entry',
                    winner_qb.full_name,
                    winner_record.request_id,
                )

            # Attach every loser as a peer waiter so both requesters resolve via
            # the primary→peer future-mirror; register the durable alias when
            # retention is supplied, then drop the loser from the journal.
            for j, (loser_record, _loser_qb) in enumerate(group):
                if j == winner_idx:
                    continue
                loser_req = reconstruct_merge_request(loser_record, config)
                registry.attach(bare_id, WaiterRecord(
                    request_id=loser_req.request_id,
                    future=loser_req.result,
                    source='recovery',
                    submitted_tip=loser_record.snapshot_tip,
                ))
                # Alias onto the ACTUAL in-flight primary (the enqueued winner
                # when acquire succeeded, else the pre-existing entry) so a
                # durable poll on a loser id resolves to the real primary
                # outcome — matching coalesce_or_enqueue_merge_request.
                if retention is not None and primary_request_id:
                    retention.record_alias(
                        loser_req.request_id, primary_request_id,
                    )
                store.remove(loser_record.request_id)
                coalesced += 1

            if divergence_seen:
                logger.warning(
                    'merge_queue_store: recovery collapsed branch %s across a '
                    'DIVERGENT force-push (D2) — enqueued the descendant-most '
                    'snapshot as the single winner and coalesced %d duplicate(s)',
                    winner_qb.full_name,
                    len(group) - 1,
                )
        except Exception as exc:
            logger.warning(
                'merge_queue_store: error collapsing branch group %s: %s',
                bare_id,
                exc,
                exc_info=True,
            )

    return {
        'recovered': recovered,
        'dropped': dropped,
        'coalesced': coalesced,
        'requests': recovered_requests,
        'journal_corrupt': store.journal_corrupt,
    }
