"""Protocol that codifies the task-backend surface used by ``TaskInterceptor``.

:class:`fused_memory.backends.sqlite_task_backend.SqliteTaskBackend`
implements this protocol; new task backends slot in by satisfying the same
surface so the interceptor can be typed against a single shape.

``parse_prd`` and ``expand_task`` are intentionally absent —
orchestrator-side PRD decomposition goes through ``planning_mode`` + the
curator instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from shared.defects import DeclareEvent, OutcomeEvent

from fused_memory.backends.metadata_lookup import DEFAULT_LOOKUP_LIMIT
from fused_memory.backends.task_backend_types import (
    AddTaskResult,
    DefectWriteResult,
    DependencyResult,
    GetTasksResult,
    MetadataLookupResult,
    RemoveTaskResult,
    SetTaskStatusResult,
    StatusWriteNotPersistedResult,
    TaskFactsRow,
    UpdateTaskResult,
    ValidateDependenciesResult,
)


@runtime_checkable
class TaskBackendProtocol(Protocol):
    """The 12-method + lifecycle surface every task backend must implement."""

    # ── Lifecycle ──────────────────────────────────────────────────────

    @property
    def connected(self) -> bool:
        """Whether the backend is currently usable."""
        ...

    @property
    def restart_count(self) -> int:
        """Number of successful (re)connects. SQLite backends may pin this at 1."""
        ...

    async def start(self) -> None:
        """Bring the backend up. Idempotent — repeated calls are no-ops."""
        ...

    async def close(self) -> None:
        """Tear the backend down. Idempotent."""
        ...

    async def ensure_connected(self) -> None:
        """Wait briefly until the backend is usable, or raise."""
        ...

    async def is_alive(self) -> tuple[bool, str | None]:
        """``(alive, error_message)`` — read-only health probe."""
        ...

    # ── Reads ──────────────────────────────────────────────────────────

    async def get_tasks(
        self, project_root: str, tag: str | None = None,
        statuses: list[str] | None = None,
        fields: Sequence[str] | None = None,
    ) -> GetTasksResult:
        """``fields`` projects each row; the contract is ``fused_memory/backends/task_projection.py``."""
        ...

    async def get_task(
        self, task_id: str, project_root: str, tag: str | None = None
    ) -> dict: ...

    async def find_tasks_by_metadata(
        self,
        project_root: str,
        key: str,
        value: str | int | None = None,
        *,
        statuses: list[str] | None = None,
        limit: int = DEFAULT_LOOKUP_LIMIT,
        offset: int = 0,
        tag: str | None = None,
        include_value: bool = False,
        include_rows: bool = False,
    ) -> MetadataLookupResult:
        """One page of tasks whose top-level ``metadata[key]`` matches; see plans/task-metadata-lookup-prd.md."""
        ...

    async def get_statuses_raw(
        self,
        project_root: str,
        tag: str | None = None,
        ids: list[str] | None = None,
    ) -> dict[str, str]:
        """Return ``{id_str: status_str}`` without decoding metadata columns."""
        ...

    async def get_status_counts(
        self, project_root: str, tag: str | None = None,
    ) -> dict[str, int]:
        """Return ``{status: n}`` per-status task counts from one read; ``NULL`` counts as ``'unknown'``."""
        ...

    async def get_task_facts(
        self, ids: Sequence[str], project_root: str,
    ) -> dict[str, TaskFactsRow]:
        """Status, title, dependencies and done provenance of *ids*; see plans/live-task-facts-at-recall-prd.md C1."""
        ...

    async def get_statuses(
        self,
        project_root: str,
        ids: list[str] | None = None,
        tag: str | None = None,
    ) -> dict[str, str]:
        """Return ``{id_str: status_str}`` for all tasks in *project_root*.

        Higher-level counterpart to ``get_statuses_raw`` — implementations may
        apply additional coercion (e.g. mapping ``NULL`` → ``'unknown'``).
        """
        ...

    async def get_statuses_fresh(
        self,
        project_root: str,
        ids: list[str] | None = None,
        tag: str | None = None,
    ) -> dict[str, str]:
        """Return a snapshot-fresh ``{id_str: status_str}`` census (task 2388).

        Unlike ``get_statuses``/``get_statuses_raw``, which may be served
        from a cached connection that can pin a stale WAL read-snapshot,
        this method must read state that is current as of the call — it is
        the authoritative-census read used by reconciliation's
        ``cross_verify_task_counts`` cross-check, and a stale result there
        can mask real drift instead of surfacing it.
        """
        ...

    async def list_tags(self, project_root: str) -> list[str]:
        """Return every distinct tag with at least one task in *project_root*.

        ``get_tasks``/``get_statuses`` default to a single tag
        (``DEFAULT_TAG``) when none is given — a caller that needs a
        cross-tag-complete view (e.g. ``BackfillManager.prune``, task 2603)
        must enumerate every tag first via this method, then call
        ``get_tasks(project_root, tag=t)`` per tag and aggregate.
        """
        ...

    # ── Mutations ──────────────────────────────────────────────────────

    async def set_task_status(
        self,
        task_id: str,
        status: str,
        project_root: str,
        tag: str | None = None,
        *,
        claimant_run_id: str | None = None,
        heartbeat_at: str | None = None,
        pending_since_now: str | None = None,
    ) -> SetTaskStatusResult | StatusWriteNotPersistedResult:
        """Update ``status``, optionally stamping the claimant columns.

        ``claimant_run_id``/``heartbeat_at`` (task 2182, PRD C4/D4) are
        optional keyword-only params. Implementations treat them as tri-state
        (a sentinel default leaves the column untouched); the protocol exposes
        them as ``None``-defaulted so callers may supply them and backends stay
        assignable to this shape.

        ``pending_since_now`` supplies the clock for the ``metadata.pending_since``
        stamp (task 3816); ``None`` means the backend reads its own clock. A
        string is used verbatim and must be shaped like
        ``fused_memory/backends/sqlite_task_backend.py::task_timestamp_now``,
        never a ``datetime.isoformat()`` string. It supplies only the clock:
        whether a stamp is owed is still the backend's transition table.

        Returns :class:`StatusWriteNotPersistedResult` instead of a fabricated
        success (task 2649) when a post-write read-back shows the status
        column did not actually take the requested value.
        """
        ...

    async def set_task_claimant(
        self,
        task_id: str,
        project_root: str,
        *,
        claimant_run_id: str | None = None,
        heartbeat_at: str | None = None,
        tag: str | None = None,
    ) -> dict:
        """Stamp/refresh/clear claimant_run_id/heartbeat_at without touching status.

        Dedicated status-untouching write path (task 2182, PRD C4/D4) — kept
        separate from ``set_task_status``, which owns the status-FSM gates.
        Tri-state per param: implementations treat a sentinel default as
        "leave untouched"; the protocol exposes ``None`` defaults so callers
        may supply them and backends stay assignable to this shape (mirrors
        ``set_task_status`` above).
        """
        ...

    async def add_task(
        self,
        project_root: str,
        prompt: str | None = None,
        title: str | None = None,
        description: str | None = None,
        details: str | None = None,
        dependencies: str | None = None,
        priority: str | None = None,
        metadata: str | None = None,
        tag: str | None = None,
        status: str = 'pending',
    ) -> AddTaskResult: ...

    async def update_task(
        self,
        task_id: str,
        project_root: str,
        prompt: str | None = None,
        metadata: str | None = None,
        append: bool | None = None,
        tag: str | None = None,
        *,
        metadata_mode: str | None = None,
        title: str | None = None,
        description: str | None = None,
        details: str | None = None,
        priority: str | None = None,
        status: str | None = None,
        dependencies: list[str] | None = None,
    ) -> UpdateTaskResult:
        """Update task metadata fields (title, description, details, priority, metadata, dependencies).

        **metadata merge semantics** — resolved by ``_resolve_metadata_mode``
        (precedence: ``metadata_mode`` > ``append`` legacy shim > default):

        * ``metadata_mode='merge'`` (default when both omitted) — shallow
          last-write-wins: ``{**existing, **incoming}``.  Omitted keys
          preserved; every supplied key overwrites wholesale.
        * ``metadata_mode='additive'`` — recursive list union+dedup,
          scalar/type-collision OLD-wins.  Required by list-append callers.
          A merge nested too deeply to compute must be refused by raising
          (e.g. ``MetadataTooDeepError``), never resolved by a fallback that
          drops stored keys (task 6248).
        * ``metadata_mode='replace'`` — whole-blob overwrite.  Bypasses the
          corrupt-blob guard; the sanctioned repair path.  It is the ONLY mode
          that can retire a key ('merge'/'additive' have no deletion
          sentinel).  It is usable on done/merged tasks provided the payload
          carries the stored ``metadata.done_provenance`` verbatim: adding,
          changing or dropping it is rejected with
          ``DoneProvenanceWriteAuthorityError`` (see the MUST below).
        * ``append=True`` (legacy shim) → 'additive'.  A bare ``append=False``
          (no ``metadata_mode``) on a metadata write is **rejected** — it used
          to silently 'replace' and wiped a live in-progress task (the task-2180
          metadata-wipe incident); pass ``metadata_mode='replace'`` to CONFIRM a
          whole-blob overwrite, or ``metadata_mode='merge'``/``append=True`` to
          merge.  Omit both to get the merge default.  ``append`` also
          independently governs details-append when ``details``/``prompt`` is
          supplied — a bare ``append=False`` with NO metadata is not rejected.
        * ``metadata_mode='merge'`` **alongside** ``append=True`` on a metadata
          write is **rejected** — the one carve-out to the precedence above.
          The pair is a contradiction ('merge' is shallow last-write-wins,
          ``append=True`` means 'additive'), and silently resolving it to
          'merge' overwrote nested keys wholesale — a task's whole
          ``memory_hints`` blob, authored entities/queries and all, replaced by
          the incoming stub (the task-3581 nested-metadata clobber).  Pass
          ``metadata_mode='additive'`` (or ``append=True`` alone) to UNION, or
          drop ``append`` to CONFIRM the shallow overwrite.  ``('replace',
          True)`` and ``('additive', False)`` are unaffected, and as with the
          task-2180 guard a details-only write (NO metadata) is not rejected.

        **Implementations MUST reject ``append=True`` combined with a non-None
        ``title``, ``description`` or ``priority`` by raising**, naming the
        offending field(s) in the message (e.g.
        ``AppendUnsupportedFieldError``, which keeps the
        ``TASKMASTER_TOOL_ERROR`` code).  Those three columns are
        REPLACE-ONLY: ``append`` governs ONLY the ``details``/``prompt``
        concatenation and the metadata mode above, and has never applied to
        them.  Accepting the pair silently OVERWROTE the column — a caller
        who believed they were extending a description destroyed the whole
        original instead, with no error and no warning, in four recorded live
        repros (the worst wiping ~17KB of authored prose that existed nowhere
        else; the task-4039 defect).  Loud over silent, exactly like the two
        metadata guards above: reject unconditionally on the flag combination,
        without consulting the stored row, so the outcome cannot depend on
        invisible state and the rejection can precede the row lookup.  The way
        to EXTEND one of these fields is a read-modify-write — read the
        current value, concatenate locally, then write the COMPLETE new value
        with ``append`` omitted.  ``dependencies`` is also replace-only but is
        deliberately NOT covered.

        **Implementations MUST reject a call that supplies none of ``prompt``,
        ``metadata``, ``title``, ``description``, ``details``, ``priority`` or
        ``dependencies``** by raising (``NoFieldsToUpdateError``, which keeps the
        ``TASKMASTER_TOOL_ERROR`` code and names those parameters).  Such a call
        can only bump ``updated_at``, and reporting it as a success hid a dropped
        argument in esc-3147-7 and esc-3671-7 (a misnamed ``metadata`` was
        ignored and the reply still said ``updated: True``).  ``task_id``,
        ``project_root``, ``tag``, ``append`` and ``metadata_mode`` do not count:
        they steer a write, they are not one.  The test is "is the argument
        ``None``", never "would a column change": ``dependencies=[]`` (clear the
        list) and ``metadata='{}'`` are real writes.  Refuse after the ``status``
        and ``metadata_mode`` value refusals and before the row lookup.

        **Implementations MUST reject a non-None ``status`` by raising** (e.g.
        ``TaskmasterError('TASKMASTER_TOOL_ERROR', …)``).  ``set_task_status``
        is the only sanctioned status writer — it enforces the terminal-exit,
        phantom-done, and done-provenance gates.  Accepting ``status`` here
        would silently bypass all three.

        **Implementations MUST NOT let update_task add, change or remove
        ``metadata.done_provenance``** — ``set_task_status`` is its only
        sanctioned writer, for the same reason.  In every mode except
        ``'replace'``, reject a payload carrying the key unconditionally, before
        the row lookup (``DoneProvenanceWriteAuthorityError``).  Under
        ``'replace'``, compare against the STORED value read in the same
        transaction as the write: admit the payload only when the key's presence
        and JSON value match the stored row exactly, and refuse a payload
        carrying the key when the stored blob does not parse.

        **Implementations MUST reject a metadata payload that is not a JSON
        object** (unparseable text, or JSON that decodes to an array, null,
        string, number or boolean) in every ``metadata_mode``, by raising (e.g.
        ``MetadataNotAnObjectError``), before the row lookup.  Such a payload
        has no keys to merge; treating it as a last-write-wins replacement
        wiped the whole stored blob, ``done_provenance`` included (task 6130).

        The ``status`` param is kept in the signature as a **reject-trap**: it
        preserves the ``status=None`` passthrough that ``server/tools.py`` and
        ``task_interceptor.py`` forward via ``**kwargs``, and it makes the
        reject-only contract explicit for future backend authors.
        """
        ...

    async def apply_defect_events(
        self,
        task_id: str,
        project_root: str,
        events: Sequence[DeclareEvent | OutcomeEvent],
        *,
        tag: str | None = None,
    ) -> DefectWriteResult:
        """Fold *events* into the task's ``defects`` / ``defect_test_retirements``, all or nothing.

        The one post-creation writer of both defect keys: the rules are
        ``fused_memory/backends/defect_records.py``'s, and the read-fold-write
        runs in one write transaction. It takes none of the interceptor's
        locks and journals nothing; its caller supplies both, as
        ``TaskInterceptor.apply_defect_events`` does for the MCP tools.
        """
        ...

    async def remove_tasks(
        self,
        ids: list[str],
        project_root: str,
        tag: str | None = None,
    ) -> RemoveTaskResult: ...

    async def add_dependency(
        self,
        task_id: str,
        depends_on: str,
        project_root: str,
        tag: str | None = None,
    ) -> DependencyResult: ...

    async def remove_dependency(
        self,
        task_id: str,
        depends_on: str,
        project_root: str,
        tag: str | None = None,
    ) -> DependencyResult: ...

    async def get_dependency_edges(
        self, project_root: str, tag: str | None = None
    ) -> dict[int, list[int]]:
        """Return ``{task_id: [depends_on, ...]}`` — the dependency edge set alone.

        Lists are sorted ascending, and a task with no dependencies is ABSENT
        from the map rather than present with an empty list.
        """
        ...

    async def validate_dependencies(
        self, project_root: str, tag: str | None = None
    ) -> ValidateDependenciesResult: ...


__all__ = ['TaskBackendProtocol']
