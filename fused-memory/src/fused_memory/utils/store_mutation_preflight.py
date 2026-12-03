"""Fail-closed preflight for in-process mutation of the shared Mem0 store (task 3686).

THE POLICY THIS ENFORCES
------------------------
**Mutating memory operations belong to the fused-memory MCP server process --
the single, unsandboxed owner of the store. An in-sandbox script must never
mutate the shared store directly.**

``.mcp.json`` declares fused-memory as
``{"type": "http", "url": "http://127.0.0.1:8002/mcp"}`` -- a separate,
long-running process. A mutation routed through an MCP tool therefore executes
OUTSIDE the calling agent's landlock confinement and is unaffected by it. A
script that constructs its own ``MemoryService`` inside an agent's process tree
gets no such protection, and that is the hole this module closes.

THE MEASURED INCIDENT
---------------------
``scripts/sweep_toolcall_xml_leak.py --apply`` was run from a sandboxed agent
session. Its repair is delete-then-re-add, and the two halves sit on different
substrates:

  * the Qdrant delete is a NETWORK call to ``localhost:6333``. Landlock governs
    the FILESYSTEM only (see ``reconciliation.sandbox_guard``, which documents
    this same asymmetry from the other direction), so the delete SUCCEEDED;
  * mem0's history write is a SQLite write under ``~/.mem0`` -- a filesystem
    operation, so it was DENIED.

The mutation split in half. Memory ``7d073281-4c5d-4ba3-a01c-3a167f4460f4`` was
removed from the store and the repaired text was never written back; it
survived only in the sweep's printed report. Because landlock cannot block the
network delete, no widening of the sandbox write-set could have made that
two-phase mutation atomic -- it would only have lowered the probability. Only
an application-level refusal BEFORE the first mutation bounds the blast radius,
which is what :func:`assert_store_mutation_allowed` does.

WHERE THIS IS ENFORCED (a rule, and a dated audit of where it holds)
--------------------------------------------------------------------
SCOPE -- what "the shared store" means in the columns below (task 4319)
------------------------------------------------------------------------
Those columns enumerate mutators of the mem0 / Qdrant / Graphiti substrate
ONLY, because this guard exists for the two-substrate tear described above and
for nothing else.

``tasks.db`` and the durable escalation queue ARE shared production state, and
they ARE mutated in-process by scripts in ``fused-memory/scripts/`` -- and they
are DELIBERATELY in neither column. Task 4319 measured both and found no tear
to prevent: each is a single substrate with no network half, and each is
already atomic or lock-first
(``sqlite_task_backend.py::SqliteTaskBackend._write_unit``'s one transaction,
which every mutating method enters through; the ``os.open(O_CREAT)`` lockfile in
``escalation/queue.py::escalation_id_lock``, the first write-requiring syscall
in every mutating queue path, taken outside any handler). A capability probe
would also be actively misleading for them: their measured failure is
MIS-TARGETING, where the target directory is writable and a probe passes
exactly when the danger is present. They get a different guard for that,
``fused_memory/utils/target_store_preflight.py`` -- a read-only check that the
target already holds records, rather than a capability probe.

The consequence, which is the point of writing this down: an audit counting
"shared production store" mutators will legitimately return a LARGER number
than one counting :func:`assert_store_mutation_allowed` call sites. Neither is
wrong, and the two must not be reconciled by widening either column. Different
failure mode -> different guard -> different population. (No count is quoted
here on purpose: a number copied into a second home is a number that drifts.)

THE RULE, for authors: if you write a code path in ``fused-memory/scripts/``
that mutates the shared store in-process -- it constructs its own
``MemoryService``, or reaches Qdrant or the graph directly -- call
:func:`assert_store_mutation_allowed` before the first mutation AND before the
scan.

COVERAGE IS NOW PARTIALLY MECHANICAL. ``tests/test_store_mutation_conformance.py``
(task 4280, landed by task 4848) enforces this rule for every script whose AST
contains a CALL-SHAPED mutation -- a distinctive mutating callee name, or a
generic verb (``delete``/``update``/``add``/``save``) on a receiver whose
dotted name hints at a substrate (``qdrant``/``mem0``/``graph``/``driver``/
``backend``) -- by requiring a call to :func:`assert_store_mutation_allowed`
imported from this module. ``PREFLIGHT_EXEMPT_SCRIPTS`` below is that check's
only escape hatch, and its entries are policed for staleness: one that stops
matching a live, unguarded candidate must be deleted, not left behind. What
follows is still a dated audit, not a live guarantee -- the check enforces
the RULE, not this prose, and it is call-shaped only. See below for what
that still misses.

GUARDED, as of task 3233 -- ``amend_stale_resume_cwd_records``,
``audit_duplicate_memories``, ``backfill_entity_standing_decision``,
``cleanup_count_snapshots``, ``cleanup_pin_queue_edges``,
``clear_false_dependency_invalidations``, ``clear_malformed_empty_memory``,
``consolidate_namespace_families``, ``delete_task_count_snapshots``,
``invalidate_fabricated_shipping_edges``,
``lane_dependency_probe``, ``migrate_cross_graph_leak``, ``normalize_topic_slugs``,
``prune_recon_cycle_summaries``, ``purge_knowlive_namespace``,
``replay_failed_mem0_intents``, ``retro_stamp_topics``,
``sweep_episode_toolcall_xml_leak``, ``sweep_orphan_flag_markers``,
``sweep_toolcall_xml_leak``, ``tag_cgl_eta_rehome_scope`` (21 call sites).
This column IS exhaustive, because CALLING this function is what "guarded"
MEANS: ``grep -rln 'assert_store_mutation_allowed(' fused-memory/scripts/
--include='*.py'`` re-derives it, and re-dates it, in one line.

Note the trailing ``(`` in that command, which task 4293 had to add. The older
bare-name spelling now over-reports by three: ``bake_off_storage_shape`` and
``cleanup_test_collections`` NAME this function in the docstring notes
explaining why they deliberately do not call it, and ``cgl_eta_auto_apply_impl``
names it in the comment explaining that it inherits the guard instead. Prose
about the rule is not conformance to it, and a re-derivation that cannot tell
them apart is not one.

GUARDED BY INHERITANCE, same date -- ``cgl_eta_auto_apply_impl``. It is the one
entry that is NOT a call site and that the grep above will never name, so it
has to be listed by hand or it reads as a gap. It has NO argparse at all: it
builds ``SimpleNamespace(apply=True)`` unconditionally and drives
``migrate_cross_graph_leak.run()``'s three-phase graph write in process, so
"under ``--apply``" does not even describe it. That single call is its entire
mutation surface, and it reaches it by EXECUTING the real
``migrate_cross_graph_leak.py`` through ``importlib.spec_from_file_location``
(never via ``sys.modules``), so migrate's probe runs for it exactly as it does
for the CLI. It carries no probe of its own on purpose -- a second one would
double-probe every run -- which makes the coverage conditional: it holds for
exactly as long as the guard stays inside migrate's ``run()``. Moved to
migrate's ``main()``/``build_arg_parser()``, this script becomes the only
unguarded bulk-apply in the tree, silently.
``tests/test_cgl_eta_auto_apply_impl.py`` pins both halves.

KNOWN UNGUARDED, same date -- as of task 4848, NONE. No shared-store mutator in
``fused-memory/scripts/`` is currently KNOWN to be unguarded.

That is a dated measurement, NOT an invariant, and it must not be restated as
one. A script added tomorrow that makes a call-shaped mutation without calling the
guard is now caught the next time the suite runs -- but the check is
call-shaped only, so it is not omniscient. Raw Cypher/SQL assembled inside a
STRING LITERAL is invisible to it: ``migrate_cross_graph_leak.py``'s graph
``DETACH DELETE`` is classified a non-candidate for exactly this reason, and
stays guarded by hand rather than by the mechanism. ``cgl_eta_auto_apply_impl``
is a second, deliberate non-candidate one level removed: its only mutation is
invoking ``migrate_cross_graph_leak.run()`` via ``importlib``, not a mutating
callee itself, so it is never flagged and carries NO allowlist entry --
being undetected and being exempt are different dispositions, and the
GUARDED BY INHERITANCE column above, not ``PREFLIGHT_EXEMPT_SCRIPTS``, is
still the only place that records it. "Guarded" also means only what the column
says -- the script's OWN mutations, from its ``run()``-level probe onward. It
does not cover the writes ``MemoryService.initialize()`` performs before
``run()`` is ever called (Graphiti index creation plus the W6-ε dup-uuid-edge
scan-and-repair), which no probe in this repo currently dominates; that gap is
systemic and is tracked by tasks 4318 and 4350. The empty column is also NOT
provably exhaustive, for two reasons that have not changed and are still
measured:

  * mutation reaches the store under too many spellings to sweep for --
    ``delete_memory``, ``update_edge``, ``delete_collection``, a raw
    ``qdrant_client.delete``, a graph ``DETACH DELETE``/``SET``, and in
    ``tag_cgl_eta_rehome_scope`` a bare ``memory.mem0.update`` -- now guarded,
    but still the example of a mutation no pattern search finds, because
    ``.update(`` also matches every dict update in the repo. What a sweep
    cannot find, it cannot report missing;
  * membership needs judgement a grep cannot make -- ``bake_off_storage_shape``
    and ``cleanup_test_collections`` also mutate unguarded, but only ever touch
    scratch ``_test_*`` substrate and never the shared store, so they are
    deliberately in neither column. Task 4293 wrote that reasoning, with the
    premises that would kill it, into each of those two files. Task 7792 added
    ``seed_scratch_reference_graph`` on the same footing: it writes only
    ``evalmem_`` graphs on the scratch FalkorDB and never touches mem0 or Qdrant.
    Task 12459 added ``falkordb_soak_shapes`` on that footing too: it refuses
    production, deletes only graphs its own run created, and never touches
    mem0 or Qdrant.

``tests/test_store_mutation_conformance.py`` is that mechanism now, for the
RULE. The three columns above are all still hand-written prose rather than
generated output, but they no longer share one disposition:

  * the GUARDED column is TRIPWIRED.
    ``test_guarded_script_census_matches_the_reviewed_column`` re-derives the
    set of guard-calling scripts from the tree and fails the moment it differs
    from a pinned census, naming THIS column as the second edit to make.
    Detected-on-change, not derived -- and emphatically not self-maintaining:
    an author who updates that test's constant without touching this column
    still ships a stale column. All the tripwire buys is that forgetting is
    LOUD. (It exists because this column drifted twice, the second time inside
    the very commit that re-dated it and re-asserted its exhaustiveness.)
  * GUARDED BY INHERITANCE and KNOWN UNGUARDED have NO tripwire, and cannot
    be given one, because neither is mechanically derivable: inheritance is a
    judgement about code reached through ``importlib``, and an empty column is
    a claim about ABSENCE, which no discovery pass can confirm. Both stay
    purely hand-checked, and keeping them accurate after a script changes is
    on the author, same as before. Do not generalise the tripwire above to
    these two.

Nor does the check reach ``MemoryService.initialize()``'s pre-``run()`` writes
(Graphiti startup maintenance) at all -- that gap is systemic, outside this
check's scope entirely, and stays tracked by tasks 4318 and 4350.

Two placement rules, which are the non-obvious part:

  * ONE probe per run, before the scan -- never one per record. MOST of the
    guarded scripts fan their deletes out through either
    ``asyncio.gather(..., return_exceptions=True)`` or a per-record
    ``except Exception``, so a per-record probe converts a run-wide denial into
    N irreversible deletions plus N log lines instead of an abort.
    (``clear_malformed_empty_memory`` is the single-target exception -- one
    required ``--memory-id``, one delete, no fan-out -- where the rule holds
    trivially.) The rule now rests on BOTH fan-out shapes rather than just
    ``gather``: every site task 4293 added is a sequential loop whose body is
    wrapped in a per-record ``except Exception``, and because
    :class:`StoreMutationUnavailable` subclasses ``RuntimeError`` those
    handlers SWALLOW a refusal raised inside the loop -- converting it into N
    error rows while the remaining records mutate, and in several of them into
    a zero exit code a caller reads as a clean run. In five of task 4293's
    eight scripts the natural-looking site -- the existing ``--apply`` gate --
    sits inside exactly such a loop, which is why placement had to be
    re-derived per script rather than pattern-matched.
  * A refusal RAISES; it does not return a report-shaped refusal. Several of
    these scripts already refuse ``--apply`` through their normal return path
    on other grounds (an empty scan, a truncated scan, a safety cap). Those are
    handled outcomes an operator can reasonably read past. A half-completed
    store mutation is not, so this refusal must not be mistakable for one.
    The guard also emits the refusal's operator-facing record itself: a call
    site passes its own ``logger=`` and an ``extra_detail=`` naming its
    mechanism (see :func:`assert_store_mutation_allowed`), and must not wrap
    the guard in an ``except StoreMutationUnavailable`` arm that logs --
    ``tests/test_store_mutation_conformance.py`` fails any guarded script
    that does.

On this section's own history, which is why it is shaped this way: an earlier
draft stated the rule as a universal, and a one-line grep disproved it -- the
policy at the top of this file had outrun the code by five call sites for a
whole task cycle, and the section written to close that gap reopened it. A
dated snapshot with a named gap survives a new script; a universal does not.
Do not tidy this back into one.

WHY A CAPABILITY PROBE, NOT AN "AM I SANDBOXED?" INFERENCE
----------------------------------------------------------
A process cannot reliably introspect its own confinement from the inside, and
there is no runtime sandbox detector in this repo. A real create-and-remove
probe is honest in both worlds: it passes wherever the mutation would actually
work (an operator shell, an unsandboxed role, the MCP server itself) and fails
wherever it would not -- with no policy table to drift out of date.

``os.access(W_OK)`` is provably insufficient here. In the measured failure
``history.db`` was mode 0644 / uid 1000, ``os.access(W_OK)`` returned True, and
SQLite even accepted ``BEGIN IMMEDIATE`` -- while creating a NEW file in the
same directory raised EACCES, because a syscall filter denied the write the
directory's own mode permitted. The repo's only other write-probe idiom
(``_var_tmp_writable`` in ``tests/reconciliation/test_recon_sandbox_guard.py``)
documents exactly this and mandates a real write attempt for the same reason.

Pure stdlib plus a lazy read of mem0's own configuration. No Qdrant, no
network, no ``MemoryService``.
"""

from __future__ import annotations

import contextlib
import logging
import os
import uuid
from pathlib import Path

__all__ = [
    'PREFLIGHT_EXEMPT_SCRIPTS',
    'StoreMutationUnavailable',
    'assert_store_mutation_allowed',
    'resolve_history_dir',
]


class StoreMutationUnavailable(RuntimeError):
    """Raised when this process cannot safely mutate the shared Mem0 store.

    CALLER CONTRACT: on this exception the caller MUST NOT begin the mutation.
    Refusing to start is the entire point -- the failure mode being prevented
    is a HALF-completed mutation (Qdrant point already deleted, history write
    denied), which destroys content that then exists nowhere but a log.

    Modelled on ``reconciliation.sandbox_guard.RemediationSandboxUnavailable``:
    same ``RuntimeError`` base, same fail-closed posture, same convention of
    stating the caller contract in the docstring rather than leaving it to the
    call site.

    The remedy is never to weaken the guard. Route the mutation through the
    fused-memory MCP server (the unsandboxed owner of the store), or re-run the
    operation from an unsandboxed operator shell.
    """


def _mem0_configured_history_db_path() -> str:
    """Return mem0's own configured ``history_db_path``.

    Imported LAZILY and isolated behind this seam for two reasons: importing
    ``mem0.configs.base`` drags in the embeddings / vector-store / LLM config
    stack and costs seconds, and the seam lets the tests pin the resolution
    contract hermetically without paying that cost or touching a real
    ``~/.mem0``.
    """
    from mem0.configs.base import MemoryConfig

    return MemoryConfig().history_db_path


def resolve_history_dir() -> Path:
    """Resolve the directory holding mem0's history database.

    Derived from mem0's own configuration, never hardcoded. ``mem0.configs.base``
    computes ``mem0_dir = os.environ.get('MEM0_DIR') or ~/.mem0`` and derives
    ``history_db_path`` from it -- but it does so at IMPORT time, so a
    ``MEM0_DIR`` set later in the process would be silently ignored by a plain
    re-read of the configured default. ``MEM0_DIR`` is therefore consulted here
    at CALL time and takes precedence, with the configured ``history_db_path``
    as the fallback.

    Hardcoding ``~/.mem0`` would be worse than useless: under a redirected
    ``MEM0_DIR`` the guard would probe a directory mem0 is not using and report
    "mutation is safe" about the wrong filesystem location.
    """
    env_dir = os.environ.get('MEM0_DIR')
    if env_dir:
        return Path(env_dir).expanduser()
    return Path(_mem0_configured_history_db_path()).expanduser().parent


def _create_probe_file(path: Path) -> None:
    """Create *path* exclusively, then leave it for the caller to unlink.

    ``O_CREAT | O_EXCL`` so the probe can never truncate a pre-existing file --
    the target directory holds live production state. Isolated as a seam so a
    test can simulate the measured EACCES without needing a genuinely
    write-denied directory (which is not reproducible portably, and is a no-op
    when the suite runs as root).
    """
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)


def _refusal_record_message(
    *, operation: str, history_dir: Path, extra_detail: str | None, cause: OSError
) -> str:
    """Compose the operator-facing ERROR record for a refused *operation*.

    Every guarded script used to hand-copy this prose into its own
    ``except StoreMutationUnavailable`` arm, and the copies drifted. Only the
    marker, the diagnosis, the remedy and the ``--apply`` tail are shared; the
    one script-specific part is *extra_detail*, spliced in after "so" and
    ended here with exactly one full stop, whatever the caller wrote.
    """
    ending = f', so {extra_detail.rstrip().rstrip(".")}.' if extra_detail else '.'
    diagnosis = (
        f'{operation}: NOT started (fail-closed) -- this process cannot write '
        f"mem0's history directory {str(history_dir)!r}{ending}"
    )
    return (
        f'{diagnosis} Route this operation through the fused-memory MCP server '
        f'(the unsandboxed owner of the store), or re-run from an unsandboxed '
        f"operator shell. To obtain this run's report safely from anywhere, "
        f're-run without --apply. ({cause!r})'
    )


def assert_store_mutation_allowed(
    *,
    operation: str,
    logger: logging.Logger | None = None,
    extra_detail: str | None = None,
) -> None:
    """Refuse *operation* unless this process can actually write mem0's history dir.

    Probes real capability by creating a uniquely-named file in the resolved
    history directory and removing it again. Catches ANY OS-level refusal, not
    just ``PermissionError``: a syscall filter surfaces as EACCES, a missing
    directory as ENOENT, a read-only bind mount as EROFS. All three mean the
    mutation must not begin.

    A missing directory raises rather than passing -- an environment where
    mem0's history directory does not exist is an unknown one, not a permissive
    one, and silently proceeding is the failure mode this module exists to
    prevent.

    Args:
        operation: Human-readable name of the mutation being gated (e.g.
            ``'sweep_toolcall_xml_leak --apply'``). Echoed into the refusal
            message so an operator can tell WHICH operation was refused.
        logger: The CALLER's own logger. When given, a refusal emits exactly
            one ERROR record through it -- naming the operation, the probed
            directory and the probe's error -- before raising. It is the
            caller's rather than this module's because, in most guarded
            scripts, that record is the only diagnosis an operator sees.
            Omitted, nothing is logged. CALLER CONTRACT: the record tells the
            operator to re-run without ``--apply``, so pass a logger only when
            *operation* is the ``--apply`` mode of a dry-run-by-default script.
        extra_detail: This script's own part of that record: the mechanism by
            which its mutation would split in half, plus its "nothing was X'd"
            clause, read as a continuation after "so". Its final full stop is
            optional; the record supplies exactly one. CALLER CONTRACT: never
            restate the shared remedy or the ``--apply`` tail, which the
            record already carries. Only the record reads it, so it requires
            *logger*.

    Raises:
        StoreMutationUnavailable: When the probe cannot be created. The caller
            MUST NOT begin the mutation. Raised the same whether or not a
            *logger* was given.
        ValueError: When *extra_detail* is given without *logger*. Checked
            before the probe, so a miswired call site fails on every run rather
            than only on the rare refused one.
    """
    if extra_detail is not None and logger is None:
        raise ValueError(
            f'assert_store_mutation_allowed(operation={operation!r}) was given '
            f'extra_detail without a logger; only the record emitted through '
            f"the caller's logger reads extra_detail, so it would be silently "
            f"discarded. Pass the calling module's logger, or drop extra_detail."
        )

    history_dir = resolve_history_dir()
    probe = history_dir / f'.store-mutation-probe-{uuid.uuid4().hex}'
    try:
        _create_probe_file(probe)
    except OSError as exc:
        if logger is not None:
            logger.error(
                _refusal_record_message(
                    operation=operation,
                    history_dir=history_dir,
                    extra_detail=extra_detail,
                    cause=exc,
                )
            )
        raise StoreMutationUnavailable(
            f'Refusing to begin {operation!r}: this process cannot create files in '
            f"mem0's history directory {str(history_dir)!r} ({exc!r}). "
            f'SQLite must create a rollback journal beside history.db, so a '
            f"directory that denies file creation makes mem0's history write "
            f'fail with "attempt to write a readonly database" -- while a Qdrant '
            f'delete, being a NETWORK call, still succeeds. That splits a '
            f'delete-then-re-add in half and destroys content. Mutating memory '
            f'operations must go through the fused-memory MCP server (the '
            f'unsandboxed owner of the store); an in-sandbox script must never '
            f'mutate the shared store directly.'
        ) from exc
    finally:
        # Unconditional cleanup: the probe is scratch, never residue. A failed
        # create leaves nothing to remove, hence the suppressed OSError.
        with contextlib.suppress(OSError):
            probe.unlink()


# ---------------------------------------------------------------------------
# The static conformance check's escape hatch (task 4280 / 4848)
# ---------------------------------------------------------------------------
#
# tests/test_store_mutation_conformance.py asserts that every script under
# fused-memory/scripts/ whose AST contains a mutating call (see that module's
# docstring for the exact two-tier definition) also calls
# assert_store_mutation_allowed. This dict is its ONLY escape hatch. It lives
# HERE, beside the guard, rather than in the test module, for the same reason
# this file's docstring carries the hand-maintained GUARDED /
# GUARDED-BY-INHERITANCE / KNOWN-UNGUARDED audit as its main content: this
# module IS the repo's self-audit surface, so keeping the machine-checked
# exemption set one edit away from the prose audit is what keeps the two from
# drifting apart the way the policy claim drifted from the code for a whole
# task cycle before task 4293 caught it. It also makes the exemptions
# importable by a future non-pytest consumer (an operator audit script, a
# hooks/project-checks lint) rather than trapped behind a test module.
#
# The VALUE TYPE is what forces a justification: a bare set could not hold
# one, but a str value can be inspected, and
# tests/test_store_mutation_conformance.py's anti-rot suite polices that it
# is non-empty, still accurate, and matches this exact key set -- so entries
# cannot merely accumulate. Keyed by bare filename, not line number: line
# numbers churn on every unrelated edit and would rot silently.
PREFLIGHT_EXEMPT_SCRIPTS: dict[str, str] = {
    'bake_off_storage_shape.py': (
        "Its two unprobed mutations (drop_collections's delete_collection, "
        "seed_arm's backend.add) are bounded to scratch substrate: the "
        'collection prefix is force-set from the reaper\'s own '
        'load_cleanup_script().E2_BAKEOFF_PREFIX on the run\'s own config '
        "copy, and no CLI flag reaches it (--project-suffix moves only the "
        "suffix), so neither call can be pointed at a 'fused'-prefixed "
        'production collection; run_bake_off also sets '
        'config.mem0.persist_history=False on that same copy, so every arm\'s '
        'mem0 instance keeps its history in a private in-memory DB and writes '
        'no shared SQLite history either. Measured against this file as it '
        'stands (task 4293 for the collection prefix, task 6100 for the '
        'history), not a standing exemption: it dies the moment a '
        'CLI flag reaches the collection prefix, or run_bake_off stops turning '
        'config.mem0.persist_history off. Does not cover the live path\'s '
        'MemoryService.initialize() call (Graphiti startup maintenance '
        'against production FalkorDB) -- that residual is unaddressed here '
        'and stays tracked by tasks 4318 and 4350.'
    ),
    'cleanup_test_collections.py': (
        'Blast radius is statically bounded: only collection names starting '
        'with a member of PREFIXES are deleted, and the production '
        "'fused' collection_prefix default cannot match one. It never "
        'constructs a MemoryService, so it writes no mem0 SQLite history '
        'and needs none of the capability this probe tests for. It is also '
        'an unattended cron job contracted to always exit 0 -- every '
        "failure path here is a bare `return`, never `sys.exit` -- and this "
        'probe refuses by raising, which would break that contract. '
        'Measured against this file as it stands (task 4293), not a '
        'standing exemption: it dies the moment this script constructs a '
        'MemoryService, or any input can widen PREFIXES past its two '
        'test-only names.'
    ),
    'seed_scratch_reference_graph.py': (
        'Its unprobed mutations (RESTORE of the copy, graph.delete() of that '
        'same fresh copy when verification fails, and SAVE) are FalkorDB-only '
        'and bounded to the scratch server: the target comes from '
        'scratch_falkordb_from_env, which raises ProductionFalkorDBTarget for '
        'production, and every graph name passes require_scratch_name '
        "(evalmem_ only). RESTORE never uses REPLACE and refuses a name the "
        'target already holds, so it cannot overwrite anything. It constructs '
        'no MemoryService and no Qdrant client, so it writes no mem0 SQLite '
        'history and needs none of the capability this probe tests for. '
        'Measured against this file as it stands (task 7792), not a standing '
        'exemption: it dies the moment this script gains a MemoryService or a '
        'Qdrant client, its target can resolve to production, or a graph name '
        'can bypass require_scratch_name.'
    ),
    'falkordb_soak_shapes.py': (
        'Its unprobed mutations (index creation, Entity/RELATES_TO writes and '
        'graph.delete()) are FalkorDB-only and bounded to a non-production '
        'soak server: require_soak_endpoint raises ProductionFalkorDBTarget '
        'before any connection is made, and both commands refuse to start on a '
        'graph name the server already holds (_refuse_existing), so each '
        'graph.delete() removes a graph this run created. It constructs no '
        'MemoryService and no Qdrant client, so it writes no mem0 SQLite '
        'history and needs none of the capability this probe tests for. '
        'Measured against this file as it stands (task 12459), not a standing '
        'exemption: it dies the moment this script gains a MemoryService or a '
        'Qdrant client, its target can resolve to production, or it deletes a '
        'graph it did not create.'
    ),
}
