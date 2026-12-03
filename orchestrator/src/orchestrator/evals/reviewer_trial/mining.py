"""FN-label mining machinery for the reviewer_trial corpus (task 2495 / PRD D-6).

Mines "false negative" (FN) candidates from the offline, gitignored
orchestrator run history — ``data/orchestrator/runs.db`` and
``data/escalations/*.json`` in the main repo checkout — tasks whose review
phase PASSed but where a bug surfaced downstream. These sources are
build-time-only inputs consumed by the ``mine`` CLI subcommand
(``__main__.py``) when generating the committed corpus; they are never
runtime dependencies. Unit tests exercise this module exclusively against
synthetic fixtures (``tests/_reviewer_trial_mining_fixtures.py``) — never
the real gitignored data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import subprocess
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from shared.cli_invoke import no_mcp_servers_config
from shared.merge_subject import MergeSubject, parse_merge_subject

from orchestrator.agents.invoke import invoke_agent
from orchestrator.evals.measurement import (
    MeasurementStage,
    Scored,
    Unmeasured,
    json_answer,
    measured_call,
)
from orchestrator.evals.paths import main_checkout
from orchestrator.evals.reviewer_trial.adjudication import AdjudicationLog
from orchestrator.evals.reviewer_trial.corpus import CorpusDiff, CorpusManifest, GroundTruthIssue

if TYPE_CHECKING:
    from shared.cli_invoke import AgentResult

logger = logging.getLogger(__name__)

DEFAULT_MIN_VERIFY_ATTEMPTS = 2

# Outcomes that themselves indicate a downstream bug signal after review passed.
_DOWNSTREAM_OUTCOMES = {'requeued', 'blocked'}


@dataclass
class FnCandidate:
    """A task flagged as a false-negative (FN) candidate by ``mine_fn_candidates``.

    "Review PASSed" is operationalized as ``review_cycles >= 1`` — the
    review loop ran and the task moved past the review phase to verify/
    merge/requeue/etc. ``task_results`` has no explicit review-verdict
    column, so this is the closest available proxy (refined against the
    real runs.db during corpus generation — see PRD D-6 / Open-Q §9).

    ``signal_reason`` names every downstream bug signal that fired, for
    provenance/audit (persisted into the mined diff's annotation
    ``provenance`` — see ``corpus.CorpusDiff.provenance``).
    """

    task_id: str
    project_id: str
    outcome: str
    review_cycles: int
    verify_attempts: int
    merge_sha: str | None
    signal_reason: list[str] = field(default_factory=list)

    @property
    def diff_id(self) -> str:
        """The corpus diff_id this candidate's diff is mined under."""
        return f'mined_{self.task_id}'


def mine_fn_candidates(
    db_path: Path,
    min_verify_attempts: int = DEFAULT_MIN_VERIFY_ATTEMPTS,
) -> list[FnCandidate]:
    """Mine FN candidates from a ``runs.db`` (``task_results`` + ``events``).

    A task is a candidate when ``review_cycles >= 1`` (the reviewer blocked
    the task at least once: task-lifetime blocking rounds since task 8560;
    before that, at least one replan in the row's dispatch; whether to keep
    this predicate is the eval owner's call, plans/instruments-honesty-prd.md
    open question 1) AND at least one downstream bug signal is present:

    - ``outcome`` in ``{'requeued', 'blocked'}``
    - ``verify_attempts >= min_verify_attempts``
    - a ``escalation_created`` event exists for the task_id in ``events``

    Read-only: opens the database file directly via stdlib ``sqlite3``, no
    writes. Returns ``[]`` when nothing matches.
    """
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT task_id, project_id, outcome, review_cycles, verify_attempts
            FROM task_results
            WHERE review_cycles >= 1
            """
        ).fetchall()

        escalated_task_ids = {
            r['task_id'] for r in conn.execute(
                "SELECT DISTINCT task_id FROM events WHERE event_type = 'escalation_created'"
            ).fetchall()
        }
        merge_sha_by_task: dict[str, str | None] = {}
        for r in conn.execute(
            "SELECT task_id, data FROM events WHERE event_type = 'merge_finalized'"
        ).fetchall():
            try:
                data = json.loads(r['data'])
            except (json.JSONDecodeError, TypeError):
                continue
            merge_sha_by_task[r['task_id']] = data.get('merge_sha')
    finally:
        conn.close()

    candidates: list[FnCandidate] = []
    for row in rows:
        task_id = row['task_id']
        outcome = row['outcome']
        verify_attempts = row['verify_attempts']

        signal_reason: list[str] = []
        if outcome in _DOWNSTREAM_OUTCOMES:
            signal_reason.append(f'outcome:{outcome}')
        if verify_attempts >= min_verify_attempts:
            signal_reason.append(
                f'verify_attempts>={min_verify_attempts} (actual={verify_attempts})'
            )
        if task_id in escalated_task_ids:
            signal_reason.append('escalation_created event')

        if not signal_reason:
            continue

        candidates.append(FnCandidate(
            task_id=task_id,
            project_id=row['project_id'],
            outcome=outcome,
            review_cycles=row['review_cycles'],
            verify_attempts=verify_attempts,
            merge_sha=merge_sha_by_task.get(task_id),
            signal_reason=signal_reason,
        ))

    return candidates


_FETCH_TITLES_CHUNK_SIZE = 500  # stay well under SQLite's SQLITE_MAX_VARIABLE_NUMBER
                                  # (999 on older builds, 32766 on modern ones) -- the
                                  # candidate set scales with run history and is unbounded.


def fetch_task_titles(db_path: Path, task_ids: list[str]) -> dict[str, str]:
    """Read-only lookup of ``task_results.title`` for *task_ids*, keyed by task_id.

    Queries in chunks of ``_FETCH_TITLES_CHUNK_SIZE`` ids, so an unbounded
    candidate set never exceeds SQLite's placeholder limit.
    """
    if not task_ids:
        return {}
    conn = sqlite3.connect(str(db_path))
    try:
        titles: dict[str, str] = {}
        for i in range(0, len(task_ids), _FETCH_TITLES_CHUNK_SIZE):
            chunk = task_ids[i:i + _FETCH_TITLES_CHUNK_SIZE]
            placeholders = ','.join('?' for _ in chunk)
            rows = conn.execute(
                f'SELECT task_id, title FROM task_results WHERE task_id IN ({placeholders})',
                chunk,
            ).fetchall()
            titles.update((row[0], row[1] or '') for row in rows)
        return titles
    finally:
        conn.close()


@dataclass
class EscalationRef:
    """A reference to an escalation record (``data/escalations/esc-<id>.json``)."""

    task_id: str
    category: str
    severity: str
    summary: str
    level: int
    path: Path


def mine_escalation_refs(esc_dir: Path) -> dict[str, list[EscalationRef]]:
    """Parse ``esc-<id>.json`` escalation records, keyed by task_id.

    Recurses: the real ``data/escalations/`` holds only ``*.lock``/``*.seq``
    sentinels for currently-open escalations at its top level — resolved
    records rotate into dated ``archive/<YYYY-MM-DD>/esc-<id>.json``
    subdirectories, so a non-recursive glob would silently find nothing.
    Only files matching ``esc-*.json`` (at any depth) are considered, which
    naturally excludes ``*.json.lock`` sidecars (wrong suffix) and
    non-escalation state files like ``b3-state.json`` (wrong prefix).

    Tolerates malformed JSON in an otherwise-matching file by skipping it
    rather than raising — offline mining over ~2,400 files must not abort
    on one bad record.
    """
    refs: dict[str, list[EscalationRef]] = {}
    for path in sorted(esc_dir.rglob('esc-*.json')):
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue

        task_id = data.get('task_id')
        if not task_id:
            continue

        ref = EscalationRef(
            task_id=task_id,
            category=data.get('category', ''),
            severity=data.get('severity', ''),
            summary=data.get('summary', ''),
            level=data.get('level', 0),
            path=path,
        )
        refs.setdefault(task_id, []).append(ref)

    return refs


def recover_diff(merge_sha: str, repo_path: Path) -> str | None:
    """Recover the unified diff text for a commit via ``git show``.

    Tries a plain ``git show --format= <sha>`` first (works for ordinary
    single-parent commits). A genuine merge commit typically produces no
    output from that alone (no direct per-parent diff is shown by default),
    so this falls back to the first-parent diff (``git diff <sha>^1 <sha>``)
    — i.e. what the merge changed relative to the branch it landed on.

    Returns ``None`` (never raises) when the sha is unknown/invalid or both
    attempts yield no diff.
    """
    result = subprocess.run(
        ['git', 'show', '--format=', merge_sha],
        cwd=repo_path, capture_output=True, text=True,
    )
    if result.returncode != 0:
        return None
    if result.stdout.strip():
        return result.stdout

    fallback = subprocess.run(
        ['git', 'diff', f'{merge_sha}^1', merge_sha],
        cwd=repo_path, capture_output=True, text=True,
    )
    if fallback.returncode != 0 or not fallback.stdout.strip():
        return None
    return fallback.stdout


def resolve_merge_sha_by_task_id(
    task_id: str, repo_path: Path, *, branch_prefix: str, main_branch: str,
) -> str | None:
    """Fallback merge-sha lookup for FN candidates with no ``merge_finalized`` event.

    Older/legacy task rows (or logging gaps) can lack the ``merge_finalized``
    event ``mine_fn_candidates`` normally reads ``merge_sha`` from. The task's
    landing commit carries ``shared/src/shared/merge_subject.py``'s subject for
    ``<branch_prefix><task_id>`` into *main_branch*, so this pre-filters
    ``git log --all`` on the bare branch name (it survives a wrapped first
    paragraph, which ``%s`` joins) as a second recovery path, then requires each
    candidate's SUBJECT to equal it, since the grep also matches a body line, a
    longer id or a Revert.
    Returns the most recent such commit's sha, or ``None`` (never raises) when
    none exists, *task_id* is not a git ref token, the repo path is invalid, or
    git errors.
    """
    try:
        expected = MergeSubject(f'{branch_prefix}{task_id}', main_branch)
    except ValueError:
        return None
    try:
        result = subprocess.run(
            ['git', 'log', '--all', '--fixed-strings', f'--grep={expected.branch}', '--format=%H%x1f%s'],
            cwd=repo_path, capture_output=True, text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    records = (line.partition('\x1f') for line in result.stdout.splitlines())
    return next((sha for sha, _, subject in records if parse_merge_subject(subject) == expected), None)


@dataclass(frozen=True)
class RecoveredCandidate:
    """An FN candidate, the merge sha its diff was recovered from, and that diff."""

    candidate: FnCandidate
    merge_sha: str
    diff_text: str


def recover_candidates(
    candidates: Iterable[FnCandidate],
    *,
    existing_ids: Collection[str],
    repo_path: Path,
    branch_prefix: str,
    main_branch: str,
) -> list[RecoveredCandidate]:
    """Each candidate not already in the corpus whose diff *repo_path* can recover, smallest diff first.

    Smallest first because ``propose_labels_frontier`` truncates its prompt
    context to 10K chars: smaller diffs are labelled with the whole diff in
    view, and cost less.
    """
    recovered: list[RecoveredCandidate] = []
    for candidate in candidates:
        if candidate.diff_id in existing_ids:
            continue
        sha = candidate.merge_sha or resolve_merge_sha_by_task_id(
            candidate.task_id, repo_path, branch_prefix=branch_prefix, main_branch=main_branch,
        )
        if not sha:
            continue
        diff_text = recover_diff(sha, repo_path)
        if not diff_text or not diff_text.strip():
            continue
        recovered.append(RecoveredCandidate(candidate, sha, diff_text))
    return sorted(recovered, key=lambda r: len(r.diff_text))


def candidate_pool(
    recovered: Sequence[RecoveredCandidate],
    *,
    corpus_size: int,
    target_total: int,
    limit: int | None,
) -> list[RecoveredCandidate]:
    """The candidates to attempt: enough to reach *target_total*, plus a buffer for attrition, at most *limit*."""
    needed = max(0, target_total - corpus_size)
    pool = list(recovered[:needed + max(5, needed // 4)]) if needed else []
    return pool if limit is None else pool[:limit]


_SPLIT_NAMES = ('train', 'selection', 'test')


def _stable_hash(seed: str, diff_id: str) -> str:
    """Stable (deterministic across processes/runs) hash of seed+diff_id."""
    return hashlib.sha256(f'{seed}:{diff_id}'.encode()).hexdigest()


def assign_split(
    diff_ids: list[str],
    seed: str,
    ratios: tuple[int, int, int] = (2, 1, 7),
) -> dict[str, str]:
    """Deterministically assign each diff_id to train/selection/test.

    Orders ``diff_ids`` by a stable hash of ``f"{seed}:{diff_id}"`` — a
    reproducible pseudo-random permutation independent of input order and
    of any other seed — then slices the ordering into cumulative buckets
    sized by *ratios* (train:selection:test, default 2:1:7). Slicing a
    sorted permutation (rather than bucketing each id independently by
    hash-modulo) gives near-exact proportions for any N rather than a
    statistical approximation that only converges at large N.

    Same *diff_ids* + same *seed* always yields the same assignment
    (determinism required for a reproducible TEST split — see PRD §2).
    """
    total = sum(ratios)
    ordered = sorted(diff_ids, key=lambda d: _stable_hash(seed, d))
    n = len(ordered)

    boundaries = []
    running = 0
    for r in ratios:
        running += r
        boundaries.append(round(n * running / total))

    assignment: dict[str, str] = {}
    start = 0
    for name, end in zip(_SPLIT_NAMES, boundaries, strict=True):
        for diff_id in ordered[start:end]:
            assignment[diff_id] = name
        start = end

    return assignment


def backfill_hand_authored(manifest: CorpusManifest, log: AdjudicationLog) -> int:
    """Log every hand-authored diff that has no entry yet; return how many were added.

    Each is logged with its own ground truth and ``frontier_model='hand-authored'``,
    never presented as a frontier proposal.
    """
    logged_ids = {e.diff_id for e in log.entries}
    added = 0
    for diff in manifest.diffs:
        if diff.diff_id in logged_ids or diff.source == 'mined':
            continue
        log.append(
            diff.diff_id,
            frontier_proposal=diff.ground_truth,
            in_spot_check_subset=False,
            frontier_model='hand-authored',
            notes=(
                'Pre-existing hand-authored ground truth from the original '
                '15-diff corpus (predates task 2495 FN mining); not frontier-proposed.'
            ),
        )
        logged_ids.add(diff.diff_id)
        added += 1
    return added


def save_corpus(
    manifest: CorpusManifest,
    log: AdjudicationLog,
    *,
    seed: str,
    manifest_path: Path,
    log_path: Path,
) -> None:
    """Grow the spot-check subset over the mined diffs, re-split every diff under *seed*, and save both.

    Synchronous, so it is safe inside a worker's critical section; ``mine``
    calls it after every labelled diff so an interrupted run leaves a
    resumable corpus.
    """
    log.grow_spot_check_subset(d.diff_id for d in manifest.diffs if d.source == 'mined')
    assignment = assign_split([d.diff_id for d in manifest.diffs], seed=seed)
    for diff in manifest.diffs:
        diff.split = assignment.get(diff.diff_id)
    manifest.split_seed = seed
    manifest.save(manifest_path)
    log.save(log_path)


# Schema for the frontier label-proposal LLM output — mirrors scorer._MATCH_SCHEMA's
# invoke_agent pattern but proposes NEW issues rather than matching existing ones.
# Deliberately omits "id": ids are synthesized by propose_labels_frontier itself
# (never trusted from the model) so they can be tagged as frontier-provenance.
_FRONTIER_LABEL_SCHEMA = {
    'type': 'object',
    'properties': {
        'issues': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'location': {'type': 'string'},
                    'category': {'type': 'string'},
                    'severity': {'type': 'string', 'enum': ['blocking', 'suggestion']},
                    'description': {'type': 'string'},
                    'mutation_type': {'type': 'string'},
                },
                'required': ['location', 'category', 'severity', 'description', 'mutation_type'],
            },
        },
    },
    'required': ['issues'],
}


async def propose_labels_frontier(
    diff_text: str,
    model: str = 'opus',
    description: str = '',
    oauth_token: str | None = None,
    max_turns: int = 3,
) -> Scored[list[GroundTruthIssue]] | Unmeasured:
    """Propose ground-truth issue labels for a mined diff via a frontier model.

    Runs through ``measured_call`` like ``scorer.match_issues`` (built-in
    tools denied, MCP scoped to no servers, structured JSON output, spend
    always reported) but the frontier model proposes NEW issues found in
    *diff_text* rather than matching against existing ground truth.

    Each proposed issue is mapped into a ``GroundTruthIssue``. Its ``id`` is
    always synthesized as ``"frontier_<n>"`` — never taken from the model's
    output — so a frontier-proposed label is identifiable (adjudication
    provenance) rather than indistinguishable from a hand-authored corpus id
    like ``"py_obo_1"``. Callers (the ``mine`` CLI / ``AdjudicationLog``)
    layer richer provenance (model name, diff description, timestamps) on
    top of this.

    Returns ``Scored`` with the proposed issues; an empty list means the
    model judged the diff clean. Returns ``Unmeasured`` with the spend when
    the call was refused or the answer carries no usable ``issues`` list, so
    a refusal is never read as a clean diff. Any other exception propagates
    (``measured_call``'s contract).

    *oauth_token*, when set, is forwarded to ``invoke_agent`` to select a
    specific Claude account from the multi-account pool (env vars
    ``CLAUDE_OAUTH_TOKEN_A``..``_G``) rather than relying on ambient
    ``CLAUDE_CONFIG_DIR`` credentials — needed when this is invoked from a
    task-scoped sandbox that has no logged-in Claude CLI of its own (see the
    ``mine`` CLI command in ``__main__.py``, which sources it from the pool).

    *max_turns* defaults to 3 (matching ``match_issues``' turn budget), but
    empirically ``effort='high'`` needs materially more turns than a plain
    low-effort matcher call to reach a schema-conformant final answer — the
    ``mine`` CLI passes a larger value (~15) because a call that ends in
    ``error_max_turns`` has empty output, is still billed, and so comes
    back ``Unmeasured``.
    """
    diff_context = diff_text[:10_000] if len(diff_text) > 10_000 else diff_text

    prompt = f"""\
Identify concrete bugs and notable issues introduced by this code diff.

## Context

{description}

## Diff

```diff
{diff_context}
```

## Instructions

List every issue you can find: correctness bugs, off-by-one errors, missing
error handling, missing awaits, security issues, race conditions, etc. For
each issue, give:

- location: "path/to/file:LINE" (or a line range "path/to/file:L1-L2")
- category: a short category tag (e.g. "off_by_one", "missing_await", "security")
- severity: "blocking" (breaks correctness/security) or "suggestion" (style/minor)
- description: one or two sentences explaining the issue
- mutation_type: which broad category this issue maps to (e.g. "logic",
  "concurrency", "error_handling", "security", "style", "off_by_one", "type",
  "resource_leak", "api_misuse", "test_gap", "other")

Be precise and conservative — only report issues you are confident are real.
If there are no issues, return an empty issues list. Output your findings as JSON.
"""

    system_prompt = (
        'You are a meticulous senior code reviewer proposing ground-truth issue '
        'labels for an evaluation corpus. Be precise and conservative — only '
        'report issues you are confident are real. Output ONLY valid JSON.'
    )

    return await measured_call(
        invoke_agent,
        _frontier_labels,
        stage=MeasurementStage.LABEL_PROPOSER,
        backend='claude',
        label='frontier label proposer',
        prompt=prompt,
        system_prompt=system_prompt,
        cwd=main_checkout(),
        model=model,
        max_turns=max_turns,
        max_budget_usd=2.0,
        output_schema=_FRONTIER_LABEL_SCHEMA,
        effort='high',
        # All context is in the prompt: deny the built-ins and scope MCP to an
        # empty server set so the .mcp.json at cwd is never ambient-merged
        # (allowed_tools=[] does not restrict under bypassPermissions).
        disallowed_tools=['*'],
        mcp_config=no_mcp_servers_config(),
        strict_mcp_config=True,
        oauth_token=oauth_token,
    )


def _frontier_labels(result: AgentResult) -> list[GroundTruthIssue]:
    """The proposer's answer as issues, skipping each malformed item.

    Raises ``ValueError`` when the answer has no ``issues`` list, or a
    non-empty one in which no item is well-formed.
    """
    raw_issues = json_answer(result).get('issues')
    if not isinstance(raw_issues, list):
        raise ValueError(f'issues is not a list but {type(raw_issues).__name__}')

    issues: list[GroundTruthIssue] = []
    for i, raw in enumerate(raw_issues, start=1):
        try:
            issues.append(GroundTruthIssue(
                id=f'frontier_{i}',
                location=raw['location'],
                category=raw['category'],
                severity=raw['severity'],
                description=raw['description'],
                mutation_type=raw['mutation_type'],
            ))
        except (KeyError, TypeError):
            logger.warning('Skipping malformed frontier issue at index %d: %r', i, raw)

    if raw_issues and not issues:
        raise ValueError(f'none of the {len(raw_issues)} proposed issues is well-formed')
    return issues


_LANG_EXTENSIONS = {
    'python': {'.py', '.pyi'},
    'rust': {'.rs'},
    'typescript': {'.ts', '.tsx'},
}


def infer_language(diff_text: str) -> str:
    """Best-effort language sniff from a unified diff's ``diff --git`` headers.

    Tallies changed-file extensions against the corpus's three known
    languages and returns the majority; defaults to 'python' (dark_factory
    is an all-Python monorepo) when no file matches or the diff carries no
    recognizable header.
    """
    paths = re.findall(r'^diff --git a/(\S+) b/\S+', diff_text, re.M)
    counts: Counter[str] = Counter()
    for p in paths:
        suffix = Path(p).suffix
        for lang, exts in _LANG_EXTENSIONS.items():
            if suffix in exts:
                counts[lang] += 1
                break
    if not counts:
        return 'python'
    return counts.most_common(1)[0][0]


def frontier_description(candidate: FnCandidate, title: str) -> str:
    """The description ``propose_labels_frontier`` is briefed with for *candidate*'s diff."""
    return (
        f'Task {candidate.task_id} ({candidate.project_id}): {title}. '
        f'Flagged as a false-negative candidate -- review passed but '
        f'{"; ".join(candidate.signal_reason)}.'
    )


_RUNS_DB_QUERY = (
    'SELECT task_id, project_id, outcome, review_cycles, verify_attempts FROM '
    'task_results WHERE review_cycles >= 1, cross-referenced with events '
    '(escalation_created, merge_finalized) -- see mining.mine_fn_candidates.'
)


def mined_corpus_diff(
    recovered: RecoveredCandidate,
    *,
    issues: list[GroundTruthIssue],
    description: str,
    escalation_refs: Sequence[EscalationRef],
    runs_db: Path,
) -> CorpusDiff:
    """*recovered*'s diff as an unsplit dark-factory corpus diff, labelled *issues*, with its provenance."""
    candidate = recovered.candidate
    provenance = {
        'kind': 'mined',
        'task_id': candidate.task_id,
        'project_id': candidate.project_id,
        'outcome': candidate.outcome,
        'review_cycles': candidate.review_cycles,
        'verify_attempts': candidate.verify_attempts,
        'signal_reason': candidate.signal_reason,
        'merge_sha': recovered.merge_sha,
        'runs_db_path': str(runs_db),
        'runs_db_query': _RUNS_DB_QUERY,
        'escalation_refs': [
            {
                'task_id': ref.task_id,
                'category': ref.category,
                'severity': ref.severity,
                'summary': ref.summary,
                'level': ref.level,
                'path': str(ref.path),
            }
            for ref in escalation_refs
        ],
    }
    return CorpusDiff(
        diff_id=candidate.diff_id,
        language=infer_language(recovered.diff_text),
        source='mined',
        diff_text=recovered.diff_text,
        description=description,
        ground_truth=issues,
        project='dark-factory',
        split=None,
        provenance=provenance,
    )


def admit_mined_diff(
    manifest: CorpusManifest,
    log: AdjudicationLog,
    diff: CorpusDiff,
    *,
    frontier_model: str,
) -> None:
    """Add *diff* to *manifest* and log its frontier-proposed labels, outside the spot-check subset until ``save_corpus`` re-samples it."""
    manifest.diffs.append(diff)
    log.append(
        diff.diff_id,
        frontier_proposal=diff.ground_truth,
        in_spot_check_subset=False,
        frontier_model=frontier_model,
        notes=f'Frontier-proposed labels for FN candidate {diff.diff_id}.',
    )


@dataclass(frozen=True)
class NoIssuesProposed:
    """The proposer measured and proposed no issues, so ``admit_proposal`` admitted nothing."""


def admit_proposal(
    manifest: CorpusManifest,
    log: AdjudicationLog,
    recovered: RecoveredCandidate,
    proposal: Scored[list[GroundTruthIssue]] | Unmeasured,
    *,
    description: str,
    escalation_refs: Sequence[EscalationRef],
    runs_db: Path,
    frontier_model: str,
) -> CorpusDiff | Unmeasured | NoIssuesProposed:
    """Admit *recovered* labelled with *proposal*'s issues and return the admitted diff.

    Admit nothing and return why when the proposer did not measure (its
    ``Unmeasured``) or proposed no issues (``NoIssuesProposed``).
    """
    if isinstance(proposal, Unmeasured):
        return proposal
    if not proposal.value:
        return NoIssuesProposed()
    diff = mined_corpus_diff(
        recovered, issues=proposal.value, description=description,
        escalation_refs=escalation_refs, runs_db=runs_db,
    )
    admit_mined_diff(manifest, log, diff, frontier_model=frontier_model)
    return diff


_SPLIT_RATIO_NAMES = ('train', 'selection', 'test')


@dataclass
class AuditReport:
    """Structured result of ``audit_corpus``'s five corpus-integrity checks.

    ``ok`` is True only when every check passes; otherwise ``failures``
    names each failing check so a CLI/CI caller can report exactly what's
    wrong rather than a bare pass/fail.
    """

    ok: bool
    diff_count: int
    failures: list[str] = field(default_factory=list)


def audit_corpus(
    manifest: CorpusManifest,
    adjudication_log: AdjudicationLog,
    min_diffs: int = 50,
    ratios: tuple[int, int, int] = (2, 1, 7),
    ratio_tolerance: float = 0.1,
) -> AuditReport:
    """Audit corpus integrity across five signals (task 2495 / PRD D-6).

    Checks, each contributing a named reason to ``AuditReport.failures``
    when violated:

    - ``diff_count``            — ``len(manifest.diffs) >= min_diffs``.
    - ``missing_split``         — every diff has a non-``None`` ``split``.
    - ``split_ratio``           — train/selection/test proportions
      approximate *ratios* (default 2:1:7) within *ratio_tolerance*.
    - ``missing_provenance``    — every ``source == 'mined'`` diff carries
      non-empty ``provenance``.
    - ``adjudication_coverage`` — *adjudication_log* has an entry for every
      diff_id in the manifest.
    - ``spot_check_subset_empty`` — *adjudication_log* flags a non-empty
      documented human spot-check subset.

    Never raises: an empty manifest simply fails ``diff_count`` (and, since
    there's nothing to compute a ratio over, skips the ``split_ratio``
    check rather than dividing by zero).
    """
    diffs = manifest.diffs
    failures: list[str] = []

    if len(diffs) < min_diffs:
        failures.append('diff_count')

    if any(d.split is None for d in diffs):
        failures.append('missing_split')

    split_counts = Counter(d.split for d in diffs if d.split is not None)
    n_split = sum(split_counts.values())
    if n_split:
        total_ratio = sum(ratios)
        for name, target in zip(_SPLIT_RATIO_NAMES, ratios, strict=True):
            actual = split_counts.get(name, 0) / n_split
            if abs(actual - target / total_ratio) > ratio_tolerance:
                failures.append('split_ratio')
                break

    if any(d.source == 'mined' and not d.provenance for d in diffs):
        failures.append('missing_provenance')

    coverage = adjudication_log.coverage(d.diff_id for d in diffs)
    if not coverage.ok:
        failures.append('adjudication_coverage')

    if not adjudication_log.spot_check_subset():
        failures.append('spot_check_subset_empty')

    return AuditReport(ok=not failures, diff_count=len(diffs), failures=failures)
