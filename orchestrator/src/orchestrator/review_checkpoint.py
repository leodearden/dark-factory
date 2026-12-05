"""Periodic deep review checkpoints — integration verification + architectural review."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING

from shared.account_reserve import WorkClass, WorkKind
from shared.cli_invoke import (
    AllAccountsCappedException,
    classify_cap_kill,
    invoke_with_cap_retry,
)

from orchestrator.agents.invoke import invoke_agent
from orchestrator.agents.roles import (
    DEEP_REVIEW_DEFECT_FILING,
    DEEP_REVIEWER,
    submit_only_instructions,
)
from orchestrator.config import OrchestratorConfig
from orchestrator.l0_promotion import promote_l0_to_l1
from orchestrator.relocated_venv import retire_relocated_venvs
from orchestrator.review_merge_window import (
    MergeWindow,
    read_merge_window,
    render_review_scope,
)
from orchestrator.review_pre_test import (
    PreTestCommandResult,
    render_pre_test_section,
    run_pre_test_commands,
)
from orchestrator.review_working_tree import (
    Phase1WorkingTree,
    attribute_phase1,
    qualified_phase1_summary,
    read_working_tree_state,
    render_working_tree_section,
)
from orchestrator.routing import RoleDefaults
from orchestrator.routing_dispatch import resolve_and_record_route
from orchestrator.verify import VerifyResult, run_full_verification
from orchestrator.workflow_types import classify_failure

if TYPE_CHECKING:
    from escalation.queue import EscalationQueue
    from shared.cost_store import CostStore
    from shared.usage_gate import UsageGate

    from orchestrator.event_store import EventStore
    from orchestrator.mcp_lifecycle import McpLifecycle

logger = logging.getLogger(__name__)


def render_reflection_instructions(*, project_id: str, review_id: str) -> str:
    """Step 4 of the deep-review prompt: preserve the review's insights as memories.

    Public because ``fused-memory/tests/test_referent_declaration_examples.py``
    runs its ``add_memory`` example through the live entities_gate.
    """
    return f"""\
4. **Reflect on your findings** — write separate memories for each insight worth preserving:
   - **Patterns and surprises** — recurring issues, unexpected gaps, systemic weaknesses
     (`category="observations_and_summaries"`)
   - **Discovered conventions** — implicit rules you noticed in the code that aren't documented
     (`category="preferences_and_norms"`)
   - **Architectural insights** — structural observations about how modules interact, where
     coupling is tight or loose, where the design is fragile
     (`category="decisions_and_rationale"`)
   - Use `add_memory(content=..., category=..., project_id="{project_id}", agent_id="claude-review-{review_id}")`,
     adding `entities` to declare the task(s) the insight is about, for example:
     `add_memory(content="Task 3127's retry loop swallows the timeout error", category="observations_and_summaries", project_id="{project_id}", agent_id="claude-review-{review_id}", entities=[{{'kind': 'task', 'id': 3127}}])`
   - Declare only the referents the insight is about, and pass `[]` when none apply. Omitting
     `entities` always succeeds; a declaration that your own content contradicts is rejected
   - Write each insight as its own memory — don't batch into one blob
   - Skip anything obvious from the code itself; focus on what a future agent couldn't easily rediscover"""


NO_BRIEFING_NOTICE = (
    'No review briefing is available for this project, so there are no declared '
    '`known_gaps`, `conventions` or `stability_concerns`. Judge findings from the '
    'code alone.'
)


def review_escalation_task_id(review_id: str) -> str:
    """The task_id the deep reviewer files escalations under, and the one ReviewCheckpoint._promote_reviewer_escalations promotes from."""
    return f'review-{review_id}'


class ReviewOutcome(StrEnum):
    RAN = 'ran'
    SKIPPED_CAPPED = 'skipped_capped'


def _render_briefing_section(briefing: str | None) -> str:
    if briefing is None:
        return f"""\
## Review Briefing

{NO_BRIEFING_NOTICE}
"""
    return f"""\
## Review Briefing

The following is the project's review briefing — it describes purpose, key scenarios,
conventions, known gaps, and stability concerns. Use it to contextualise your review.
Respect `known_gaps` — do not flag intentionally deferred work. Enforce `conventions` —
violations are always bugs. Pay special attention to `stability_concerns`.

```yaml
{briefing}
```
"""


@dataclass
class ReviewReport:
    review_id: str
    mode: str  # 'focused' or 'full'
    phase1: VerifyResult
    outcome: ReviewOutcome
    briefing_missing: bool
    findings_count: int = 0
    tasks_created: list[str] = field(default_factory=list)
    escalated_findings: int = 0
    cost_usd: float = 0.0
    duration_ms: int = 0
    parse_failed: bool = False
    phase1_working_tree: Phase1WorkingTree | None = None
    pre_test: tuple[PreTestCommandResult, ...] = ()
    scope: MergeWindow | None = None

    @property
    def ran(self) -> bool:
        return self.outcome is ReviewOutcome.RAN


def _landed(merges: Sequence[str | None]) -> tuple[str, ...]:
    """The distinct merge commits among *merges*, in recorded order."""
    return tuple(dict.fromkeys(sha for sha in merges if sha is not None))


class ReviewCheckpoint:
    """Coordinates periodic deep review checkpoints during an orchestrator run.

    Tracks successful merges, triggers focused reviews every N merges, and
    optionally runs a full review after all tasks complete.  A review's merge
    scope is fixed when it starts: merges recorded while it runs stay
    unreviewed and count toward the next review.
    """

    def __init__(
        self,
        config: OrchestratorConfig,
        mcp: McpLifecycle,
        usage_gate: UsageGate | None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.mcp = mcp
        self.usage_gate = usage_gate
        self._clock = clock
        self.cost_store: CostStore | None = None
        self.escalation_queue: EscalationQueue | None = None
        self.run_id: str = ''
        # Wired post-construction in the harness (like cost_store/run_id) so the
        # (config, mcp, usage_gate) constructor stays unchanged (task η). When
        # set, _run_review emits a routing_decision event for the resolved
        # deep_reviewer route.
        self.event_store: EventStore | None = None

        self._merge_count = 0
        # The merge commit of each DONE no review that ran has covered, None
        # for a DONE that landed none, oldest first.
        self._unreviewed_merges: list[str | None] = []
        self._review_in_flight = False
        self._reports: list[ReviewReport] = []

        # Full-review rate-limit state (run-forever idle path).  Kept SEPARATE
        # from the unreviewed merges above, which every focused checkpoint that
        # ran trims; the full-review ceiling must not be perturbed by focused
        # cadence.
        self._last_full_review_time: float | None = None
        self._last_full_review_at_merge: int = 0

    def record_merge(self, merge_sha: str | None) -> None:
        """Record a task's DONE; *merge_sha* is the merge commit it landed on main, None when it landed none."""
        self._merge_count += 1
        self._unreviewed_merges.append(merge_sha)
        logger.debug(
            'Review checkpoint: DONE %d recorded, %d unreviewed, %d landed a merge',
            self._merge_count, len(self._unreviewed_merges),
            len(_landed(self._unreviewed_merges)),
        )

    def should_trigger(self) -> bool:
        """Return True when enough merges have accumulated since the last review."""
        return len(self._unreviewed_merges) >= self.config.review.interval

    @contextmanager
    def _sole_review(self) -> Iterator[None]:
        """Hold the one review slot: a review marks reviewed the merges unreviewed when it started, so two must never overlap."""
        if self._review_in_flight:
            raise RuntimeError(
                'a review checkpoint is already running; reviews must not overlap, '
                'because each marks reviewed the merges unreviewed when it started'
            )
        self._review_in_flight = True
        try:
            yield
        finally:
            self._review_in_flight = False

    async def run_focused(self) -> ReviewReport:
        """Run a focused review scoped to the merges unreviewed when it starts."""
        with self._sole_review():
            covered = len(self._unreviewed_merges)
            report = await self._run_review('focused', _landed(self._unreviewed_merges))
            if report.ran:
                del self._unreviewed_merges[:covered]
        self._reports.append(report)
        return report

    def should_run_full(self, now: float) -> bool:
        """Return True when the run-forever full-review ceiling is open.

        Both gates must be open (a true AND ceiling): at least
        ``full_review_min_interval_secs`` since the last full review (the very
        first review is unconstrained on time — ``_last_full_review_time`` is
        None) AND at least ``full_review_min_tasks`` merges since the last full
        review.  ``now`` must be a reading of this checkpoint's
        ``clock`` (``time.monotonic`` in production), supplied by the
        caller so it shares a clock with the timestamp ``run_full()`` records.

        Only consulted on the run-forever idle path; the exit / --until-idle
        post-loop review stays unconditional.
        """
        time_gate = (
            self._last_full_review_time is None
            or now - self._last_full_review_time
            >= self.config.review.full_review_min_interval_secs
        )
        task_gate = (
            self._merge_count - self._last_full_review_at_merge
            >= self.config.review.full_review_min_tasks
        )
        return time_gate and task_gate

    async def run_full(self) -> ReviewReport:
        """Run a full review of the entire project, covering the merges recorded when it starts."""
        with self._sole_review():
            covered = len(self._unreviewed_merges)
            merges_at_start = self._merge_count
            report = await self._run_review('full', ())
            if report.ran:
                del self._unreviewed_merges[:covered]
                # Record full-review trackers so should_run_full() re-closes the gate.
                self._last_full_review_time = self._clock()
                self._last_full_review_at_merge = merges_at_start
        self._reports.append(report)
        return report

    async def _run_review(self, mode: str, merges: Sequence[str]) -> ReviewReport:
        """Shared implementation for focused and full reviews."""
        # Guard: reject pytest tmp_path fixtures to prevent junk escalations
        project_str = str(self.config.project_root)
        if '/tmp/pytest-' in project_str or '/tmp/pytest' in project_str:
            raise ValueError(
                f'Refusing to run review against pytest fixture path: {project_str}'
            )

        review_id = datetime.now(UTC).strftime('%Y%m%dT%H%M%S')
        start = self._clock()

        scope = await read_merge_window(
            self.config.project_root, self.config.git.main_branch, merges,
        )
        if merges and scope is None:
            logger.warning(
                'Review checkpoint [%s]: merge window of %d merge(s) unreadable; '
                'reviewing at full scope',
                review_id, len(merges),
            )
        logger.info(
            'Review checkpoint [%s] starting — mode=%s, scope=%s',
            review_id, mode,
            'all' if scope is None else f'{scope.base[:12]}..{scope.tip[:12]}',
        )

        pre_test = await run_pre_test_commands(
            self.config.review.pre_test_commands,
            cwd=self.config.project_root,
            timeout_secs=self.config.review.pre_test_timeout_secs,
            env=self.config.verify_env,
        )

        phase1, working_tree = await self._run_phase1(review_id)

        briefing_content = self._load_briefing()
        briefing_missing = briefing_content is None

        # Phase 2+3: architectural coherence + triage (Opus agent)
        prompt = self._build_prompt(
            phase1, scope, briefing_content, review_id,
            working_tree=working_tree,
            pre_test=pre_test,
        )

        # Build MCP config for fused-memory + escalation access
        escalation_url = None
        esc = self.config.escalation
        escalation_url = f'http://{esc.host}:{esc.port}/mcp'
        mcp_config = self.mcp.mcp_config_json(escalation_url=escalation_url)

        logger.info('Review [%s]: Phase 2+3 — invoking deep reviewer agent', review_id)
        started_at = datetime.now(UTC).isoformat()
        # Route resolution (task η): resolve model/effort/budget/max_turns through
        # the single layered resolver + emit a routing_decision event. deep_reviewer
        # is STRUCTURALLY project-level (no task/task_metadata anywhere in scope),
        # so no task_id/scheduler/in_memory_task is passed — no metadata.routing
        # mirror. backend stays the site's own config.backends.deep_reviewer read
        # (resolver-external, PRD boundary under harness-backend-reconnect-pi).
        system_prompt = DEEP_REVIEWER.system_prompt
        decision = await resolve_and_record_route(
            role_name='deep_reviewer',
            system_prompt=system_prompt,
            role_defaults=RoleDefaults(
                DEEP_REVIEWER.default_model,
                # Kept == EffortConfig.deep_reviewer's default, pinned by
                # orchestrator/tests/test_out_of_band_routing.py::TestDeepReviewerAdoptsResolveRoute
                'xhigh',
                DEEP_REVIEWER.default_budget, DEEP_REVIEWER.default_max_turns,
            ),
            config=self.config,
            event_store=self.event_store,
            cost_store=self.cost_store,
        )
        backend = getattr(self.config.backends, 'deep_reviewer', 'claude')
        try:
            result = await invoke_with_cap_retry(
                usage_gate=self.usage_gate,
                label=f'Review checkpoint [{review_id}]',
                invoke_fn=invoke_agent,
                prompt=prompt,
                system_prompt=system_prompt,
                cwd=self.config.project_root,
                model=decision.model,
                max_turns=decision.max_turns,
                max_budget_usd=decision.budget_usd,
                allowed_tools=DEEP_REVIEWER.allowed_tools or None,
                disallowed_tools=DEEP_REVIEWER.disallowed_tools or None,
                mcp_config=mcp_config,
                effort=decision.effort,
                backend=backend,
                work_class=WorkClass(
                    kind=WorkKind.ESSENTIAL, project_id=self.config.fused_memory.project_id,
                    role='deep_reviewer',
                ),
            )
        except AllAccountsCappedException as e:
            # BD-1: the reason text is single-sourced from the SAME
            # classify_failure(e) table workflow.py/steward.py/
            # dry_run_unblock.py all consult for an AllAccountsCappedException
            # — review_checkpoint keeps its own distinct degraded control
            # flow: skip the review and leave the trigger armed, so the
            # checkpoint re-fires at the next trigger point.
            disp = classify_failure(e)
            logger.warning(
                'Review %s: skipped — %s (%d retries in %.1fs); trigger kept for '
                'the next checkpoint',
                review_id, disp.reason_prefix.lower(), e.retries, e.elapsed_secs,
            )
            return ReviewReport(
                review_id=review_id,
                mode=mode,
                phase1=phase1,
                outcome=ReviewOutcome.SKIPPED_CAPPED,
                briefing_missing=briefing_missing,
                findings_count=0,
                tasks_created=[],
                escalated_findings=0,
                cost_usd=0.0,
                duration_ms=int((self._clock() - start) * 1000),
                phase1_working_tree=working_tree,
                pre_test=pre_test,
                scope=scope,
            )
        completed_at = datetime.now(UTC).isoformat()

        elapsed_ms = int((self._clock() - start) * 1000)

        if self.cost_store:
            try:
                # Report the RESOLVED model (task η) — diverges from raw
                # config.models.deep_reviewer under a policy rule / override.
                # `model` is that routing-resolved lineage alias; `model_id` is
                # the exact version the CLI actually served (task 4826).
                model_name = decision.model
                capped_reason = classify_cap_kill(
                    result, budget_usd=decision.budget_usd, max_turns=decision.max_turns,
                    backend=backend,
                )
                await self.cost_store.save_invocation(
                    run_id=self.run_id,
                    task_id=None,
                    project_id=self.config.fused_memory.project_id,
                    account_name=result.account_name,
                    model=model_name,
                    role='deep_reviewer',
                    cost_usd=result.cost_usd,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    cache_read_tokens=result.cache_read_tokens,
                    cache_create_tokens=result.cache_create_tokens,
                    duration_ms=elapsed_ms,
                    capped=capped_reason is not None,
                    capped_reason=capped_reason,
                    model_id=result.model_id,
                    started_at=started_at,
                    completed_at=completed_at,
                )
            except Exception:
                logger.warning('Failed to save review invocation cost', exc_info=True)

        # Parse agent output for task creation info
        tasks_created: list[str] = []
        findings_count = 0
        escalated = 0
        parse_failed = False

        parsed = result.structured_output or self._try_parse_json(result.output)

        if parsed:
            findings = parsed.get('findings', [])
            findings_count = len(findings)
            tasks_created = [
                f.get('task_id', '') for f in findings
                if f.get('triage') == 'create_task' and f.get('task_id')
            ]
            escalated = sum(
                1 for f in findings if f.get('triage') == 'escalate'
            )
        else:
            parse_failed = True
            logger.warning(
                'Review [%s]: reviewer produced unparseable output (success=%s): %s',
                review_id, result.success, (result.output or '')[:200],
            )

        # Promote any L0 escalations the reviewer filed to L1.  The reviewer
        # runs outside a task workflow, so no steward reads what it files
        # under review_escalation_task_id(review_id).
        self._promote_reviewer_escalations(review_id)

        report = ReviewReport(
            review_id=review_id,
            mode=mode,
            phase1=phase1,
            outcome=ReviewOutcome.RAN,
            briefing_missing=briefing_missing,
            findings_count=findings_count,
            tasks_created=tasks_created,
            escalated_findings=escalated,
            cost_usd=result.cost_usd,
            duration_ms=elapsed_ms,
            parse_failed=parse_failed,
            phase1_working_tree=working_tree,
            pre_test=pre_test,
            scope=scope,
        )

        self._save_report(report, result.output)

        logger.info(
            'Review [%s] complete: %d findings, %d tasks created, '
            '%d escalated, cost=$%.2f',
            review_id, findings_count, len(tasks_created),
            escalated, result.cost_usd,
        )

        return report

    async def _run_phase1(
        self, review_id: str,
    ) -> tuple[VerifyResult, Phase1WorkingTree | None]:
        """Mechanical verification, plus the working-tree state it measured."""
        logger.info('Review [%s]: Phase 1 — running full verification', review_id)
        await asyncio.to_thread(
            retire_relocated_venvs,
            self.config.project_root, tuple(self.config.module_configs_or_empty),
        )
        state = await read_working_tree_state(self.config.project_root)
        # A periodic project-wide review of the main checkout, not a task's verify: it queues as background.
        phase1 = await run_full_verification(
            self.config.project_root, self.config, role='background', event_store=self.event_store,
        )
        working_tree = None if state is None else await asyncio.to_thread(
            attribute_phase1, phase1, state,
            root=self.config.project_root,
            run_dirs=tuple(self.config.module_configs_or_empty),
        )
        logger.info(
            'Review [%s]: Phase 1 complete — %s',
            review_id, qualified_phase1_summary(phase1, working_tree),
        )
        return phase1, working_tree

    def _promote_reviewer_escalations(self, review_id: str) -> int:
        """Promote pending L0 escalations from this review run to level 1.

        The deep reviewer runs outside a task workflow, so any escalations
        it emits land against review_escalation_task_id(review_id), which
        has no steward.  Post-hoc, we promote them directly to L1
        (human-visible) and dismiss the L0.  Returns the number promoted.
        """
        if self.escalation_queue is None:
            return 0

        synthetic_task_id = review_escalation_task_id(review_id)
        pending = self.escalation_queue.get_by_task(
            synthetic_task_id, status='pending', level=0,
        )
        if not pending:
            return 0

        promoted = 0
        for esc in pending:
            promote_l0_to_l1(
                self.escalation_queue, esc,
                agent_role='review-checkpoint',
                why='review checkpoint has no steward',
                detail_suffix='',
                filing_claimant_run_id=None,
                resolved_by='review-checkpoint',
                worktree=esc.worktree,
            )
            promoted += 1

        logger.info(
            'Review [%s]: promoted %d L0 escalation(s) to L1',
            review_id, promoted,
        )
        return promoted

    def _load_briefing(self) -> str | None:
        """The review briefing's text, or None when there is no usable briefing."""
        briefing_path = self.config.project_root / self.config.review.briefing_path
        try:
            content = briefing_path.read_text()
        except FileNotFoundError:
            reason = 'absent'
        except OSError as e:
            reason = f'unreadable ({e})'
        else:
            if content.strip():
                return content
            reason = 'empty'
        logger.warning(
            'No usable review briefing at %s: %s — review will rely on code inspection only',
            briefing_path, reason,
        )
        return None

    def _build_prompt(
        self,
        phase1: VerifyResult,
        scope: MergeWindow | None,
        briefing_content: str | None,
        review_id: str,
        *,
        working_tree: Phase1WorkingTree | None = None,
        pre_test: Sequence[PreTestCommandResult] = (),
    ) -> str:
        """Assemble the user prompt for the deep review agent."""
        project_root = str(self.config.project_root)
        project_id = self.config.fused_memory.project_id
        escalation_task_id = review_escalation_task_id(review_id)

        reflection_block = render_reflection_instructions(
            project_id=project_id, review_id=review_id
        )
        submit_resolve_block = submit_only_instructions(
            f'{{"source": "review-cycle", "review_id": "{review_id}", '
            f'"files": ["path/to/file-or-directory", ...], '
            f'"escalation_id": "<review escalation id>", '
            f'"suggestion_hash": "<per-finding hash>"}}',
            outcome_target='finding description',
            project_root_expr=f'"{project_root}"',
            step_label='1',
            caller_indent='     ',
            defects=DEEP_REVIEW_DEFECT_FILING,
        )

        scope_block = render_review_scope(scope)

        phase1_block = f"""\
## Phase 1 Results (Mechanical Verification)

These tests/lint/typecheck results were run automatically. Use them as input —
do NOT re-run these checks yourself.

**Status:** {'PASSED' if phase1.passed else 'FAILED'}
**Summary:** {qualified_phase1_summary(phase1, working_tree)}
"""
        phase1_block += render_working_tree_section(phase1, working_tree)
        phase1_block += render_pre_test_section(pre_test)
        if not phase1.passed:
            if phase1.test_output:
                phase1_block += f"""
### Test Output (last 3000 chars)
```
{phase1.test_output[-3000:]}
```
"""
            if phase1.lint_output:
                phase1_block += f"""
### Lint Output (last 2000 chars)
```
{phase1.lint_output[-2000:]}
```
"""
            if phase1.type_output:
                phase1_block += f"""
### Type Check Output (last 2000 chars)
```
{phase1.type_output[-2000:]}
```
"""

        return f"""\
## Agent Identity

- **agent_id:** `claude-review-{review_id}`
- **task_id:** `{escalation_task_id}`
- **project_id:** `{project_id}`
- **project_root:** `{project_root}`

{scope_block}

{phase1_block}

{_render_briefing_section(briefing_content)}
## Your Task

1. **Search project memory** for recent decisions and known issues before starting:
   - `search(query="recent decisions and known issues", project_id="{project_id}")`

2. **Read code** — trace critical paths, audit stubs, check cross-module consistency.

3. **Triage each finding** and act:
   - Clear-cut issues — submit a candidate (single step, no resolve_ticket):
{submit_resolve_block}
   - Ambiguous/architectural → `escalate_info(task_id="{escalation_task_id}", category=..., summary=...)`
   - Known/accepted → dismiss (don't report)

{reflection_block}

5. **Output** structured JSON at the end of your response:

```json
{{
  "findings": [
    {{
      "severity": "critical|important|minor",
      "category": "stub|wiring|consistency|test_gap|dead_code|stability",
      "location": "path/to/file.py:line",
      "description": "what's wrong",
      "triage": "create_task|escalate|dismiss",
      "task_id": "id-if-created"
    }}
  ],
  "summary": "one paragraph overview"
}}
```
"""

    def _save_report(self, report: ReviewReport, agent_output: str) -> None:
        """Persist review report as JSON."""
        reports_dir = self.config.project_root / self.config.review.reports_dir
        reports_dir.mkdir(parents=True, exist_ok=True)

        data = {
            'review_id': report.review_id,
            'mode': report.mode,
            'outcome': report.outcome.value,
            'briefing_missing': report.briefing_missing,
            'scope': report.scope.to_dict() if report.scope is not None else None,
            'phase1_passed': report.phase1.passed,
            'phase1_summary': qualified_phase1_summary(
                report.phase1, report.phase1_working_tree,
            ),
            'findings_count': report.findings_count,
            'parse_failed': report.parse_failed,
            'tasks_created': report.tasks_created,
            'escalated_findings': report.escalated_findings,
            'cost_usd': report.cost_usd,
            'duration_ms': report.duration_ms,
            'agent_output': agent_output[:10000],  # truncate for storage
        }
        if report.phase1_working_tree is not None:
            data['phase1_working_tree'] = report.phase1_working_tree.to_dict()
        if report.pre_test:
            data['pre_test_commands'] = [asdict(r) for r in report.pre_test]

        path = reports_dir / f'review-{report.review_id}.json'
        path.write_text(json.dumps(data, indent=2))
        logger.info('Review report saved: %s', path)

    @staticmethod
    def _try_parse_json(text: str) -> dict | None:
        """Try to extract a JSON object from agent output."""
        # Look for the last JSON block in the output
        last_brace = text.rfind('}')
        if last_brace == -1:
            return None
        # Walk backwards to find the matching opening brace
        depth = 0
        for i in range(last_brace, -1, -1):
            if text[i] == '}':
                depth += 1
            elif text[i] == '{':
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[i:last_brace + 1])
                    except json.JSONDecodeError:
                        return None
        return None
