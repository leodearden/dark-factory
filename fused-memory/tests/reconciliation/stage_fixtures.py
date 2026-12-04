"""Shared stage construction fixtures for unit tests across ``tests/``.

A plain module, imported as ``from reconciliation.stage_fixtures import ...``,
so no test module imports a builder from another test module. It follows the
``reconciliation/consolidator_fixtures.py`` precedent, including its reasons
for not being a conftest fixture.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

from fused_memory.config.schema import ReconciliationConfig
from fused_memory.models.reconciliation import StageId
from fused_memory.models.scope import ProjectId, ProjectRoot, ProjectScope
from fused_memory.reconciliation.stages.task_knowledge_sync import TaskKnowledgeSync

__all__ = ['make_configured_task_knowledge_sync_stage', 'mock_stage_deps']


def mock_stage_deps() -> dict:
    """Keyword deps for constructing any stage subclass in a unit test.

    The plain default case: bare mocks, no ``tmp_path`` root, and the
    ``test_project`` / ``/tmp/test`` scope, so a change to BaseStage's
    constructor lands in one place. A suite that needs stubbed
    ``memory_service`` returns, a ``tmp_path`` ``explore_codebase_root`` or a
    non-default scope builds its own dict rather than bending this one.
    """
    return {
        'memory_service': AsyncMock(),
        'taskmaster': AsyncMock(),
        'journal': AsyncMock(),
        'config': ReconciliationConfig(enabled=True, explore_codebase_root='/tmp/test'),
        'scope': ProjectScope(ProjectId('test_project'), ProjectRoot('/tmp/test')),
    }


def make_configured_task_knowledge_sync_stage(
    deps: dict, *, project_id: str, project_root: str, run_id: str = 'test-run'
) -> TaskKnowledgeSync:
    """A TaskKnowledgeSync over *deps*, scoped to the given project, with a run id set.

    The run id is always set so the stage's missing-run-id RuntimeError guard
    never fires unexpectedly. The default ``'test-run'`` matches the run id the
    test flag objects carry, so the run-partition filter keeps them; pass
    another to exercise partition boundaries.
    """
    stage = TaskKnowledgeSync(StageId.task_knowledge_sync, **deps)
    stage.scope = ProjectScope(ProjectId(project_id), ProjectRoot(project_root))
    stage._current_run_id = run_id
    return stage
