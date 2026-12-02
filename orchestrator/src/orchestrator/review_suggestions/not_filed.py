"""The record a reviewed task keeps of a review suggestion deliberately not filed as a task.

The records live in the reviewed task's metadata under NOT_FILED_METADATA_KEY,
so they outlive its worktree; the full suggestion stays in the verdict archive.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from orchestrator.agents.triage import suggestion_hash

NOT_FILED_METADATA_KEY = 'review_suggestions_not_filed'


class NotFiledReason(StrEnum):
    COMMIT_MESSAGE = 'commit_message'
    EDITED_TASK_RECORD = 'edited_task_record'
    REWRITTEN_SINCE_RAISED = 'rewritten_since_raised'


_NOTED_FIELDS = ('location', 'category', 'description')


@dataclass(frozen=True)
class UnfiledSuggestion:
    suggestion: Mapping[str, Any]
    reason: NotFiledReason

    def note(self) -> dict[str, str]:
        return {
            'suggestion_hash': suggestion_hash(dict(self.suggestion)),
            'reason': self.reason.value,
            **{field: str(self.suggestion.get(field) or '') for field in _NOTED_FIELDS},
        }
