"""A merge-queue double that observes a workflow's submission reaching the queue.

``TaskWorkflow._submit_to_merge_queue`` ends by putting a request on
``workflow.merge_queue`` and then awaiting the merge worker's answer. A test
that only needs to know the submission got that far installs
:class:`RaisingMergeQueue`: its first ``put`` raises :class:`Enqueued` carrying
the request, so no merge worker is needed and nothing waits.

Distinct in purpose from ``_merge_queue_doubles.ResolvingMergeQueue``, which
plays the worker and answers each request with an outcome.
"""

from __future__ import annotations

import asyncio
from typing import Protocol


class QueuedRequest(Protocol):
    task_id: str


class Enqueued(Exception):
    """Raised by :class:`RaisingMergeQueue` when a submission reaches the merge queue."""

    def __init__(self, request: QueuedRequest) -> None:
        super().__init__('the submission reached the merge queue')
        self.request = request


class RaisingMergeQueue(asyncio.Queue[QueuedRequest]):
    """A merge queue that observes the first put by raising :class:`Enqueued` with the request."""

    def __init__(self) -> None:
        super().__init__()
        self.put_calls = 0

    async def put(self, item: QueuedRequest) -> None:
        self.put_calls += 1
        raise Enqueued(item)
