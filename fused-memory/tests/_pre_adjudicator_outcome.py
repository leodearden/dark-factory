"""The proposal ``outcome`` payload as the executor wrote it before the adjudicator.

Not collected (no ``test_`` prefix); imported as
``from _pre_adjudicator_outcome import ...`` by the tests that decode rows
written before the adjudicator fields existed. The shape is historical and
pinned: ``ProposalOutcome.to_payload`` as at commit a473533aee.
"""

from __future__ import annotations

from typing import Any


def pre_adjudicator_outcome(
    *, state: str, acted_run_id: str, acted_at: str, **overrides: Any,
) -> dict[str, Any]:
    """A pre-adjudicator outcome of *state*, every other key empty unless *overrides* sets it.

    Each override must name one of the historical keys.
    """
    payload: dict[str, Any] = {
        'state': state,
        'acted_run_id': acted_run_id,
        'acted_at': acted_at,
        'verdict': None,
        'reason_codes': [],
        'predicate_version': None,
        'canonical_id': None,
        'canonical_minted': False,
        'tagged_ids': [],
        'tag_failure_ids': [],
        'stripped_ids': [],
        'gate_task_id': None,
        'closure_codes': [],
    }
    unknown = overrides.keys() - payload.keys()
    assert not unknown, f'not a pre-adjudicator outcome key: {sorted(unknown)}'
    return payload | overrides
