"""What `orchestrator verify-cache status` prints: each role's mode, the
registry's recorded greens by tier, its per-test recordings by module, and the
kill switch."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from orchestrator.config import VerifyCacheConfig
from orchestrator.verify_cache.registry import PolicyState, RegistryError, RegistrySummary
from orchestrator.verify_evidence import UnitTier


def render_status(modes: VerifyCacheConfig, summary: RegistrySummary | RegistryError, now: datetime) -> list[str]:
    """The report's lines; an unreadable registry claims no counts and no policy."""
    mode = f'mode: task={modes.task_mode} merge={modes.merge_mode}'
    if isinstance(summary, RegistryError):
        return [mode, f'registry: {summary.path} UNREADABLE — {summary.cause}']
    presence = 'present' if summary.exists else 'absent — cold start'
    counts = ' '.join(f'{tier}={summary.entries_by_tier.get(tier, 0)}' for tier in UnitTier)
    return [
        mode, f'registry: {summary.path} ({presence})', f'entries: {counts}',
        _recordings_line(summary.recordings_by_module), _policy_line(summary.policy, now),
    ]


def _recordings_line(by_module: Mapping[str, int]) -> str:
    total = sum(by_module.values())
    if not total:
        return 'recordings: 0'
    counts = ' '.join(f'{module}={count}' for module, count in sorted(by_module.items()))
    return f'recordings: {total} ({counts})'


def _policy_line(policy: PolicyState, now: datetime) -> str:
    if policy.disabled_until is None or not policy.is_disabled(now):
        return f'policy: enabled (streak {policy.streak})'
    return (
        f'policy: DISABLED until {policy.disabled_until.isoformat()} — {policy.reason} '
        f'(streak {policy.streak}, leaks: {", ".join(policy.leaks)})'
    )
