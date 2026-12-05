"""Whose verify a landing rested on, and whether it counts toward a deep verify's
yield (task 7810)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from orchestrator.merge_lane.typecheck_coverage import TypecheckCoverage


@dataclass(frozen=True)
class VouchingVerdict:
    """The green verify another request's landing rested on.

    ``request_id`` dispatched that verify, ``merge_sha`` is the commit it
    verified, and ``host`` is where it ran (``None`` when unknown).
    """

    request_id: str
    merge_sha: str
    host: str | None

    def to_wire(self) -> dict[str, Any]:
        """The journal form :meth:`from_wire` reads back."""
        return {'request_id': self.request_id, 'merge_sha': self.merge_sha, 'host': self.host}

    @classmethod
    def from_wire(cls, raw: object) -> VouchingVerdict:
        """Decode a journal form, raising ``ValueError`` naming the bad value."""
        if not isinstance(raw, Mapping):
            raise ValueError(f'vouched_by must be a mapping, got {raw!r}')
        host = raw.get('host')
        if host is not None and not isinstance(host, str):
            raise ValueError(f'vouched_by.host must be a str or None, got {host!r}')
        return cls(
            request_id=_non_empty_str(raw, 'request_id'),
            merge_sha=_non_empty_str(raw, 'merge_sha'),
            host=host,
        )


@dataclass(frozen=True)
class Vouch:
    """What a green verify hands each in-flight entry its tree contains (task 10995).

    ``verdict`` is the green verify, ``coverage`` its type gate, and ``deep``
    is True only for a chain tip's verify, whose adoptions count toward a
    deep verify's yield.
    """

    verdict: VouchingVerdict
    coverage: TypecheckCoverage | None
    deep: bool


@dataclass(frozen=True)
class LandingAttribution:
    """How one landing counts, decided once and written into both of its records.

    ``landed_via_chain`` is ``1`` when the landing is part of a deep verify's
    yield, else ``None``.  ``vouched_by`` names the verify it landed on when
    that was not its own.  The two are independent: a chain's owner counts
    toward the yield on its own verdict.  The write-ahead landed row journals
    this value and the request's outcome carries it, so a landing finalized
    live and one finalized at the next start agree.
    """

    landed_via_chain: int | None = None
    vouched_by: VouchingVerdict | None = None


ORDINARY_LANDING = LandingAttribution()
"""A sequential landing on its own verify: no chain yield, no vouch."""


def finalized_fields(verdict: VouchingVerdict | None) -> dict[str, str | None]:
    """The three merge_finalized keys naming *verdict*, all null without one."""
    return {
        'vouching_request_id': verdict.request_id if verdict else None,
        'vouching_merge_sha': verdict.merge_sha if verdict else None,
        'vouching_host': verdict.host if verdict else None,
    }


def _non_empty_str(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f'vouched_by.{key} must be a non-empty str, got {value!r}')
    return value
