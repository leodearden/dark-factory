"""How a ``submit_task`` filing site asks its agent to declare the defects a candidate carries.

``plans/defect-tests-prd.md`` decisions 12 and 15, leaf θ1. A filing site names a
:class:`DefectFiling`; :func:`render_defect_filing` turns it into the prompt text.
Every vocabulary token, the ref form included, is rendered from ``shared.defects``
and ``shared.followup_items``, so no enum value or ref grammar is re-spelled here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Self

from shared.defects import (
    DEFECTS_METADATA_KEY,
    DefectOrigin,
    DefectStatus,
    IssueKind,
    ref_components,
    ref_shape,
)
from shared.followup_items import BUNDLE_MINTED_DEFECT_ORIGIN

__all__ = ['DefectFiling', 'render_defect_filing']


def _require_sources(origin: DefectOrigin, sources: tuple[tuple[str, str], ...]) -> None:
    expected = [component.name for component in ref_components(origin)]
    given = [name for name, _ in sources]
    if given != expected:
        raise ValueError(
            f'a filer-minted {origin.value} ref {ref_shape(origin)} needs a source for exactly '
            f'the components {expected} (shared.defects.ref_components); got {given}'
        )
    blank = [name for name, text in sources if not text.strip()]
    if blank:
        raise ValueError(f'a {origin.value} filing names a blank source for components {blank}')


@dataclass(frozen=True)
class DefectFiling:
    """The origin a site's filings declare, and where its agent finds each ref component.

    ``ref_sources`` pairs each component name, in grammar order, with the text
    telling the filer where that component's value comes from. Empty means the
    submit boundary mints the ref, which only ``BUNDLE_MINTED_DEFECT_ORIGIN`` allows.
    """

    origin: DefectOrigin
    ref_sources: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if self.ref_sources:
            _require_sources(self.origin, self.ref_sources)
        elif self.origin is not BUNDLE_MINTED_DEFECT_ORIGIN:
            raise ValueError(
                f'only BUNDLE_MINTED_DEFECT_ORIGIN ({BUNDLE_MINTED_DEFECT_ORIGIN.value}) has its '
                f'ref minted by the submit boundary; a {self.origin.value} filing must be '
                'filer_minted, naming a source for each ref component'
            )

    @classmethod
    def filer_minted(cls, origin: DefectOrigin, **sources: str) -> Self:
        order = {component.name: index for index, component in enumerate(ref_components(origin))}
        ordered = tuple(sorted(sources.items(), key=lambda item: order.get(item[0], len(order))))
        _require_sources(origin, ordered)
        return cls(origin, ordered)

    @classmethod
    def boundary_minted(cls, origin: DefectOrigin) -> Self:
        return cls(origin, ())

    @property
    def boundary_mints_ref(self) -> bool:
        return not self.ref_sources


def _non_defect_kinds() -> str:
    *head, last = (kind.value for kind in IssueKind if kind is not IssueKind.DEFECT)
    return f'{", ".join(head)} or {last}'


def _entry_skeleton(filing: DefectFiling) -> str:
    ref = {} if filing.boundary_mints_ref else {'ref': ref_shape(filing.origin)}
    return json.dumps({
        **ref,
        'origin': filing.origin.value,
        'summary': '<one line: the wrong behaviour>',
        'declared_at': '<UTC ISO-8601 time with an offset>',
        'declared_by': '<your agent id>',
        'status': DefectStatus.OPEN.value,
    })


def _ref_lines(filing: DefectFiling) -> list[str]:
    shape = ref_shape(filing.origin)
    if filing.boundary_mints_ref:
        return [
            f'- Omit `ref`: the submit boundary mints it as `{shape}` from the bundle. So declare '
            'at most one defect per `submit_task`, and file a further correctness defect as its '
            'own `submit_task`.'
        ]
    specs = ref_components(filing.origin)
    return [
        f'- The `ref` is `{shape}`, with each component filled in:',
        *(
            f'  - `<{name}>`: {source}; it must be {spec.description}.'
            for (name, source), spec in zip(filing.ref_sources, specs, strict=True)
        ),
    ]


def render_defect_filing(filing: DefectFiling) -> str:
    """The prompt text asking the filer to declare its candidate's correctness defects."""
    return '\n'.join([
        f'Declare each correctness defect this candidate fixes in `metadata.{DEFECTS_METADATA_KEY}`, '
        'and leave that key out when it fixes none:',
        f'- Only a correctness defect, i.e. wrong runtime behaviour. Never a {_non_defect_kinds()} '
        'finding, a maintainability finding, or a lint or type error.',
        '- One entry per defect, shaped as:',
        f'  {_entry_skeleton(filing)}',
        '- `declared_at` is when you file, in UTC as ISO-8601 with an offset (e.g. '
        '`2026-01-31T09:30:00+00:00`); `declared_by` is your agent id; `status` is always '
        f'`{DefectStatus.OPEN.value}`.',
        *_ref_lines(filing),
        f'- A `submit_task` error naming `metadata.{DEFECTS_METADATA_KEY}` is correctable: fix '
        'what its `detail` names and resubmit once.',
    ])
