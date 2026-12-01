"""The defect events a curator combine writes onto its target (plans/defect-tests-prd.md decision 7, B15).

A combine folds a candidate into an existing task, so the candidate's ``metadata.defects`` must land
on that task rather than vanish with the candidate. Pure: the caller writes the events.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from shared.defects import Declare, DefectDeclaration, Sighting

from fused_memory.backends.defect_records import DefectRecords

__all__ = ['combine_defect_events']


def combine_defect_events(
    target_metadata: Mapping[str, object], declarations: Sequence[DefectDeclaration],
) -> tuple[Declare | Sighting, ...]:
    """One event per declaration: a Sighting when the target already carries its ref, else a Declare.

    A ref is carried when the target's stored records hold it or an earlier
    declaration of this call declared it. The events are dry-run over the
    target's records, so every refusal surfaces here, before anything is
    written; the caller writes them through the backend core
    (``SqliteTaskBackend.apply_defect_events``) under its own write lock.

    Raises:
        DefectWriteRefused: ``StoredDefectRecordsMalformed`` or
            ``DefectRefsNotUnique`` for the target's stored records, or
            ``DefectTransitionRefused`` for an event they refuse.
    """
    if not declarations:
        return ()
    records = DefectRecords.from_metadata(target_metadata)
    carried = {defect.ref for defect in records.defects}
    events: list[Declare | Sighting] = []
    for declaration in declarations:
        if declaration.ref in carried:
            events.append(Sighting(ref=declaration.ref))
        else:
            carried.add(declaration.ref)
            events.append(Declare(declaration=declaration))
    records.apply(events)
    return tuple(events)
