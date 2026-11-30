"""The window backfill of the triage-contest marker (task 6840).

``scripts/mark_window_triage_contests.py`` marks a contested child with
``x_contested_by_triage`` only when that child's own ``add_memory`` ack,
archived in a Claude session transcript, proves write triage's judge wrote the
contest. The transcripts here are REAL jsonl files on ``tmp_path``, in the
archived Claude shape.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from _fm_helpers import load_script_module

from fused_memory.maintenance.link_heal_store import LiveRecord
from fused_memory.memory_metadata import TRIAGE_CONTESTED_METADATA_KEY
from fused_memory.server.grouped_read import AMENDMENT_KIND, CONTESTED_METADATA_KEY, PARENT_ID_KEY
from fused_memory.server.write_triage import (
    CANONICAL_ID_KEY,
    OUTCOME_AMENDED,
    OUTCOME_CONTESTED,
    OUTCOME_RESTATED,
    OUTCOME_STORED,
    ROUTED_KEY,
)

SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / 'mark_window_triage_contests.py'

mod = load_script_module(SCRIPT_PATH, mod_name='mark_window_triage_contests')

ADD_MEMORY_TOOL = 'mcp__fused-memory__add_memory'
SEARCH_TOOL = 'mcp__fused-memory__search'

DF = 'dark_factory'
WINDOW_SINCE = datetime(2026, 10, 11, 10, 52, 9, tzinfo=UTC)
IN_WINDOW = '2026-10-12T09:06:14.347Z'

CHILD_A = 'aaaaaaaa-0000-4000-8000-000000000001'
CHILD_B = 'aaaaaaaa-0000-4000-8000-000000000002'
CANONICAL = 'cccccccc-0000-4000-8000-000000000001'


def ack(memory_ids: Sequence[str], **extra: Any) -> dict[str, Any]:
    """An ``add_memory`` reply as the server serialises it."""
    return {
        'memory_ids': list(memory_ids),
        'stores_written': ['mem0'],
        'category': 'observations_and_summaries',
        'message': "Memory queued for ['mem0']",
        **extra,
    }


def contested_ack(memory_id: str, canonical_id: str = CANONICAL) -> dict[str, Any]:
    return ack([memory_id], **{ROUTED_KEY: OUTCOME_CONTESTED, CANONICAL_ID_KEY: canonical_id})


def tool_use_line(
    tool_use_id: str,
    *,
    metadata: Mapping[str, Any] | str | None = None,
    project_id: str = DF,
    name: str = ADD_MEMORY_TOOL,
) -> dict[str, Any]:
    tool_input: dict[str, Any] = {
        'project_id': project_id,
        'content': 'a note',
        'category': 'observations_and_summaries',
    }
    if metadata is not None:
        tool_input['metadata'] = metadata
    return {
        'type': 'assistant',
        'timestamp': IN_WINDOW,
        'message': {
            'content': [{'type': 'tool_use', 'id': tool_use_id, 'name': name, 'input': tool_input}],
        },
    }


def tool_result_line(
    tool_use_id: str, reply: Mapping[str, Any] | str, *, as_blocks: bool = False,
) -> dict[str, Any]:
    text = reply if isinstance(reply, str) else json.dumps(reply)
    content: Any = [{'type': 'text', 'text': text}] if as_blocks else text
    return {
        'type': 'user',
        'timestamp': IN_WINDOW,
        'message': {
            'content': [{'type': 'tool_result', 'tool_use_id': tool_use_id, 'content': content}],
        },
    }


def add_memory_call(
    tool_use_id: str,
    reply: Mapping[str, Any] | str,
    *,
    metadata: Mapping[str, Any] | str | None = None,
    project_id: str = DF,
    as_blocks: bool = False,
) -> list[dict[str, Any]]:
    """One archived ``add_memory`` call: its tool_use line, then its tool_result line."""
    return [
        tool_use_line(tool_use_id, metadata=metadata, project_id=project_id),
        tool_result_line(tool_use_id, reply, as_blocks=as_blocks),
    ]


def write_transcript(path: Path, lines: Sequence[Mapping[str, Any] | str]) -> Path:
    """*lines* as a jsonl transcript at *path*; a str line is written verbatim."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(f'{line if isinstance(line, str) else json.dumps(line)}\n' for line in lines),
    )
    return path


def index(*roots: Path, modified_since: datetime = WINDOW_SINCE):
    return mod.index_add_memory_acks(list(roots), modified_since=modified_since)


class TestAddMemoryAckIndex:
    def test_a_contested_ack_in_a_subagent_transcript_is_indexed(self, tmp_path):
        path = write_transcript(
            tmp_path / 'archive' / '6533' / 'cwd' / 'session' / 'subagents' / 'agent-1.jsonl',
            add_memory_call('toolu_A', contested_ack(CHILD_A), metadata={'source': 'x'}),
        )

        acks = index(tmp_path / 'archive')

        assert list(acks) == [(DF, CHILD_A)]
        (found,) = acks[(DF, CHILD_A)]
        assert found.project_id == DF
        assert found.memory_id == CHILD_A
        assert found.routed == OUTCOME_CONTESTED
        assert found.canonical_id == CANONICAL
        assert found.caller_declares_attach is False
        assert found.source.path == path
        assert found.source.tool_use_id == 'toolu_A'
        assert found.source.timestamp == IN_WINDOW

    def test_a_result_given_as_text_blocks_parses_the_same(self, tmp_path):
        write_transcript(
            tmp_path / 's.jsonl',
            add_memory_call('toolu_A', contested_ack(CHILD_A), as_blocks=True),
        )

        (found,) = index(tmp_path)[(DF, CHILD_A)]

        assert (found.routed, found.canonical_id) == (OUTCOME_CONTESTED, CANONICAL)

    def test_a_hand_declared_call_is_indexed_as_declaring_the_attach(self, tmp_path):
        declared = {
            PARENT_ID_KEY: CANONICAL, 'kind': AMENDMENT_KIND, CONTESTED_METADATA_KEY: True,
        }
        write_transcript(
            tmp_path / 's.jsonl', add_memory_call('toolu_A', ack([CHILD_A]), metadata=declared),
        )

        (found,) = index(tmp_path)[(DF, CHILD_A)]

        assert found.caller_declares_attach is True
        assert found.routed is None
        assert found.canonical_id is None

    def test_input_metadata_given_as_a_json_string_is_parsed(self, tmp_path):
        declared = json.dumps({PARENT_ID_KEY: CANONICAL, 'kind': AMENDMENT_KIND})
        write_transcript(
            tmp_path / 's.jsonl', add_memory_call('toolu_A', ack([CHILD_A]), metadata=declared),
        )

        (found,) = index(tmp_path)[(DF, CHILD_A)]

        assert found.caller_declares_attach is True

    def test_lines_that_prove_nothing_are_ignored(self, tmp_path):
        write_transcript(tmp_path / 's.jsonl', [
            tool_use_line('toolu_S', name=SEARCH_TOOL),
            tool_result_line('toolu_S', contested_ack(CHILD_A)),
            tool_result_line('toolu_UNPAIRED', contested_ack(CHILD_A)),
            '{"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": ',
            *add_memory_call(
                'toolu_E', ack([CHILD_A], error='boom', error_type='Refused', routed='contested'),
            ),
            *add_memory_call('toolu_0', ack([], routed='contested')),
            *add_memory_call('toolu_2', ack([CHILD_A, CHILD_B], routed='contested')),
            *add_memory_call('toolu_T', 'Error: the tool raised'),
        ])

        assert dict(index(tmp_path)) == {}

    def test_a_file_last_written_before_the_window_is_not_read(self, tmp_path):
        path = write_transcript(
            tmp_path / 's.jsonl', add_memory_call('toolu_A', contested_ack(CHILD_A)),
        )
        before = (WINDOW_SINCE - timedelta(days=1)).timestamp()
        os.utime(path, (before, before))

        assert dict(index(tmp_path)) == {}

    def test_acks_for_one_id_in_two_files_are_both_returned(self, tmp_path):
        first = write_transcript(
            tmp_path / 'a.jsonl', add_memory_call('toolu_A', contested_ack(CHILD_A)),
        )
        second = write_transcript(
            tmp_path / 'b' / 'a.jsonl', add_memory_call('toolu_A', contested_ack(CHILD_A)),
        )

        acks = index(tmp_path)[(DF, CHILD_A)]

        assert sorted(found.source.path for found in acks) == sorted([first, second])


OTHER_PARENT = 'cccccccc-0000-4000-8000-000000000002'


def contested_record(*, parent: str = CANONICAL, **meta: Any) -> LiveRecord:
    """A live contested child of *parent*, carrying *meta* too."""
    return LiveRecord(
        memory_id=CHILD_A,
        text='the contesting note',
        metadata={
            PARENT_ID_KEY: parent, 'kind': AMENDMENT_KIND, CONTESTED_METADATA_KEY: True, **meta,
        },
    )


def archived_ack(
    *,
    routed: str | None = OUTCOME_CONTESTED,
    canonical_id: str | None = CANONICAL,
    caller_declares_attach: bool = False,
    tool_use_id: str = 'toolu_A',
):
    return mod.AddMemoryAck(
        project_id=DF,
        memory_id=CHILD_A,
        routed=routed,
        canonical_id=canonical_id,
        caller_declares_attach=caller_declares_attach,
        source=mod.AckSource(
            path=Path('/archive/s.jsonl'), tool_use_id=tool_use_id, timestamp=IN_WINDOW,
        ),
    )


class TestWindowContestProvenance:
    def test_one_contested_ack_onto_the_live_parent_proves_the_judge(self):
        provenance = mod.classify_window_contest(contested_record(), [archived_ack()])

        assert provenance is mod.Provenance.JUDGE_PROVEN

    def test_the_same_session_archived_twice_still_proves_the_judge(self):
        acks = [archived_ack(), archived_ack(tool_use_id='toolu_A')]

        assert mod.classify_window_contest(contested_record(), acks) is mod.Provenance.JUDGE_PROVEN

    def test_a_child_carrying_the_marker_is_already_marked(self):
        record = contested_record(**{TRIAGE_CONTESTED_METADATA_KEY: True})

        assert mod.classify_window_contest(record, [archived_ack()]) is mod.Provenance.ALREADY_MARKED

    @pytest.mark.parametrize('contested', [None, False])
    def test_an_uncontested_child_is_not_contested(self, contested):
        meta = {PARENT_ID_KEY: CANONICAL, 'kind': AMENDMENT_KIND}
        if contested is not None:
            meta[CONTESTED_METADATA_KEY] = contested
        record = LiveRecord(memory_id=CHILD_A, text='a note', metadata=meta)

        assert mod.classify_window_contest(record, [archived_ack()]) is mod.Provenance.NOT_CONTESTED

    def test_a_contest_with_no_ack_is_unproven(self):
        assert mod.classify_window_contest(contested_record(), []) is mod.Provenance.UNPROVEN

    def test_any_call_that_declared_the_attach_makes_it_hand_declared(self):
        acks = [archived_ack(), archived_ack(routed=None, canonical_id=None, caller_declares_attach=True)]

        assert mod.classify_window_contest(contested_record(), acks) is mod.Provenance.HAND_DECLARED

    @pytest.mark.parametrize(
        ('record', 'acks'),
        [
            pytest.param(contested_record(parent=OTHER_PARENT), [archived_ack()], id='reparented'),
            pytest.param(contested_record(), [archived_ack(routed=OUTCOME_AMENDED)], id='amended'),
            pytest.param(contested_record(), [archived_ack(routed=OUTCOME_RESTATED)], id='restated'),
            pytest.param(contested_record(), [archived_ack(routed=OUTCOME_STORED)], id='stored'),
            pytest.param(
                contested_record(), [archived_ack(routed=None, canonical_id=None)], id='no-routed',
            ),
            pytest.param(
                contested_record(),
                [archived_ack(), archived_ack(canonical_id=OTHER_PARENT)],
                id='acks-disagree-on-canonical',
            ),
            pytest.param(
                contested_record(),
                [archived_ack(), archived_ack(routed=OUTCOME_AMENDED)],
                id='acks-disagree-on-routed',
            ),
            pytest.param(
                contested_record(**{TRIAGE_CONTESTED_METADATA_KEY: 'true'}),
                [archived_ack()],
                id='marker-not-exactly-true',
            ),
        ],
    )
    def test_evidence_that_does_not_agree_is_a_conflict(self, record, acks):
        assert mod.classify_window_contest(record, acks) is mod.Provenance.EVIDENCE_CONFLICT
