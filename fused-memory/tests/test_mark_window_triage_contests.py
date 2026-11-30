"""The window backfill of the triage-contest marker (task 6840).

``scripts/mark_window_triage_contests.py`` marks a contested child with
``x_contested_by_triage`` only when that child's own ``add_memory`` ack,
archived in a Claude session transcript, proves write triage's judge wrote the
contest. The transcripts here are REAL jsonl files on ``tmp_path``, in the
archived Claude shape.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from _fm_helpers import load_script_module
from _link_heal_harness import (
    ALL_LINK_HEAL_PREFIXES,
    DF,
    PARENT,
    REIFY,
    FailingCensus,
    LinkHealHarness,
    assert_store_invariants,
    build_harness,
)

from fused_memory.maintenance.link_heal_store import WRITE_TOOL, LinkCensus, LiveRecord, ToolCaller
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


WINDOW_SINCE_ARG = '2026-10-11T10:52:09+00:00'
NOW = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
CREATED_IN_WINDOW = '2026-10-15T08:00:00+00:00'
CREATED_BEFORE_WINDOW = '2026-10-01T08:00:00+00:00'
LEDGER_FILENAME = 'link_heal_window_contests.db'


@dataclass(frozen=True)
class WindowChildren:
    """The children :func:`seed_window` seeded, by what each one is."""

    judge_df: str = 'd0000000-0000-4000-8000-00000000000a'
    hand_df: str = 'd0000000-0000-4000-8000-00000000000b'
    unproven_df: str = 'd0000000-0000-4000-8000-00000000000c'
    marked_df: str = 'd0000000-0000-4000-8000-00000000000d'
    early_df: str = 'd0000000-0000-4000-8000-00000000000e'
    amendment_df: str = 'd0000000-0000-4000-8000-00000000000f'
    judge_reify: str = 'e0000000-0000-4000-8000-00000000000a'

    @property
    def seeded(self) -> tuple[tuple[str, str], ...]:
        df = (
            self.judge_df, self.hand_df, self.unproven_df,
            self.marked_df, self.early_df, self.amendment_df,
        )
        return (*((DF, child) for child in df), (REIFY, self.judge_reify))


CHILDREN = WindowChildren()
HAND_DECLARED_META = {PARENT_ID_KEY: PARENT, 'kind': AMENDMENT_KIND, CONTESTED_METADATA_KEY: True}


def seed_window(harness: LinkHealHarness, archive: Path) -> None:
    """The window population and the session transcript that wrote it."""

    def child(memory_id: str, project: str = DF, created_at: str = CREATED_IN_WINDOW, **kw: Any):
        harness.seed_link(
            child=memory_id, child_text=f'the note {memory_id}', project=project,
            meta={'created_at': created_at}, **kw,
        )

    child(CHILDREN.judge_df, contested=True)
    child(CHILDREN.hand_df, contested=True)
    child(CHILDREN.unproven_df, contested=True)
    child(CHILDREN.marked_df, contested=True, contested_by_triage=True)
    child(CHILDREN.early_df, contested=True, created_at=CREATED_BEFORE_WINDOW)
    child(CHILDREN.amendment_df)
    child(CHILDREN.judge_reify, project=REIFY, contested=True)
    write_transcript(archive / 'cwd' / 'session.jsonl', [
        *add_memory_call('toolu_1', contested_ack(CHILDREN.judge_df, PARENT), metadata={'source': 's'}),
        *add_memory_call('toolu_2', ack([CHILDREN.hand_df]), metadata=HAND_DECLARED_META),
        *add_memory_call('toolu_3', contested_ack(CHILDREN.early_df, PARENT)),
        *add_memory_call('toolu_4', contested_ack(CHILDREN.marked_df, PARENT)),
        *add_memory_call('toolu_5', contested_ack(CHILDREN.judge_reify, PARENT), project_id=REIFY),
    ])


async def _harness(mock_config, tmp_path: Path, prefixes: list[str]):
    built = await build_harness(mock_config, tmp_path, metadata_patch_prefixes=prefixes)
    yield built
    await built.journal.close()
    assert_store_invariants(built)


@pytest_asyncio.fixture
async def harness(mock_config, tmp_path):
    async for built in _harness(mock_config, tmp_path, ALL_LINK_HEAL_PREFIXES):
        yield built


@dataclass
class Backfill:
    """One test's backfill runs: the seeded server, the archive, the ledger dir."""

    harness: LinkHealHarness
    config: Any
    root: Path
    calls: list[tuple[str, dict[str, Any]]]

    @property
    def archive(self) -> Path:
        return self.root / 'archive'

    @property
    def ledger_dir(self) -> Path:
        return self.root / 'ledger'

    @property
    def ledger_path(self) -> Path:
        return self.ledger_dir / LEDGER_FILENAME

    def argv(self, *extra: str) -> list[str]:
        return [
            '--project', DF, '--project', REIFY,
            '--transcripts-root', str(self.archive),
            '--since', WINDOW_SINCE_ARG,
            *extra,
        ]

    def env(self, *, tool_caller: ToolCaller | None = None, census: LinkCensus | None = None):
        caller = tool_caller or self.harness.recording_tool_caller(self.calls)
        return mod.BackfillEnv(
            config_loader=lambda _path: self.config,
            tool_caller_for=lambda _url: contextlib.nullcontext(caller),
            census_for=lambda _config: contextlib.nullcontext(census or self.harness.mem0),
            ledger_dir_for=lambda _config: self.ledger_dir,
            home_root_for=lambda _config: self.root / 'home',
            now=lambda: NOW,
        )

    async def run(self, capsys, *extra: str, **env: Any) -> tuple[int, dict[str, Any] | None]:
        """The script's exit code and the JSON report it printed, if any."""
        code = await mod.run(self.argv(*extra), self.env(**env))
        out = capsys.readouterr().out
        return code, (json.loads(out) if out.strip() else None)

    def writes(self) -> list[dict[str, Any]]:
        return [arguments for tool, arguments in self.calls if tool == WRITE_TOOL]

    def ledger_rows(self, table: str) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        conn = sqlite3.connect(f'file:{self.ledger_path}?mode=ro', uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in conn.execute(f'SELECT * FROM {table} ORDER BY id')]
        finally:
            conn.close()


@pytest.fixture
def backfill(harness, mock_config, tmp_path) -> Backfill:
    made = Backfill(harness=harness, config=mock_config, root=tmp_path / 'backfill', calls=[])
    seed_window(harness, made.archive)
    return made


@pytest.mark.asyncio
class TestDryRun:
    async def test_the_dry_run_counts_every_class_and_writes_nothing(self, backfill, capsys):
        code, report = await backfill.run(capsys)

        assert code == mod.EXIT_OK
        assert report is not None
        df, reify = report['projects'][DF], report['projects'][REIFY]
        assert df['counts'] == {
            'population': 3,
            'judge_proven': 1,
            'hand_declared': 1,
            'evidence_conflict': 0,
            'unproven': 1,
            'already_marked': 1,
            'read_failed': 0,
        }
        assert df['children']['judge_proven'] == [CHILDREN.judge_df]
        assert df['children']['hand_declared'] == [CHILDREN.hand_df]
        assert df['children']['unproven'] == [CHILDREN.unproven_df]
        assert reify['counts']['judge_proven'] == 1
        assert reify['children']['judge_proven'] == [CHILDREN.judge_reify]
        printed = json.dumps(report)
        assert CHILDREN.early_df not in printed
        assert CHILDREN.amendment_df not in printed
        assert backfill.writes() == []
        assert backfill.harness.mem0.write_count == 0

    async def test_the_dry_run_is_ledgered_with_the_reported_counts(self, backfill, capsys):
        _code, report = await backfill.run(capsys)

        (run,) = backfill.ledger_rows('runs')
        assert report is not None
        assert run['run_id'] == report['run_id']
        assert run['mode'] == 'dry_run'
        assert run['since'] == WINDOW_SINCE_ARG
        assert run['until'] == NOW.isoformat()
        assert json.loads(run['counts_json']) == {
            project: body['counts'] for project, body in report['projects'].items()
        }
        assert backfill.ledger_rows('marks') == []

    async def test_an_unreachable_server_is_refused_before_anything_is_written(
        self, backfill, capsys,
    ):
        async def unreachable(tool: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
            backfill.calls.append((tool, dict(arguments)))
            raise ConnectionError('connection refused')

        code, report = await backfill.run(capsys, tool_caller=unreachable)

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.writes() == []
        assert backfill.ledger_rows('runs') == []

    async def test_a_failed_census_is_refused_before_anything_is_written(self, backfill, capsys):
        code, report = await backfill.run(capsys, census=FailingCensus())

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.writes() == []
        assert backfill.ledger_rows('runs') == []

    @pytest.mark.parametrize(
        'extra',
        [
            pytest.param(['--until', WINDOW_SINCE_ARG], id='empty-window'),
            pytest.param(['--until', '2026-10-20T00:00:00'], id='no-utc-offset'),
        ],
    )
    async def test_a_bad_window_is_refused(self, backfill, capsys, extra):
        code, report = await backfill.run(capsys, *extra)

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.calls == []

    async def test_a_missing_transcripts_root_is_refused(self, backfill, capsys):
        missing = str(backfill.root / 'no-such-archive')

        code, report = await backfill.run(capsys, '--transcripts-root', missing)

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.calls == []
