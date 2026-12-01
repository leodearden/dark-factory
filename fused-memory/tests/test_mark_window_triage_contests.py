"""The window backfill of the triage-contest marker (task 6840).

``scripts/mark_window_triage_contests.py`` marks a contested child with
``x_contested_by_triage`` only when that child's own ``add_memory`` ack,
archived in a Claude session transcript, proves write triage's judge wrote the
contest. The transcripts here are REAL jsonl files on ``tmp_path``, in the
archived Claude shape.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sqlite3
from collections.abc import Callable, Mapping, Sequence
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
    PARENT_TEXT,
    REIFY,
    WITHOUT_LINK_HEAL_PREFIX,
    FailingCensus,
    LinkHealHarness,
    assert_store_invariants,
    build_harness,
    corpus_basis,
    run_corpus_plan,
)

from fused_memory.maintenance import link_heal_defaults
from fused_memory.maintenance.link_heal import HealAction, Report
from fused_memory.maintenance.link_heal_executor import link_heal_agent_id
from fused_memory.maintenance.link_heal_ledger import LOCK_FILENAME, LinkHealLedger, RunLock
from fused_memory.maintenance.link_heal_store import (
    READ_TOOL,
    WRITE_TOOL,
    LinkCensus,
    LiveRecord,
    ToolCaller,
)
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

SCRIPTS_DIR = Path(__file__).parent.parent / 'scripts'
SCRIPT_PATH = SCRIPTS_DIR / 'mark_window_triage_contests.py'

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


def scan(*roots: Path, modified_since: datetime = WINDOW_SINCE):
    return mod.index_add_memory_acks(list(roots), modified_since=modified_since)


def index(*roots: Path, modified_since: datetime = WINDOW_SINCE):
    return scan(*roots, modified_since=modified_since).acks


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

    def test_a_call_answered_after_other_tool_results_is_still_paired(self, tmp_path):
        write_transcript(tmp_path / 's.jsonl', [
            tool_use_line('toolu_A'),
            tool_use_line('toolu_S', name=SEARCH_TOOL),
            tool_result_line('toolu_S', ack([CHILD_B])),
            tool_result_line('toolu_A', contested_ack(CHILD_A)),
        ])

        assert list(index(tmp_path)) == [(DF, CHILD_A)]

    def test_a_file_that_vanished_after_listing_is_counted_and_skipped(self, tmp_path):
        write_transcript(tmp_path / 'a.jsonl', add_memory_call('toolu_A', contested_ack(CHILD_A)))
        (tmp_path / 'gone.jsonl').symlink_to(tmp_path / 'no-such-session.jsonl')

        found = scan(tmp_path)

        assert list(found.acks) == [(DF, CHILD_A)]
        assert found.unreadable == 1

    @pytest.mark.skipif(os.geteuid() == 0, reason='root reads a mode-000 file')
    def test_a_file_that_cannot_be_opened_is_counted_and_skipped(self, tmp_path):
        write_transcript(tmp_path / 'a.jsonl', add_memory_call('toolu_A', contested_ack(CHILD_A)))
        locked = write_transcript(
            tmp_path / 'locked.jsonl', add_memory_call('toolu_B', contested_ack(CHILD_B)),
        )
        locked.chmod(0)
        try:
            found = scan(tmp_path)
        finally:
            locked.chmod(0o644)

        assert list(found.acks) == [(DF, CHILD_A)]
        assert found.unreadable == 1


OTHER_PARENT = 'cccccccc-0000-4000-8000-000000000002'


def contested_record(
    *, parent: str = CANONICAL, extra: Mapping[str, Any] | None = None,
) -> LiveRecord:
    """A live contested child of *parent*, carrying *extra* metadata too."""
    return LiveRecord(
        memory_id=CHILD_A,
        text='the contesting note',
        metadata={
            PARENT_ID_KEY: parent, 'kind': AMENDMENT_KIND, CONTESTED_METADATA_KEY: True, **(extra or {}),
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
        record = contested_record(extra={TRIAGE_CONTESTED_METADATA_KEY: True})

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
                contested_record(extra={TRIAGE_CONTESTED_METADATA_KEY: 'true'}),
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


def child_text(memory_id: str) -> str:
    return f'the note {memory_id}'


def seed_window(harness: LinkHealHarness, archive: Path) -> None:
    """The window population and the session transcript that wrote it."""

    def child(memory_id: str, project: str = DF, created_at: str = CREATED_IN_WINDOW, **kw: Any):
        harness.seed_link(
            child=memory_id, child_text=child_text(memory_id), project=project,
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


async def _harness(build_memory_service, mock_config, tmp_path: Path, prefixes: list[str]):
    built = await build_harness(
        build_memory_service, mock_config, tmp_path, metadata_patch_prefixes=prefixes,
    )
    yield built
    await built.journal.close()
    assert_store_invariants(built)


@pytest_asyncio.fixture
async def harness(build_memory_service, mock_config, tmp_path):
    async for built in _harness(build_memory_service, mock_config, tmp_path, ALL_LINK_HEAL_PREFIXES):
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

    async def undo(self, capsys, run_ref: str) -> tuple[int, dict[str, Any] | None]:
        """``--undo RUN`` as an operator types it: no survey arguments."""
        code = await mod.run(['--undo', run_ref], self.env())
        out = capsys.readouterr().out
        return code, (json.loads(out) if out.strip() else None)

    def writes(self) -> list[dict[str, Any]]:
        return [arguments for tool, arguments in self.calls if tool == WRITE_TOOL]

    def ledger_insert_run(self, run_id: str, mode: str) -> None:
        """A run row as another backfill run would have ledgered it."""
        conn = sqlite3.connect(self.ledger_path)
        try:
            with conn:
                conn.execute(
                    'INSERT INTO runs (run_id, mode, started_at) VALUES (?, ?, ?)',
                    (run_id, mode, NOW.isoformat()),
                )
        finally:
            conn.close()

    def ledger_rows(self, table: str) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        conn = sqlite3.connect(f'file:{self.ledger_path}?mode=ro', uri=True)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in conn.execute(f'SELECT * FROM {table} ORDER BY id')]
        finally:
            conn.close()


def seeded_backfill(harness: LinkHealHarness, config: Any, tmp_path: Path) -> Backfill:
    made = Backfill(harness=harness, config=config, root=tmp_path / 'backfill', calls=[])
    seed_window(harness, made.archive)
    return made


@pytest.fixture
def backfill(harness, mock_config, tmp_path) -> Backfill:
    return seeded_backfill(harness, mock_config, tmp_path)


@pytest_asyncio.fixture
async def unadmitted_backfill(build_memory_service, mock_config, tmp_path):
    """The seeded window over a server whose metadata allowlist does not admit ``link-heal-``."""
    async for built in _harness(build_memory_service, mock_config, tmp_path, WITHOUT_LINK_HEAL_PREFIX):
        yield seeded_backfill(built, mock_config, tmp_path)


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
        assert report['transcripts']['unreadable'] == 0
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
            'projects': {project: body['counts'] for project, body in report['projects'].items()},
        }
        assert backfill.ledger_rows('marks') == []

    async def test_a_child_the_survey_cannot_read_fails_the_run(self, backfill, capsys):
        backfill.harness.mem0.read_failures.add(CHILDREN.unproven_df)

        code, report = await backfill.run(capsys)

        assert code == mod.EXIT_FAILED
        assert report is not None
        counts = report['projects'][DF]['counts']
        assert (counts['read_failed'], counts['unproven']) == (1, 0)
        assert counts['judge_proven'] == 1

    async def test_an_unreadable_transcript_is_reported_and_not_fatal(self, backfill, capsys):
        (backfill.archive / 'gone.jsonl').symlink_to(backfill.root / 'no-such-session.jsonl')

        code, report = await backfill.run(capsys)

        assert code == mod.EXIT_OK
        assert report is not None
        assert report['transcripts']['unreadable'] == 1
        assert report['projects'][DF]['counts']['judge_proven'] == 1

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


JUDGE_PROVEN = ((DF, CHILDREN.judge_df), (REIFY, CHILDREN.judge_reify))


def marker_of(backfill: Backfill, project: str, child: str) -> Any:
    return backfill.harness.mem0.payload(project, child).get(TRIAGE_CONTESTED_METADATA_KEY)


def mark_rows(backfill: Backfill) -> dict[str, tuple[str, str | None]]:
    """Each ledgered mark's (state, detail), by child."""
    return {m['child_id']: (m['state'], m['detail']) for m in backfill.ledger_rows('marks')}


def after_first_read_of(
    backfill: Backfill, child: str, change: Callable[[dict[str, Any]], None],
) -> ToolCaller:
    """The recording caller, applying *change* to *child*'s payload once the survey has read it."""
    inner = backfill.harness.recording_tool_caller(backfill.calls)
    reads: list[str] = []

    async def call(tool: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        reply = await inner(tool, arguments)
        if tool == READ_TOOL and arguments['memory_id'] == child:
            reads.append(child)
            if len(reads) == 1:
                change(backfill.harness.mem0.payload(DF, child))
        return reply

    return call


def payloads(backfill: Backfill) -> dict[tuple[str, str], dict[str, Any]]:
    return {key: dict(backfill.harness.mem0.payload(*key)) for key in CHILDREN.seeded}


def written_children(backfill: Backfill) -> list[str]:
    return [arguments['memory_id'] for arguments in backfill.writes()]


async def corpus_plan(backfill: Backfill, tmp_path: Path, name: str):
    """link-heal's own plan over the window, with RELATED verdicts on the judge and hand
    children: the children it reported contested, and the heals it planned."""
    bases = tuple(
        corpus_basis(
            'RELATED', child=child, child_text=child_text(child), parent_text=PARENT_TEXT, key=key,
        )
        for key, child in (('H001', CHILDREN.judge_df), ('H002', CHILDREN.hand_df))
    )
    ledger = LinkHealLedger(tmp_path / f'{name}.db')
    try:
        report = await run_corpus_plan(backfill.harness, ledger, tmp_path / f'{name}.json', bases)
        heals = {(row.planned.child_id, row.planned.action) for row in ledger.run_actions(report.run_id)}
        contested = {
            record.child_id
            for record in ledger.run_records(report.run_id)
            if record.decision is Report.CONTESTED_REPORTED
        }
    finally:
        ledger.close()
    assert report.counts.contested_reported == len(contested)
    return contested, heals


@pytest.mark.asyncio
class TestApply:
    async def test_apply_marks_only_the_judge_proven_children(self, backfill, capsys):
        before = payloads(backfill)

        code, report = await backfill.run(capsys, '--apply')

        assert code == mod.EXIT_OK
        assert report is not None
        assert report['marks'] == {
            'applied': 2, 'skipped_stale': 0, 'unconfirmed': 0, 'failed': 0, 'not_attempted': 0,
        }
        agent_id = link_heal_agent_id(report['run_id'])
        writes = backfill.writes()
        assert sorted((w['project_id'], w['memory_id']) for w in writes) == sorted(JUDGE_PROVEN)
        for arguments in writes:
            assert arguments['metadata_patch'] == {TRIAGE_CONTESTED_METADATA_KEY: True}
            assert arguments['store'] == 'mem0'
            assert arguments['agent_id'] == agent_id
            assert 'metadata_delete_keys' not in arguments
        after = payloads(backfill)
        for key in CHILDREN.seeded:
            expected = dict(before[key])
            if key in JUDGE_PROVEN:
                expected[TRIAGE_CONTESTED_METADATA_KEY] = True
            assert after[key] == expected, key

    async def test_each_applied_mark_is_ledgered_with_its_images(self, backfill, capsys):
        _code, report = await backfill.run(capsys, '--apply')

        assert report is not None
        marks = backfill.ledger_rows('marks')
        assert sorted((m['project_id'], m['child_id']) for m in marks) == sorted(JUDGE_PROVEN)
        contested = {PARENT_ID_KEY: PARENT, 'kind': AMENDMENT_KIND, CONTESTED_METADATA_KEY: True}
        for mark in marks:
            assert mark['run_id'] == report['run_id']
            assert mark['state'] == 'applied'
            assert json.loads(mark['pre_image_json']) == contested
            assert json.loads(mark['post_image_json']) == {
                **contested, TRIAGE_CONTESTED_METADATA_KEY: True,
            }
            (archived,) = json.loads(mark['ack_json'])
            assert archived['routed'] == OUTCOME_CONTESTED
        (run,) = backfill.ledger_rows('runs')
        assert (run['run_id'], run['mode']) == (report['run_id'], 'apply')
        assert json.loads(run['counts_json']) == {
            'projects': {project: body['counts'] for project, body in report['projects'].items()},
            'marks': report['marks'],
        }

    async def test_a_marked_judge_contest_falls_to_link_heals_detach(
        self, backfill, capsys, tmp_path,
    ):
        contested_before, heals_before = await corpus_plan(backfill, tmp_path, 'before')

        await backfill.run(capsys, '--apply')
        contested_after, heals_after = await corpus_plan(backfill, tmp_path, 'after')

        assert heals_before == set()
        assert heals_after == {(CHILDREN.judge_df, HealAction.DETACH)}
        assert contested_before - contested_after == {child for _project, child in JUDGE_PROVEN}
        assert contested_after == {CHILDREN.hand_df, CHILDREN.unproven_df, CHILDREN.early_df}
        assert marker_of(backfill, DF, CHILDREN.hand_df) is None

    async def test_a_child_reparented_since_the_survey_is_skipped_stale(self, backfill, capsys):
        caller = after_first_read_of(
            backfill, CHILDREN.judge_df, lambda payload: payload.update({PARENT_ID_KEY: OTHER_PARENT}),
        )

        code, report = await backfill.run(capsys, '--apply', tool_caller=caller)

        assert code == mod.EXIT_OK
        assert report is not None
        assert CHILDREN.judge_df not in written_children(backfill)
        assert marker_of(backfill, DF, CHILDREN.judge_df) is None
        assert mark_rows(backfill)[CHILDREN.judge_df] == ('skipped_stale', PARENT_ID_KEY)
        assert report['marks']['skipped_stale'] == 1

    async def test_a_child_whose_text_changed_since_the_survey_is_skipped_stale(
        self, backfill, capsys,
    ):
        caller = after_first_read_of(
            backfill, CHILDREN.judge_df,
            lambda payload: payload.update(data='the note, edited since the survey'),
        )

        code, report = await backfill.run(capsys, '--apply', tool_caller=caller)

        assert code == mod.EXIT_OK
        assert report is not None
        assert CHILDREN.judge_df not in written_children(backfill)
        assert marker_of(backfill, DF, CHILDREN.judge_df) is None
        assert mark_rows(backfill)[CHILDREN.judge_df] == ('skipped_stale', 'child_sha256')

    async def test_a_write_the_re_read_does_not_show_fails_the_run(self, backfill, capsys):
        inner = backfill.harness.recording_tool_caller(backfill.calls)

        async def marker_lost_after_write(tool: str, arguments: dict[str, Any]):
            reply = await inner(tool, arguments)
            if tool == WRITE_TOOL:
                backfill.harness.mem0.payload(DF, arguments['memory_id']).pop(
                    TRIAGE_CONTESTED_METADATA_KEY,
                )
            return reply

        code, report = await backfill.run(capsys, '--apply', tool_caller=marker_lost_after_write)

        assert code == mod.EXIT_FAILED
        assert report is not None
        assert report['marks'] == {
            'applied': 0, 'skipped_stale': 0, 'unconfirmed': 1, 'failed': 0, 'not_attempted': 1,
        }
        rows = mark_rows(backfill)
        assert rows[CHILDREN.judge_df] == ('unconfirmed', f'verify: {TRIAGE_CONTESTED_METADATA_KEY}')
        assert rows[CHILDREN.judge_reify] == ('not_attempted', None)
        assert written_children(backfill) == [CHILDREN.judge_df]

    async def test_an_apply_while_link_heal_holds_the_run_lock_is_refused(
        self, backfill, capsys,
    ):
        backfill.ledger_dir.mkdir(parents=True)
        with RunLock(backfill.ledger_dir / LOCK_FILENAME):
            code, report = await backfill.run(capsys, '--apply')

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.writes() == []
        assert backfill.ledger_rows('runs') == []

    async def test_a_refused_write_stops_the_run(self, unadmitted_backfill, capsys):
        backfill = unadmitted_backfill

        code, report = await backfill.run(capsys, '--apply')

        assert code == mod.EXIT_FAILED
        assert report is not None
        assert report['marks'] == {
            'applied': 0, 'skipped_stale': 0, 'unconfirmed': 1, 'failed': 0, 'not_attempted': 1,
        }
        assert written_children(backfill) == [CHILDREN.judge_df]
        states = mark_rows(backfill)
        assert states[CHILDREN.judge_reify] == ('not_attempted', None)
        refused_state, refused_detail = states[CHILDREN.judge_df]
        assert refused_state == 'unconfirmed'
        assert refused_detail is not None
        assert 'Mem0UpdateNotAuthorized' in refused_detail
        for key in CHILDREN.seeded:
            if key != (DF, CHILDREN.marked_df):
                assert marker_of(backfill, *key) is None, key

    async def test_a_second_apply_finds_them_already_marked(self, backfill, capsys):
        await backfill.run(capsys, '--apply')
        backfill.calls.clear()

        code, report = await backfill.run(capsys, '--apply')

        assert code == mod.EXIT_OK
        assert report is not None
        assert backfill.writes() == []
        assert report['marks']['applied'] == 0
        assert sorted(report['projects'][DF]['children']['already_marked']) == sorted(
            [CHILDREN.judge_df, CHILDREN.marked_df],
        )
        assert report['projects'][REIFY]['children']['already_marked'] == [CHILDREN.judge_reify]


def sharing_prefix(run_id: str) -> str:
    """Another run id with *run_id*'s first 8 characters."""
    rest = '0' * 24 if run_id[8:] != '0' * 24 else 'f' * 24
    return run_id[:8] + rest


def link_keys(backfill: Backfill, project: str, child: str) -> dict[str, Any]:
    payload = backfill.harness.mem0.payload(project, child)
    return {key: payload.get(key) for key in (PARENT_ID_KEY, 'kind', CONTESTED_METADATA_KEY)}


async def applied_run(backfill: Backfill, capsys) -> str:
    code, report = await backfill.run(capsys, '--apply')
    assert code == mod.EXIT_OK
    assert report is not None
    backfill.calls.clear()
    return report['run_id']


@pytest.mark.asyncio
class TestUndo:
    @pytest.mark.parametrize('ref_length', [None, 8], ids=['full-run-id', 'run8'])
    async def test_undo_takes_back_every_applied_mark(self, backfill, capsys, ref_length):
        apply_run = await applied_run(backfill, capsys)
        links = {key: link_keys(backfill, *key) for key in JUDGE_PROVEN}

        code, report = await backfill.undo(capsys, apply_run[:ref_length])

        assert code == mod.EXIT_OK
        assert report is not None
        assert report['undo_of'] == apply_run
        assert report['marks']['applied'] == len(JUDGE_PROVEN)
        writes = backfill.writes()
        assert sorted((w['project_id'], w['memory_id']) for w in writes) == sorted(JUDGE_PROVEN)
        for arguments in writes:
            assert arguments['metadata_delete_keys'] == [TRIAGE_CONTESTED_METADATA_KEY]
            assert 'metadata_patch' not in arguments
            assert arguments['agent_id'] == link_heal_agent_id(report['run_id'])
        for key in JUDGE_PROVEN:
            assert TRIAGE_CONTESTED_METADATA_KEY not in backfill.harness.mem0.payload(*key)
            assert link_keys(backfill, *key) == links[key]
        apply_marks = [m for m in backfill.ledger_rows('marks') if m['run_id'] == apply_run]
        assert {m['state'] for m in apply_marks} == {'undone'}
        (undo_run,) = [run for run in backfill.ledger_rows('runs') if run['mode'] == 'undo']
        assert (undo_run['run_id'], undo_run['undo_of']) == (report['run_id'], apply_run)
        assert json.loads(undo_run['counts_json']) == {'marks': report['marks']}

    async def test_a_marker_already_gone_is_skipped_stale(self, backfill, capsys):
        apply_run = await applied_run(backfill, capsys)
        backfill.harness.mem0.payload(DF, CHILDREN.judge_df).pop(TRIAGE_CONTESTED_METADATA_KEY)

        code, report = await backfill.undo(capsys, apply_run)

        assert code == mod.EXIT_OK
        assert report is not None
        assert written_children(backfill) == [CHILDREN.judge_reify]
        undo_marks = {
            m['child_id']: (m['state'], m['detail'])
            for m in backfill.ledger_rows('marks')
            if m['run_id'] == report['run_id']
        }
        assert undo_marks[CHILDREN.judge_df] == ('skipped_stale', TRIAGE_CONTESTED_METADATA_KEY)
        assert undo_marks[CHILDREN.judge_reify][0] == 'applied'
        assert report['marks']['skipped_stale'] == 1

    async def test_an_undo_while_link_heal_holds_the_run_lock_is_refused(self, backfill, capsys):
        apply_run = await applied_run(backfill, capsys)

        with RunLock(backfill.ledger_dir / LOCK_FILENAME):
            code, report = await backfill.undo(capsys, apply_run)

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.writes() == []
        assert all(marker_of(backfill, *key) is True for key in JUDGE_PROVEN)
        assert [run['mode'] for run in backfill.ledger_rows('runs')] == ['apply']

    async def test_a_second_undo_of_the_same_run_is_refused(self, backfill, capsys):
        apply_run = await applied_run(backfill, capsys)
        await backfill.undo(capsys, apply_run)
        backfill.calls.clear()

        code, report = await backfill.undo(capsys, apply_run)

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.writes() == []

    async def test_an_undo_of_a_dry_run_is_refused(self, backfill, capsys):
        _code, dry = await backfill.run(capsys)
        assert dry is not None
        backfill.calls.clear()

        code, report = await backfill.undo(capsys, dry['run_id'])

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.writes() == []

    async def test_an_undo_of_an_unknown_run_is_refused(self, backfill, capsys):
        await applied_run(backfill, capsys)

        code, report = await backfill.undo(capsys, 'ffffffff')

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.writes() == []

    @pytest.mark.parametrize('ref_length', [0, 3, 7], ids=['empty', 'three', 'seven'])
    async def test_a_run_ref_shorter_than_eight_characters_is_refused(
        self, backfill, capsys, ref_length,
    ):
        apply_run = await applied_run(backfill, capsys)

        code, report = await backfill.undo(capsys, apply_run[:ref_length])

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.writes() == []

    async def test_a_run_ref_that_is_not_lowercase_hex_is_refused(self, backfill, capsys):
        apply_run = await applied_run(backfill, capsys)

        code, report = await backfill.undo(capsys, apply_run.upper())

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.writes() == []

    async def test_a_run_ref_naming_two_runs_is_refused(self, backfill, capsys):
        apply_run = await applied_run(backfill, capsys)
        backfill.ledger_insert_run(sharing_prefix(apply_run), 'dry_run')

        code, report = await backfill.undo(capsys, apply_run[:8])

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.writes() == []


def cancelled_on_first_write(backfill: Backfill, *, after_it_lands: bool) -> ToolCaller:
    """The recording caller, cancelled as an operator's Ctrl-C would at the first write."""
    inner = backfill.harness.recording_tool_caller(backfill.calls)

    async def call(tool: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        if tool == WRITE_TOOL and not after_it_lands:
            raise asyncio.CancelledError
        reply = await inner(tool, arguments)
        if tool == WRITE_TOOL:
            raise asyncio.CancelledError
        return reply

    return call


async def interrupted_apply(backfill: Backfill, capsys, *, after_it_lands: bool) -> str:
    """An --apply stopped at its first write; the stopped run's id."""
    caller = cancelled_on_first_write(backfill, after_it_lands=after_it_lands)
    with pytest.raises(asyncio.CancelledError):
        await backfill.run(capsys, '--apply', tool_caller=caller)
    backfill.calls.clear()
    (run,) = backfill.ledger_rows('runs')
    return run['run_id']


def mark_states(backfill: Backfill, run_id: str) -> dict[str, str]:
    return {m['child_id']: m['state'] for m in backfill.ledger_rows('marks') if m['run_id'] == run_id}


@pytest.mark.asyncio
class TestInterruptedApply:
    async def test_a_write_in_flight_is_ledgered_as_sending(self, backfill, capsys):
        apply_run = await interrupted_apply(backfill, capsys, after_it_lands=True)

        assert marker_of(backfill, DF, CHILDREN.judge_df) is True
        assert mark_states(backfill, apply_run) == {
            CHILDREN.judge_df: 'sending', CHILDREN.judge_reify: 'not_attempted',
        }

    async def test_undo_takes_back_a_mark_that_landed_before_the_stop(self, backfill, capsys):
        apply_run = await interrupted_apply(backfill, capsys, after_it_lands=True)

        code, report = await backfill.undo(capsys, apply_run)

        assert code == mod.EXIT_OK
        assert report is not None
        assert report['marks']['applied'] == 1
        assert written_children(backfill) == [CHILDREN.judge_df]
        assert marker_of(backfill, DF, CHILDREN.judge_df) is None
        assert mark_states(backfill, apply_run)[CHILDREN.judge_df] == 'undone'

    async def test_undo_writes_nothing_for_a_send_that_never_landed(self, backfill, capsys):
        apply_run = await interrupted_apply(backfill, capsys, after_it_lands=False)

        code, report = await backfill.undo(capsys, apply_run)

        assert code == mod.EXIT_OK
        assert report is not None
        assert report['marks']['skipped_stale'] == 1
        assert backfill.writes() == []
        assert marker_of(backfill, DF, CHILDREN.judge_df) is None


def reads_fail_after_first_write(backfill: Backfill) -> ToolCaller:
    """The recording caller, whose every read raises once a write has been sent."""
    inner = backfill.harness.recording_tool_caller(backfill.calls)
    wrote: list[str] = []

    async def call(tool: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        if tool == READ_TOOL and wrote:
            raise ConnectionError('connection reset')
        if tool == WRITE_TOOL:
            wrote.append(arguments['memory_id'])
        return await inner(tool, arguments)

    return call


def write_raises(backfill: Backfill, *, after_it_lands: bool) -> ToolCaller:
    """The recording caller, whose every write raises, after or before the patch lands."""
    inner = backfill.harness.recording_tool_caller(backfill.calls)

    async def call(tool: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        if tool != WRITE_TOOL:
            return await inner(tool, arguments)
        if after_it_lands:
            await inner(tool, arguments)
        raise ConnectionError('read timeout')

    return call


def second_read_of_fails(backfill: Backfill, child: str) -> ToolCaller:
    """The recording caller, whose second read of *child* (the corroborating one) raises."""
    inner = backfill.harness.recording_tool_caller(backfill.calls)
    reads: list[str] = []

    async def call(tool: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
        if tool == READ_TOOL and arguments['memory_id'] == child:
            reads.append(child)
            if len(reads) == 2:
                raise ConnectionError('connection reset')
        return await inner(tool, arguments)

    return call


async def failed_apply(backfill: Backfill, capsys, caller: ToolCaller) -> tuple[str, list[str]]:
    """An --apply its first mark stopped; its run id, and the children it wrote."""
    code, report = await backfill.run(capsys, '--apply', tool_caller=caller)
    assert code == mod.EXIT_FAILED
    assert report is not None
    written = written_children(backfill)
    backfill.calls.clear()
    return report['run_id'], written


@pytest.mark.asyncio
class TestUnconfirmedWrite:
    async def test_a_landed_write_whose_verify_read_fails_is_unconfirmed_and_undone(
        self, backfill, capsys,
    ):
        apply_run, _written = await failed_apply(
            backfill, capsys, reads_fail_after_first_write(backfill),
        )

        rows = mark_rows(backfill)
        assert rows[CHILDREN.judge_df] == ('unconfirmed', 'verify read: ConnectionError')
        assert rows[CHILDREN.judge_reify] == ('not_attempted', None)
        assert marker_of(backfill, DF, CHILDREN.judge_df) is True

        code, report = await backfill.undo(capsys, apply_run)

        assert code == mod.EXIT_OK
        assert report is not None
        assert report['marks']['applied'] == 1
        assert written_children(backfill) == [CHILDREN.judge_df]
        assert marker_of(backfill, DF, CHILDREN.judge_df) is None
        assert mark_states(backfill, apply_run)[CHILDREN.judge_df] == 'undone'

    async def test_a_write_that_raises_after_landing_is_unconfirmed_and_undone(
        self, backfill, capsys,
    ):
        apply_run, _written = await failed_apply(
            backfill, capsys, write_raises(backfill, after_it_lands=True),
        )

        state, detail = mark_rows(backfill)[CHILDREN.judge_df]
        assert state == 'unconfirmed'
        assert detail is not None
        assert detail.startswith('ConnectionError')
        assert marker_of(backfill, DF, CHILDREN.judge_df) is True

        code, report = await backfill.undo(capsys, apply_run)

        assert code == mod.EXIT_OK
        assert report is not None
        assert marker_of(backfill, DF, CHILDREN.judge_df) is None
        assert mark_states(backfill, apply_run)[CHILDREN.judge_df] == 'undone'

    async def test_a_write_that_raises_before_landing_is_unconfirmed_and_undo_writes_nothing(
        self, backfill, capsys,
    ):
        apply_run, _written = await failed_apply(
            backfill, capsys, write_raises(backfill, after_it_lands=False),
        )

        assert mark_rows(backfill)[CHILDREN.judge_df][0] == 'unconfirmed'
        assert marker_of(backfill, DF, CHILDREN.judge_df) is None

        code, report = await backfill.undo(capsys, apply_run)

        assert code == mod.EXIT_OK
        assert report is not None
        assert report['marks']['skipped_stale'] == 1
        assert backfill.writes() == []

    async def test_a_corroboration_read_failure_is_failed_and_never_sent(self, backfill, capsys):
        apply_run, written = await failed_apply(
            backfill, capsys, second_read_of_fails(backfill, CHILDREN.judge_df),
        )

        rows = mark_rows(backfill)
        assert rows[CHILDREN.judge_df] == ('failed', 'ConnectionError')
        assert rows[CHILDREN.judge_reify][0] == 'not_attempted'
        assert written == []

        code, report = await backfill.undo(capsys, apply_run)

        assert (code, report) == (mod.EXIT_REFUSED, None)
        assert backfill.writes() == []


class TestRunLockSharedWithLinkHeal:
    def test_both_scripts_lock_the_same_ledger_directory_in_production(self, mock_config):
        link_heal_cli = load_script_module(SCRIPTS_DIR / 'link_heal.py', mod_name='link_heal_cli')

        backfill_dir = mod.BackfillEnv().ledger_dir_for(mock_config)

        assert backfill_dir == link_heal_cli.LinkHealEnv().ledger_dir_for(mock_config)
        assert backfill_dir == link_heal_defaults.config_ledger_dir(mock_config)
