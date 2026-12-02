"""A seeded held pool, a judge stubbed at the LLM boundary, and a pack sweep built over them.

Tasks are written straight to a real ``SqliteTaskBackend``; a real ``TaskInterceptor`` is used only
to hold them (``backfill_followup_holds``), so the pool is held exactly as the live stock is. The
judge is a real ``TaskCurator`` whose ``invoke`` answers each pack it is shown as one whole pack.

Hubs are keys more than 2% of the held pool declare, so :meth:`SweepWorld.seed_padding` adds over a
hundred unrelated held members: below that, any key two pack members share is a hub. The sweep's
clock runs :data:`SWEEP_DELAY` after seeding, past the 14-day rider reservation.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final
from unittest.mock import AsyncMock

from _curator_helpers import agent_result, make_config
from shared.cli_invoke import AgentResult
from shared.cost_store import CostStore
from shared.prompt_artifact import PromptArtifactStore

from fused_memory.backends.sqlite_task_backend import SqliteTaskBackend
from fused_memory.config.schema import FusedMemoryConfig, TaskmasterConfig
from fused_memory.middleware.pack_ledger import LEDGER_FILENAME, PackLedger
from fused_memory.middleware.pack_sweep import PackSweep, TaskRows
from fused_memory.middleware.task_curator import TaskCurator
from fused_memory.middleware.task_interceptor import TaskInterceptor
from fused_memory.models.scope import resolve_project_id
from fused_memory.reconciliation.event_buffer import EventBuffer

SWEEP_DELAY: Final = timedelta(days=30)
PADDING: Final = 110
LOCK_DEPTH: Final = 12
_PROMPT_MEMBERS = re.compile(r'^members: (.+)$', re.MULTILINE)


def prompt_members(prompt: str) -> list[int]:
    """The member ids the judge prompt's ``members:`` line names, in order."""
    found = _PROMPT_MEMBERS.search(prompt)
    assert found is not None, prompt
    return [int(task_id) for task_id in found.group(1).split(', ')]


def whole_pack_answer(members: list[int]) -> dict[str, Any]:
    return {
        'verdict': 'pack',
        'groups': [{
            'member_ids': members,
            'title': f'Pack of {members}',
            'description': f'One task for {members}',
            'details': f'Do {members} as one change',
            'justification': 'one concern',
        }],
        'justification': 'coherent',
    }


def judge_whole_pack(**kwargs: Any) -> AgentResult:
    """An ``invoke`` answer judging every pack it is shown whole."""
    return agent_result(whole_pack_answer(prompt_members(kwargs['prompt'])))


def sweep_config() -> FusedMemoryConfig:
    config = make_config()
    config.taskmaster = None
    config.curator.lock_depth = LOCK_DEPTH
    config.curator.pack_sweep.mode = 'observe'
    return config


async def no_pending_tickets() -> Collection[str]:
    return ()


def tasks_db_row_hash_of(rows: list[Mapping[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class StoreDouble:
    """The sweep's task reads over *backend*: each read's root recorded, *failing_roots*' raising."""

    backend: SqliteTaskBackend
    failing_roots: frozenset[str] = frozenset()
    reads: list[str] = field(default_factory=list)

    async def get_tasks(
        self,
        project_root: str,
        tag: str | None = None,
        statuses: list[str] | None = None,
        fields: Sequence[str] | None = None,
    ) -> Mapping[str, Any]:
        self.reads.append(project_root)
        if project_root in self.failing_roots:
            raise RuntimeError(f'task store unreadable at {project_root}')
        return await self.backend.get_tasks(project_root, tag=tag, statuses=statuses, fields=fields)


def build_curator(config: FusedMemoryConfig, tmp_path: Path, invoke: AsyncMock) -> TaskCurator:
    """A real curator over *config* whose LLM is *invoke*, its stores under *tmp_path*."""
    return TaskCurator(
        config,
        prompt_store=PromptArtifactStore(tmp_path / 'prompts'),
        cost_store=CostStore(tmp_path / 'costs.db'),
        invoke=invoke,
    )


@dataclass
class SweepWorld:
    """One project's held pool over real stores, with the judge's ``invoke`` stub."""

    tmp_path: Path
    root: str
    project_id: str
    backend: SqliteTaskBackend
    interceptor: TaskInterceptor
    config: FusedMemoryConfig
    ledger: PackLedger
    invoke: AsyncMock
    curator: TaskCurator
    seeded_at: datetime

    @property
    def sweep_now(self) -> datetime:
        return self.seeded_at + SWEEP_DELAY

    async def seed(
        self,
        title: str,
        *,
        parent: int,
        files: tuple[str, ...],
        description: str = '',
        details: str = '',
        priority: str = 'low',
        metadata: Mapping[str, Any] | None = None,
    ) -> int:
        """A pending low agent follow-up, written past every submit-boundary guard."""
        stored = {
            'source': 'agent-followup',
            'spawn_context': 'agent_followup',
            'spawned_from': str(parent),
            'files': list(files),
            **(metadata or {}),
        }
        created = await self.backend.add_task(
            project_root=self.root, title=title, description=description, details=details,
            priority=priority, metadata=json.dumps(stored),
        )
        return int(created['id'])

    async def seed_padding(self, count: int = PADDING) -> list[int]:
        """Unrelated held members: each its own parent and file, no recipe in the title."""
        return [
            await self.seed(
                f'Tighten widget handling {i}', parent=5000 + i, files=(f'pad/widget_{i}.py',),
                metadata={'suggestion_hash': f'pad-{i}'},
            )
            for i in range(count)
        ]

    async def hold_all(self) -> None:
        await self.interceptor.backfill_followup_holds(self.root, known_roots=[self.root])

    async def row(self, task_id: int) -> dict[str, Any]:
        return dict(await self.backend.get_task(str(task_id), self.root))

    async def row_hash(self) -> str:
        """A hash of every task row in the store, whatever its status."""
        return tasks_db_row_hash_of(list((await self.backend.get_tasks(self.root))['tasks']))

    def build_sweep(
        self,
        *,
        tasks: TaskRows | None = None,
        ledger: PackLedger | None = None,
        curator: Callable[[], Awaitable[TaskCurator | None]] | None = None,
        projects_with_pending_tickets: Callable[[], Awaitable[Collection[str]]] = no_pending_tickets,
        known_projects: Mapping[str, str] | None = None,
        clock: Callable[[], datetime] | None = None,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> PackSweep:
        async def this_curator() -> TaskCurator | None:
            return self.curator

        async def never_sleep(_seconds: float) -> None:
            raise AssertionError('this sweep was not built to sleep')

        return PackSweep(
            self.config,
            tasks=tasks or self.backend,
            ledger=ledger or self.ledger,
            curator=curator or this_curator,
            projects_with_pending_tickets=projects_with_pending_tickets,
            known_projects=known_projects or {self.project_id: self.root},
            clock=clock or (lambda: self.sweep_now),
            sleep=sleep or never_sleep,
        )


@contextlib.asynccontextmanager
async def sweep_world(tmp_path: Path) -> AsyncIterator[SweepWorld]:
    """An empty project at ``tmp_path/'proj'`` with every store the sweep reads."""
    root_path = tmp_path / 'proj'
    root_path.mkdir()
    root = str(root_path)
    backend = SqliteTaskBackend(TaskmasterConfig(project_root=str(tmp_path)))
    await backend.start()
    event_buffer = EventBuffer(db_path=tmp_path / 'events.db', buffer_size_threshold=100)
    await event_buffer.initialize()
    config = sweep_config()
    interceptor = TaskInterceptor(backend, None, event_buffer, config)
    invoke = AsyncMock(side_effect=judge_whole_pack)
    curator = build_curator(config, tmp_path, invoke)
    try:
        yield SweepWorld(
            tmp_path=tmp_path,
            root=root,
            project_id=resolve_project_id(root),
            backend=backend,
            interceptor=interceptor,
            config=config,
            ledger=PackLedger(tmp_path / 'data' / LEDGER_FILENAME),
            invoke=invoke,
            curator=curator,
            seeded_at=datetime.now(UTC),
        )
    finally:
        await interceptor.close()
        await event_buffer.close()
        await backend.close()


def item_record(key: str, *, parent: int, files: tuple[str, ...]) -> dict[str, Any]:
    return {'key': key, 'summary': f'observation {key}', 'files': list(files), 'origin_task': str(parent)}


@dataclass(frozen=True)
class ObservePool:
    """The seeded pool: two a2 packs, one c2 recipe pack, four excluded members and the padding.

    Each excluded member shares a non-hub key and the parent of ``pack_a``, so only its exclusion
    keeps it out of that pack.
    """

    pack_a: tuple[int, int]
    pack_b: tuple[int, int]
    recipe: tuple[int, int]
    excluded: Mapping[str, int]
    held: int


async def seed_observe_pool(world: SweepWorld) -> ObservePool:
    a_files = (('pa/shared_a.py', 'pa/k1.py', 'pa/k2.py'), ('pa/shared_a.py', 'pa/k3.py', 'pa/k4.py'))
    pack_a = (
        await world.seed(
            'Guard the retry budget in the client', parent=501, files=a_files[0],
            description='first a', details='details a1',
            metadata={'followup_items': [item_record('a1-item', parent=501, files=a_files[0])]},
        ),
        await world.seed(
            'Bound the retry budget in the server', parent=501, files=a_files[1],
            description='second a', details='details a2', priority='polish',
            metadata={'followup_items': [item_record('a2-item', parent=501, files=a_files[1])]},
        ),
    )
    pack_b = (
        await world.seed(
            'Name the queue timeout', parent=502, files=('pb/shared_b.py',),
            metadata={'suggestion_hash': 'b1-hash'},
        ),
        await world.seed(
            'Log the queue timeout', parent=502, files=('pb/shared_b.py', 'pb/other.py'),
            metadata={'suggestion_hash': 'b2-hash'},
        ),
    )
    recipe = (
        await world.seed(
            'Deduplicate the two copies of the retry helper', parent=601, files=('pc/retry.py',),
            metadata={'suggestion_hash': 'c1-hash'},
        ),
        await world.seed(
            'Deduplicate the copies of the backoff table', parent=602, files=('pd/backoff.py',),
            metadata={'suggestion_hash': 'c2-hash'},
        ),
    )
    marked_at = (world.seeded_at - timedelta(days=1)).isoformat()
    excluded = {
        'claimed': await world.seed('Tidy the client k1', parent=501, files=('pa/k1.py',)),
        'has_branch': await world.seed(
            'Tidy the client k2', parent=501, files=('pa/k2.py',),
            metadata={'branch_base_sha': 'abc123'},
        ),
        'dedupe_skipped': await world.seed(
            'Tidy the server k3', parent=501, files=('pa/k3.py',),
            metadata={'dedupe_skipped': {'reason': 'curator outage', 'at': marked_at}},
        ),
        'rider': await world.seed(
            'Tidy the server k4', parent=501, files=('pa/k4.py',), metadata={'rider_of': 999},
        ),
    }
    padding = await world.seed_padding()
    await world.hold_all()
    await world.backend.set_task_claimant(
        str(excluded['claimed']), world.root, claimant_run_id='run-holding-it',
    )
    held = len(pack_a) + len(pack_b) + len(recipe) + len(excluded) + len(padding)
    return ObservePool(pack_a=pack_a, pack_b=pack_b, recipe=recipe, excluded=excluded, held=held)


FIVE_PACK_DECLINE: Final = 'the host was too broad'


async def seed_five_member_pack(world: SweepWorld) -> tuple[int, int, int, int, int]:
    """One a2 pack of five members, each sharing one file with the next; the first was declined.

    Each shared file is declared by two members only, so none is a hub of the padded pool.
    """
    chain = ('pe/ab.py', 'pe/bc.py', 'pe/cd.py', 'pe/de.py')
    seeded = [
        await world.seed(
            f'Harden the export step {letter}', parent=701, files=chain[max(0, i - 1):i + 1],
            metadata={
                'suggestion_hash': f'export-{letter}',
                **({'rider_ledger': {'declines': 1, 'last_decline_reason': FIVE_PACK_DECLINE}}
                   if i == 0 else {}),
            },
        )
        for i, letter in enumerate('abcde')
    ]
    await world.seed_padding()
    await world.hold_all()
    a, b, c, d, e = seeded
    return a, b, c, d, e
