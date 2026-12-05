"""Task 5796: the cadenced PTODO liveness sweep.

The sweep runs reify-audit's task-DB-dependent PTODO lanes against a project's
main checkout and files one deduplicated healing task per run.  These tests
drive its public pass, ``run_ptodo_liveness_pass``, end to end against a fake
reify-audit and an in-memory task store (filing, dedup, escalation,
provisioning and the pass log line), plus the fingerprint rule and findings
parser it is built on, pinned against reify's canonical emitter
``ptodo-baseline-gen``.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest
from _orch_helpers import assert_isolated_git_repo, git_env_with_ceiling
from escalation.queue import EscalationQueue
from shared.proc_group import scan_process_groups_under_path
from shared.task_metadata import parse_metadata
from shared.task_submit import SubmitFailed, SubmittedTask
from shared.testing_own_time import run_on_own_time

from orchestrator.ptodo_liveness_sweep import (
    ESCALATION_ROLE,
    ESCALATION_SENTINEL,
    FILING_ESCALATION_ROLE,
    FINGERPRINTS_KEY,
    SPAWN_CONTEXT,
    PtodoFinding,
    Severity,
    fingerprint,
    parse_audit_findings,
    run_ptodo_liveness_pass,
)

pytestmark = pytest.mark.medium


def _finding_json(
    path: str, summary: str, *, severity: str = 'High', pattern: str = 'PTodo', evidence: list | None = None,
) -> dict:
    return {
        'pattern': pattern,
        'severity': severity,
        'task_id': path,
        'summary': summary,
        'evidence': evidence if evidence is not None else [{'File': {'path': path}}],
    }


def _stderr_with(findings: list[dict], *, breadcrumb: str = '') -> str:
    return breadcrumb + json.dumps(findings, indent=2) + '\n'


class TestFingerprint:
    def test_reify_orphaned_example(self):
        assert fingerprint(
            'crates/reify-eval/src/engine_purposes.rs', 'orphaned: line 7: #4551 status=done: // FIXME(#4551): x',
        ) == 'crates/reify-eval/src/engine_purposes.rs :: orphaned :: #4551 status=done: // FIXME(#4551): x'

    def test_reify_unknown_id_example(self):
        assert fingerprint(
            'crates/reify-solver/src/lib.rs', 'unknown-id: line 99: #9999: // TODO(#9999): placeholder',
        ) == 'crates/reify-solver/src/lib.rs :: unknown-id :: #9999: // TODO(#9999): placeholder'

    def test_g_allow_orphaned(self):
        assert fingerprint(
            'src/x.rs', 'g-allow-orphaned: line 3: #1234 status=done: // G-allow: consumer task #1234',
        ) == 'src/x.rs :: g-allow-orphaned :: #1234 status=done: // G-allow: consumer task #1234'

    def test_inverse_lane_summary_without_line_prefix_keeps_its_text_whole(self):
        summary = "task-cites-deleted-path: task #123 cites deleted path 'a/b.rs' (last touched abc)"
        assert fingerprint('123', summary) == (
            "123 :: task-cites-deleted-path :: task #123 cites deleted path 'a/b.rs' (last touched abc)"
        )

    def test_whitespace_runs_are_folded_and_trimmed(self):
        assert fingerprint('src/a.rs', 'orphaned: line 1: #1 status=done: //  TODO(#1):   a  ') == (
            'src/a.rs :: orphaned :: #1 status=done: // TODO(#1): a'
        )

    def test_summary_without_colon(self):
        assert fingerprint('src/a.rs', 'no colon here') == 'src/a.rs :: no colon here :: '


class TestParseAuditFindings:
    def test_breadcrumb_then_pretty_array(self):
        stderr = _stderr_with(
            [
                _finding_json('src/a.rs', 'orphaned: line 1: #4242 status=done: // TODO(#4242): heal me'),
                _finding_json('src/a.rs', 'unknown-id: line 3: #9999: // FIXME(#9999): x', severity='Medium'),
            ],
            breadcrumb='reify-audit: jcodemunch seam unavailable; P1 skipped\n',
        )
        parsed = parse_audit_findings(stderr)
        assert parsed is not None
        assert parsed == (
            PtodoFinding(
                path='src/a.rs',
                severity=Severity.HIGH,
                summary='orphaned: line 1: #4242 status=done: // TODO(#4242): heal me',
                located_in_tree=True,
            ),
            PtodoFinding(
                path='src/a.rs',
                severity=Severity.MEDIUM,
                summary='unknown-id: line 3: #9999: // FIXME(#9999): x',
                located_in_tree=True,
            ),
        )
        assert parsed[0].kind == 'orphaned'
        assert parsed[0].fingerprint == 'src/a.rs :: orphaned :: #4242 status=done: // TODO(#4242): heal me'
        assert parsed[1].kind == 'unknown-id'

    def test_structural_kinds_and_other_patterns_are_dropped(self):
        stderr = _stderr_with([
            _finding_json('src/a.rs', 'untracked: line 1: // TODO: wire this'),
            _finding_json('src/a.rs', 'malformed-cite: line 2: // TODO(task-3445): x', severity='Medium'),
            _finding_json('src/a.rs', 'phantom-tracking: line 3: // tracked separately', severity='Medium'),
            _finding_json('src/a.rs', 'bare-ignore: line 4: #[ignore]'),
            _finding_json('77', 'orphaned: line 5: #77 status=done: x', pattern='P5PhantomDone'),
            _finding_json('src/a.rs', 'orphaned: line 6: #4242 status=done: // TODO(#4242): heal me'),
        ])
        parsed = parse_audit_findings(stderr)
        assert parsed is not None
        assert [f.kind for f in parsed] == ['orphaned']

    def test_inverse_lane_finding_is_not_located_in_tree(self):
        stderr = _stderr_with([
            _finding_json(
                '123',
                "task-cites-deleted-path: task #123 cites deleted path 'a/b.rs' (last touched abc)",
                severity='Medium',
                evidence=[{'MetadataFiles': {'entries': ['a/b.rs']}}, {'Commit': {'sha': 'abc', 'subject': 's'}}],
            ),
            _finding_json(
                '124',
                "task-cites-renamed-path: task #124 cites renamed path 'c.rs' (renamed to 'd.rs' in abc)",
                severity='Medium',
                evidence=[{'MetadataFiles': {'entries': ['c.rs']}}, {'File': {'path': 'd.rs'}}],
            ),
            _finding_json('src/a.rs', 'unknown-id: line 3: #9999: // FIXME(#9999): x', severity='Medium'),
        ])
        parsed = parse_audit_findings(stderr)
        assert parsed is not None
        assert [(f.path, f.located_in_tree) for f in parsed] == [('123', False), ('124', False), ('src/a.rs', True)]

    def test_empty_array(self):
        assert parse_audit_findings('[]\n') == ()

    def test_evidence_without_a_file_path_is_not_located_in_tree(self):
        stderr = _stderr_with([_finding_json('src/a.rs', 'orphaned: line 1: #1 status=done: x', evidence=[
            {'File': None}, 'Unit', {'Commit': {'sha': 'abc'}},
        ])])
        parsed = parse_audit_findings(stderr)
        assert parsed is not None
        assert [f.located_in_tree for f in parsed] == [False]

    @pytest.mark.parametrize(
        'entry',
        [
            'not an object',
            {'pattern': 'PTodo', 'severity': 'High', 'summary': 'orphaned: x', 'evidence': []},
            {**_finding_json('src/a.rs', 'orphaned: x'), 'task_id': 7},
            {**_finding_json('src/a.rs', 'orphaned: x'), 'summary': None},
            _finding_json('src/a.rs', 'orphaned: x', severity='Critical'),
            {**_finding_json('src/a.rs', 'orphaned: x'), 'evidence': {'File': {'path': 'src/a.rs'}}},
            {**_finding_json('77', 'x'), 'pattern': None},
        ],
        ids=[
            'non-object', 'missing-task-id', 'int-task-id', 'null-summary', 'unknown-severity', 'evidence-not-a-list',
            'null-pattern',
        ],
    )
    def test_an_entry_without_the_finding_shape_makes_the_array_unreadable(self, entry):
        stderr = _stderr_with([_finding_json('src/b.rs', 'orphaned: line 1: #1 status=done: x'), entry])
        assert parse_audit_findings(stderr) is None

    def test_setup_error_without_an_array_is_none(self):
        stderr = (
            'reify-audit: error loading tasks from fused-memory: MCP protocol error: get_tasks: missing or '
            'non-array `tasks` field in response: {"code":"unknown_argument","declared":["project_root"]}\n'
        )
        assert parse_audit_findings(stderr) is None


_REIFY_ROOT = Path(os.environ.get('REIFY_ROOT', '/home/leo/src/reify'))
_REIFY_AUDIT = _REIFY_ROOT / 'target' / 'release' / 'reify-audit'
_BASELINE_GEN = _REIFY_ROOT / 'target' / 'release' / 'ptodo-baseline-gen'
#: Own-time budget for one reify binary run over the seeded repo; measured at well under a second.
_REIFY_BINARY_OWN_TIME_BUDGET_SECS = 60.0


def _git(repo: Path, *args: str) -> None:
    assert_isolated_git_repo(repo)
    subprocess.run(['git', *args], cwd=repo, env=git_env_with_ceiling(repo), check=True, capture_output=True)


def _seed_reify_shaped_repo(repo: Path) -> Path:
    """A git repo holding the four things reify-audit's PTODO lanes need to run hermetically."""
    repo.mkdir()
    subprocess.run(['git', 'init', '-b', 'main', str(repo)], check=True, capture_output=True)
    _git(repo, 'config', 'user.email', 'ptodo-test@example.com')
    _git(repo, 'config', 'user.name', 'PTODO Test')
    (repo / 'src').mkdir()
    (repo / 'src' / 'a.rs').write_text('// TODO(#4242): heal me\nfn a() {}\n// FIXME(#9999): x\n', encoding='utf-8')
    (repo / 'src' / 'b.rs').write_text('//   TODO(#4242):   heal    me\n', encoding='utf-8')
    _git(repo, 'add', 'src')
    _git(repo, 'commit', '--no-verify', '-m', 'seed')

    db_path = repo / '.taskmaster' / 'tasks' / 'tasks.db'
    db_path.parent.mkdir(parents=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute('CREATE TABLE tasks (id INTEGER, tag TEXT, status TEXT, metadata TEXT)')
        conn.executemany(
            'INSERT INTO tasks VALUES (?, ?, ?, ?)',
            [(4242, 'master', 'done', '{}'), (5151, 'master', 'pending', '{}')],
        )
        conn.commit()
    finally:
        conn.close()

    tasks_file = repo / 'tasks-fixture.json'
    tasks_file.write_text(json.dumps([{
        'task_id': '5151', 'status': 'pending', 'files': [], 'done_provenance': None, 'title': 'fixture',
        'prd': None, 'consumer_ref': None, 'audit_foundation': None, 'done_at': None,
    }]), encoding='utf-8')
    (repo / 'data' / 'orchestrator').mkdir(parents=True)
    (repo / 'data' / 'orchestrator' / 'runs.db').touch()
    return tasks_file


class TestFingerprintMatchesReifyBaselineGen:
    """reify's ptodo-baseline-gen is the canonical fingerprint emitter; the Python copy must agree with it."""

    @pytest.fixture(autouse=True)
    def _require_reify_binaries(self):
        for binary in (_REIFY_AUDIT, _BASELINE_GEN):
            if not os.access(binary, os.X_OK):
                pytest.skip(f'{binary} is not an executable reify release binary')

    def test_parsed_fingerprints_equal_baseline_gen_output(self, tmp_path):
        repo = tmp_path / 'repo'
        tasks_file = _seed_reify_shaped_repo(repo)
        env = git_env_with_ceiling(repo)
        env.pop('REIFY_PTODO_TASKS_DB', None)

        audit = run_on_own_time(
            [
                str(_REIFY_AUDIT), '--project-root', str(repo), '--pattern', 'PTODO', '--require-tasks-db',
                '--tasks-file', str(tasks_file),
            ],
            budget=_REIFY_BINARY_OWN_TIME_BUDGET_SECS, cwd=repo, env=env,
        )
        baseline = run_on_own_time(
            [str(_BASELINE_GEN), '--project-root', str(repo)],
            budget=_REIFY_BINARY_OWN_TIME_BUDGET_SECS, cwd=repo, env=env,
        )
        baseline.check_returncode()

        parsed = parse_audit_findings(audit.stderr)
        assert parsed, f'reify-audit exited {audit.returncode} with no DB-dependent findings:\n{audit.stderr}'
        assert {f.fingerprint for f in parsed} == set(baseline.stdout.splitlines())


#: fused-memory/src/fused_memory/server/tools.py::RESULT_BYTE_BUDGET: a lookup row over it comes back elided.
_LOOKUP_ROW_BYTE_BUDGET = 48_000


def _json_bytes(value: object) -> int:
    return len(json.dumps(value).encode('utf-8'))


class FakeTaskStore:
    """An in-memory HealingTaskStore: the SchedulerChronicFlakeTaskClient surface the sweep is handed.

    Like fused-memory's find_tasks_by_metadata, it elides a matched_value too big for one lookup row.
    """

    def __init__(self) -> None:
        self.tasks: dict[str, dict] = {}
        self.calls: list[tuple] = []
        self.submitted: list[dict] = []
        self.lookup_error: Exception | None = None
        self.submit_refusal: str | None = None
        self._next_id = 9000

    def seed(self, status: str, fingerprints: list[str]) -> str:
        task_id = str(self._next_id)
        self._next_id += 1
        self.tasks[task_id] = {'status': status, 'metadata': {FINGERPRINTS_KEY: list(fingerprints)}}
        return task_id

    def set_status(self, task_id: str, status: str) -> None:
        self.tasks[task_id]['status'] = status

    async def submit_task(self, arguments: dict) -> SubmittedTask | SubmitFailed:
        self.submitted.append(arguments)
        self.calls.append(('submit_task', arguments.get('planning_mode')))
        if self.submit_refusal is not None:
            return SubmitFailed(reason=self.submit_refusal)
        status = 'deferred' if arguments.get('planning_mode') else 'pending'
        task_id = self.seed(status, [])
        self.tasks[task_id]['metadata'] = dict(arguments.get('metadata', {}))
        return SubmittedTask(task_id=task_id, status=status)

    async def find_tasks_by_metadata(
        self, key: str, value: str | None, statuses, *, include_value: bool = False,
    ) -> tuple[list[dict], Exception | None]:
        if self.lookup_error is not None:
            return [], self.lookup_error
        rows = []
        for task_id, task in self.tasks.items():
            held = task['metadata'].get(key)
            if held is None or task['status'] not in statuses:
                continue
            if value is not None and value != held and not (isinstance(held, list) and value in held):
                continue
            row = {'task_id': int(task_id), 'status': task['status']}
            if include_value and _json_bytes(held) > _LOOKUP_ROW_BYTE_BUDGET:
                row.update(matched_value={'_elided': True, 'bytes': _json_bytes(held)}, truncated_value=True)
            elif include_value:
                row['matched_value'] = held
            rows.append(row)
        return rows, None

    async def commit_planning(self, task_ids: list[str]) -> None:
        self.calls.append(('commit_planning', [str(i) for i in task_ids]))
        for task_id in task_ids:
            if self.tasks[str(task_id)]['status'] == 'deferred':
                self.tasks[str(task_id)]['status'] = 'pending'


def _write_executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _record_call_line(calls_file: Path) -> str:
    return (
        '{ printf "%s" "$(pwd -P)"; for arg in "$@"; do printf "\\t%s" "$arg"; done; printf "\\n"; }'
        f' >> "{calls_file}"\n'
    )


def _read_calls(calls_file: Path) -> list[list[str]]:
    if not calls_file.exists():
        return []
    return [line.split('\t') for line in calls_file.read_text(encoding='utf-8').splitlines()]


@dataclass
class SweepRig:
    """A project root whose target/release/reify-audit is a fake replaying canned stderr and exit code."""

    root: Path
    canned: Path
    store: FakeTaskStore
    queue: EscalationQueue

    @property
    def binary(self) -> Path:
        return self.root / 'target' / 'release' / 'reify-audit'

    @property
    def staged_audit(self) -> Path:
        return self.canned / 'staged-reify-audit'

    def write_fake_audit(self, path: Path) -> None:
        _write_executable(
            path,
            '#!/bin/sh\n'
            + _record_call_line(self.canned / 'audit-calls.tsv')
            + f'cat "{self.canned / "stderr"}" >&2\n'
            + f'exit "$(cat "{self.canned / "exit_code"}")"\n',
        )

    def set_audit(self, stderr: str, exit_code: int) -> None:
        (self.canned / 'stderr').write_text(stderr, encoding='utf-8')
        (self.canned / 'exit_code').write_text(f'{exit_code}\n', encoding='utf-8')

    def audit_calls(self) -> list[list[str]]:
        return _read_calls(self.canned / 'audit-calls.tsv')

    def add_crate(self) -> None:
        crate = self.root / 'crates' / 'reify-audit'
        crate.mkdir(parents=True)
        (crate / 'Cargo.toml').write_text('[package]\nname = "reify-audit"\n', encoding='utf-8')

    def install_fake_cargo(self, monkeypatch: pytest.MonkeyPatch, *, exit_code: int = 0, stderr: str = '') -> None:
        """A `cargo` first on PATH that records its call, then builds the fake audit or fails with *stderr*."""
        (self.canned / 'cargo-stderr').write_text(stderr, encoding='utf-8')
        build = (
            f'mkdir -p target/release && cp "{self.staged_audit}" target/release/reify-audit\n'
            if exit_code == 0
            else f'cat "{self.canned / "cargo-stderr"}" >&2\nexit {exit_code}\n'
        )
        bin_dir = self.canned / 'bin'
        _write_executable(bin_dir / 'cargo', '#!/bin/sh\n' + _record_call_line(self.canned / 'cargo-calls.tsv') + build)
        monkeypatch.setenv('PATH', f'{bin_dir}{os.pathsep}{os.environ["PATH"]}')

    def cargo_calls(self) -> list[list[str]]:
        return _read_calls(self.canned / 'cargo-calls.tsv')

    def pending_escalations(self, role: str = ESCALATION_ROLE) -> list:
        return self.queue.get_by_task(ESCALATION_SENTINEL, status='pending', agent_role=role)

    async def run_pass(self, **kwargs):
        return await run_ptodo_liveness_pass(
            self.root, task_client=self.store, escalation_queue=self.queue,
            filing_claimant_run_id='run-5796-test', **kwargs,
        )


@pytest.fixture
def rig(tmp_path: Path) -> SweepRig:
    canned = tmp_path / 'canned'
    canned.mkdir()
    root = tmp_path / 'checkout'
    root.mkdir()
    built = SweepRig(root=root, canned=canned, store=FakeTaskStore(), queue=EscalationQueue(tmp_path / 'escalations'))
    built.write_fake_audit(built.staged_audit)
    built.write_fake_audit(built.binary)
    built.set_audit('[]\n', 0)
    return built


ORPHANED_A = _finding_json('src/a.rs', 'orphaned: line 1: #4242 status=done: // TODO(#4242): heal me')
G_ALLOW_B = _finding_json(
    'src/b.rs', 'g-allow-orphaned: line 3: #4243 status=done: // G-allow: consumer task #4243',
)
DELETED_PATH_123 = _finding_json(
    '123',
    "task-cites-deleted-path: task #123 cites deleted path 'a/b.rs' (last touched abc)",
    severity='Medium',
    evidence=[{'MetadataFiles': {'entries': ['a/b.rs']}}, {'Commit': {'sha': 'abc', 'subject': 's'}}],
)
UNTRACKED_A = _finding_json('src/a.rs', 'untracked: line 9: // TODO: wire this')
UNKNOWN_ID_C = _finding_json('src/c.rs', 'unknown-id: line 4: #9999: // FIXME(#9999): x', severity='Medium')


def _fingerprint_of(entry: dict) -> str:
    return fingerprint(entry['task_id'], entry['summary'])


@pytest.mark.asyncio
class TestCompletedRunFilesOneHealingTask:
    async def test_first_run_files_one_task_for_the_db_dependent_findings(self, rig: SweepRig):
        findings = [ORPHANED_A, G_ALLOW_B, DELETED_PATH_123, UNTRACKED_A]
        rig.set_audit(_stderr_with(findings), 2)

        report = await rig.run_pass()

        [call] = rig.audit_calls()
        assert call[0] == str(rig.root.resolve())
        assert call[-5:] == ['--project-root', str(rig.root), '--pattern', 'PTODO', '--require-tasks-db']
        [arguments] = rig.store.submitted
        filed_id = next(iter(rig.store.tasks))
        assert rig.store.calls == [('submit_task', True), ('commit_planning', [filed_id])]

        metadata = arguments['metadata']
        assert metadata[FINGERPRINTS_KEY] == sorted(
            _fingerprint_of(entry) for entry in (ORPHANED_A, G_ALLOW_B, DELETED_PATH_123)
        )
        assert metadata['files'] == ['src/a.rs', 'src/b.rs']
        assert metadata['spawn_context'] == SPAWN_CONTEXT
        assert arguments['priority'] == 'medium'
        assert arguments['project_root'] == str(rig.root)
        assert len(arguments['title']) <= 100
        _metadata, warnings = parse_metadata(metadata, direction='write')
        assert warnings == []

        description = arguments['description']
        headings = [line for line in description.splitlines() if line.startswith('#')]
        for located in ('src/a.rs', 'src/b.rs', '123'):
            assert any(located in heading for heading in headings), located
        for entry in (ORPHANED_A, G_ALLOW_B, DELETED_PATH_123):
            assert entry['summary'] in description
        assert UNTRACKED_A['summary'] not in description
        assert '## How to heal each finding' in description.splitlines()
        rubric = description.partition('## How to heal each finding')[2].partition('## Findings')[0]
        rubric_bullets = [line for line in rubric.splitlines() if line.startswith('- ')]
        for kind in ('orphaned', 'g-allow-orphaned', 'task-cites-deleted-path'):
            assert any(f'`{kind}`' in bullet for bullet in rubric_bullets), kind
        assert 'docs/prds/reify-audit-ptodo-detector.md §19' in rubric

        assert report.exit_code == 2
        assert report.total_findings == 4
        assert report.db_dependent_findings == 3
        assert report.new_findings == 3
        assert report.filed_task_id == filed_id

    async def test_a_repeat_run_while_the_task_is_open_files_nothing(self, rig: SweepRig):
        rig.set_audit(_stderr_with([ORPHANED_A, G_ALLOW_B]), 2)
        await rig.run_pass()

        report = await rig.run_pass()

        assert len(rig.store.submitted) == 1
        assert report.new_findings == 0
        assert report.filed_task_id is None

    async def test_closing_the_task_forgets_its_fingerprints(self, rig: SweepRig):
        rig.set_audit(_stderr_with([ORPHANED_A]), 1)
        first = await rig.run_pass()
        assert first.filed_task_id is not None
        rig.store.set_status(first.filed_task_id, 'done')

        again = await rig.run_pass()

        assert len(rig.store.submitted) == 2
        assert again.filed_task_id not in (None, first.filed_task_id)

    async def test_only_fingerprints_no_open_task_carries_are_filed(self, rig: SweepRig):
        rig.store.seed('pending', [_fingerprint_of(ORPHANED_A)])
        rig.set_audit(_stderr_with([ORPHANED_A, UNKNOWN_ID_C]), 1)

        report = await rig.run_pass()

        [arguments] = rig.store.submitted
        assert arguments['metadata'][FINGERPRINTS_KEY] == [_fingerprint_of(UNKNOWN_ID_C)]
        assert ORPHANED_A['summary'] not in arguments['description']
        assert report.db_dependent_findings == 2
        assert report.new_findings == 1

    @pytest.mark.parametrize('stderr', [_stderr_with([UNTRACKED_A]), '[]\n'], ids=['structural-only', 'empty'])
    async def test_nothing_db_dependent_files_nothing(self, rig: SweepRig, stderr: str):
        rig.set_audit(stderr, 0)

        report = await rig.run_pass()

        assert rig.store.submitted == []
        assert report.filed_task_id is None
        assert report.db_dependent_findings == 0

    async def test_an_unreadable_task_store_files_nothing(self, rig: SweepRig):
        rig.store.lookup_error = RuntimeError('fused-memory unreachable')
        rig.set_audit(_stderr_with([ORPHANED_A]), 1)

        report = await rig.run_pass()

        assert rig.store.submitted == []
        assert report.filed_task_id is None
        [escalation] = rig.pending_escalations(FILING_ESCALATION_ROLE)
        assert 'fused-memory unreachable' in escalation.summary

    async def test_a_carrier_too_big_for_one_lookup_row_files_nothing(self, rig: SweepRig):
        oversized = [f'src/z.rs :: orphaned :: #{n} status=done: {"x" * 1000}' for n in range(60)]
        assert _json_bytes(oversized) > _LOOKUP_ROW_BYTE_BUDGET
        carrier = rig.store.seed('pending', [*oversized, _fingerprint_of(ORPHANED_A)])
        rig.set_audit(_stderr_with([ORPHANED_A]), 1)

        report = await rig.run_pass()

        assert rig.store.submitted == []
        assert report.filed_task_id is None
        [escalation] = rig.pending_escalations(FILING_ESCALATION_ROLE)
        assert carrier in escalation.summary

    async def test_many_new_findings_are_filed_across_passes_in_carriers_one_row_can_return(self, rig: SweepRig):
        findings = [
            _finding_json(f'src/m{n:02}.rs', f'orphaned: line 1: #{n} status=done: // TODO(#{n}): {"y" * 1000}')
            for n in range(60)
        ]
        rig.set_audit(_stderr_with(findings), 60)

        first = await rig.run_pass()
        second = await rig.run_pass()
        third = await rig.run_pass()

        carried = [arguments['metadata'][FINGERPRINTS_KEY] for arguments in rig.store.submitted]
        assert len(carried) == 2
        assert all(_json_bytes(fingerprints) < _LOOKUP_ROW_BYTE_BUDGET for fingerprints in carried)
        assert sorted(carried[0] + carried[1]) == sorted(_fingerprint_of(entry) for entry in findings)
        assert first.new_findings == 60
        assert second.new_findings == 60 - len(carried[0])
        assert third.new_findings == 0
        assert rig.pending_escalations(FILING_ESCALATION_ROLE) == []

    async def test_a_refused_filing_holds_one_escalation_until_a_pass_files(self, rig: SweepRig):
        rig.store.submit_refusal = 'path outside project scope'
        rig.set_audit(_stderr_with([ORPHANED_A]), 1)
        refused = await rig.run_pass()
        await rig.run_pass()

        [escalation] = rig.pending_escalations(FILING_ESCALATION_ROLE)
        assert escalation.category == 'infra_issue'
        assert escalation.level == 1
        assert FILING_ESCALATION_ROLE.startswith('orchestrator-')
        assert 'path outside project scope' in escalation.summary
        assert refused.filed_task_id is None
        assert refused.new_findings == 1
        assert rig.pending_escalations(ESCALATION_ROLE) == []

        rig.store.submit_refusal = None
        filed = await rig.run_pass()

        assert filed.filed_task_id is not None
        assert rig.pending_escalations(FILING_ESCALATION_ROLE) == []
        resolved = rig.queue.get(escalation.id)
        assert resolved is not None
        assert resolved.status == 'resolved'

    async def test_a_half_filed_deferred_carrier_is_released(self, rig: SweepRig):
        carrier = rig.store.seed('deferred', [_fingerprint_of(ORPHANED_A)])
        rig.set_audit(_stderr_with([ORPHANED_A]), 1)

        await rig.run_pass()

        assert rig.store.calls == [('commit_planning', [carrier])]
        assert rig.store.submitted == []

    async def test_no_high_finding_files_at_low_priority(self, rig: SweepRig):
        rig.set_audit(_stderr_with([UNKNOWN_ID_C, DELETED_PATH_123]), 0)

        await rig.run_pass()

        [arguments] = rig.store.submitted
        assert arguments['priority'] == 'low'
        assert arguments['metadata']['files'] == ['src/c.rs']


TASKS_DB_REFUSED_STDERR = (
    "reify-audit: --require-tasks-db: task DB unusable at '/x/tasks.db' — unable to open database file: "
    '/x/tasks.db; refusing rather than letting the DB-backed lanes report a vacuous clean\n'
)
SETUP_ERROR_STDERR = (
    'reify-audit: error loading tasks from fused-memory: MCP protocol error: get_tasks: missing or '
    'non-array `tasks` field in response: {"code":"unknown_argument"}\n'
)


def _text_of(escalation) -> str:
    return f'{escalation.summary}\n{escalation.detail}'


@pytest.mark.asyncio
class TestFailedRunsSurfaceOneEscalation:
    async def test_a_refused_task_db_opens_one_infra_escalation(self, rig: SweepRig):
        rig.set_audit(TASKS_DB_REFUSED_STDERR, 255)

        report = await rig.run_pass()

        [escalation] = rig.pending_escalations()
        assert escalation.task_id == ESCALATION_SENTINEL
        assert escalation.agent_role == ESCALATION_ROLE
        assert ESCALATION_ROLE.startswith('orchestrator-')
        assert escalation.category == 'infra_issue'
        assert escalation.level == 1
        assert escalation.filing_claimant_run_id == 'run-5796-test'
        assert len(escalation.summary) <= 200
        assert '255' in escalation.summary
        assert '/x/tasks.db' in _text_of(escalation)
        assert rig.store.submitted == []
        assert report.exit_code == 255

    async def test_a_setup_error_without_a_findings_array_opens_one_infra_escalation(self, rig: SweepRig):
        rig.set_audit(SETUP_ERROR_STDERR, 125)

        await rig.run_pass()

        [escalation] = rig.pending_escalations()
        assert escalation.category == 'infra_issue'
        assert 'exit 125' in escalation.summary
        assert rig.store.submitted == []

    async def test_a_persisting_failure_amends_the_same_record(self, rig: SweepRig):
        rig.set_audit(TASKS_DB_REFUSED_STDERR, 255)
        await rig.run_pass()
        rig.set_audit(SETUP_ERROR_STDERR, 125)

        await rig.run_pass()

        [escalation] = rig.pending_escalations()
        assert '255' in escalation.summary
        assert 'exit 125' in escalation.amendments[-1]['summary']

    async def test_restating_the_same_failure_after_another_role_amends_adds_nothing(self, rig: SweepRig):
        rig.set_audit(TASKS_DB_REFUSED_STDERR, 255)
        await rig.run_pass()
        rig.set_audit(SETUP_ERROR_STDERR, 125)
        await rig.run_pass()
        [escalation] = rig.pending_escalations()
        rig.queue.amend(escalation.id, summary='steward: waiting on reify 10211', agent_role='steward')

        await rig.run_pass()

        [escalation] = rig.pending_escalations()
        assert [amendment['agent_role'] for amendment in escalation.amendments] == [ESCALATION_ROLE, 'steward']

    async def test_a_malformed_findings_array_opens_one_infra_escalation(self, rig: SweepRig):
        rig.set_audit(_stderr_with([ORPHANED_A, {**UNKNOWN_ID_C, 'task_id': None}]), 2)

        report = await rig.run_pass()

        [escalation] = rig.pending_escalations()
        assert escalation.category == 'infra_issue'
        assert 'unreadable findings array' in escalation.summary
        assert rig.store.submitted == []
        assert report.exit_code == 2
        assert report.total_findings is None

    async def test_the_next_completed_run_resolves_the_pending_record(self, rig: SweepRig):
        rig.set_audit(TASKS_DB_REFUSED_STDERR, 255)
        await rig.run_pass()
        [escalation] = rig.pending_escalations()
        rig.set_audit('[]\n', 0)

        await rig.run_pass()

        assert rig.pending_escalations() == []
        resolved = rig.queue.get(escalation.id)
        assert resolved is not None
        assert resolved.status == 'resolved'

    async def test_without_a_queue_a_failed_run_is_logged(self, rig: SweepRig, caplog: pytest.LogCaptureFixture):
        rig.set_audit(SETUP_ERROR_STDERR, 125)

        with caplog.at_level(logging.WARNING, logger='orchestrator.ptodo_liveness_sweep'):
            report = await run_ptodo_liveness_pass(
                rig.root, task_client=rig.store, escalation_queue=None, filing_claimant_run_id=None,
            )

        assert report.exit_code == 125
        assert any(
            record.levelno == logging.WARNING and 'exit 125' in record.getMessage() for record in caplog.records
        )


@pytest.mark.asyncio
class TestBinaryProvisioning:
    async def test_no_binary_and_no_crate_escalates_and_spawns_nothing(
        self, rig: SweepRig, monkeypatch: pytest.MonkeyPatch,
    ):
        rig.binary.unlink()
        rig.install_fake_cargo(monkeypatch)

        await rig.run_pass()

        [escalation] = rig.pending_escalations()
        assert str(rig.binary) in _text_of(escalation)
        assert rig.cargo_calls() == []
        assert rig.audit_calls() == []
        assert rig.store.submitted == []

    async def test_a_missing_binary_is_built_from_the_crate_then_run(
        self, rig: SweepRig, monkeypatch: pytest.MonkeyPatch,
    ):
        rig.binary.unlink()
        rig.add_crate()
        rig.install_fake_cargo(monkeypatch)
        rig.set_audit(_stderr_with([ORPHANED_A]), 1)

        report = await rig.run_pass()

        assert rig.cargo_calls() == [[str(rig.root.resolve()), 'build', '--release', '-p', 'reify-audit']]
        assert len(rig.audit_calls()) == 1
        assert report.filed_task_id is not None
        assert rig.pending_escalations() == []

    async def test_a_failed_build_escalates_quoting_it(self, rig: SweepRig, monkeypatch: pytest.MonkeyPatch):
        rig.binary.unlink()
        rig.add_crate()
        rig.install_fake_cargo(monkeypatch, exit_code=101, stderr='error[E0425]: cannot find value `x` in this scope\n')

        await rig.run_pass()

        [escalation] = rig.pending_escalations()
        assert 'build failed' in escalation.summary
        assert 'error[E0425]' in _text_of(escalation)
        assert rig.audit_calls() == []
        assert rig.store.submitted == []

    @pytest.mark.timing(reason='the audit timeout is the behaviour under test')
    async def test_an_overrunning_audit_is_killed_and_escalated(self, rig: SweepRig):
        _write_executable(rig.binary, '#!/bin/sh\nsleep 30 &\nsleep 30\n')

        await rig.run_pass(audit_timeout_secs=0.5)

        [escalation] = rig.pending_escalations()
        assert 'timed out' in escalation.summary
        assert scan_process_groups_under_path(rig.root.resolve(), exclude_pgids={os.getpgrp()}) == set()
        assert rig.store.submitted == []


def _pass_line(caplog: pytest.LogCaptureFixture) -> str:
    [record] = [
        record for record in caplog.records
        if record.levelno == logging.INFO
        and record.getMessage().startswith('ptodo-liveness-sweep: reify-audit exit=')
    ]
    return record.getMessage()


@pytest.mark.asyncio
class TestPassLogLine:
    @pytest.mark.parametrize(
        ('stderr', 'code', 'reason'),
        [(TASKS_DB_REFUSED_STDERR, 255, 'exit 255'), (SETUP_ERROR_STDERR, 125, 'exit 125')],
        ids=['refused', 'setup-error'],
    )
    async def test_a_vacuous_run_logs_unknown_counts_and_names_the_failure(
        self, rig: SweepRig, caplog: pytest.LogCaptureFixture, stderr: str, code: int, reason: str,
    ):
        rig.set_audit(stderr, code)

        with caplog.at_level(logging.INFO, logger='orchestrator.ptodo_liveness_sweep'):
            report = await rig.run_pass()

        line = _pass_line(caplog)
        assert 'nothing new' not in line
        assert 'vacuous' in line
        assert reason in line
        assert 'findings=unknown' in line
        assert report.exit_code == code
        assert report.total_findings is None
        assert report.db_dependent_findings is None
        assert report.new_findings is None
        assert report.filed_task_id is None

    async def test_a_run_with_no_binary_logs_as_vacuous(self, rig: SweepRig, caplog: pytest.LogCaptureFixture):
        rig.binary.unlink()

        with caplog.at_level(logging.INFO, logger='orchestrator.ptodo_liveness_sweep'):
            report = await rig.run_pass()

        line = _pass_line(caplog)
        assert 'vacuous' in line
        assert 'no binary' in line
        assert 'nothing new' not in line
        assert report.exit_code is None
        assert report.total_findings is None

    async def test_a_refused_filing_logs_why_nothing_was_filed(
        self, rig: SweepRig, caplog: pytest.LogCaptureFixture,
    ):
        rig.store.submit_refusal = 'metadata rejected'
        rig.set_audit(_stderr_with([ORPHANED_A]), 1)

        with caplog.at_level(logging.INFO, logger='orchestrator.ptodo_liveness_sweep'):
            await rig.run_pass()

        line = _pass_line(caplog)
        assert 'new=1' in line
        assert 'metadata rejected' in line
        assert line.endswith('nothing filed')

    async def test_a_completed_run_logs_its_counts(self, rig: SweepRig, caplog: pytest.LogCaptureFixture):
        rig.set_audit(_stderr_with([UNTRACKED_A]), 0)

        with caplog.at_level(logging.INFO, logger='orchestrator.ptodo_liveness_sweep'):
            await rig.run_pass()

        line = _pass_line(caplog)
        assert 'findings=1' in line
        assert 'db_dependent=0' in line
        assert 'new=0' in line
        assert line.endswith('-> nothing new')
        assert 'vacuous' not in line
