"""Task 5796: the cadenced PTODO liveness sweep.

The sweep runs reify-audit's task-DB-dependent PTODO lanes against a project's
main checkout and files one deduplicated healing task per run.  These tests
drive its pure seam (the fingerprint rule and the findings parser) and pin the
Python fingerprint rule against reify's own canonical emitter,
``ptodo-baseline-gen``.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path

import pytest
from _orch_helpers import assert_isolated_git_repo, git_env_with_ceiling

from orchestrator.ptodo_liveness_sweep import PtodoFinding, fingerprint, parse_audit_findings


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
                severity='High',
                summary='orphaned: line 1: #4242 status=done: // TODO(#4242): heal me',
                located_in_tree=True,
            ),
            PtodoFinding(
                path='src/a.rs',
                severity='Medium',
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

    def test_setup_error_without_an_array_is_none(self):
        stderr = (
            'reify-audit: error loading tasks from fused-memory: MCP protocol error: get_tasks: missing or '
            'non-array `tasks` field in response: {"code":"unknown_argument","declared":["project_root"]}\n'
        )
        assert parse_audit_findings(stderr) is None


_REIFY_ROOT = Path(os.environ.get('REIFY_ROOT', '/home/leo/src/reify'))
_REIFY_AUDIT = _REIFY_ROOT / 'target' / 'release' / 'reify-audit'
_BASELINE_GEN = _REIFY_ROOT / 'target' / 'release' / 'ptodo-baseline-gen'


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

        audit = subprocess.run(
            [
                str(_REIFY_AUDIT), '--project-root', str(repo), '--pattern', 'PTODO', '--require-tasks-db',
                '--tasks-file', str(tasks_file),
            ],
            cwd=repo, env=env, capture_output=True, text=True, timeout=60,
        )
        baseline = subprocess.run(
            [str(_BASELINE_GEN), '--project-root', str(repo)],
            cwd=repo, env=env, capture_output=True, text=True, timeout=60, check=True,
        )

        parsed = parse_audit_findings(audit.stderr)
        assert parsed, f'reify-audit exited {audit.returncode} with no DB-dependent findings:\n{audit.stderr}'
        assert {f.fingerprint for f in parsed} == set(baseline.stdout.splitlines())
