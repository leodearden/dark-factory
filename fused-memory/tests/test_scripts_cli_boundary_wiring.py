"""Process-boundary WIRING of the ``fused-memory/scripts`` CLIs migrated onto ``run_cli``.

The helper's behaviour (both buffering regimes, both stdout failure kinds, the
``2>&1 | head`` shape) is owned by ``shared/tests/test_cli_boundary.py``. This
file pins only that each script in :data:`_MIGRATED_SCRIPTS` is WIRED to it: its
parser is a ``LoudArgumentParser`` and its ``__main__`` guard calls
``shared.cli_boundary.run_cli``. The exit status a closed stdout produces is
decided at interpreter finalization, so every test runs the script in a real
child process and observes only argv, exit status and streams. The one
exception reads a script's own ``EXIT_RUN_FAILED``: that is the agreement pin
``shared.cli_boundary.EXIT_STDOUT_FAILED``'s docstring asks each consumer with
its own exit-code table for.

Later migration batches append to :data:`_MIGRATED_SCRIPTS`, and to
:data:`_STORE_FREE_RUNS` for an ordinary run that needs no store, rather than
growing a ``_spawn`` of their own.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from _cli_boundary_assertions import assert_one_stdout_failure_line
from _fm_helpers import load_script_module

from fused_memory.services.write_journal import WriteJournal

pytestmark = pytest.mark.medium

_SCRIPTS_DIR = Path(__file__).parent.parent / 'scripts'
_CORPUS_FIXTURE_ARCHIVE = Path(__file__).parent / 'fixtures' / 'transcript_corpus'
_STAMP = '20260101T000000Z'

_MIGRATED_SCRIPTS = [
    ('memory_eval_retrieval_probe.py', '--derive-registry'),
    ('memory_eval_transcript_corpus.py', '--archive-root'),
    ('audit_duplicate_memories.py', '--ann-threshold'),
    ('telemetry_query.py', '--journal'),
    ('backfill_gate_backlog_summaries.py', '--queue-dir'),
    ('investigate_cross_graph_duplication.py', '--uuid'),
    ('measure_stale_status_snapshot_sweep.py', '--triage-note'),
    ('repair_recon_citation.py', '--target-run-id'),
    ('run_write_triage_config_matrix.py', '--data-root'),
    ('duplicate_cluster_report.py', '--plan'),
    ('sweep_episode_toolcall_xml_leak.py', '--project-id'),
]
"""``(script, a flag its help must show)`` for every migrated script."""

_MIGRATED = pytest.mark.parametrize(
    ('script', 'help_flag'),
    _MIGRATED_SCRIPTS,
    ids=[Path(script).stem for script, _ in _MIGRATED_SCRIPTS],
)

def _probe_derive_registry_argv(out_root: Path) -> list[str]:
    """Prints ~67 KB of registry candidates and writes no artifact."""
    return ['--derive-registry']


def _corpus_fixture_run_argv(out_root: Path) -> list[str]:
    """Writes three artifacts under *out_root*, then prints a short report."""
    return [
        '--archive-root', str(_CORPUS_FIXTURE_ARCHIVE),
        '--out-root', str(out_root), '--stamp', _STAMP,
    ]


def _telemetry_seeded_journal_argv(out_root: Path) -> list[str]:
    """Seeds one row in a real write journal under *out_root*; the run prints it as JSON."""
    data_dir = out_root / 'telemetry'

    async def _seed() -> None:
        journal = WriteJournal(data_dir)
        await journal.initialize()
        try:
            write_op_id = str(uuid.uuid4())
            await journal.log_write_op(
                write_op_id=write_op_id, operation='add_memory', project_id='p',
            )
            await journal.log_backend_op(
                write_op_id=write_op_id, backend='mem0', operation='add_memory',
                result_summary='result', duration_ms=1.0,
            )
        finally:
            await journal.close()

    asyncio.run(_seed())
    return [
        '--journal', str(data_dir / 'write_journal.db'),
        '--since', '2000-01-01T00:00:00+00:00',
    ]


def _gate_backlog_dry_run_argv(out_root: Path) -> list[str]:
    """A dry run over *out_root* as an empty queue: prints a short report, mutates nothing."""
    return ['--queue-dir', str(out_root)]


def _duplicate_report_plan_argv(out_root: Path) -> list[str]:
    """Rebuilds a report from one saved plan under *out_root*, then prints its summary."""
    plan = out_root / 'plan-procedural_knowledge.json'
    plan.write_text(json.dumps({
        'near_duplicate_groups': [],
        'threshold': 0.85,
        'scan_coverage': {
            'procedural_knowledge': {'scanned': 0, 'truncated': 0, 'scan_limit': 5000},
        },
    }), encoding='utf-8')
    return [
        '--config', str(_SCRIPTS_DIR.parent / 'config' / 'duplicate-audit.yaml'),
        '--out-root', str(out_root / 'reports'), '--project-id', 'p',
        '--plan', str(plan), '--run-stamp', _STAMP,
    ]


_STORE_FREE_RUNS = pytest.mark.parametrize(
    ('script', 'argv_for'),
    [
        pytest.param(
            'memory_eval_retrieval_probe.py', _probe_derive_registry_argv,
            id='memory_eval_retrieval_probe',
        ),
        pytest.param(
            'memory_eval_transcript_corpus.py', _corpus_fixture_run_argv,
            id='memory_eval_transcript_corpus',
        ),
        pytest.param(
            'telemetry_query.py', _telemetry_seeded_journal_argv,
            id='telemetry_query',
        ),
        pytest.param(
            'backfill_gate_backlog_summaries.py', _gate_backlog_dry_run_argv,
            id='backfill_gate_backlog_summaries',
        ),
        pytest.param(
            'duplicate_cluster_report.py', _duplicate_report_plan_argv,
            id='duplicate_cluster_report',
        ),
    ],
)
"""An ordinary run per script that prints a report without opening a store,
as ``(script, argv built from an artifact root)``."""

_BUFFERING = pytest.mark.parametrize(
    'unbuffered', [False, True], ids=['block-buffered', 'unbuffered'],
)
"""The axis a closed stdout's failure turns on: in-band when unbuffered, at a
later flush when block-buffered."""


def _spawn(script: str, *argv: str, closed_stdout: bool, unbuffered: bool) -> tuple[int, str, str]:
    """Run *script* in a child process; return ``(exit status, stdout, stderr)``.

    With *closed_stdout*, fd 1 is a pipe whose read end is closed BEFORE the
    spawn: left open, the child's write would land in the kernel's pipe buffer
    and never fail. *unbuffered* is pinned rather than inherited, because
    ``PYTHONUNBUFFERED`` decides where the write fails and an inherited value
    tests whichever regime the ambient environment supplies.
    """
    env = {**os.environ}
    if unbuffered:
        env['PYTHONUNBUFFERED'] = '1'
    else:
        env.pop('PYTHONUNBUFFERED', None)
    cmd = [sys.executable, str(_SCRIPTS_DIR / script), *argv]

    if closed_stdout:
        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        try:
            proc = subprocess.Popen(cmd, stdout=write_fd, stderr=subprocess.PIPE, env=env)
        finally:
            os.close(write_fd)
    else:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)

    try:
        out, err = proc.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise
    return (
        proc.returncode,
        (out or b'').decode('utf-8', 'replace'),
        (err or b'').decode('utf-8', 'replace'),
    )


def _assert_one_clean_stdout_failure(code: int, err: str) -> str:
    """The boundary's contract: its status, no shutdown noise, one error line."""
    assert 'Traceback' not in err
    assert 'Exception ignored' not in err
    return assert_one_stdout_failure_line(code, err)


@_MIGRATED
@_BUFFERING
class TestHelp:
    def test_into_a_closed_pipe_is_one_clean_stdout_failure(self, script, help_flag, unbuffered):
        code, _, err = _spawn(script, '--help', closed_stdout=True, unbuffered=unbuffered)

        error = _assert_one_clean_stdout_failure(code, err)
        assert 'closed the output pipe' in error

    def test_on_a_healthy_stdout_exits_zero_with_the_full_usage(
        self, script, help_flag, unbuffered,
    ):
        code, out, _ = _spawn(script, '--help', closed_stdout=False, unbuffered=unbuffered)

        assert code == 0
        assert 'usage:' in out
        assert help_flag in out


@_MIGRATED
@_BUFFERING
@pytest.mark.parametrize('closed_stdout', [False, True], ids=['healthy-stdout', 'closed-stdout'])
def test_an_unrecognized_flag_still_exits_two(script, help_flag, unbuffered, closed_stdout):
    """Asserts ``usage:`` rather than ``unrecognized``: the audit's required
    ``--project-id`` makes argparse report the missing argument first."""
    code, _, err = _spawn(
        script, '--definitely-not-a-flag', closed_stdout=closed_stdout, unbuffered=unbuffered,
    )

    assert code == 2
    assert 'usage:' in err


@_STORE_FREE_RUNS
@_BUFFERING
def test_an_ordinary_run_into_a_closed_pipe_is_one_clean_stdout_failure(
    script, argv_for, unbuffered, tmp_path,
):
    code, _, err = _spawn(
        script, *argv_for(tmp_path), closed_stdout=True, unbuffered=unbuffered,
    )

    _assert_one_clean_stdout_failure(code, err)


@_BUFFERING
class TestTheStdoutFailureLineNamesOnlyWhatWasWritten:
    """A stdout failure AFTER the artifacts landed names them; a run that
    wrote nothing claims nothing."""

    def test_the_corpus_names_its_report_and_agrees_on_the_exit_status(
        self, unbuffered, tmp_path,
    ):
        corpus = load_script_module(
            _SCRIPTS_DIR / 'memory_eval_transcript_corpus.py',
            mod_name='memory_eval_transcript_corpus',
        )
        report_path = tmp_path / corpus.EVAL_ID / f'report-{_STAMP}.txt'

        code, _, err = _spawn(
            'memory_eval_transcript_corpus.py', *_corpus_fixture_run_argv(tmp_path),
            closed_stdout=True, unbuffered=unbuffered,
        )

        assert code == corpus.EXIT_RUN_FAILED
        error = _assert_one_clean_stdout_failure(code, err)
        assert 'closed the output pipe' in error
        assert error.endswith(f'(the report was written to {report_path})')
        assert report_path.exists()

    def test_the_probes_derive_registry_run_claims_no_artifact(self, unbuffered, tmp_path):
        code, _, err = _spawn(
            'memory_eval_retrieval_probe.py', *_probe_derive_registry_argv(tmp_path),
            closed_stdout=True, unbuffered=unbuffered,
        )

        error = _assert_one_clean_stdout_failure(code, err)
        assert '(' not in error
        assert 'written to' not in error
