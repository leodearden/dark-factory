"""Tests for the verify-summary LOAD STAMP — task 3353, ruling D17.

D17's first deliverable: every per-command entry of a verify ``summary.json``
records the host load the command actually ran under, at its START and at its
END. That is what turns the production corpus itself into the measurement —
"wait for a quiet host" stops being a precondition for sizing a budget,
because every run says how quiet its host was.

Two invariants run through every case here, and neither is new: both are
copied from ``verify._psi_cpu_some10_or_none``, the module's existing PSI
consumer, so the stamp cannot drift from its neighbour.

- A DEGRADED component reads ``None``, never ``0.0``. ``0.0`` is a real and
  common reading — it means an idle host — so fabricating it for a failed read
  would make "we could not tell" indistinguishable from "the host was quiet",
  in the one record whose purpose is to tell those apart. The same
  null-on-degraded convention is already in the flake ledger's SQL.
- A telemetry read may never change a gate's verdict (INV-1). The reader
  already fails open by value, so the wrapper is belt to that braces.
"""

from __future__ import annotations

import contextlib
import json
import logging
import shlex
from typing import Any

import pytest
from _serial_recovery_helpers import xdist_offenders
from shared.testing_virtual_clock import virtual_clock_test


def _sample(**overrides):
    """A healthy host sample; overrides degrade exactly the component under test."""
    from shared.psi import PsiSample

    # dict[str, Any], not the inferred join: a dict mixing floats with bools
    # widens to dict[str, float], and PsiSample's bool/str fields reject that
    # under **-unpacking. The helper is override-driven anyway.
    fields: dict[str, Any] = dict(
        cpu_some10=2.50,
        cpu_some60=1.80,
        mem_some10=1.23,
        mem_full10=0.0,
        io_some10=0.75,
        read_ok=True,
        runqueue_ratio=0.75,
        runqueue_read_ok=True,
    )
    fields.update(overrides)
    return PsiSample(**fields)


def _loadavg():
    """A fixed ``os.getloadavg()`` reading, so the record under test is deterministic."""
    return (3.5, 2.0, 1.0)


class TestLoadSample:
    """``verify._load_sample()`` — ONE dict describing host load at an instant."""

    def test_the_exact_key_set(self):
        """The record is flat and closed: four keys, no nesting.

        Flat for the same reason the rest of this schema is flat — the value is
        written straight into JSON, so anything needing its own serialisation
        step is a second place for the shape to drift.
        """
        from orchestrator.verify import _load_sample

        assert set(_load_sample(read=_sample, loadavg=_loadavg)) == {
            'cpu_some10',
            'cpu_some60',
            'runqueue_ratio',
            'loadavg1',
        }

    def test_a_healthy_sample_carries_floats(self):
        from orchestrator.verify import _load_sample

        record = _load_sample(read=_sample)

        assert record['cpu_some10'] == pytest.approx(2.50)
        assert record['cpu_some60'] == pytest.approx(1.80)
        assert record['runqueue_ratio'] == pytest.approx(0.75)
        assert all(isinstance(v, float) for v in record.values())

    def test_an_idle_host_reads_zero_not_null(self):
        """The complement of the convention, and the one a truthiness bug breaks.

        A genuinely quiet host reads 0.0 across the board with every read_ok
        True. Nulling that would discard a successful measurement — and 0.0 is
        the single most interesting reading for a budget census, since it is
        what the "measure on a quiet host" advice was asking for.
        """
        from orchestrator.verify import _load_sample

        record = _load_sample(
            read=lambda: _sample(cpu_some10=0.0, cpu_some60=0.0, runqueue_ratio=0.0),
            loadavg=lambda: (0.0, 0.0, 0.0),
        )

        assert record == {
            'cpu_some10': 0.0,
            'cpu_some60': 0.0,
            'runqueue_ratio': 0.0,
            'loadavg1': 0.0,
        }

    def test_a_degraded_host_reads_null_not_zero(self):
        """``read_ok=False`` governs the HOST component — both CPU windows."""
        from orchestrator.verify import _load_sample

        record = _load_sample(read=lambda: _sample(read_ok=False))

        assert record['cpu_some10'] is None
        assert record['cpu_some60'] is None

    def test_a_degraded_host_nulls_only_the_host_component(self):
        """Per-component degradation, mirroring ``shared.psi``'s own contract.

        A host-PSI failure must not discard a runqueue reading that actually
        succeeded — the two are read independently, and collapsing them would
        be the silent-fail-soft shape INV-11 forbids.
        """
        from orchestrator.verify import _load_sample

        record = _load_sample(read=lambda: _sample(read_ok=False))

        assert record['runqueue_ratio'] == pytest.approx(0.75)

    def test_a_degraded_runqueue_nulls_only_itself(self):
        from orchestrator.verify import _load_sample

        record = _load_sample(read=lambda: _sample(runqueue_read_ok=False))

        assert record['runqueue_ratio'] is None
        assert record['cpu_some10'] == pytest.approx(2.50)
        assert record['cpu_some60'] == pytest.approx(1.80)

    def test_a_degraded_runqueue_reading_of_zero_is_still_null(self):
        """``read_ok=False`` wins over the value, which is the fail-open zero."""
        from orchestrator.verify import _load_sample

        record = _load_sample(
            read=lambda: _sample(runqueue_ratio=0.0, runqueue_read_ok=False),
        )

        assert record['runqueue_ratio'] is None

    def test_a_raising_psi_reader_nulls_only_the_psi_components(self, caplog):
        """INV-1: a telemetry failure may not raise into a verify verdict.

        WARNING, not DEBUG: the reader already fails open BY VALUE via its
        read_ok flags, so reaching this handler at all means the telemetry path
        broke in a way it does not itself model. Swallowing that quietly is the
        silent-degradation shape the tree-wide gate exists to catch.

        The loadavg is a separate read, so a broken PSI path does not discard
        it: per-component degradation (INV-11), as for the runqueue above.
        """
        from orchestrator.verify import _load_sample

        def boom():
            raise RuntimeError('/proc went away')

        with caplog.at_level(logging.WARNING, logger='orchestrator.verify'):
            record = _load_sample(read=boom, loadavg=_loadavg)

        assert record == {
            'cpu_some10': None,
            'cpu_some60': None,
            'runqueue_ratio': None,
            'loadavg1': 3.5,
        }
        assert any(r.levelno == logging.WARNING for r in caplog.records)
        assert '_load_sample' in caplog.text

    def test_loadavg1_is_the_one_minute_load_average_as_a_float(self):
        """Comparable with the sar loadavg series the host was measured on.

        An int from the source is still recorded as a float, so a reader never
        has to special-case the type of one column.
        """
        from orchestrator.verify import _load_sample

        assert _load_sample(read=_sample, loadavg=_loadavg)['loadavg1'] == 3.5
        whole = _load_sample(read=_sample, loadavg=lambda: (4, 2, 1))['loadavg1']
        assert whole == 4.0
        assert isinstance(whole, float)

    def test_an_unobtainable_loadavg_reads_null_not_zero(self):
        """``os.getloadavg`` documents OSError; that reads None, never 0.0.

        The PSI components are read independently and stay intact.
        """
        from orchestrator.verify import _load_sample

        def unobtainable():
            raise OSError('Load averages are unobtainable')

        record = _load_sample(read=_sample, loadavg=unobtainable)

        assert record['loadavg1'] is None
        assert record['cpu_some10'] == pytest.approx(2.50)
        assert record['cpu_some60'] == pytest.approx(1.80)
        assert record['runqueue_ratio'] == pytest.approx(0.75)

    def test_a_raising_loadavg_is_not_a_bare_except(self):
        """Same as the PSI half: a BaseException from the loadavg read propagates."""
        from orchestrator.verify import _load_sample

        def interrupt():
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            _load_sample(read=_sample, loadavg=interrupt)

    def test_a_raising_reader_is_not_a_bare_except(self, caplog):
        """A BaseException — KeyboardInterrupt, SystemExit — must propagate.

        Swallowing those would make a verify unkillable, which is a strictly
        worse failure than a missing telemetry field.
        """
        from orchestrator.verify import _load_sample

        def interrupt():
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            _load_sample(read=interrupt)

    @pytest.mark.parametrize(
        'degrade',
        [{}, {'read_ok': False}, {'runqueue_read_ok': False}],
        ids=['healthy', 'host-degraded', 'runqueue-degraded'],
    )
    def test_the_record_is_json_native(self, degrade):
        """It lands in summary.json verbatim, so it must serialise with no step."""
        from orchestrator.verify import _load_sample

        record = _load_sample(read=lambda: _sample(**degrade))

        assert json.loads(json.dumps(record)) == record

    def test_the_zero_argument_call_reads_the_live_host(self):
        """The shipped call shape — the default reader is the module's own.

        Values are NOT asserted: this runs on a live host under a verify leg,
        so any threshold would be a guessed number. What is asserted is the
        shape and the never-raise guarantee.
        """
        from orchestrator.verify import _load_sample

        record = _load_sample()

        assert set(record) == {'cpu_some10', 'cpu_some60', 'runqueue_ratio', 'loadavg1'}
        assert all(v is None or isinstance(v, float) for v in record.values())

    def test_there_is_exactly_one_psi_reader_in_the_module(self):
        """INV-5, and D17's explicit "do not write a second PSI reader".

        The stamp reuses the import verify.py already had. Asserted by object
        identity rather than by reading source text, which is the same shape
        the sampler's own re-home guard uses.
        """
        import shared.psi

        import orchestrator.verify

        assert orchestrator.verify.read_psi_sample is shared.psi.read_psi_sample


# The live orchestrator `test_command` (orchestrator/orchestrator.yaml:5) —
# the dominant case, and the one that makes a single resolved integer a lie:
# it carries NO `-n`, so the worker count is decided by pyproject `addopts`,
# which the verify path never reads.
LIVE_TEST_COMMAND = (
    'uv run --directory orchestrator pytest tests/ --tb=short -q --timeout=300'
)

WORKER_COUNT_SPELLINGS = [
    pytest.param('-n 8', id='short'),
    pytest.param('--numprocesses 8', id='long'),
    pytest.param('-n=8', id='short-attached'),
    pytest.param('--numprocesses=8', id='long-attached'),
    pytest.param('-n8', id='short-concatenated'),
]

# tests/scripts/orchestrator.yaml's `test_command`. It already names `-n auto`,
# so verify's role cap lands on its argv as a SECOND `-n`.
TESTS_SCRIPTS_TEST_COMMAND = (
    'uv run --project shared pytest tests/scripts/ --tb=short -q --timeout=300'
    ' -n auto --dist loadgroup'
)


class TestXdistWorkers:
    """``verify._xdist_workers(cmd, verify_env)`` — two facts, neither guessed.

    D17 asks for "the xdist worker count actually in effect". Measured, the
    dominant live case admits no single answer: the command above carries no
    ``-n``, so the count comes from pyproject ``addopts``, which verify never
    reads. Collapsing that to one integer would mean either guessing (report
    the env value even when nothing says ``auto``) or fabricating (report a
    default) — and a guessed worker count inside a measurement corpus is
    indistinguishable from a measured one a month later, which is the exact
    class of fabricated datum this deliverable exists to remove.

    So: two orthogonal, separately-sourced, independently-nullable facts. The
    census derives the count where it is derivable and says "unknown" where it
    is not.
    """

    @pytest.fixture(autouse=True)
    def _no_ambient_worker_count(self, monkeypatch):
        """Every test in this class starts from a KNOWN ambient environment.

        `auto_num_workers` reports what the command's subprocess will actually
        see, which INCLUDES an ambient `PYTEST_XDIST_AUTO_NUM_WORKERS` — and
        this repo pins that key to '16' in top-level `verify_env`, so these
        tests run with it exported whenever the fleet verifies this branch.
        Deleting it here is what makes a null assertion below a statement about
        the code rather than about the runner; the tests that care about the
        ambient value set it themselves.
        """
        monkeypatch.delenv('PYTEST_XDIST_AUTO_NUM_WORKERS', raising=False)

    def test_the_exact_key_set(self):
        from orchestrator.verify import _xdist_workers

        assert set(_xdist_workers(LIVE_TEST_COMMAND, {})) == {
            'n_flag',
            'auto_num_workers',
        }

    def test_an_explicit_worker_count_is_read_off_the_flag(self):
        from orchestrator.verify import _xdist_workers

        record = _xdist_workers('uv run pytest tests/ -n 8 --timeout=300', {})

        assert record['n_flag'] == '8'

    def test_n_auto_is_reported_verbatim_not_resolved(self):
        """``'auto'`` is what the command SAYS; resolving it here would guess."""
        from orchestrator.verify import _xdist_workers

        assert _xdist_workers('uv run pytest tests/ -n auto', {})['n_flag'] == 'auto'

    def test_the_concatenated_auto_is_reported_verbatim(self):
        """``-nauto`` is what the command SAYS, exactly as ``-n auto`` is."""
        from orchestrator.verify import _xdist_workers

        assert _xdist_workers('uv run pytest tests/ -nauto', {})['n_flag'] == 'auto'

    @pytest.mark.parametrize('flag', WORKER_COUNT_SPELLINGS)
    def test_every_worker_count_spelling_is_read(self, flag):
        """The SPELLINGS are tested, not one literal.

        A stamp that bound ``-n`` alone reported ``n_flag: null`` for a module
        config written with the long spelling — which the census reads as "no
        flag on argv, so addopts decided the count". That is a wrong fact,
        silently, in the corpus this deliverable exists to make trustworthy; no
        live config uses the long spelling today, so it was latent rather than
        active. Both attached forms and the concatenated ``-n8`` are here
        because argparse reads all three, and pytest-xdist accepts them.
        """
        from orchestrator.verify import _xdist_workers

        assert _xdist_workers(f'uv run pytest tests/ {flag}', {})['n_flag'] == '8'

    @pytest.mark.parametrize('flag', WORKER_COUNT_SPELLINGS)
    def test_every_spelling_the_stamp_reads_is_one_serial_recovery_sheds(self, flag):
        """The telemetry never claims a worker flag the serial strip would leave.

        ``test_every_worker_count_spelling_is_read`` pins the stamp reading
        each of these spellings. A spelling the stamp reads as a count but
        ``serial_pytest`` keeps on argv is one the ``-p no:xdist`` re-run
        rejects as an unrecognized argument: two disagreeing answers to "is
        this a worker flag".
        """
        from orchestrator.verify_cmd import (
            parse_config_command,
            render,
            serial_pytest,
        )

        serial = render(serial_pytest(parse_config_command(f'uv run pytest tests/ {flag}')))

        assert xdist_offenders(shlex.split(serial)) == []

    @pytest.mark.parametrize(
        'cmd',
        [
            'uv run pytest tests/ --dist loadgroup',
            'uv run pytest tests/ --dist=loadgroup',
            'uv run pytest tests/ --maxprocesses 4',
        ],
        ids=['dist', 'dist-attached', 'maxprocesses'],
    )
    def test_a_mode_or_a_cap_is_not_a_worker_count(self, cmd):
        """The narrowing that makes ``_XDIST_N_FLAGS`` its own set, behaviourally.

        ``verify_cmd._XDIST_OPTIONS`` is xdist's whole option surface, the
        family a serial recovery must SHED, so it also carries ``--dist`` (a
        distribution MODE) and ``--maxprocesses`` (a CAP). Reusing it here would report ``'loadgroup'``
        as a worker count — the fabricated datum this stamp exists to remove.
        """
        from orchestrator.verify import _xdist_workers

        assert _xdist_workers(cmd, {})['n_flag'] is None

    def test_a_count_after_a_mode_is_still_found(self):
        """The walk does not stop at the first value flag it declines."""
        from orchestrator.verify import _xdist_workers

        record = _xdist_workers(
            'uv run pytest tests/ --dist loadgroup --numprocesses 8', {},
        )

        assert record['n_flag'] == '8'

    def test_an_empty_attached_value_names_no_count(self):
        """``--numprocesses=`` is a pytest usage error, not a count of ``''``."""
        from orchestrator.verify import _xdist_workers

        assert _xdist_workers('uv run pytest tests/ --numprocesses=', {})['n_flag'] is None

    def test_the_count_spellings_are_a_narrowing_of_the_shed_family(self):
        """Both containments, so the narrowing stays deliberate.

        ``_XDIST_N_FLAGS`` is a subset of the flags a serial recovery sheds (it
        may not name one that module does not recognise) and of the flags whose
        value is the adjacent token (the walk's pair-binding is what reads it).
        Either containment breaking is drift, and would break silently.
        """
        from orchestrator.verify import _XDIST_N_FLAGS
        from orchestrator.verify_cmd import (
            _PYTEST_VALUE_FLAGS,
            _XDIST_OPTIONS,
        )

        assert _XDIST_N_FLAGS <= _XDIST_OPTIONS
        assert _XDIST_N_FLAGS <= _PYTEST_VALUE_FLAGS

    def test_the_live_command_carries_no_flag_and_says_so(self):
        """The dominant case: addopts decides, and verify cannot see addopts."""
        from orchestrator.verify import _xdist_workers

        assert _xdist_workers(LIVE_TEST_COMMAND, {})['n_flag'] is None

    def test_a_non_pytest_command_yields_no_flag(self):
        """Mirrors the no-op guard ``apply_pytest_numprocesses`` documents."""
        from orchestrator.verify import _xdist_workers

        assert _xdist_workers('uv run ruff check src/ tests/', {})['n_flag'] is None
        assert _xdist_workers('uv run pyright src/', {})['n_flag'] is None

    def test_a_governed_wrapper_yields_no_flag_rather_than_a_misparse(self):
        """The reason there is no regex here.

        Once cpu-governed, the command is an opaque outer
        ``<exec> -- /bin/bash -c '...'`` string. A regex would happily find the
        inner ``-n 8`` and report it as this command's flag; the structured
        parser reports OPAQUE, which is the truth about what verify can see.
        The stamp is taken BEFORE the wrap for exactly this reason, so this
        case is defence in depth rather than the live path.
        """
        from orchestrator.verify import _xdist_workers

        governed = (
            "/opt/df/cpu-governed-exec.sh -- /bin/bash -c "
            "'uv run pytest tests/ -n 8'"
        )
        assert _xdist_workers(governed, {})['n_flag'] is None

    def test_a_raw_retained_chain_yields_no_flag(self):
        """An `&&` chain has no ONE invocation's flag to report."""
        from orchestrator.verify import _xdist_workers

        chain = 'cd shared && uv run pytest tests/ -n 4 && uv run pytest tests/scripts/'
        assert _xdist_workers(chain, {})['n_flag'] is None

    def test_auto_num_workers_comes_off_the_passed_env(self):
        from orchestrator.verify import _xdist_workers

        record = _xdist_workers(
            'uv run pytest tests/ -n auto', {'PYTEST_XDIST_AUTO_NUM_WORKERS': '6'},
        )

        assert record['auto_num_workers'] == '6'

    def test_auto_num_workers_is_null_when_the_env_does_not_set_it(self):
        from orchestrator.verify import _xdist_workers

        assert _xdist_workers(LIVE_TEST_COMMAND, {})['auto_num_workers'] is None
        assert _xdist_workers(LIVE_TEST_COMMAND, None)['auto_num_workers'] is None

    def test_an_ambient_value_is_recorded_not_nulled(self, monkeypatch):
        """*verify_env* is the config OVERLAY, not the env the command runs in.

        `_target_subprocess_env` builds the child env from `os.environ` (minus
        the venv/`ORCH_` scrub) and applies the overlay LAST, so an ambient
        `PYTEST_XDIST_AUTO_NUM_WORKERS` IS in effect for the command — and
        `dark-factory-orchestrator.yaml` names exactly that at unit level.
        Reading the overlay alone stamped `null`: "not set" about a variable
        that was set, in the record whose purpose is saying what the run saw.
        """
        from orchestrator.verify import _xdist_workers

        monkeypatch.setenv('PYTEST_XDIST_AUTO_NUM_WORKERS', '8')

        assert _xdist_workers(LIVE_TEST_COMMAND, {})['auto_num_workers'] == '8'
        assert _xdist_workers(LIVE_TEST_COMMAND, None)['auto_num_workers'] == '8'

    def test_the_overlay_wins_over_an_ambient_value(self, monkeypatch):
        """The overlay is applied LAST by the builder, so config beats ambient."""
        from orchestrator.verify import _xdist_workers

        monkeypatch.setenv('PYTEST_XDIST_AUTO_NUM_WORKERS', '8')
        record = _xdist_workers(
            LIVE_TEST_COMMAND, {'PYTEST_XDIST_AUTO_NUM_WORKERS': '6'},
        )

        assert record['auto_num_workers'] == '6'

    @pytest.mark.parametrize(
        ('ambient', 'overlay'),
        [(None, None), ('8', None), (None, '6'), ('8', '6')],
        ids=['neither', 'ambient-only', 'overlay-only', 'both'],
    )
    def test_the_recorded_value_is_the_one_the_spawn_will_use(
        self, monkeypatch, ambient, overlay,
    ):
        """INV-10: the stamp and the spawn read ONE env resolution.

        Asserted against `_target_subprocess_env` itself — the builder
        `_run_cmd` hands to the subprocess — rather than against a re-spelled
        `overlay-then-ambient` expression here, because a second spelling of the
        precedence is exactly what would drift silently. Every cell of the
        2x2 is covered so agreement cannot come from both sides being null.
        """
        from orchestrator.verify import (
            _target_subprocess_env,
            _xdist_workers,
        )

        if ambient is not None:
            monkeypatch.setenv('PYTEST_XDIST_AUTO_NUM_WORKERS', ambient)
        verify_env = {'PYTEST_XDIST_AUTO_NUM_WORKERS': overlay} if overlay else {}

        assert _xdist_workers(LIVE_TEST_COMMAND, verify_env)['auto_num_workers'] == (
            _target_subprocess_env(dict(verify_env)).get(
                'PYTEST_XDIST_AUTO_NUM_WORKERS',
            )
        )

    def test_the_two_facts_are_independent(self):
        """Neither field is derived from the other — that is the whole point.

        The env value is reported even with no ``-n auto`` to consume it, and a
        literal ``-n`` is reported with no env value present. A reader that
        wants the effective count joins them itself and can see when it cannot.
        """
        from orchestrator.verify import _xdist_workers

        env = {'PYTEST_XDIST_AUTO_NUM_WORKERS': '6'}

        assert _xdist_workers(LIVE_TEST_COMMAND, env) == {
            'n_flag': None,
            'auto_num_workers': '6',
        }
        assert _xdist_workers('uv run pytest tests/ -n 8', {}) == {
            'n_flag': '8',
            'auto_num_workers': None,
        }

    @pytest.mark.parametrize(
        'cmd',
        ['', '   ', 'uv run pytest tests/ -n', "pytest 'unclosed", '&&', '-n 8'],
        ids=['empty', 'blank', 'dangling-n', 'unbalanced-quote', 'bare-op', 'bare-flag'],
    )
    def test_a_malformed_command_never_raises(self, cmd):
        """Same never-raise contract as ``_load_sample``: nulls, not an exception.

        ``-n`` with no following token is the interesting one — the structured
        splitter falls back to bare-flag classification rather than indexing
        past the end, so there is no value to report and none is invented.
        """
        from orchestrator.verify import _xdist_workers

        record = _xdist_workers(cmd, {})

        assert set(record) == {'n_flag', 'auto_num_workers'}
        assert record['n_flag'] is None

    def test_the_record_is_json_native(self):
        from orchestrator.verify import _xdist_workers

        record = _xdist_workers(
            'uv run pytest tests/ -n 8', {'PYTEST_XDIST_AUTO_NUM_WORKERS': '6'},
        )

        assert json.loads(json.dumps(record)) == record

    @pytest.mark.parametrize(
        ('cmd', 'expected'),
        [
            (TESTS_SCRIPTS_TEST_COMMAND + ' -n 8', '8'),
            ('uv run pytest tests/ --numprocesses=auto -n8', '8'),
            ('uv run pytest tests/ -n 0 -n 4', '4'),
        ],
        ids=[
            'tests-scripts-leg-as-capped',
            'mixed-spellings',
            'a-zero-count-outvoted',
        ],
    )
    def test_a_later_worker_count_outvotes_an_earlier_one(self, cmd, expected):
        """The stamp records the count pytest runs with, not an overridden one.

        Ruling D17 (task 3353) wants the count in effect. Which count argv
        applies, and the flag/value pairing, are pinned at the decoder seam:
        ``test_serial_confirm_pytest.py::TestTheWorkerCountDecoder``.
        """
        from orchestrator.verify import _xdist_workers

        assert _xdist_workers(cmd, {})['n_flag'] == expected

    def test_the_stamp_reads_the_cap_verify_appends(self):
        from orchestrator.verify import (
            _with_pytest_numprocesses_str,
            _xdist_workers,
        )
        from orchestrator.verify_cmd import worker_count_values

        capped = _with_pytest_numprocesses_str(TESTS_SCRIPTS_TEST_COMMAND, '8')

        assert capped is not None
        assert worker_count_values(shlex.split(capped)) == ['auto', '8']
        assert _xdist_workers(capped, {})['n_flag'] == '8'


class TestLoadReachesTheSummaryPayload:
    """``_build_summary_payload`` rebuilds each entry from an explicit WHITELIST.

    Not a passthrough — so a field absent from that list is silently dropped.
    Its own docstring records the time that happened to ``segments``, leaving
    the one structured record of which segments never ran available only as
    free text inside the aggregated ``output`` blob. ``load`` is the same
    shape of field landing in the same place, so it gets the same guard.
    """

    def _load(self, cpu=2.5):
        return {
            'start': {'cpu_some10': cpu, 'cpu_some60': 1.8, 'runqueue_ratio': 0.75},
            'end': {'cpu_some10': 9.5, 'cpu_some60': 4.0, 'runqueue_ratio': 2.25},
            'xdist': {'n_flag': None, 'auto_num_workers': '6'},
        }

    def _run(self, label='test', **overrides):
        run = {
            'label': label,
            'cmd': f'uv run {label}',
            'rc': 0,
            'output': '',
            'timed_out': False,
            'started_at': 'ts',
            'duration_secs': 1.5,
            'segments': None,
            'load': self._load(),
        }
        run.update(overrides)
        return run

    def test_every_command_entry_carries_its_load(self):
        from orchestrator.verify import _build_summary_payload

        payload = _build_summary_payload(
            [self._run('test'), self._run('lint', load=self._load(cpu=7.5))],
            'clean',
            '',
            role='task',
        )

        assert [e['load'] for e in payload['commands']] == [
            self._load(),
            self._load(cpu=7.5),
        ]

    def test_a_run_dict_with_no_load_key_serialises_as_null(self):
        """`.get`, not `[]` — the remote merge-verify path hand-builds run dicts.

        Those predate the key, so indexing would raise a KeyError on the merge
        path. This is the exact accommodation `segments` already documents for
        the same callers.
        """
        from orchestrator.verify import _build_summary_payload

        legacy = self._run()
        del legacy['load']

        payload = _build_summary_payload([legacy], 'clean', '', role='task')

        assert payload['commands'][0]['load'] is None

    def test_load_is_present_on_every_entry_even_when_null(self):
        """Unconditional: absent-vs-null is the ambiguity the key exists to kill."""
        from orchestrator.verify import _build_summary_payload

        legacy = self._run()
        del legacy['load']

        payload = _build_summary_payload(
            [legacy, self._run('lint')], 'clean', '', role='task',
        )

        assert all('load' in entry for entry in payload['commands'])

    def test_a_skipped_leg_contributes_no_entry_at_all(self):
        """Unchanged behaviour — `cmd is None` is filtered before the rebuild."""
        from orchestrator.verify import _build_summary_payload

        payload = _build_summary_payload(
            [self._run('test'), self._run('type', cmd=None, load=None)],
            'clean',
            '',
            role='task',
        )

        assert [e['label'] for e in payload['commands']] == ['test']

    def test_the_payload_is_json_native(self):
        from orchestrator.verify import _build_summary_payload

        payload = _build_summary_payload([self._run()], 'clean', '', role='task')

        assert json.loads(json.dumps(payload)) == payload


# The stamp is only worth anything if it is TAKEN. Everything above proves the
# record serialises; these drive `run_verification` for real against a tmp_path
# worktree and read the summary.json it WRITES.
#
# That distinction is not hypothetical here. Every test in
# test_verify_segmented_fallback.py once spied on `_persist_attempt_logs`'
# ARGUMENT, and that seam cannot see `_build_summary_payload`'s key whitelist
# dropping a field on the way to disk — which is exactly what happened to
# `segments`: the docstrings claimed the JSON and the tests asserting the JSON
# were asserting the argument.

_CHAIN_TEST_COMMAND = (
    'cd shared && uv run pytest tests/ -q && uv run --project shared pytest tests/scripts/ -q'
)


def _module_config(
    *,
    segmented: bool,
    lint_command: str | None = 'uv run ruff check src/',
    type_check_command: str | None = None,
):
    """A `__fallback__` module config; type is left SKIPPED by default.

    *segmented* picks a TEST command that `segment_chained_test` splits into
    segments (an `&&` chain) or one it runs whole.
    """
    from orchestrator.config import ModuleConfig

    return ModuleConfig(
        prefix='__fallback__',
        test_command=_CHAIN_TEST_COMMAND if segmented else 'uv run pytest tests/ -n 8',
        lint_command=lint_command,
        type_check_command=type_check_command,
    )


async def _drive_run_verification(
    tmp_path, module_config, *, segmented, reader,
    on_load_sample=None, on_run_cmd=None, admission_slot=None, run_cmd=None,
):
    """Drive the REAL `run_verification` with only `_run_cmd` and the /proc read faked.

    Every command returns rc 0 at once, unless *run_cmd* is given to stand in
    for `_run_cmd` instead. *on_run_cmd* is called with each command's
    `capture` (None for a spawn that takes none), and *on_load_sample* before
    each sample is drawn.

    *reader* is handed to the REAL `_load_sample`, so its never-raise wrapper
    and its read_ok -> None mapping are the ones under test here. Patching
    `verify.read_psi_sample` would NOT work: `_load_sample`'s `read=` default is
    bound at def time, so a later patch of the module attribute never reaches
    it. And the real function is bound BEFORE the patch: inside the `with`, the
    module attribute IS the mock, so calling through it would re-enter it.

    *admission_slot*, when given, turns admission on and stands in for
    `_admission_slot`; otherwise admission is off.
    """
    from unittest.mock import patch

    from orchestrator import verify as verify_mod
    from orchestrator.config import OrchestratorConfig

    real_load_sample = verify_mod._load_sample

    def scripted_load_sample():
        if on_load_sample is not None:
            on_load_sample()
        return real_load_sample(read=reader)

    async def fake_run_cmd(
        cmd, cwd, timeout, env=None, log_path=None, capture=None, **_kw,
    ):
        if on_run_cmd is not None:
            on_run_cmd(capture)
        return 0, 'ok', False

    (tmp_path / '.task').mkdir(parents=True, exist_ok=True)
    config = OrchestratorConfig(
        project_root=tmp_path, verify_admission_enabled=admission_slot is not None,
    )
    with contextlib.ExitStack() as patches:
        patches.enter_context(
            patch('orchestrator.verify._run_cmd', side_effect=run_cmd or fake_run_cmd),
        )
        patches.enter_context(
            patch('orchestrator.verify._load_sample', side_effect=scripted_load_sample),
        )
        if admission_slot is not None:
            patches.enter_context(patch('orchestrator.verify._admission_slot', admission_slot))
            patches.enter_context(
                patch('orchestrator.verify._verify_admission_active', return_value=True),
            )
        return await verify_mod.run_verification(
            tmp_path,
            config,
            module_config,
            attempt_id=1,
            # Load-bearing, not decoration: run_verification persists only when
            # attempt_id AND task_id are both set.
            task_id='3353',
            max_retries=0,
            segment_chained_test=segmented,
        )


async def _run_and_read_summary(tmp_path, *, segmented, reader, run_cmd=None):
    """Drive the REAL `run_verification` and return (result, parsed summary.json)."""
    result = await _drive_run_verification(
        tmp_path, _module_config(segmented=segmented), segmented=segmented, reader=reader,
        run_cmd=run_cmd,
    )

    summary_path = tmp_path / '.task' / 'verify' / 'attempt-1.__fallback__.summary.json'
    assert summary_path.exists(), (
        f'run_verification persisted no summary JSON at {summary_path}; wrote '
        f'{sorted(p.name for p in (tmp_path / ".task" / "verify").glob("*"))}'
    )
    return result, json.loads(summary_path.read_text(encoding='utf-8'))


@contextlib.contextmanager
def _virtual_clock_leg_io(escape_probe=None):
    """Stub the leg I/O the virtual-clock loop refuses: both stubs sit outside the timed window.

    The real pytest temp root is allocated and removed on an executor, and the
    real ruff escape probe runs on a thread.
    """
    from unittest.mock import patch

    from orchestrator.pytest_temp_root import PytestTempRoot

    @contextlib.asynccontextmanager
    async def default_temp_root():
        yield PytestTempRoot(None)

    async def no_escape_probe(worktree):
        return None

    with (
        patch('orchestrator.verify.private_pytest_temp_root', default_temp_root),
        patch(
            'orchestrator.verify._report_ruff_config_escape',
            side_effect=escape_probe or no_escape_probe,
        ),
    ):
        yield


def _rising_reader():
    """A reader whose every call reads a BUSIER host than the last.

    Monotonic rather than a fixed pair, which is what makes the start/end
    assertions safe under the concurrent test/lint/type gather: the legs
    interleave their samples arbitrarily, but a single leg's start is always
    drawn before its own end.
    """
    import itertools

    counter = itertools.count(1)

    def read():
        n = float(next(counter))
        return _sample(cpu_some10=n, cpu_some60=n / 2, runqueue_ratio=n / 4)

    return read


def _raising_reader():
    def read():
        raise OSError('/proc/pressure/cpu went away mid-verify')

    return read


@pytest.mark.parametrize('segmented', [False, True], ids=['unsegmented', 'segmented'])
class TestTheStampIsTakenOnTheRealPath:
    """INV-10, and the guard D17 names.

    Parametrized over BOTH execution branches of `_run_or_skip_timed` — the
    plain one and the `&&`-chain segmented one — so the stamp cannot land on
    one path only. That asymmetry is not imagined: the `-n` cap sitting three
    lines away WAS silently dropped on the segmented path, because the rewrite
    landed on `cmd` while segments were built from `config_cmd`, and task 3478
    existed to remove it.
    """

    @pytest.fixture(autouse=True)
    def _deterministic_worker_count_sources(self, monkeypatch, code_default_config):
        """Pin BOTH sources of `PYTEST_XDIST_AUTO_NUM_WORKERS` to absent.

        The stamped value is what `_target_subprocess_env` would hand the
        spawn, and that has two inputs — neither of which this test supplies,
        and both of which the ambient environment does:

        - the CONFIG overlay. `OrchestratorConfig(project_root=tmp_path)` looks
          like "the defaults", but conftest's autouse `_isolate_orch_config`
          pins ORCH_CONFIG_PATH at the operational yaml, which pins the key to
          '16'. Measured: without this fixture the stamp reads '16' here.
          `code_default_config` is conftest's sanctioned opt-in for reading CODE
          DEFAULTS and is requested rather than re-spelled: it re-points
          ORCH_CONFIG_PATH at a guaranteed-absent file, which a bare delenv is
          NOT equivalent to — deleting it lets `settings_customise_sources` fall
          back to the RELATIVE `config.yaml`, and this module's test command
          runs pytest from the `orchestrator/` cwd.
        - `os.environ`. Measured '8' on this host, exported at unit level by
          `dark-factory-orchestrator.yaml`.

        Pinning both absent is what lets `test_the_xdist_facts_ride_along`
        assert a literal None instead of re-deriving the expected value from the
        same resolution it is checking.
        """
        monkeypatch.delenv('PYTEST_XDIST_AUTO_NUM_WORKERS', raising=False)

    @staticmethod
    def _stamped(summary):
        return [c for c in summary['commands'] if c['cmd'] is not None]

    @pytest.mark.asyncio
    async def test_every_command_that_ran_carries_a_start_and_an_end(
        self, tmp_path, segmented,
    ):
        _result, summary = await _run_and_read_summary(
            tmp_path, segmented=segmented, reader=_rising_reader(),
        )

        entries = self._stamped(summary)
        assert entries, 'no command entry reached the written summary at all'
        for entry in entries:
            assert entry['load'] is not None, (
                f"{entry['label']}: load never reached disk — "
                '_build_summary_payload rebuilds from a key whitelist'
            )
            assert set(entry['load']) == {'start', 'end', 'xdist'}

    @pytest.mark.asyncio
    async def test_the_start_and_end_are_two_distinct_samples(
        self, tmp_path, segmented,
    ):
        """The point of the pair: a budget reader wants the load DURING the run.

        A single sample reused for both would serialise identically and satisfy
        every shape assertion above, so this is the one that catches it.
        """
        _result, summary = await _run_and_read_summary(
            tmp_path, segmented=segmented, reader=_rising_reader(),
        )

        for entry in self._stamped(summary):
            start, end = entry['load']['start'], entry['load']['end']
            assert start != end, f"{entry['label']}: one sample reused for both ends"
            assert start['cpu_some10'] < end['cpu_some10'], (
                f"{entry['label']}: end sample was drawn before the start sample"
            )

    @pytest.mark.asyncio
    async def test_the_xdist_facts_ride_along(self, tmp_path, segmented):
        """The VALUE that reached disk, not merely the key set.

        The key set is satisfied by a record of two nulls, so it cannot see the
        claim this deliverable actually rests on: that the facts are read off
        the RENDERED command, post `-n` cap and PRE the governance wrap, so a
        real `-n` survives. Moving `_xdist_workers(cmd, verify_env)` below
        `_govern_cpu_str` — or resolving it at the `CheckRun`, where `cmd` is
        already the opaque `<exec> -- /bin/bash -c '...'` string — would null
        `n_flag` on every merge run and leave a shape assertion green. That is
        the same seam whose `-n` cap, three lines away, WAS once silently
        dropped.

        The two labels differ for structural reasons, and both are asserted so
        neither a blanket None nor a blanket '8' passes:
          - test/unsegmented is `... pytest tests/ -n 8` -> '8'.
          - test/segmented is an `&&` chain: not one pytest invocation, so
            `_xdist_workers` rejects it rather than reporting an inner
            segment's flag as the whole command's -> None.
          - lint is `uv run ruff check src/`, not pytest at all -> None.

        `auto_num_workers` is asserted too, and deterministically — but only
        because `_deterministic_worker_count_sources` above pins BOTH of its
        sources absent. `TestXdistWorkers` covers the non-null cells against a
        supplied overlay and a set ambient key.
        """
        _result, summary = await _run_and_read_summary(
            tmp_path, segmented=segmented, reader=_rising_reader(),
        )

        n_flag_by_label = {'test': None if segmented else '8', 'lint': None}
        entries = self._stamped(summary)
        assert {e['label'] for e in entries} == set(n_flag_by_label)
        for entry in entries:
            xdist = entry['load']['xdist']
            assert set(xdist) == {'n_flag', 'auto_num_workers'}
            assert xdist['n_flag'] == n_flag_by_label[entry['label']], (
                f"{entry['label']}: the flag on disk is not the one the "
                f"rendered command carried"
            )
            assert xdist['auto_num_workers'] is None, (
                f"{entry['label']}: nothing set PYTEST_XDIST_AUTO_NUM_WORKERS "
                f"for this spawn, so the stamp must say so"
            )

    @pytest.mark.asyncio
    async def test_a_skipped_leg_contributes_no_entry(self, tmp_path, segmented):
        """Unchanged behaviour: the type leg has no command, so there is nothing
        to stamp and no entry to stamp it on."""
        _result, summary = await _run_and_read_summary(
            tmp_path, segmented=segmented, reader=_rising_reader(),
        )

        assert 'type' not in {c['label'] for c in summary['commands']}

    @pytest.mark.asyncio
    async def test_the_written_summary_is_still_json(self, tmp_path, segmented):
        _result, summary = await _run_and_read_summary(
            tmp_path, segmented=segmented, reader=_rising_reader(),
        )

        assert json.loads(json.dumps(summary)) == summary


@pytest.mark.parametrize('segmented', [False, True], ids=['unsegmented', 'segmented'])
class TestTelemetryFailureDoesNotChangeTheVerdict:
    """INV-1 / INV-11 on the REAL path: a broken /proc may not fail a verify.

    The verdict is compared against the healthy run's verdict rather than
    against a hardcoded expectation, so this stays a statement about EQUALITY
    under degradation — it cannot pass by both runs being broken in the same
    new way.
    """

    @pytest.mark.asyncio
    async def test_the_verdict_is_identical_with_a_broken_reader(
        self, tmp_path, segmented,
    ):
        healthy, healthy_summary = await _run_and_read_summary(
            tmp_path / 'healthy', segmented=segmented, reader=_rising_reader(),
        )
        degraded, degraded_summary = await _run_and_read_summary(
            tmp_path / 'degraded', segmented=segmented, reader=_raising_reader(),
        )

        assert (degraded.passed, degraded.timed_out, degraded.category) == (
            healthy.passed, healthy.timed_out, healthy.category,
        )
        assert degraded_summary['rc'] == healthy_summary['rc']
        assert degraded_summary['category'] == healthy_summary['category']
        assert degraded_summary['timed_out'] == healthy_summary['timed_out']

    @pytest.mark.asyncio
    async def test_the_load_fields_are_null_throughout_rather_than_zero(
        self, tmp_path, segmented,
    ):
        """Null, not 0.0 — a broken read must not render as an idle host.

        Only the PSI keys: the live host's loadavg is a separate read that a
        broken PSI reader does not degrade.
        """
        _result, summary = await _run_and_read_summary(
            tmp_path, segmented=segmented, reader=_raising_reader(),
        )

        entries = [c for c in summary['commands'] if c['cmd'] is not None]
        assert entries
        for entry in entries:
            for end in ('start', 'end'):
                record = entry['load'][end]
                assert {k: record[k] for k in ('cpu_some10', 'cpu_some60', 'runqueue_ratio')} == {
                    'cpu_some10': None,
                    'cpu_some60': None,
                    'runqueue_ratio': None,
                }
                assert record['loadavg1'] is None or isinstance(record['loadavg1'], float)

    @pytest.mark.asyncio
    async def test_the_record_is_still_structurally_complete(
        self, tmp_path, segmented,
    ):
        """Degraded means "nulls inside", never "the key went missing"."""
        _result, summary = await _run_and_read_summary(
            tmp_path, segmented=segmented, reader=_raising_reader(),
        )

        for entry in [c for c in summary['commands'] if c['cmd'] is not None]:
            assert set(entry['load']) == {'start', 'end', 'xdist'}


class TestTheWindowClosesWhenTheCommandDoes:
    """Both ends of the pair are drawn around the COMMAND, not around the leg.

    `load_start` is sited inside the admission slot with an explicit rationale:
    "the recorded load must be the load the command RAN under, not the load
    while it queued for a slot — which on a busy host is a different number,
    and the more flattering one." The closing end owes the same debt in the
    opposite direction. Drawn at the `CheckRun`, it lands AFTER the slot is
    released — and on a contended host the release is exactly the instant a
    queued leg is admitted, so the reading can include load the command did not
    run under — and after the lint leg's `_report_ruff_config_escape`, which
    spawns a subprocess.

    That is the distortion `load_start`'s placement exists to avoid, and
    `CheckRun.load`'s own docstring asserts it does not happen: "``start``/
    ``end`` are ``_load_sample()`` records taken around the command's own
    execution". These two tests are what make that sentence checkable.
    """

    @staticmethod
    def _slot_recorder(events):
        import contextlib

        @contextlib.asynccontextmanager
        async def recording_slot(role, config, request):
            events.append('slot-enter')
            try:
                yield
            finally:
                events.append('slot-exit')

        return recording_slot

    @pytest.mark.asyncio
    async def test_both_samples_are_drawn_while_the_slot_is_held(self, tmp_path):
        """The ordering, observed through a fake slot rather than inferred.

        A TEST leg only — lint and type are left unconfigured — so the events
        are one leg's and cannot interleave with a concurrent leg's under the
        gather.
        """
        events: list[str] = []
        await _drive_run_verification(
            tmp_path,
            _module_config(segmented=False, lint_command=None),
            segmented=False,
            reader=_rising_reader(),
            on_load_sample=lambda: events.append('load-sample'),
            on_run_cmd=lambda _capture: events.append('command'),
            admission_slot=self._slot_recorder(events),
        )

        # A fresh tmp_path worktree has no `.venv`, so `is_cold` is True and
        # the shared-venv pre-provision spawns its own `_run_cmd` before any
        # leg starts. The assertion is scoped to the slot window rather than
        # pinning that incidental spawn — and the sample COUNT below is what
        # keeps the scoping from hiding a stray sample drawn outside it.
        assert events.count('slot-enter') == 1, events
        window = events[events.index('slot-enter'):]

        assert window == [
            'slot-enter', 'load-sample', 'command', 'load-sample', 'slot-exit',
        ], (
            'the load window must open and close INSIDE the slot: a sample '
            'drawn after the release reads a host that has already admitted '
            f'the next queued leg. Observed {events}'
        )
        assert events.count('load-sample') == 2, (
            f'a sample was drawn outside the slot entirely: {events}'
        )

    @pytest.mark.asyncio
    async def test_the_clock_closes_with_the_command_not_after_the_diagnostics(
        self, tmp_path,
    ):
        """`duration_secs` and the load window close together — so proving one
        end moved without the other is what this pins.

        Driven through `_report_ruff_config_escape`, the one post-run step that
        genuinely blocks: it is gated to ruff-bearing LINT legs and spawns a
        subprocess. Stubbed here with a 0.5s sleep against a command that
        returns instantly, so a clock closed after it reads ~0.5s and one
        closed with the command reads ~0. The 250x margin is deliberate —
        this must not become a timing-sensitive test.
        """
        import asyncio
        from unittest.mock import patch

        async def slow_escape_probe(worktree):
            await asyncio.sleep(0.5)

        with patch(
            'orchestrator.verify._report_ruff_config_escape',
            side_effect=slow_escape_probe,
        ):
            _result, summary = await _run_and_read_summary(
                tmp_path, segmented=False, reader=_rising_reader(),
            )

        lint = next(c for c in summary['commands'] if c['label'] == 'lint')
        assert lint['duration_secs'] < 0.25, (
            'the lint leg spent 0.5s in a post-run DIAGNOSTIC that its '
            'duration_secs must not describe; the command itself returned '
            f"instantly. Measured {lint['duration_secs']}s"
        )

    @virtual_clock_test
    async def test_the_clock_is_the_loop_clock_the_command_budget_runs_on(self, tmp_path):
        import asyncio

        async def lint_spends_thirty_seconds(
            cmd, cwd, timeout, env=None, log_path=None, capture=None, **_kw,
        ):
            if 'ruff' in cmd:
                await asyncio.sleep(30.0)
            return 0, 'ok', False

        with _virtual_clock_leg_io():
            _result, summary = await _run_and_read_summary(
                tmp_path, segmented=False, reader=_rising_reader(),
                run_cmd=lint_spends_thirty_seconds,
            )

        lint = next(c for c in summary['commands'] if c['label'] == 'lint')
        assert lint['duration_secs'] == pytest.approx(30.0), (
            'duration_secs must be read on the event loop clock, the one '
            "`_run_cmd` enforces the leg's timeout on; the lint command spent 30s "
            f"on it. Measured {lint['duration_secs']}s"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize('segmented', [False, True], ids=['unsegmented', 'segmented'])
    async def test_the_window_closes_before_the_capture_directories_are_removed(
        self, tmp_path, segmented,
    ):
        """The clock and the load window close at one instant, and it must come
        before the capture teardown: `allocate_command_capture`'s exit spawns an
        `rm -rf` child (orchestrator/tree_removal.py::remove_tree) whose cost on
        a loaded host is not the command's (task 12091).
        """
        capture_dirs: list = []
        samples: list[tuple[bool, ...]] = []

        def record_capture(capture):
            if capture is not None:
                assert capture.directory is not None, 'no capture directory was allocated'
                capture_dirs.append(capture.directory)

        await _drive_run_verification(
            tmp_path,
            _module_config(segmented=segmented, lint_command=None),
            segmented=segmented,
            reader=_rising_reader(),
            on_load_sample=lambda: samples.append(tuple(d.exists() for d in capture_dirs)),
            on_run_cmd=record_capture,
        )

        assert len(capture_dirs) == (2 if segmented else 1), capture_dirs
        assert samples[-1] == (True,) * len(capture_dirs), (
            "the leg's closing load sample, and the duration_secs taken beside "
            'it, were drawn after its capture directory was removed, so both '
            'describe an `rm -rf` spawn rather than the command. Samples, as '
            f'existence of {capture_dirs}: {samples}'
        )
        assert not any(d.exists() for d in capture_dirs), (
            f'capture directories outlived the verify: {capture_dirs}'
        )
