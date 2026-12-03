"""Task 6565: the remote gate contract (orchestrator/remote_gate.py, design D2/D3/D5).

ensure-gate.sh and reap-gates.sh run here against real temporary directories
and git repositories, with a fake ``uv`` (which "builds" a gate binary) and a
fake ``orchestrator`` shim (which honours ``ORCH_GATE_BIN``) on PATH.  The
RemoteRunner tests drive the gate through a scripted transport, or through a
"host" that is this machine.  Nothing here reaches a remote host.

The INV-2 section replaces test_merge_verdict_integrity_inv2.py: a remote
verdict is adoptable only from a gate that answered the dispatcher's identity.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import fcntl
import json
import math
import os
import shlex
import shutil
import signal
import subprocess
import time
import typing
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import pytest
from _gate_fixtures import RecordingEvents, is_tag_listing, is_tag_push, without_push_ssh_config
from _task_verify_fixtures import task_verify_spec
from click.testing import CliRunner
from df_pytest_isolation import read_leaked_pid
from shared.proc_group import (
    pid_running,
    process_group_members,
    process_group_terminated,
    read_stat_fields,
)

from orchestrator.deployed_sha import DeployedSha
from orchestrator.event_store import EventType
from orchestrator.remote_gate import (
    GATE_ROOT_MARKER,
    REAP_STAMP,
    EnsureReport,
    GateIdentity,
    GateIdentityPair,
    GateReplyError,
    ReapStamp,
    ReapStampUnreadable,
    classify_remote_exit,
    ensure_script_text,
    local_gate_identity,
    off_wire_field,
    parse_ensure_report,
    parse_gate_identity,
    parse_reap_stamp,
    reap_script_text,
    reap_stamp_script_text,
    wire_classes,
    wire_fields,
    wire_fingerprint,
)
from orchestrator.verify import VerifyResult
from orchestrator.verify_runner import (
    GIT_PUSH_SSH_CONFIG,
    REMOTE_TOOL_PATH_PRELUDE,
    DriftDetector,
    DriftVerdict,
    HostAllocator,
    MergeVerifySpec,
    RemoteRunner,
    RunnerUnavailable,
    UnscopedTypecheckSpec,
    VerifyRunnerPool,
    result_to_json,
)

pytestmark = pytest.mark.medium

FAKE_FINGERPRINT = 'a' * 64

# ---------------------------------------------------------------------------
# wire_fingerprint
# ---------------------------------------------------------------------------


def test_wire_fingerprint_is_pinned_for_todays_wire_classes():
    """A changed vector means a wire shape changed: re-pin it deliberately.

    The Rule B mock-shape registry
    (``fused-memory/scripts/check_bare_magicmock_config.py::_DATACLASS_SHAPES``)
    derives ``VerifyResult``'s fields from the same class definition, so a field
    change re-pins only this vector.
    """
    assert wire_fingerprint(wire_classes()) == (
        '92992a22c0a6312680e8ccb5eb97a1109d105b7be6f89f6a94bcce18180fb1ee'
    )


def _one_class(name: str, *fields_: tuple[str, object] | tuple[str, object, object]) -> type:
    return dataclasses.make_dataclass(name, list(fields_))


def test_adding_a_field_changes_the_fingerprint():
    before = _one_class('Verdict', ('passed', bool), ('summary', str))
    after = _one_class('Verdict', ('passed', bool), ('summary', str), ('leg', str))
    assert wire_fingerprint([before]) != wire_fingerprint([after])


def test_changing_a_field_type_changes_the_fingerprint():
    before = _one_class('Verdict', ('passed', bool))
    after = _one_class('Verdict', ('passed', 'int'))
    assert wire_fingerprint([before]) != wire_fingerprint([after])


def test_string_and_evaluated_annotations_fingerprint_alike():
    """``from __future__ import annotations`` modules and plain ones agree."""
    evaluated = _one_class('Leg', ('module', str | None), ('ids', tuple[str, ...]))
    stringly = _one_class('Leg', ('module', 'str | None'), ('ids', 'tuple[str, ...]'))
    assert wire_fingerprint([evaluated]) == wire_fingerprint([stringly])


def test_defaults_do_not_enter_the_fingerprint():
    """A default_factory's repr carries an address; it must not reach the hash."""
    with_default = dataclasses.make_dataclass(
        'Spec', [('env', dict, field(default_factory=lambda: {}))],
    )
    bare = _one_class('Spec', ('env', dict))
    assert wire_fingerprint([with_default]) == wire_fingerprint([bare])


def test_class_order_does_not_matter():
    a, b = _one_class('A', ('x', int)), _one_class('B', ('y', str))
    assert wire_fingerprint([a, b]) == wire_fingerprint([b, a])


def test_an_off_wire_field_leaves_the_fingerprint_and_the_wire_fields():
    on_wire = _one_class('Verdict', ('passed', bool))
    with_off_wire = _one_class(
        'Verdict', ('passed', bool), ('record', 'object | None', off_wire_field(default=None)),
    )

    assert wire_fingerprint([with_off_wire]) == wire_fingerprint([on_wire])
    assert [f.name for f in wire_fields(with_off_wire)] == ['passed']


def test_local_gate_identity_pairs_the_sha_with_this_process_fingerprint():
    identity = local_gate_identity('1' * 40)
    assert identity == GateIdentity('1' * 40, wire_fingerprint(wire_classes()))


def _component_types(tp: object) -> list[object]:
    """*tp*'s origin and arguments, with a Callable's parameter list flattened."""
    origin = typing.get_origin(tp)
    args = [a for arg in typing.get_args(tp) for a in (arg if isinstance(arg, list) else [arg])]
    return args if origin is None else [origin, *args]


def _nested_dataclasses(cls: type) -> dict[str, frozenset[type]]:
    hints = typing.get_type_hints(cls)
    nested: dict[str, frozenset[type]] = {}
    for f in wire_fields(cls):
        found: set[type] = set()
        stack: list[object] = [hints[f.name]]
        while stack:
            tp = stack.pop()
            if isinstance(tp, type) and dataclasses.is_dataclass(tp):
                found.add(tp)
            else:
                stack.extend(_component_types(tp))
        if found:
            nested[f.name] = frozenset(found)
    return nested


def test_nested_dataclass_walk_sees_through_optional_tuple_and_mapping():
    inner = _one_class('Inner', ('x', int))
    outer = _one_class(
        'Outer',
        ('maybe', inner | None),
        ('many', tuple[inner, ...]),
        ('by_id', Mapping[str, inner]),
        ('plain', str),
    )
    assert _nested_dataclasses(outer) == {'maybe': {inner}, 'many': {inner}, 'by_id': {inner}}


_T = typing.TypeVar('_T')


@dataclass
class _Box(typing.Generic[_T]):
    x: _T


def test_nested_dataclass_walk_sees_a_generic_dataclass_and_a_callable_parameter():
    inner = _one_class('Inner', ('x', int))
    outer = _one_class(
        'Outer',
        ('parameterised', _Box[int]),
        ('hook', Callable[[inner], None]),
    )
    assert _nested_dataclasses(outer) == {'parameterised': {_Box}, 'hook': {inner}}


def test_nested_dataclass_walk_skips_a_dataclass_behind_an_off_wire_field():
    unlisted = _one_class('Unlisted', ('x', int))
    outer = _one_class(
        'Outer', ('plain', str), ('record', unlisted | None, off_wire_field(default=None)),
    )
    assert _nested_dataclasses(outer) == {}


def test_every_dataclass_nested_in_a_wire_class_is_a_wire_class():
    """A nested shape outside wire_classes() could change without moving the fingerprint."""
    wire = set(wire_classes())
    unlisted = sorted(
        f'{cls.__qualname__}.{name} -> {nested.__module__}.{nested.__qualname__}'
        for cls in wire
        for name, found in _nested_dataclasses(cls).items()
        for nested in found - wire
    )
    assert unlisted == [], (
        'a dataclass nested in a wire class\'s fields is wire shape the fingerprint '
        'does not hash: add it to '
        'orchestrator/src/orchestrator/remote_gate.py::wire_classes and re-pin '
        'test_wire_fingerprint_is_pinned_for_todays_wire_classes'
    )


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------

_IDENTITY = {'code_sha': '2' * 40, 'wire_fingerprint': FAKE_FINGERPRINT}


def test_parse_gate_identity_reads_one_identity_object():
    assert parse_gate_identity(json.dumps(_IDENTITY) + '\n') == GateIdentity('2' * 40, FAKE_FINGERPRINT)


@pytest.mark.parametrize('stdout', [
    '',
    'not json',
    json.dumps(_IDENTITY) + '\n' + json.dumps(_IDENTITY),
    json.dumps({**_IDENTITY, 'extra': 1}),
    json.dumps({'code_sha': '2' * 40}),
    json.dumps({**_IDENTITY, 'code_sha': 'HEAD'}),
    json.dumps({**_IDENTITY, 'wire_fingerprint': 'abc'}),
    json.dumps([_IDENTITY]),
])
def test_parse_gate_identity_rejects_anything_else(stdout: str):
    with pytest.raises(GateReplyError):
        parse_gate_identity(stdout)


def test_parse_ensure_report_reads_built_and_identity():
    stdout = json.dumps({'built': True, 'identity': _IDENTITY})
    assert parse_ensure_report(stdout) == EnsureReport(True, GateIdentity('2' * 40, FAKE_FINGERPRINT))


@pytest.mark.parametrize('reply', [
    {'built': 'yes', 'identity': _IDENTITY},
    {'identity': _IDENTITY},
    {'built': False, 'identity': {'code_sha': '2' * 40}},
])
def test_parse_ensure_report_rejects_a_malformed_reply(reply: dict):
    with pytest.raises(GateReplyError):
        parse_ensure_report(json.dumps(reply))


def test_identity_pair_matches_only_when_both_values_agree():
    local = GateIdentity('3' * 40, FAKE_FINGERPRINT)
    assert GateIdentityPair(local, local).matches
    assert not GateIdentityPair(local, GateIdentity('4' * 40, FAKE_FINGERPRINT)).matches
    assert not GateIdentityPair(local, GateIdentity('3' * 40, 'b' * 64)).matches
    assert GateIdentityPair(local, local).to_wire() == {
        'local': local.to_wire(), 'remote': local.to_wire(),
    }


# ---------------------------------------------------------------------------
# classify_remote_exit (design D5 + the 2026-10-20 Q1 ruling)
# ---------------------------------------------------------------------------

_PUSH_REFUSED_CONNECTION = (
    'ssh: connect to host leo-laptop port 22: Connection refused\r\n'
    'fatal: Could not read from remote repository.\n'
)


@pytest.mark.parametrize(('rc', 'stderr', 'channel', 'kind'), [
    (255, '', 'ssh', 'transport'),
    (None, '', 'ssh', 'transport'),
    (1, '', 'ssh', 'gate'),
    (2, "Error: No such command 'gate-identity'.", 'ssh', 'gate'),
    (127, 'orchestrator: command not found', 'ssh', 'gate'),
    (70, 'ensure-gate: rebuilt gate failed its handshake', 'ssh', 'gate'),
    # A remote command's own output cannot pass for the ssh client's.
    (1, 'ssh: connect to host qdrant port 6333: Connection refused', 'ssh', 'gate'),
    (255, '', 'git_push', 'transport'),
    (None, '', 'git_push', 'transport'),
    (128, _PUSH_REFUSED_CONNECTION, 'git_push', 'transport'),
    (128, 'ssh: connect to host leo-laptop port 22: Connection timed out', 'git_push', 'transport'),
    (128, 'ssh: Could not resolve hostname leo-laptop: Name or service not known', 'git_push', 'transport'),
    (128, 'kex_exchange_identification: read: Connection reset by peer', 'git_push', 'transport'),
    (128, 'Connection timed out during banner exchange', 'git_push', 'transport'),
    (128, 'Connection closed by 192.168.1.20 port 22', 'git_push', 'transport'),
    # The connection lost mid-push: the laptop went to sleep.
    (128, 'Connection to leo-laptop closed by remote host.\nfatal: the remote end hung up', 'git_push', 'transport'),
    (128, 'Timeout, server leo-laptop not responding.\nfatal: the remote end hung up', 'git_push', 'transport'),
    (128, 'client_loop: send disconnect: Broken pipe\nfatal: sha1 file write error', 'git_push', 'transport'),
    (1, 'remote: Connection to db closed by remote host.\n ! [remote rejected] x', 'git_push', 'gate'),
    (1, 'Connection to leo-laptop closed by remote host.', 'ssh', 'gate'),
    (1, ' ! [remote rejected] abc -> refs/gate/abc (deny updating a hidden ref)', 'git_push', 'gate'),
    (128, "fatal: '/home/leo/src/dark-factory' does not appear to be a git repository", 'git_push', 'gate'),
    (1, ' ! [remote rejected] main -> main (Working directory has unstaged changes)', 'git_push', 'gate'),
    (128, 'remote: error: refusing to update checked out branch', 'git_push', 'gate'),
    (128, 'error: an upstream test said: Connection refused', 'git_push', 'gate'),
])
def test_classify_remote_exit(rc, stderr, channel, kind):
    assert classify_remote_exit(rc, stderr, channel=channel) == kind


def test_classify_remote_exit_refuses_a_success():
    with pytest.raises(ValueError):
        classify_remote_exit(0)


# ---------------------------------------------------------------------------
# gate-identity CLI
# ---------------------------------------------------------------------------


def test_gate_identity_cli_prints_head_and_fingerprint():
    from orchestrator.cli import main
    from orchestrator.deployed_sha import checkout_head, resolve_code_checkout

    result = CliRunner().invoke(main, ['gate-identity'])

    assert result.exit_code == 0, result.output
    checkout = resolve_code_checkout()
    assert checkout is not None
    assert parse_gate_identity(result.output) == local_gate_identity(checkout_head(checkout))


def test_gate_identity_cli_fails_without_a_checkout(monkeypatch):
    from orchestrator.cli import main

    monkeypatch.setattr('orchestrator.deployed_sha.resolve_code_checkout', lambda: None)
    result = CliRunner().invoke(main, ['gate-identity'])
    assert result.exit_code == 1


# ---------------------------------------------------------------------------
# ensure-gate.sh against a real repository
# ---------------------------------------------------------------------------

# Fake `uv sync`: "builds" a gate binary that answers gate-identity with its own
# checkout's HEAD.  $FAKE_UV_LOG counts builds; $FAKE_UV_BROKEN builds a binary
# that fails; $FAKE_UV_EXIT fails the sync itself with that status;
# $FAKE_UV_SLEEP widens the race window.
_FAKE_UV = r'''#!/usr/bin/env bash
set -eu
echo "uv $*" >> "$FAKE_UV_LOG"
[[ -z ${FAKE_UV_EXIT:-} ]] || exit "$FAKE_UV_EXIT"
sleep "${FAKE_UV_SLEEP:-0}"
mkdir -p .venv/bin
if [[ -n ${FAKE_UV_BROKEN:-} ]]; then
	printf '#!/usr/bin/env bash\necho broken >&2\nexit 1\n' > .venv/bin/orchestrator
else
	cat > .venv/bin/orchestrator <<'BIN'
#!/usr/bin/env bash
[[ $1 == gate-identity ]] || exit 2
sha=$(git -C "$(dirname "$0")/../.." rev-parse HEAD)
printf '{"code_sha": "%s", "wire_fingerprint": "%s"}\n' "$sha" "$(printf 'a%.0s' {1..64})"
BIN
fi
chmod +x .venv/bin/orchestrator
'''

# The ORCH_GATE_BIN-honouring host shim (design D3), minus its logging.
_FAKE_SHIM = '#!/usr/bin/env bash\nexec "${ORCH_GATE_BIN:?}" "$@"\n'


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ['git', '-C', str(repo), *args], capture_output=True, text=True, check=True,
    ).stdout.strip()


@dataclass
class _Remote:
    root: Path
    source: Path
    sha: str
    env: dict[str, str]
    uv_log: Path

    @property
    def gate(self) -> Path:
        return self.root / self.sha

    def builds(self) -> int:
        return len(self.uv_log.read_text().splitlines()) if self.uv_log.exists() else 0

    def popen(self, **extra_env: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            ['bash', '-c', ensure_script_text(), 'ensure-gate'],
            env={**self.env, **extra_env}, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
        )

    def ensure(self, **extra_env: str) -> subprocess.CompletedProcess[str]:
        proc = self.popen(**extra_env)
        stdout, stderr = proc.communicate(timeout=60)
        return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)

    def break_gate_binary(self) -> None:
        (self.gate / '.venv/bin/orchestrator').write_text('#!/usr/bin/env bash\nexit 1\n')

    def trash(self) -> list[Path]:
        return sorted(self.root.glob('.trash-*'))


@pytest.fixture
def remote(tmp_path: Path) -> _Remote:
    source = tmp_path / 'source'
    source.mkdir()
    _git(source, 'init', '-q')
    (source / 'README').write_text('df\n')
    _git(source, 'add', '-A')
    _git(source, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'one')
    sha = _git(source, 'rev-parse', 'HEAD')
    _git(source, 'update-ref', f'refs/gate/{sha}', sha)
    fakebin = tmp_path / 'bin'
    fakebin.mkdir()
    for name, text in (('uv', _FAKE_UV), ('orchestrator', _FAKE_SHIM)):
        (fakebin / name).write_text(text)
        (fakebin / name).chmod(0o755)
    uv_log = tmp_path / 'uv.log'
    env = {
        'PATH': f'{fakebin}:{os.environ["PATH"]}',
        'HOME': str(tmp_path),
        'GATE_ROOT': str(tmp_path / 'gates'),
        'SHA': sha,
        'SOURCE': str(source),
        'FAKE_UV_LOG': str(uv_log),
    }
    return _Remote(root=tmp_path / 'gates', source=source, sha=sha, env=env, uv_log=uv_log)


def test_ensure_script_text_is_the_packaged_script():
    packaged = Path(__file__).parents[1] / 'src/orchestrator/remote_gate/ensure-gate.sh'
    assert ensure_script_text() == packaged.read_text()


def test_first_ensure_builds_a_ready_gate_and_reports_its_identity(remote: _Remote):
    result = remote.ensure()

    assert result.returncode == 0, result.stderr
    assert parse_ensure_report(result.stdout) == EnsureReport(
        built=True, identity=GateIdentity(remote.sha, FAKE_FINGERPRINT),
    )
    assert (remote.gate / '.ready').exists()
    assert (remote.root / GATE_ROOT_MARKER).exists()
    assert _git(remote.gate, 'rev-parse', 'HEAD') == remote.sha
    assert remote.builds() == 1
    assert 'uv sync --all-packages --frozen' in remote.uv_log.read_text()
    assert _git(remote.source, 'for-each-ref', 'refs/gate') == ''


def test_a_ready_gate_is_reused_not_rebuilt(remote: _Remote):
    assert remote.ensure().returncode == 0
    result = remote.ensure()

    assert result.returncode == 0, result.stderr
    assert parse_ensure_report(result.stdout).built is False
    assert remote.builds() == 1


def test_a_gate_that_fails_its_first_handshake_is_never_marked_ready(remote: _Remote):
    result = remote.ensure(FAKE_UV_BROKEN='1')

    assert result.returncode not in (0, 255)
    assert result.stdout == ''
    assert 'failed its handshake' in result.stderr
    assert remote.gate.exists()
    assert not (remote.gate / '.ready').exists()


def test_a_gate_answering_another_commit_is_reported_but_never_marked_ready(remote: _Remote):
    """A shim that ignores ORCH_GATE_BIN answers for its own tree: no proof, no .ready."""
    other = '0' * 40
    (Path(remote.env['PATH'].split(':')[0]) / 'orchestrator').write_text(
        '#!/usr/bin/env bash\n'
        f'printf \'{{"code_sha": "{other}", "wire_fingerprint": "{FAKE_FINGERPRINT}"}}\\n\'\n',
    )

    result = remote.ensure()

    assert result.returncode == 0, result.stderr
    assert parse_ensure_report(result.stdout) == EnsureReport(
        built=True, identity=GateIdentity(other, FAKE_FINGERPRINT),
    )
    assert not (remote.gate / '.ready').exists()
    assert remote.ensure().returncode == 0
    assert remote.builds() == 2, 'an unproven dir is rebuilt, never reused'


def test_a_non_ready_dir_is_trashed_and_rebuilt(remote: _Remote):
    remote.gate.mkdir(parents=True)
    (remote.gate / 'half-built').write_text('x')

    result = remote.ensure()

    assert result.returncode == 0, result.stderr
    assert parse_ensure_report(result.stdout).built is True
    assert not (remote.gate / 'half-built').exists()
    assert remote.trash() == []
    assert (remote.gate / '.ready').exists()


def test_a_build_that_keeps_failing_leaves_no_checkout_behind(remote: _Remote):
    """Each failed build is trashed by the next ensure, and the trash is deleted at once.

    A reprobe re-runs ensure every couple of minutes; keeping each failed
    checkout until the reaper's one-day rule would fill the remote disk.
    """
    for _ in range(3):
        assert remote.ensure(FAKE_UV_BROKEN='1').returncode not in (0, 255)

    assert remote.trash() == []
    assert sorted(p.name for p in remote.root.iterdir() if not p.name.startswith('.')) == [
        remote.sha,
    ]


def test_a_ready_gate_that_fails_its_handshake_is_rebuilt_once(remote: _Remote):
    assert remote.ensure().returncode == 0
    remote.break_gate_binary()

    result = remote.ensure()

    assert result.returncode == 0, result.stderr
    assert parse_ensure_report(result.stdout).built is True
    assert remote.builds() == 2
    assert remote.trash() == []


def test_a_ready_gate_that_fails_again_after_its_rebuild_exits_non_zero(remote: _Remote):
    assert remote.ensure().returncode == 0
    remote.break_gate_binary()

    result = remote.ensure(FAKE_UV_BROKEN='1')

    assert result.returncode not in (0, 255)
    assert 'rebuilt gate' in result.stderr
    assert not (remote.gate / '.ready').exists()
    assert remote.builds() == 2


def test_concurrent_ensures_of_one_sha_build_it_once(remote: _Remote):
    procs = [remote.popen(FAKE_UV_SLEEP='1') for _ in range(2)]
    outputs = [proc.communicate(timeout=60) for proc in procs]

    assert [proc.returncode for proc in procs] == [0, 0], [err for _, err in outputs]
    assert sorted(parse_ensure_report(out).built for out, _ in outputs) == [False, True]
    assert remote.builds() == 1


def test_every_ensure_refreshes_the_gate_dir_mtime(remote: _Remote):
    assert remote.ensure().returncode == 0
    old = time.time() - 30 * 86400
    os.utime(remote.gate, (old, old))

    assert remote.ensure().returncode == 0
    assert remote.gate.stat().st_mtime > old + 29 * 86400


def test_the_build_lock_file_is_left_in_place(remote: _Remote):
    assert remote.ensure().returncode == 0
    assert (remote.root / f'.build-{remote.sha}.lock').is_file()


@pytest.mark.parametrize(('failure_env', 'status'), [
    pytest.param({'FAKE_UV_BROKEN': '1'}, 70, id='handshake-die'),
    pytest.param({'FAKE_UV_EXIT': '1'}, 1, id='build-set-e-abort'),
])
def test_a_failed_ensure_unlinks_its_build_lock(
    remote: _Remote, failure_env: dict[str, str], status: int,
):
    result = remote.ensure(**failure_env)

    assert result.returncode == status, result.stderr
    assert remote.gate.exists(), 'the clone runs only under the lock, so this run held it'
    assert not (remote.root / f'.build-{remote.sha}.lock').exists()


def _path_with_fake_flock(bindir: Path, script: str, path: str) -> str:
    """*path* behind a *bindir* holding a ``flock`` that runs *script*."""
    bindir.mkdir()
    (bindir / 'flock').write_text(script)
    (bindir / 'flock').chmod(0o755)
    return f'{bindir}:{path}'


def test_an_ensure_that_times_out_on_the_build_lock_leaves_it_in_place(
    remote: _Remote, tmp_path: Path,
):
    """Only the run holding the lock unlinks it, never one that failed to take it."""
    path = _path_with_fake_flock(tmp_path / 'flockbin', '#!/usr/bin/env bash\nexit 1\n', remote.env['PATH'])
    remote.root.mkdir(parents=True)
    lock_path = remote.root / f'.build-{remote.sha}.lock'
    with lock_path.open('w') as held:
        fcntl.flock(held, fcntl.LOCK_EX)

        result = remote.ensure(PATH=path)

        assert result.returncode == 75, result.stderr
        assert lock_path.exists()
        assert os.fstat(held.fileno()).st_ino == lock_path.stat().st_ino


def _a_child_flock_waits_on(parent: int, handle: typing.IO[str]) -> bool:
    """Whether a child of *parent* is blocked in flock on the file *handle* has open.

    A waiter row reads ``<id>: -> FLOCK <mode> <access> <pid> <maj:min:inode> ...``.
    Its device is the superblock's, which can differ from st_dev, so only the
    inode is matched; the parent keeps another process's waiter from matching.
    """
    inode = f':{os.fstat(handle.fileno()).st_ino}'
    for line in Path('/proc/locks').read_text().splitlines():
        match line.split():
            case [_, '->', 'FLOCK', _, _, pid, file_id, *_] if file_id.endswith(inode):
                waiter = read_stat_fields(Path('/proc', pid), skip_malformed=True)
                if waiter is not None and waiter.ppid == parent:
                    return True
    return False


_ENSURE_EXIT_CEILING_SECS = 60


def test_an_ensure_whose_lock_file_is_replaced_while_it_waits_locks_the_new_file(remote: _Remote):
    """A holder may unlink the lock: winning a file no longer at the lock path is no lock."""
    remote.root.mkdir(parents=True)
    lock = remote.root / f'.build-{remote.sha}.lock'
    handles = [lock.open('w')]
    fcntl.flock(handles[0], fcntl.LOCK_EX)
    proc = remote.popen()
    try:
        first = handles[0]
        assert _holds_within(lambda: _a_child_flock_waits_on(proc.pid, first), 30)

        lock.unlink()
        second = lock.open('w')
        handles.append(second)
        fcntl.flock(second, fcntl.LOCK_EX)
        first.close()

        assert _holds_within(lambda: _a_child_flock_waits_on(proc.pid, second), 10)
        assert remote.builds() == 0

        second.close()
        _, stderr = proc.communicate(timeout=_ENSURE_EXIT_CEILING_SECS)
        assert proc.returncode == 0, stderr
        assert remote.builds() == 1
    finally:
        for handle in handles:
            handle.close()
        proc.kill()
        proc.communicate(timeout=_ENSURE_EXIT_CEILING_SECS)


def test_ensure_never_exits_with_the_ssh_transport_status(remote: _Remote):
    """rc 255 means 'the ssh client failed'; a gate failure must not look like one.

    A tool that itself exits 255 (here ``uv sync``) aborts the script under
    ``set -e`` with that status, so only the EXIT trap stands between it and
    the ssh client's own failure code.
    """
    (Path(remote.env['PATH'].split(':')[0]) / 'uv').write_text('#!/usr/bin/env bash\nexit 255\n')
    result = remote.ensure()
    assert result.returncode == 70, result.stderr


@pytest.mark.parametrize(('name', 'value'), [
    ('SHA', 'main'),
    ('GATE_ROOT', 'relative/gates'),
    ('SOURCE', ''),
])
def test_ensure_rejects_a_malformed_contract(remote: _Remote, name: str, value: str):
    result = remote.ensure(**{name: value})
    assert result.returncode == 64
    assert not remote.root.exists() or not remote.gate.exists()


# ---------------------------------------------------------------------------
# RemoteRunner end to end: real git, the real ensure script, "ssh" run locally
# (acceptance 1 of task 6565: the gate is the injected deployed sha, never
# the code checkout's HEAD)
# ---------------------------------------------------------------------------

_VERDICT = VerifyResult(
    passed=True, test_output='ok', lint_output='', type_output='', summary='gate verified',
)


def _gate_uv(fingerprint: str, verdict_json: str) -> str:
    """A fake ``uv sync`` building a gate binary that answers like a real one.

    ``gate-identity`` prints its own checkout's HEAD with *fingerprint*;
    ``verify-merge`` logs that HEAD and its arguments to ``$GATE_VERIFY_LOG``
    and prints *verdict_json*.
    """
    return (
        '#!/usr/bin/env bash\nset -eu\nmkdir -p .venv/bin\n'
        "cat > .venv/bin/orchestrator <<'BIN'\n"
        '#!/usr/bin/env bash\n'
        'here=$(git -C "$(dirname "$0")/../.." rev-parse HEAD)\n'
        'case $1 in\n'
        'gate-identity) printf \'{"code_sha": "%s", "wire_fingerprint": "%s"}\\n\' '
        f'"$here" {fingerprint} ;;\n'
        'verify-merge) echo "$here $*" >> "$GATE_VERIFY_LOG"; '
        f'printf "%s\\n" {shlex.quote(verdict_json)} ;;\n'
        '*) exit 2 ;;\n'
        'esac\n'
        'BIN\n'
        'chmod +x .venv/bin/orchestrator\n'
    )


class _LocalHost:
    """A RemoteRunner ``run`` for a host that is this machine.

    ``ssh <opts> gate-host <cmd>`` runs ``bash -c <cmd>`` as a non-login ssh
    shell would: a bare system PATH (*sysbin* standing in for /usr/local/bin)
    and HOME, nothing else.  ``git push gate-host:<path> ...`` pushes to
    ``<path>``.  Everything else runs as given.
    """

    def __init__(self, *, sysbin: Path, home: Path, verify_log: Path) -> None:
        self.ssh_env = {
            'PATH': f'{sysbin}:/usr/bin:/bin', 'HOME': str(home),
            'GATE_VERIFY_LOG': str(verify_log),
        }
        self.calls: list[list[str]] = []

    async def run(self, argv: list[str], *, cwd: str | Path | None = None) -> tuple[int, str, str]:
        self.calls.append(list(argv))
        env = None
        cmd = without_push_ssh_config(argv)
        if argv[0] == 'ssh':
            cmd, env = ['bash', '-c', argv[-1]], self.ssh_env
        elif cmd[:2] == ['git', 'push'] and cmd[2].startswith('gate-host:'):
            cmd[2] = cmd[2].removeprefix('gate-host:')
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=cwd, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        out, err = await proc.communicate()
        return proc.returncode or 0, out.decode().strip(), err.decode().strip()


@dataclass
class _GateScene:
    dispatcher: Path
    deployed: str
    head: str
    source: Path
    project: Path
    gates: Path
    verify_log: Path
    host: _LocalHost

    def runner(self) -> RemoteRunner:
        return RemoteRunner(
            'laptop', 'gate-host', str(self.project), str(self.dispatcher),
            df_remote_checkout=str(self.source),
            gate_checkouts_path=str(self.gates),
            deployed_sha=DeployedSha(self.deployed, indeterminate=False, dirty_wire_path=False),
            code_checkout=str(self.dispatcher),
            run=self.host.run,
            id_factory=iter(('rid-1', 'rid-2')).__next__,
        )


def _commit(repo: Path, name: str) -> str:
    (repo / name).write_text(name)
    _git(repo, 'add', '-A')
    _git(repo, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', name)
    return _git(repo, 'rev-parse', 'HEAD')


@pytest.fixture
def gate_scene(tmp_path: Path) -> _GateScene:
    dispatcher = tmp_path / 'dispatcher'
    dispatcher.mkdir()
    _git(dispatcher, 'init', '-q')
    deployed = _commit(dispatcher, 'deployed')
    head = _commit(dispatcher, 'landed-after-start')
    source = tmp_path / 'laptop-df'
    source.mkdir()
    _git(source, 'init', '-q')
    project = tmp_path / 'project.git'
    _git(tmp_path, 'init', '-q', '--bare', str(project))
    sysbin, home = tmp_path / 'sysbin', tmp_path / 'home'
    (home / '.local/bin').mkdir(parents=True)
    sysbin.mkdir()
    uv = home / '.local/bin/uv'
    uv.write_text(_gate_uv(wire_fingerprint(wire_classes()), result_to_json(_VERDICT)))
    shim = sysbin / 'orchestrator'
    shim.write_text(_FAKE_SHIM)
    for tool in (uv, shim):
        tool.chmod(0o755)
    verify_log = tmp_path / 'gate-verify.log'
    return _GateScene(
        dispatcher=dispatcher, deployed=deployed, head=head, source=source,
        project=project, gates=tmp_path / 'gates', verify_log=verify_log,
        host=_LocalHost(sysbin=sysbin, home=home, verify_log=verify_log),
    )


def _spec() -> MergeVerifySpec:
    return MergeVerifySpec(
        verify_commands=(),
        unscoped_typecheck=UnscopedTypecheckSpec(commands=()),
        task_files=None,
        verify_env={},
        cold_timeout_secs=60.0,
    )


@pytest.mark.asyncio
async def test_a_dispatch_verifies_in_the_deployed_shas_gate_not_the_checkout_head(
    gate_scene: _GateScene,
):
    """The checkout moved on after the process started; the gate did not.

    Runs the real publish push, the real ensure-gate.sh (uv found on the
    non-login shell's PATH only through REMOTE_TOOL_PATH_PRELUDE) and the
    verify through the host shim with ORCH_GATE_BIN.
    """
    scene = gate_scene
    store = RecordingEvents()

    result = await scene.runner().run_merge_verify(
        scene.head, _spec(), event_store=store, task_id='t-6565',
    )

    assert result == _VERDICT
    gate = scene.gates / scene.deployed
    assert _git(gate, 'rev-parse', 'HEAD') == scene.deployed
    assert (gate / '.ready').exists()
    assert not (scene.gates / scene.head).exists()
    [ran] = scene.verify_log.read_text().splitlines()
    assert ran.startswith(f'{scene.deployed} verify-merge --sha {scene.head} ')
    assert _git(scene.source, 'for-each-ref', 'refs/gate') == ''
    assert _git(scene.project, 'for-each-ref', 'refs/merge-verify') == ''
    assert store.of(EventType.runner_stale) == [
        {'runner': 'laptop', 'local_head': scene.deployed, 'remote_head': None},
    ]
    assert store.of(EventType.runner_synced) == [{
        'runner': 'laptop', 'kind': 'gate_checkout',
        'from_head': None, 'to_head': scene.deployed, 'forced': False,
    }]


@pytest.mark.asyncio
async def test_a_second_dispatch_reuses_the_gate_silently(gate_scene: _GateScene):
    runner = gate_scene.runner()
    await runner.run_merge_verify(gate_scene.head, _spec())
    store = RecordingEvents()

    assert await runner.run_merge_verify(gate_scene.head, _spec(), event_store=store) == _VERDICT

    assert store.events == []
    assert len(gate_scene.verify_log.read_text().splitlines()) == 2


# ---------------------------------------------------------------------------
# RemoteRunner gate failures, scripted transport (design D3/D5)
# ---------------------------------------------------------------------------

_SHA = 'e' * 40
_GATE_BIN = f'/gates/{_SHA}/.venv/bin/orchestrator'


_Reply = tuple[int, str, str] | BaseException | Callable[[], Awaitable[tuple[int, str, str]]]


class _Scripted:
    """Answers each RemoteRunner command by its role and records it."""

    def __init__(self, **replies: _Reply) -> None:
        identity = local_gate_identity(_SHA).to_wire()
        self.replies: dict[str, _Reply] = {
            'publish': (0, '', ''),
            'ensure': (0, json.dumps({'built': False, 'identity': identity}), ''),
            'tag_list': (0, '', ''),
            'tag_push': (0, '', ''),
            'verify_push': (0, '', ''),
            'delete': (0, '', ''),
            'verify': (0, result_to_json(_VERDICT), ''),
            'cancel': (0, '', ''),
            'probe': (1, '', ''),
            'reap': (0, '{"gate_root": true, "age_secs": 0}', ''),
            'other': (0, '', ''),
            **replies,
        }
        self.calls: list[tuple[str, list[str], object]] = []

    @staticmethod
    def role(argv: list[str]) -> str:
        plain = without_push_ssh_config(argv)
        if is_tag_listing(argv):
            return 'tag_list'
        if is_tag_push(argv):
            return 'tag_push'
        if plain[:2] == ['git', 'push']:
            if '--delete' in plain:
                return 'delete'
            return 'publish' if ':refs/gate/' in plain[3] else 'verify_push'
        if argv[0] == 'ssh':
            if argv[-1].endswith(' ensure-gate'):
                return 'ensure'
            if ' reap-gates ' in argv[-1]:
                return 'reap'
            if 'pgrep' in argv[-1]:
                return 'probe'
            return 'cancel' if 'cancel-verify' in argv[-1] else 'verify'
        return 'other'

    def roles(self) -> list[str]:
        return [role for role, _, _ in self.calls]

    async def run(self, argv: list[str], *, cwd: object = None) -> tuple[int, str, str]:
        role = self.role(argv)
        self.calls.append((role, list(argv), cwd))
        reply = self.replies[role]
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            return await reply()
        return reply


def _scripted_runner(transport: _Scripted, **overrides: Any) -> RemoteRunner:
    kwargs: dict[str, Any] = {
        'df_remote_checkout': '/laptop/dark-factory',
        'gate_checkouts_path': '/gates',
        'deployed_sha': DeployedSha(_SHA, indeterminate=False, dirty_wire_path=False),
        'code_checkout': '/dispatcher/checkout',
        'run': transport.run,
        'id_factory': lambda: 'rid',
        **overrides,
    }
    return RemoteRunner('laptop', 'leo-laptop', 'leo-laptop', '/project', **kwargs)


async def _unavailable(transport: _Scripted) -> RunnerUnavailable:
    with pytest.raises(RunnerUnavailable) as excinfo:
        await _scripted_runner(transport).run_merge_verify('mergesha', _spec())
    return excinfo.value


@pytest.mark.asyncio
async def test_publish_pushes_the_deployed_sha_by_url_from_the_code_checkout():
    transport = _Scripted()

    await _scripted_runner(transport).run_merge_verify('mergesha', _spec())

    assert transport.roles() == ['publish', 'ensure', 'tag_list', 'verify_push', 'verify', 'delete']
    _, publish, cwd = transport.calls[0]
    assert publish == [
        'git', *GIT_PUSH_SSH_CONFIG, 'push',
        'leo-laptop:/laptop/dark-factory', f'{_SHA}:refs/gate/{_SHA}',
    ]
    assert cwd == '/dispatcher/checkout'
    _, verify_push, _ = transport.calls[3]
    assert verify_push[:1 + len(GIT_PUSH_SSH_CONFIG)] == ['git', *GIT_PUSH_SSH_CONFIG]
    ensure = transport.calls[1][1][-1]
    assert ensure.startswith(f'{REMOTE_TOOL_PATH_PRELUDE} env GATE_ROOT=/gates SHA={_SHA} ')
    assert 'SOURCE=/laptop/dark-factory bash -c ' in ensure
    assert gate_argv_for(transport.calls[4][1][-1])[:3] == ['verify-merge', '--sha', 'mergesha']


@pytest.mark.asyncio
async def test_the_tag_mirror_pushes_to_the_project_remote_on_the_bounded_transport():
    transport = _Scripted(tag_list=(0, f'{"a" * 40} refs/tags/v1', ''))

    await _scripted_runner(transport).run_merge_verify('mergesha', _spec())

    assert transport.roles() == [
        'publish', 'ensure', 'tag_list', 'tag_push', 'verify_push', 'verify', 'delete',
    ]
    _, tag_push, cwd = transport.calls[3]
    assert tag_push == ['git', *GIT_PUSH_SSH_CONFIG, 'push', 'leo-laptop', 'refs/tags/*:refs/tags/*']
    assert cwd == '/project'


def gate_argv_for(remote_cmd: str) -> list[str]:
    words = shlex.split(remote_cmd)
    assert words[:3] == ['env', f'ORCH_GATE_BIN={_GATE_BIN}', 'orchestrator'], words
    return words[3:]


@pytest.mark.asyncio
async def test_a_gate_answering_another_commit_is_wire_shape_before_any_verify():
    """An un-updated host shim runs a shared tree that answers with its own HEAD."""
    other = GateIdentity('0' * 40, wire_fingerprint(wire_classes()))
    transport = _Scripted(ensure=(0, json.dumps({'built': False, 'identity': other.to_wire()}), ''))

    exc = await _unavailable(transport)

    assert exc.kind == 'wire_shape'
    assert exc.identity == GateIdentityPair(local=local_gate_identity(_SHA), remote=other)
    assert 'install_laptop_gate_shim.sh' in str(exc)
    assert transport.roles() == ['publish', 'ensure']


@pytest.mark.asyncio
async def test_a_fingerprint_mismatch_is_wire_shape_without_blaming_the_shim():
    other = GateIdentity(_SHA, 'f' * 64)
    transport = _Scripted(ensure=(0, json.dumps({'built': True, 'identity': other.to_wire()}), ''))

    exc = await _unavailable(transport)

    assert exc.kind == 'wire_shape'
    assert exc.identity is not None and exc.identity.remote == other
    assert 'install_laptop_gate_shim.sh' not in str(exc)
    assert transport.roles() == ['publish', 'ensure']


@pytest.mark.asyncio
@pytest.mark.parametrize(('ensure', 'kind', 'shim'), [
    ((255, '', 'ssh: connect to host leo-laptop port 22: No route to host'), 'transport', False),
    (OSError('no ssh binary'), 'transport', False),
    ((70, '', 'ensure-gate: fresh gate failed its handshake'), 'gate', False),
    ((75, '', 'ensure-gate: build lock not acquired within 300s'), 'gate', False),
    ((2, '', "Error: No such command 'gate-identity'.\nensure-gate: fresh gate failed"), 'gate', True),
    ((0, 'not json', ''), 'gate', False),
    ((0, json.dumps({'built': 'yes'}), ''), 'gate', False),
])
async def test_an_ensure_failure_is_classed_and_spends_no_verify(ensure, kind, shim):
    transport = _Scripted(ensure=ensure)

    exc = await _unavailable(transport)

    assert exc.kind == kind
    assert ('install_laptop_gate_shim.sh' in str(exc)) is shim
    assert transport.roles() == ['publish', 'ensure']


@pytest.mark.asyncio
async def test_an_ensure_that_never_answers_is_gate(monkeypatch):
    monkeypatch.setattr('orchestrator.verify_runner.ENSURE_CLIENT_TIMEOUT_SECS', 0.05)

    async def hang() -> tuple[int, str, str]:
        await asyncio.Event().wait()
        raise AssertionError('unreachable')

    exc = await _unavailable(_Scripted(ensure=hang))

    assert exc.kind == 'gate'
    assert 'exceeded' in str(exc)


def test_pushes_ride_the_batch_mode_bounded_ssh_transport():
    """No push may prompt, or wait out the kernel's SYN retries, against a sleeping laptop."""
    [flag, value] = GIT_PUSH_SSH_CONFIG
    assert flag == '-c'
    key, command = value.split('=', 1)
    assert key == 'core.sshCommand'
    words = shlex.split(command)
    assert words[0] == 'ssh'
    options = {words[i + 1].split('=', 1)[0] for i, w in enumerate(words) if w == '-o'}
    assert options >= {'BatchMode', 'ConnectTimeout', 'ServerAliveInterval', 'ServerAliveCountMax'}
    assert 'BatchMode=yes' in words


@pytest.mark.asyncio
@pytest.mark.parametrize('role', ['publish', 'verify_push'])
async def test_a_push_that_never_returns_is_gate(monkeypatch, role):
    """Past the bound the ssh session is alive, so the host was reached and its receive-pack hung.

    A sleeping or lost host fails well inside the bound on the batch-mode
    ssh options, with an ssh client line ('transport'); see the classify table.
    """
    monkeypatch.setattr('orchestrator.verify_runner.ENSURE_CLIENT_TIMEOUT_SECS', 0.05)

    async def hang() -> tuple[int, str, str]:
        await asyncio.Event().wait()
        raise AssertionError('unreachable')

    transport = _Scripted(**{role: hang})
    exc = await _unavailable(transport)

    assert exc.kind == 'gate'
    assert 'exceeded' in str(exc)
    assert 'verify' not in transport.roles()


@dataclass(frozen=True)
class _HungPushScene:
    runner: RemoteRunner
    sha: str
    ssh_pidfile: Path

    @property
    def git_marker(self) -> str:
        """A string only the publish push's git command line carries."""
        return f'refs/gate/{self.sha}'


def _hung_push_scene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _HungPushScene:
    """A RemoteRunner on the default transport whose publish push hangs in a fake ssh.

    The fake ssh records its own pid atomically and never answers git.
    """
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    _git(checkout, 'init', '-q')
    sha = _commit(checkout, 'deployed')
    fakebin = tmp_path / 'bin'
    fakebin.mkdir()
    pidfile = tmp_path / 'ssh.pid'
    ssh = fakebin / 'ssh'
    ssh.write_text(
        f'#!/usr/bin/env bash\necho $$ > {pidfile}.tmp && mv {pidfile}.tmp {pidfile}\n'
        'exec sleep 120\n'
    )
    ssh.chmod(0o755)
    monkeypatch.setenv('PATH', f'{fakebin}:{os.environ["PATH"]}')
    runner = RemoteRunner(
        'laptop', 'gate-host', 'gate-host', str(checkout),
        df_remote_checkout='/laptop/dark-factory', gate_checkouts_path='/gates',
        deployed_sha=DeployedSha(sha, indeterminate=False, dirty_wire_path=False),
        code_checkout=str(checkout),
    )
    return _HungPushScene(runner=runner, sha=sha, ssh_pidfile=pidfile)


def _child_of_this_process(marker: str) -> int | None:
    """The pid of this process's direct child whose cmdline contains *marker*, if any."""
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        fields = read_stat_fields(entry, skip_malformed=True)
        if fields is None or fields.ppid != os.getpid():
            continue
        with contextlib.suppress(OSError):
            if marker in (entry / 'cmdline').read_bytes().decode('utf-8', 'replace'):
                return int(entry.name)
    return None


def _holds_within(predicate: Callable[[], bool], ceiling: float) -> bool:
    """Poll until *predicate* holds (True) or *ceiling* seconds pass (False).

    Blocking: call it through ``asyncio.to_thread``.  A one-shot read would
    misjudge a SIGKILLed process, which is not yet a zombie at the instant its
    pipes close.
    """
    deadline = time.monotonic() + ceiling
    while not predicate():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


async def _kill_push_group(push: asyncio.Future, git_pid: int | None) -> None:
    """Test cleanup: stop the push and SIGKILL whatever of its group survived."""
    push.cancel()
    if git_pid is not None:
        for member in process_group_members(git_pid):
            if not member.terminated:
                with contextlib.suppress(OSError):
                    os.kill(member.pid, signal.SIGKILL)
    await asyncio.wait({push}, timeout=30)


# Each push test below judges the ssh while the push is still in flight and
# only then awaits it: a surviving group member holds the push's pipes open, so
# awaiting first would hang rather than fail.


@pytest.mark.asyncio
async def test_a_timed_out_push_leaves_no_git_or_ssh_behind(tmp_path: Path, monkeypatch):
    """The bound's expiry is a cancellation of the awaiting task.

    The test delivers it only once the push is hung in ssh, so no wall clock
    races the spawn chain (task 7304).  The 'gate' class of a timed-out push
    is test_a_push_that_never_returns_is_gate's.
    """
    scene = _hung_push_scene(tmp_path, monkeypatch)
    push = asyncio.ensure_future(scene.runner.publish_sha())
    git_pid = None
    try:
        ssh_pid = await asyncio.to_thread(read_leaked_pid, scene.ssh_pidfile, timeout=60.0)
        git_pid = _child_of_this_process(scene.git_marker)
        assert git_pid is not None, 'the push hung in ssh, yet no git push is a child of this process'
        push.cancel()

        assert await asyncio.to_thread(_holds_within, lambda: not pid_running(ssh_pid), 30.0), (
            "the cancelled push's ssh is still running"
        )
        with pytest.raises(asyncio.CancelledError):
            await push
        assert await asyncio.to_thread(
            _holds_within, lambda: process_group_terminated(git_pid), 30.0,
        ), 'a git push process is still running'
    finally:
        await _kill_push_group(push, git_pid)


@pytest.mark.asyncio
async def test_a_push_cancelled_mid_spawn_leaves_no_ssh_behind(tmp_path: Path, monkeypatch):
    """A cancel landing after git's fork but before create_subprocess_exec
    returns must still reach the push's whole group."""
    scene = _hung_push_scene(tmp_path, monkeypatch)
    real_spawn = asyncio.create_subprocess_exec
    spawned: list[asyncio.subprocess.Process] = []

    async def _recording_spawn(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
        spawned.append(await real_spawn(*args, **kwargs))
        return spawned[-1]

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', _recording_spawn)
    push = asyncio.ensure_future(scene.runner.publish_sha())
    git_pid = None
    try:
        deadline = time.monotonic() + 30.0
        while (git_pid := _child_of_this_process(scene.git_marker)) is None:
            if time.monotonic() >= deadline:
                pytest.fail(
                    'the git push never forked within 30.0s; the harness is broken, '
                    'which says nothing either way about process-group containment.',
                    pytrace=False,
                )
            await asyncio.sleep(0)
        # Held on the loop thread, not to_thread: this freezes the push inside
        # create_subprocess_exec's post-fork pipe connect, as load does.
        ssh_pid = read_leaked_pid(scene.ssh_pidfile, timeout=60.0)
        assert not spawned, (
            'create_subprocess_exec returned before the cancel: asyncio connected '
            "git's pipes ahead of this poll, so the test no longer reaches the "
            'mid-spawn window'
        )
        push.cancel()

        assert await asyncio.to_thread(_holds_within, lambda: not pid_running(ssh_pid), 30.0), (
            'ssh survived a push cancelled mid-spawn'
        )
        with pytest.raises(asyncio.CancelledError):
            await push
        assert await asyncio.to_thread(
            _holds_within, lambda: process_group_terminated(git_pid), 30.0,
        ), 'a git push process is still running'
    finally:
        await _kill_push_group(push, git_pid)


@pytest.mark.asyncio
async def test_the_default_transport_hands_ssh_the_dispatchers_own_locale(
    tmp_path: Path, monkeypatch,
):
    """ssh forwards LANG/LC_* to the verify host (SendEnv), so the transport
    must not pin them: a pinned locale would skew every remote env probe."""
    fakebin = tmp_path / 'bin'
    fakebin.mkdir()
    ssh = fakebin / 'ssh'
    ssh.write_text('#!/usr/bin/env bash\nprintf \'%s|%s\' "${LC_ALL-unset}" "${LANG-unset}"\n')
    ssh.chmod(0o755)
    monkeypatch.setenv('PATH', f'{fakebin}:{os.environ["PATH"]}')
    monkeypatch.setenv('LANG', 'en_GB.UTF-8')
    monkeypatch.delenv('LC_ALL', raising=False)
    runner = RemoteRunner(
        'laptop', 'gate-host', 'gate-host', str(tmp_path),
        df_remote_checkout='/laptop/dark-factory', gate_checkouts_path='/gates',
        deployed_sha=DeployedSha('d' * 40, indeterminate=False, dirty_wire_path=False),
        code_checkout=str(tmp_path),
    )

    rc, stdout, _ = await (await runner.env_probe_run())(['true'])

    assert (rc, stdout) == (0, 'unset|en_GB.UTF-8')


@pytest.mark.asyncio
@pytest.mark.parametrize(('stderr', 'kind'), [
    ('ssh: connect to host leo-laptop port 22: Connection refused\nfatal: Could not read', 'transport'),
    (' ! [remote rejected] e -> refs/gate/e (deny updating a hidden ref)', 'gate'),
])
async def test_a_failed_publish_is_classed_on_the_push_channel_and_runs_no_ensure(stderr, kind):
    transport = _Scripted(publish=(128, '', stderr))

    exc = await _unavailable(transport)

    assert exc.kind == kind
    assert transport.roles() == (['publish'] if kind == 'transport' else ['publish', 'publish'])


_LOCKED_GATE_REF = (1, '', f"error: cannot lock ref 'refs/gate/{_SHA}': reference already exists")


def _publishes(*replies: tuple[int, str, str]) -> Callable[[], Awaitable[tuple[int, str, str]]]:
    """A publish reply answering *replies* in turn, then success."""
    remaining = list(replies)

    async def publish() -> tuple[int, str, str]:
        return remaining.pop(0) if remaining else (0, '', '')

    return publish


@pytest.mark.asyncio
async def test_a_publish_colliding_on_the_gate_ref_is_retried_once():
    transport = _Scripted(publish=_publishes(_LOCKED_GATE_REF))

    result = await _scripted_runner(transport).run_merge_verify('mergesha', _spec())

    assert result == _VERDICT
    assert transport.roles() == [
        'publish', 'publish', 'ensure', 'tag_list', 'verify_push', 'verify', 'delete',
    ]


@pytest.mark.asyncio
async def test_a_task_and_a_merge_verify_publishing_one_gate_sha_at_once_both_get_their_verdict():
    transport = _Scripted(publish=_publishes(_LOCKED_GATE_REF))
    task_runner, merge_runner = _scripted_runner(transport), _scripted_runner(transport)

    results = await asyncio.gather(
        task_runner.run_task_verify(
            task_verify_spec('a' * 40, 'pytest'), task_id='t1', archive_root=None,
        ),
        merge_runner.run_merge_verify('mergesha', _spec()),
    )

    assert results == [_VERDICT, _VERDICT]
    assert transport.roles().count('publish') == 3
    verifies = [argv for role, argv, _ in transport.calls if role == 'verify']
    assert sorted(gate_argv_for(argv[-1])[0] for argv in verifies) == ['verify-merge', 'verify-task']


@pytest.mark.asyncio
async def test_a_publish_refused_twice_is_a_gate_failure_with_no_ensure():
    transport = _Scripted(publish=_publishes(_LOCKED_GATE_REF, _LOCKED_GATE_REF))

    exc = await _unavailable(transport)

    assert exc.kind == 'gate'
    assert transport.roles() == ['publish', 'publish']


@pytest.mark.asyncio
@pytest.mark.parametrize(('verify', 'kind'), [
    ((255, '', 'Connection to leo-laptop closed by remote host.'), 'transport'),
    ((1, '', 'Error: config not found'), 'gate'),
    ((127, '', 'orchestrator: command not found'), 'gate'),
])
async def test_a_failed_verify_command_is_classed_by_its_exit(verify, kind):
    exc = await _unavailable(_Scripted(verify=verify))
    assert exc.kind == kind


@pytest.mark.asyncio
async def test_cancel_verify_runs_through_the_gate_binary():
    entered, release = asyncio.Event(), asyncio.Event()

    async def held_verify() -> tuple[int, str, str]:
        entered.set()
        await release.wait()
        return (137, '', 'Killed')

    transport = _Scripted(verify=held_verify)
    runner = _scripted_runner(transport, config_path='/etc/orch.yaml')
    dispatch = asyncio.create_task(runner.run_merge_verify('mergesha', _spec()))
    await entered.wait()

    assert await runner.cancel_verify() == 0
    release.set()
    with pytest.raises(RunnerUnavailable) as excinfo:
        await dispatch

    [(_, cancel, _)] = [call for call in transport.calls if call[0] == 'cancel']
    assert gate_argv_for(cancel[-1]) == [
        'cancel-verify', '--request-id', 'rid', '--config', '/etc/orch.yaml',
    ]
    # Killed by this dispatcher's own cancel: says nothing about the host.
    assert excinfo.value.kind == 'transport'


# What leo-laptop's host shim answers a cancel sent through a gate not yet built.
_UNBUILT_GATE_CANCEL = (127, '', f'/usr/local/bin/orchestrator: line 50: {_GATE_BIN}: No such file or directory')

# The awaits a dispatch makes after claiming its request and before its verify ssh.
_PRE_VERIFY_ROLES = ('publish', 'ensure', 'verify_push')


def _hold(transport: _Scripted, role: str) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold *role*'s reply until release is set; entered is set once the role is reached."""
    entered, release = asyncio.Event(), asyncio.Event()
    reply = transport.replies[role]
    assert isinstance(reply, tuple)

    async def held() -> tuple[int, str, str]:
        entered.set()
        await release.wait()
        return reply

    transport.replies[role] = held
    return entered, release


async def _no_sleep(_: float) -> None:
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize('held_role', _PRE_VERIFY_ROLES)
async def test_a_cancel_before_the_verify_ssh_frees_the_slot_without_parking(held_role):
    transport = _Scripted(cancel=_UNBUILT_GATE_CANCEL)
    entered, release = _hold(transport, held_role)
    allocator = HostAllocator([_scripted_runner(transport)])
    lease = allocator.acquire_remote()
    assert lease is not None
    assert lease.name == 'laptop'
    dispatch = asyncio.create_task(lease.runner.run_merge_verify('mergesha', _spec()))
    await entered.wait()

    freed = await allocator.cancel_and_release(lease, sleep=_no_sleep)

    assert freed is True
    assert not allocator.is_parked('laptop')
    assert not allocator.is_busy('laptop')
    release.set()
    with pytest.raises(RunnerUnavailable):
        await dispatch
    assert 'verify' not in transport.roles()
    assert 'cancel' not in transport.roles()
    assert 'probe' not in transport.roles()


@pytest.mark.asyncio
@pytest.mark.parametrize('held_role', _PRE_VERIFY_ROLES)
async def test_a_dispatch_cancelled_before_its_verify_ssh_never_starts_it(held_role):
    transport = _Scripted(cancel=_UNBUILT_GATE_CANCEL)
    entered, release = _hold(transport, held_role)
    runner = _scripted_runner(transport)
    dispatch = asyncio.create_task(runner.run_merge_verify('mergesha', _spec()))
    await entered.wait()

    assert await runner.cancel_verify() == 0
    release.set()
    with pytest.raises(RunnerUnavailable) as excinfo:
        await dispatch

    assert excinfo.value.kind == 'transport'
    assert 'verify' not in transport.roles()
    assert 'cancel' not in transport.roles()


@pytest.mark.asyncio
async def test_the_same_kill_without_a_cancel_is_gate():
    exc = await _unavailable(_Scripted(verify=(137, '', 'Killed')))
    assert exc.kind == 'gate'


def test_a_relative_gate_root_is_refused():
    with pytest.raises(ValueError, match='absolute'):
        _scripted_runner(_Scripted(), gate_checkouts_path='gates')


def test_a_runner_needs_a_checkout_to_publish_from(monkeypatch):
    monkeypatch.setattr('orchestrator.verify_runner.resolve_code_checkout', lambda: None)
    with pytest.raises(ValueError, match='cannot be published'):
        _scripted_runner(_Scripted(), code_checkout=None)


# ---------------------------------------------------------------------------
# INV-2 (task 2884), fail closed through the gate: the replacement for
# test_merge_verdict_integrity_inv2.py.  A remote verdict is adoptable only
# from a gate that answered this dispatcher's identity; a host that cannot
# produce one is benched before any verify, and the bench is never swallowed.
# ---------------------------------------------------------------------------


class _Local:
    name = 'local'
    is_local: ClassVar[bool] = True

    def __init__(self) -> None:
        self.calls = 0

    async def health(self) -> bool:
        return True

    async def run_merge_verify(self, merge_sha: str, spec: MergeVerifySpec) -> VerifyResult:
        self.calls += 1
        return dataclasses.replace(_VERDICT, summary='local verdict')


_BROKEN_GATE = (70, '', 'ensure-gate: fresh gate failed its handshake')


@pytest.mark.asyncio
async def test_inv2_single_runner_pool_raises_and_takes_no_verdict():
    transport = _Scripted(ensure=_BROKEN_GATE)
    store = RecordingEvents()
    pool = VerifyRunnerPool([_scripted_runner(transport)], event_store=store, task_id='t')

    with pytest.raises(RunnerUnavailable) as excinfo:
        await pool.dispatch('mergesha', _spec())

    assert excinfo.value.kind == 'gate'
    assert 'verify_push' not in transport.roles()
    assert store.of(EventType.merge_verify) == []


@pytest.mark.asyncio
async def test_inv2_two_runner_pool_reports_the_bench_and_adopts_local():
    transport = _Scripted(ensure=_BROKEN_GATE)
    store = RecordingEvents()
    benched: list[tuple[str, RunnerUnavailable]] = []
    local = _Local()
    pool = VerifyRunnerPool(
        [_scripted_runner(transport), local], event_store=store, task_id='t',
        on_unavailable=lambda name, exc: benched.append((name, exc)),
    )

    result = await pool.dispatch('mergesha', _spec())

    assert result.summary == 'local verdict'
    assert [(name, exc.kind) for name, exc in benched] == [('laptop', 'gate')]
    assert [e['runner'] for e in store.of(EventType.merge_verify)] == ['local']
    assert 'verify_push' not in transport.roles()


@pytest.mark.asyncio
async def test_inv2_a_built_gate_announces_stale_then_synced_and_its_verdict_is_adopted():
    identity = local_gate_identity(_SHA).to_wire()
    transport = _Scripted(ensure=(0, json.dumps({'built': True, 'identity': identity}), ''))
    store = RecordingEvents()
    pool = VerifyRunnerPool([_scripted_runner(transport), _Local()], event_store=store, task_id='t')

    assert await pool.dispatch('mergesha', _spec()) == _VERDICT

    assert [kind for kind, _ in store.events] == [
        EventType.runner_stale, EventType.runner_synced, EventType.merge_verify,
    ]
    assert store.of(EventType.merge_verify)[0]['runner'] == 'laptop'


@pytest.mark.asyncio
async def test_inv2_a_drift_check_reports_the_unusable_remote_and_stays_inconclusive():
    benched: list[str] = []
    pool = VerifyRunnerPool(
        [_Local(), _scripted_runner(_Scripted(ensure=_BROKEN_GATE))],
        on_unavailable=lambda name, exc: benched.append(f'{name}:{exc.kind}'),
    )

    result = await DriftDetector(pool).check('mergesha', _spec())

    assert result.verdict == DriftVerdict.INCONCLUSIVE
    assert benched == ['laptop:gate']


# ---------------------------------------------------------------------------
# reap-gates.sh against real directories (design D2)
# ---------------------------------------------------------------------------


def _age(path: Path, days: float) -> None:
    then = time.time() - days * 86400
    os.utime(path, (then, then))


def _reap(root: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', reap_script_text(), 'reap-gates'],
        env={'PATH': os.environ['PATH'], 'GATE_ROOT': str(root), **env},
        capture_output=True, text=True, timeout=60,
    )


@pytest.fixture
def gate_root(tmp_path: Path) -> Path:
    root = tmp_path / 'gates'
    root.mkdir()
    (root / GATE_ROOT_MARKER).touch()
    return root


def _dir(root: Path, name: str, days: float) -> Path:
    path = root / name
    path.mkdir()
    (path / 'file').write_text('x')
    _age(path, days)
    return path


def test_the_reaper_deletes_idle_sha_dirs_and_old_trash_only(gate_root: Path):
    idle = _dir(gate_root, '1' * 40, days=8)
    used = _dir(gate_root, '2' * 40, days=6)
    not_a_sha = _dir(gate_root, 'notes', days=30)
    old_trash = _dir(gate_root, '.trash-old', days=2)
    new_trash = _dir(gate_root, '.trash-new', days=0.5)
    lock = gate_root / f'.build-{"3" * 40}.lock'
    lock.touch()
    _age(lock, 30)

    result = _reap(gate_root)

    assert result.returncode == 0, result.stderr
    assert not idle.exists() and not old_trash.exists()
    assert used.exists() and not_a_sha.exists() and new_trash.exists() and lock.exists()
    assert not [p for p in gate_root.glob('.trash-*') if p != new_trash]


def test_the_reaper_applies_the_seven_day_rule_to_the_minute(gate_root: Path):
    just_past = _dir(gate_root, '5' * 40, days=7.1)
    just_short = _dir(gate_root, '6' * 40, days=6.9)

    result = _reap(gate_root)

    assert result.returncode == 0, result.stderr
    assert not just_past.exists()
    assert just_short.exists()


def test_a_completed_reap_stamps_the_gate_root(gate_root: Path):
    _dir(gate_root, '1' * 40, days=8)
    before = time.time()

    result = _reap(gate_root)

    assert result.returncode == 0, result.stderr
    stamp = gate_root / REAP_STAMP
    assert stamp.is_file()
    assert stamp.stat().st_mtime >= before - 1


def test_a_reap_that_fails_leaves_no_stamp(gate_root: Path):
    if os.geteuid() == 0:
        pytest.skip('root empties a read-only dir')
    old_trash = _dir(gate_root, '.trash-old', days=2)
    locked = old_trash / 'locked'
    locked.mkdir()
    (locked / 'file').write_text('x')
    _age(old_trash, 2)
    locked.chmod(0o500)
    try:
        result = _reap(gate_root)
    finally:
        locked.chmod(0o700)

    assert result.returncode != 0
    assert not (gate_root / REAP_STAMP).exists()


def test_the_reaper_leaves_an_unmarked_root_alone(gate_root: Path):
    (gate_root / GATE_ROOT_MARKER).unlink()
    idle = _dir(gate_root, '1' * 40, days=30)

    assert _reap(gate_root).returncode == 0
    assert idle.exists()
    assert not (gate_root / REAP_STAMP).exists()


def test_the_reaper_skips_a_sha_whose_build_lock_is_held(gate_root: Path):
    sha = '4' * 40
    idle = _dir(gate_root, sha, days=30)
    lock_path = gate_root / f'.build-{sha}.lock'
    with open(lock_path, 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert _reap(gate_root).returncode == 0
        assert lock_path.exists()
        assert os.fstat(lock.fileno()).st_ino == lock_path.stat().st_ino
    assert idle.exists()


def test_a_reaped_sha_leaves_no_build_lock(gate_root: Path):
    sha = '1' * 40
    idle = _dir(gate_root, sha, days=8)
    lock = gate_root / f'.build-{sha}.lock'
    lock.touch()

    result = _reap(gate_root)

    assert result.returncode == 0, result.stderr
    assert not idle.exists()
    assert not lock.exists()


# A `flock` that replaces the file on the fd it is handed (its last argument)
# before locking it: the reaper's open-to-flock window, held open.
_REPLACING_FLOCK = r"""#!/usr/bin/env bash
path=$(readlink "/proc/$$/fd/${!#}")
unlink "$path"
: > "$path"
exec "$REAL_FLOCK" "$@"
"""


def test_a_reaper_whose_lock_file_was_replaced_before_it_locked_reaps_nothing(
    gate_root: Path, tmp_path: Path,
):
    sha = '5' * 40
    idle = _dir(gate_root, sha, days=30)
    path = _path_with_fake_flock(tmp_path / 'flockbin', _REPLACING_FLOCK, os.environ['PATH'])
    real_flock = shutil.which('flock')
    assert real_flock is not None

    result = _reap(gate_root, PATH=path, REAL_FLOCK=real_flock)

    assert result.returncode == 0, result.stderr
    assert idle.exists()
    assert (gate_root / f'.build-{sha}.lock').exists()


def test_the_reaper_rejects_a_relative_root(gate_root: Path):
    assert _reap(gate_root, GATE_ROOT='gates').returncode == 64


def test_reap_script_text_is_the_packaged_script():
    packaged = Path(__file__).parents[1] / 'src/orchestrator/remote_gate/reap-gates.sh'
    assert reap_script_text() == packaged.read_text()


# ---------------------------------------------------------------------------
# reap-stamp.sh against real directories (task 8520)
# ---------------------------------------------------------------------------


_STAMP_PROBE_EXIT_CEILING_SECS = 60


def _run_stamp_probe(root: Path | str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ['bash', '-c', reap_stamp_script_text(), 'reap-stamp'],
        env={'PATH': os.environ['PATH'], 'GATE_ROOT': str(root)},
        capture_output=True, text=True, timeout=_STAMP_PROBE_EXIT_CEILING_SECS,
    )


def _read_stamp(root: Path) -> ReapStamp:
    result = _run_stamp_probe(root)
    assert result.returncode == 0, result.stderr
    return parse_reap_stamp(result.stdout, path=str(root / REAP_STAMP))


def test_an_unmarked_or_missing_root_reads_as_no_gate_root(gate_root: Path, tmp_path: Path):
    (gate_root / GATE_ROOT_MARKER).unlink()
    missing = tmp_path / 'absent'

    assert _read_stamp(gate_root) == ReapStamp(
        path=str(gate_root / REAP_STAMP), gate_root=False, age_secs=None,
    )
    assert _read_stamp(missing) == ReapStamp(
        path=str(missing / REAP_STAMP), gate_root=False, age_secs=None,
    )


def test_a_marked_root_never_reaped_reads_no_age(gate_root: Path):
    assert _read_stamp(gate_root) == ReapStamp(
        path=str(gate_root / REAP_STAMP), gate_root=True, age_secs=None,
    )


def test_a_stamp_reads_its_age_on_the_hosts_clock(gate_root: Path):
    stamp = gate_root / REAP_STAMP
    stamp.touch()
    aged_at = time.time()
    _age(stamp, 1 / 24)

    reading = _read_stamp(gate_root)

    assert reading.gate_root
    assert reading.age_secs is not None
    assert 3600 <= reading.age_secs <= 3600 + math.ceil(time.time() - aged_at) + 1


def test_the_stamp_probe_rejects_a_relative_root():
    assert _run_stamp_probe('gates').returncode == 64


@pytest.mark.parametrize('stdout', [
    'nope',
    '{}',
    '{"gate_root": true}',
    '{"gate_root": true, "age_secs": true}',
    '{"gate_root": true, "age_secs": "42"}',
    '{"gate_root": 1, "age_secs": 42}',
    '{"gate_root": true, "age_secs": 42, "extra": 1}',
])
def test_parse_reap_stamp_rejects_anything_else(stdout: str):
    with pytest.raises(GateReplyError):
        parse_reap_stamp(stdout, path='/gates/.last-reap')


@pytest.mark.parametrize(('gate_root', 'age_secs', 'window', 'shows'), [
    (False, None, 0, True),
    (False, None, 1e9, True),
    (True, None, 1e9, False),
    (True, 100, 100, True),
    (True, 100, 99, False),
])
def test_a_reading_shows_a_run_within_a_window(gate_root, age_secs, window, shows):
    reading = ReapStamp(path='/gates/.last-reap', gate_root=gate_root, age_secs=age_secs)
    assert reading.shows_a_run_within(window) is shows


def test_reap_stamp_script_text_is_the_packaged_script():
    packaged = Path(__file__).parents[1] / 'src/orchestrator/remote_gate/reap-stamp.sh'
    assert reap_stamp_script_text() == packaged.read_text()


@pytest.mark.asyncio
async def test_reap_idle_gates_launches_the_reaper_detached():
    transport = _Scripted(reap=(0, '{"gate_root": true, "age_secs": 42}', ''))

    reading = await _scripted_runner(transport).reap_idle_gates()

    assert reading == ReapStamp(path='/gates/.last-reap', gate_root=True, age_secs=42)
    [(_, argv, _)] = transport.calls
    command = argv[-1]
    probe = shlex.join(['env', 'GATE_ROOT=/gates', 'bash', '-c', reap_stamp_script_text(), 'reap-stamp'])
    assert command.startswith(f'{probe}; ')
    assert f'; {REMOTE_TOOL_PATH_PRELUDE} nohup env GATE_ROOT=/gates bash -c ' in command
    assert command.endswith(' reap-gates </dev/null >/dev/null 2>&1 &')


@pytest.mark.asyncio
@pytest.mark.parametrize('reply', [(255, '', 'unreachable'), OSError('no ssh')])
async def test_a_reap_launch_that_never_reached_the_host_reads_none(reply):
    assert await _scripted_runner(_Scripted(reap=reply)).reap_idle_gates() is None


@pytest.mark.asyncio
async def test_a_reap_stamp_reply_that_does_not_parse_reads_unreadable_with_sshs_stderr():
    transport = _Scripted(reap=(0, '', 'stat: invalid option -- c\n'))

    reading = await _scripted_runner(transport).reap_idle_gates()

    assert isinstance(reading, ReapStampUnreadable)
    assert reading.path == '/gates/.last-reap'
    assert reading.stderr == 'stat: invalid option -- c\n'
    assert not reading.shows_a_run_within(math.inf)


# A hang guard: the detached reaper finishes in well under a second, so a
# passing test never waits this out.
_DETACHED_REAP_HANG_CEILING_SECS = 120


@pytest.mark.asyncio
async def test_reap_idle_gates_reads_the_stamp_of_the_run_it_launched_before(
    gate_scene: _GateScene,
):
    gates = gate_scene.gates
    gates.mkdir()
    (gates / GATE_ROOT_MARKER).touch()
    idle = _dir(gates, '1' * 40, days=8)
    stamp = gates / REAP_STAMP
    runner = gate_scene.runner()

    first = await runner.reap_idle_gates()

    assert first == ReapStamp(path=str(stamp), gate_root=True, age_secs=None)
    assert await asyncio.to_thread(_holds_within, stamp.exists, _DETACHED_REAP_HANG_CEILING_SECS)
    assert not idle.exists()

    first_run = stamp.stat().st_mtime_ns
    second = await runner.reap_idle_gates()

    assert isinstance(second, ReapStamp) and second.gate_root
    assert second.age_secs is not None
    assert 0 <= second.age_secs <= math.ceil(time.time() - first_run / 1e9) + 1
    assert await asyncio.to_thread(
        _holds_within, lambda: stamp.stat().st_mtime_ns > first_run, _DETACHED_REAP_HANG_CEILING_SECS,
    )
