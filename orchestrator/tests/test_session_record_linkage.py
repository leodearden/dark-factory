"""Tests for the pid -> session-record-slug pointer and its lease/decision consumers."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest  # pyright: ignore[reportMissingImports]
from _process_identity_variants import IdentityVariant, own_identity
from _process_tree_fakes import claude_process_tree
from _reap_report_wait import await_reap_report
from _session_hook_fixtures import launching_record, owner_ppid_env
from _shared_host_fixtures import REQUIRES_PROC, running_shared_host, write_legacy_host_pointer
from shared.process_identity import ProcessIdentity

from orchestrator import decision_registry as dr
from orchestrator import session_hooks as sh
from orchestrator import session_identity, session_leases, session_reaper, session_records
from orchestrator import session_registry as sr

pytestmark = pytest.mark.medium

# A pid virtually guaranteed dead on any host (the suite-wide idiom; see
# test_session_registry.py's own _DEAD_PID -- deliberately not imported).
_DEAD_PID = 2**31 - 1


@pytest.fixture(autouse=True)
def _isolate_fleet_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv('CLAUDE_FLEET_ROOT', str(tmp_path))


@pytest.fixture
def shared_host_pid(tmp_path_factory: pytest.TempPathFactory) -> Iterator[int]:
    with running_shared_host(tmp_path_factory.mktemp('agents-host')) as pid:
        yield pid


def _record(
    slug: str,
    *,
    owner_pid: int | None,
    status: session_records.Status = session_records.Status.RUNNING,
    owner_identity: ProcessIdentity | None = None,
) -> session_records.SessionRecord:
    return session_records.SessionRecord(
        session_slug=slug,
        status=status,
        claude_session_id='claude-session-uuid',
        claude_owner_pid=owner_pid,
        claude_owner_identity=owner_identity,
    )


class TestSessionPointerPaths:
    def test_pointer_dir_is_a_sibling_of_the_sessions_dir(self, tmp_path: Path) -> None:
        pointers = session_records.session_pointers_dir(tmp_path)

        assert pointers == tmp_path / 'sessions-by-pid'
        assert not pointers.is_relative_to(session_records.sessions_dir(tmp_path))

    def test_pointer_path_is_named_by_the_pid(self, tmp_path: Path) -> None:
        assert session_records.session_pointer_path_for_pid(1234, root=tmp_path) == (
            session_records.session_pointers_dir(tmp_path) / '1234'
        )

    def test_write_creates_the_dir_and_stores_exactly_the_slug(self, tmp_path: Path) -> None:
        assert session_records.write_session_pointer(1234, 'role-proj-uuid', root=tmp_path) is True

        path = session_records.session_pointer_path_for_pid(1234, root=tmp_path)
        assert path.read_text(encoding='utf-8') == 'role-proj-uuid'

    def test_a_second_write_for_the_same_pid_wins(self, tmp_path: Path) -> None:
        session_records.write_session_pointer(1234, 'first-slug', root=tmp_path)
        assert session_records.write_session_pointer(1234, 'second-slug', root=tmp_path) is True

        path = session_records.session_pointer_path_for_pid(1234, root=tmp_path)
        assert path.read_text(encoding='utf-8') == 'second-slug'

    def test_rewriting_the_slug_a_pointer_already_holds_leaves_the_file_untouched(
        self, tmp_path: Path
    ) -> None:
        session_records.write_session_pointer(1234, 'role-proj-uuid', root=tmp_path)
        path = session_records.session_pointer_path_for_pid(1234, root=tmp_path)
        inode_before = path.stat().st_ino

        assert session_records.write_session_pointer(1234, 'role-proj-uuid', root=tmp_path) is True

        assert path.stat().st_ino == inode_before
        assert _pointer_files(tmp_path) == [path]

    def test_non_positive_pids_are_refused_without_writing(self, tmp_path: Path) -> None:
        assert session_records.write_session_pointer(0, 'role-proj-uuid', root=tmp_path) is False
        assert session_records.write_session_pointer(-1, 'role-proj-uuid', root=tmp_path) is False
        assert not session_records.session_pointers_dir(tmp_path).exists()

    @REQUIRES_PROC
    def test_a_shared_host_pid_is_refused_without_writing(
        self, tmp_path: Path, shared_host_pid: int
    ) -> None:
        assert (
            session_records.write_session_pointer(shared_host_pid, 'role-proj-uuid', root=tmp_path)
            is False
        )
        assert not session_records.session_pointers_dir(tmp_path).exists()

    def test_slugs_that_are_not_record_keys_are_refused_without_writing(
        self, tmp_path: Path
    ) -> None:
        for slug in ('', '..', 'a/b'):
            assert session_records.write_session_pointer(1234, slug, root=tmp_path) is False, slug
        assert not session_records.session_pointers_dir(tmp_path).exists()

    def test_an_unwritable_pointer_dir_returns_false_instead_of_raising(
        self, tmp_path: Path
    ) -> None:
        session_records.session_pointers_dir(tmp_path).write_text('not a directory', encoding='utf-8')

        assert session_records.write_session_pointer(1234, 'role-proj-uuid', root=tmp_path) is False
        assert session_records.session_pointers_dir(tmp_path).read_text(encoding='utf-8') == 'not a directory'


def _write_pointer_raw(pid: int, content: str | bytes, root: Path) -> Path:
    path = session_records.session_pointer_path_for_pid(pid, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding='utf-8')
    return path


class TestResolveSessionSlugForPid:
    _PID = 1234
    _SLUG = 'role-proj-uuid'

    def test_no_pointer_file(self, tmp_path: Path) -> None:
        assert session_records.resolve_session_slug_for_pid(self._PID, root=tmp_path) is None

    @pytest.mark.parametrize('content', ['', '   \n'])
    def test_blank_pointer(self, tmp_path: Path, content: str) -> None:
        _write_pointer_raw(self._PID, content, tmp_path)

        assert session_records.resolve_session_slug_for_pid(self._PID, root=tmp_path) is None

    @pytest.mark.parametrize(
        ('content', 'traversal_target'),
        [
            ('../../etc', Path('etc')),
            ('a/b', Path('fleet/sessions/a/b')),
            ('..', Path('fleet')),
        ],
    )
    def test_pointer_that_is_not_a_record_key_never_reads_past_sessions_dir(
        self, tmp_path: Path, content: str, traversal_target: Path
    ) -> None:
        root = tmp_path / 'fleet'
        session_records.sessions_dir(root).mkdir(parents=True)
        sentinel = tmp_path / traversal_target / 'record.json'
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_text(
            _record('sentinel', owner_pid=self._PID).to_json(), encoding='utf-8'
        )
        _write_pointer_raw(self._PID, content, root)

        assert session_records.resolve_session_slug_for_pid(self._PID, root=root) is None

    def test_dangling_pointer(self, tmp_path: Path) -> None:
        session_records.write_session_pointer(self._PID, self._SLUG, root=tmp_path)

        assert session_records.resolve_session_slug_for_pid(self._PID, root=tmp_path) is None

    def test_record_that_is_not_json(self, tmp_path: Path) -> None:
        path = session_records.record_path_for_slug(self._SLUG, root=tmp_path)
        path.parent.mkdir(parents=True)
        path.write_text('{not json', encoding='utf-8')
        session_records.write_session_pointer(self._PID, self._SLUG, root=tmp_path)

        assert session_records.resolve_session_slug_for_pid(self._PID, root=tmp_path) is None

    def test_record_owned_by_a_different_pid(self, tmp_path: Path) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=self._PID + 1), root=tmp_path)
        session_records.write_session_pointer(self._PID, self._SLUG, root=tmp_path)

        assert session_records.resolve_session_slug_for_pid(self._PID, root=tmp_path) is None

    def test_record_with_no_owner_pid_no_longer_vouches_for_the_pid(
        self, tmp_path: Path
    ) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=None), root=tmp_path)
        session_records.write_session_pointer(self._PID, self._SLUG, root=tmp_path)

        assert session_records.resolve_session_slug_for_pid(self._PID, root=tmp_path) is None

    def test_record_owned_by_the_pid_resolves_to_its_slug(self, tmp_path: Path) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=self._PID), root=tmp_path)
        session_records.write_session_pointer(self._PID, self._SLUG, root=tmp_path)

        assert session_records.resolve_session_slug_for_pid(self._PID, root=tmp_path) == self._SLUG

    def test_directory_in_the_pointer_files_place(self, tmp_path: Path) -> None:
        session_records.session_pointer_path_for_pid(self._PID, root=tmp_path).mkdir(parents=True)

        assert session_records.resolve_session_slug_for_pid(self._PID, root=tmp_path) is None

    def test_pointer_that_is_not_utf8(self, tmp_path: Path) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=self._PID), root=tmp_path)
        _write_pointer_raw(self._PID, b'\xff\xfe' + self._SLUG.encode(), tmp_path)

        assert session_records.resolve_session_slug_for_pid(self._PID, root=tmp_path) is None

    @REQUIRES_PROC
    def test_a_shared_host_pid_never_resolves(self, tmp_path: Path, shared_host_pid: int) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=shared_host_pid), root=tmp_path)
        write_legacy_host_pointer(shared_host_pid, self._SLUG, tmp_path)

        assert session_records.resolve_session_slug_for_pid(shared_host_pid, root=tmp_path) is None

    @pytest.mark.parametrize('pid', [0, -1])
    def test_non_positive_pid_never_touches_the_filesystem(
        self, tmp_path: Path, pid: int
    ) -> None:
        assert session_records.resolve_session_slug_for_pid(pid, root=tmp_path) is None
        assert not session_records.session_pointers_dir(tmp_path).exists()


class TestResolveOwnRecordSlug:
    _PID = 1234
    _SLUG = 'role-proj-uuid'

    def _link(self, root: Path) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=self._PID), root=root)
        session_records.write_session_pointer(self._PID, self._SLUG, root=root)

    def test_resolves_the_claude_pid_from_env(self, tmp_path: Path) -> None:
        self._link(tmp_path)

        assert session_leases.resolve_own_record_slug({'CLAUDE_PID': '1234'}, root=tmp_path) == self._SLUG

    def test_env_none_reads_os_environ(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._link(tmp_path)
        monkeypatch.setenv('CLAUDE_PID', '1234')

        assert session_leases.resolve_own_record_slug(root=tmp_path) == self._SLUG

    @pytest.mark.parametrize(
        'env',
        [{}, {'CLAUDE_PID': ''}, {'CLAUDE_PID': '   '}, {'CLAUDE_PID': '0'},
         {'CLAUDE_PID': '-1'}, {'CLAUDE_PID': 'not-a-pid'}],
    )
    def test_an_unusable_claude_pid_is_none_and_quiet(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, env: dict[str, str]
    ) -> None:
        self._link(tmp_path)
        caplog.set_level(logging.DEBUG)

        assert session_leases.resolve_own_record_slug(env, root=tmp_path) is None
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    def test_a_valid_pid_with_no_pointer_is_none_and_quiet(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)

        assert session_leases.resolve_own_record_slug({'CLAUDE_PID': '1234'}, root=tmp_path) is None
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    def test_resolve_session_pid_keeps_its_lease_degradation_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)

        assert session_identity.resolve_session_pid({'CLAUDE_PID': ''}) == 0
        assert any(r.levelno == logging.WARNING for r in caplog.records)


class TestReapStaleSessionPointers:
    _SLUG = 'role-proj-uuid'

    def _pointer_path(self, name: str, root: Path) -> Path:
        return session_records.session_pointers_dir(root) / name

    def test_a_live_pids_pointer_to_an_existing_record_is_kept(self, tmp_path: Path) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=os.getpid()), root=tmp_path)
        session_records.write_session_pointer(os.getpid(), self._SLUG, root=tmp_path)

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == []
        assert session_records.session_pointer_path_for_pid(os.getpid(), root=tmp_path).is_file()

    def test_a_dead_pids_pointer_is_removed_even_though_its_record_exists(
        self, tmp_path: Path
    ) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=_DEAD_PID), root=tmp_path)
        session_records.write_session_pointer(_DEAD_PID, self._SLUG, root=tmp_path)
        pointer = session_records.session_pointer_path_for_pid(_DEAD_PID, root=tmp_path)

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == [pointer]
        assert not pointer.exists()

    def test_a_live_pids_pointer_to_a_reaped_record_is_removed(self, tmp_path: Path) -> None:
        session_records.write_session_pointer(os.getpid(), self._SLUG, root=tmp_path)
        pointer = session_records.session_pointer_path_for_pid(os.getpid(), root=tmp_path)

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == [pointer]
        assert not pointer.exists()

    @pytest.mark.parametrize('content', ['', '  \n', '../escape', 'a/b', '..'])
    def test_a_pointer_whose_content_is_not_a_record_key_is_removed(
        self, tmp_path: Path, content: str
    ) -> None:
        pointer = _write_pointer_raw(os.getpid(), content, tmp_path)

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == [pointer]
        assert not pointer.exists()

    @pytest.mark.parametrize('name', ['not-a-pid', '0', '-5', '12.5'])
    def test_a_file_not_named_by_a_positive_pid_is_removed(
        self, tmp_path: Path, name: str
    ) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=os.getpid()), root=tmp_path)
        pointer = self._pointer_path(name, tmp_path)
        pointer.parent.mkdir(parents=True)
        pointer.write_text(self._SLUG, encoding='utf-8')

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == [pointer]
        assert not pointer.exists()

    def test_a_writers_in_flight_temp_file_is_left_alone(self, tmp_path: Path) -> None:
        temp = self._pointer_path(f'{os.getpid()}xyz.tmp', tmp_path)
        temp.parent.mkdir(parents=True)
        temp.write_text(self._SLUG, encoding='utf-8')

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == []
        assert temp.is_file()

    def test_a_temp_file_abandoned_by_a_killed_writer_is_removed(self, tmp_path: Path) -> None:
        temp = self._pointer_path(f'{os.getpid()}xyz.tmp', tmp_path)
        temp.parent.mkdir(parents=True)
        temp.write_text(self._SLUG, encoding='utf-8')
        a_day_ago = (datetime.now(UTC) - timedelta(days=1)).timestamp()
        os.utime(temp, (a_day_ago, a_day_ago))

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == [temp]
        assert not temp.exists()

    def test_an_absent_pointer_dir_is_an_empty_pass(self, tmp_path: Path) -> None:
        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == []

    @REQUIRES_PROC
    def test_a_live_shared_hosts_pointer_is_removed(self, tmp_path: Path, shared_host_pid: int) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=shared_host_pid), root=tmp_path)
        pointer = write_legacy_host_pointer(shared_host_pid, self._SLUG, tmp_path)

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == [pointer]
        assert not pointer.exists()
        assert session_records.record_path_for_slug(self._SLUG, root=tmp_path).is_file()

    @pytest.mark.parametrize('variant', list(IdentityVariant))
    def test_a_live_pids_pointer_is_judged_by_its_records_owner_identity(
        self, tmp_path: Path, variant: IdentityVariant
    ) -> None:
        owner = _record(self._SLUG, owner_pid=os.getpid(), owner_identity=own_identity(variant))
        session_records.write_record(owner, root=tmp_path)
        session_records.write_session_pointer(os.getpid(), self._SLUG, root=tmp_path)
        pointer = session_records.session_pointer_path_for_pid(os.getpid(), root=tmp_path)
        removed = variant.judged_dead

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == ([pointer] if removed else [])
        assert pointer.exists() is not removed

    def test_a_dead_pids_pointer_to_a_record_reclaimed_by_a_live_owner_is_removed(
        self, tmp_path: Path
    ) -> None:
        owner = _record(self._SLUG, owner_pid=os.getpid(), owner_identity=own_identity())
        session_records.write_record(owner, root=tmp_path)
        session_records.write_session_pointer(_DEAD_PID, self._SLUG, root=tmp_path)
        pointer = session_records.session_pointer_path_for_pid(_DEAD_PID, root=tmp_path)

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == [pointer]
        assert not pointer.exists()

    def test_a_live_pids_pointer_to_a_record_owned_by_another_pid_is_judged_by_its_own_pid(
        self, tmp_path: Path
    ) -> None:
        elsewhere = dataclasses.replace(own_identity(), pid=_DEAD_PID)
        owner = _record(self._SLUG, owner_pid=_DEAD_PID, owner_identity=elsewhere)
        session_records.write_record(owner, root=tmp_path)
        session_records.write_session_pointer(os.getpid(), self._SLUG, root=tmp_path)

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == []
        assert session_records.session_pointer_path_for_pid(os.getpid(), root=tmp_path).is_file()

    def test_a_corrupt_record_reads_unqualified_so_a_live_pids_pointer_is_kept(
        self, tmp_path: Path
    ) -> None:
        record_path = session_records.record_path_for_slug(self._SLUG, root=tmp_path)
        record_path.parent.mkdir(parents=True)
        record_path.write_text('{not json', encoding='utf-8')
        session_records.write_session_pointer(os.getpid(), self._SLUG, root=tmp_path)

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == []
        assert session_records.session_pointer_path_for_pid(os.getpid(), root=tmp_path).is_file()

    def test_an_entry_that_cannot_be_removed_is_skipped_and_the_pass_continues(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        stuck = self._pointer_path(str(_DEAD_PID), tmp_path)
        stuck.mkdir(parents=True)
        (stuck / 'occupant').write_text('x', encoding='utf-8')
        stale = self._pointer_path('not-a-pid', tmp_path)
        stale.write_text(self._SLUG, encoding='utf-8')
        caplog.set_level(logging.DEBUG)

        assert session_reaper.reap_stale_session_pointers(root=tmp_path) == [stale]
        assert stuck.is_dir()
        assert not stale.exists()
        assert any(str(_DEAD_PID) in r.getMessage() for r in caplog.records)


def _launching_env(root: Path) -> dict[str, str]:
    return {
        'CLAUDE_FLEET_ROOT': str(root),
        'CLAUDE_SPAWN_ROLE': 'unblock',
        'CLAUDE_SPAWN_PROJECT': 'df',
        'CLAUDE_SPAWN_TASK_ID': '2085',
        'CLAUDE_SPAWN_ESCALATION_ID': 'esc-9',
        'CLAUDE_SPAWN_TITLE': 'unblock:df#2085 routing-mechanism',
        'CLAUDE_SPAWN_PROMPT': '/unblock 2085',
        'CLAUDE_SPAWN_CWD': '/home/leo/src/dark-factory',
        'CLAUDE_SPAWN_LAUNCHER_PID': '4242',
    }


class TestPointerSweepDrivers:
    def test_the_reap_verb_removes_a_dead_pids_pointer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('CLAUDE_FLEET_ROOT', str(tmp_path))
        session_records.write_session_pointer(_DEAD_PID, 'role-proj-uuid', root=tmp_path)

        assert sr.main(['reap']) == 0
        assert not session_records.session_pointer_path_for_pid(_DEAD_PID, root=tmp_path).exists()

    def test_every_spawn_removes_a_dead_pids_pointer_and_still_prints_only_its_record_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        for key, value in _launching_env(tmp_path).items():
            monkeypatch.setenv(key, value)
        session_records.write_session_pointer(_DEAD_PID, 'role-proj-uuid', root=tmp_path)

        assert sr.main(['launching']) == 0

        slug = session_records.build_session_slug('unblock', 'df', '2085', 4242)
        expected_dir = session_records.record_path_for_slug(slug, root=tmp_path).parent
        assert capsys.readouterr().out == f'{expected_dir}\n'
        await_reap_report(tmp_path)
        assert not session_records.session_pointer_path_for_pid(_DEAD_PID, root=tmp_path).exists()


_CWD = '/home/leo/src/dark-factory'


def _pointer_files(root: Path) -> list[Path]:
    pointers = session_records.session_pointers_dir(root)
    return sorted(pointers.iterdir()) if pointers.is_dir() else []


class TestSessionStartStampsPointer:
    _OWNER = 3_215_501

    def test_a_hand_launched_session_is_findable_from_its_claude_pid(
        self, tmp_path: Path
    ) -> None:
        record = sh.run_session_start(
            {'session_id': 'sess-hl', 'cwd': _CWD},
            {},
            root=tmp_path,
            process_tree=claude_process_tree(self._OWNER),
        )

        assert session_records.resolve_session_slug_for_pid(self._OWNER, root=tmp_path) == record.session_slug

    def test_the_pointer_is_keyed_on_the_claude_pid_not_the_launcher_pid(
        self, tmp_path: Path
    ) -> None:
        record = sh.run_session_start(
            {'session_id': 'sess-hl', 'cwd': _CWD},
            {},
            root=tmp_path,
            process_tree=claude_process_tree(self._OWNER),
        )

        assert record.launcher_pid != self._OWNER
        assert session_records.resolve_session_slug_for_pid(record.launcher_pid, root=tmp_path) is None

    def test_an_unresolvable_claude_pid_writes_the_record_but_no_pointer(
        self, tmp_path: Path
    ) -> None:
        record = sh.run_session_start(
            {'session_id': 'sess-hl', 'cwd': _CWD},
            {},
            root=tmp_path,
            process_tree=claude_process_tree(None),
        )

        assert session_records.read_record(record.session_slug, root=tmp_path) == record
        assert _pointer_files(tmp_path) == []

    def test_a_session_that_never_binds_gets_no_pointer(
        self, tmp_path: Path
    ) -> None:
        record = sh.run_session_start(
            {'session_id': '', 'cwd': _CWD},
            {},
            root=tmp_path,
            process_tree=claude_process_tree(self._OWNER),
        )

        assert record.claude_session_id is None
        assert _pointer_files(tmp_path) == []

    def test_an_unwritable_pointer_dir_never_breaks_the_hook(
        self, tmp_path: Path
    ) -> None:
        session_records.session_pointers_dir(tmp_path).write_text('not a directory', encoding='utf-8')

        record = sh.run_session_start(
            {'session_id': 'sess-hl', 'cwd': _CWD},
            {},
            root=tmp_path,
            process_tree=claude_process_tree(self._OWNER),
        )

        assert session_records.read_record(record.session_slug, root=tmp_path) == record


class TestRefreshEventsStampPointer:
    _OWNER = 3_215_601
    _HOOK_INPUT = {'session_id': 'sess-hl', 'cwd': _CWD, 'message': 'Proceed?'}

    def _bound_hand_launched_record(self, root: Path) -> str:
        slug = sh.hook_session_slug(self._HOOK_INPUT, {}, root=root)
        session_records.write_record(
            session_records.SessionRecord(
                session_slug=slug,
                status=session_records.Status.RUNNING,
                claude_session_id='sess-hl',
                claude_owner_pid=self._OWNER,
            ),
            root=root,
        )
        return slug

    @pytest.mark.parametrize('handler', [sh.run_notification, sh.run_stop])
    def test_a_session_already_running_at_rollout_is_linked_by_its_next_event(
        self,
        tmp_path: Path,
        handler: Callable[..., str],
    ) -> None:
        tree = claude_process_tree(self._OWNER)
        linked_root = tmp_path / 'linked'
        slug = self._bound_hand_launched_record(linked_root)
        unwritable_root = tmp_path / 'unwritable'
        self._bound_hand_launched_record(unwritable_root)
        session_records.session_pointers_dir(unwritable_root).write_text('x', encoding='utf-8')

        retitle = handler(self._HOOK_INPUT, {}, root=linked_root, process_tree=tree)

        assert session_records.resolve_session_slug_for_pid(self._OWNER, root=linked_root) == slug
        assert retitle == handler(self._HOOK_INPUT, {}, root=unwritable_root, process_tree=tree)

    def test_a_withheld_launch_window_event_stamps_nothing(
        self, tmp_path: Path
    ) -> None:
        slug = 'session-cockpit-4237001'
        session_records.write_record(
            session_records.SessionRecord(
                session_slug=slug,
                status=session_records.Status.LAUNCHING,
                launcher_pid=4237001,
                start_ts=datetime.now(UTC).isoformat(),
            ),
            root=tmp_path,
        )

        sh.run_notification(
            self._HOOK_INPUT,
            {'CLAUDE_SPAWN_SESSION_ID': slug},
            root=tmp_path,
            process_tree=claude_process_tree(self._OWNER),
        )

        assert session_records.read_record(slug, root=tmp_path).status == session_records.Status.LAUNCHING
        assert not session_records.session_pointer_path_for_pid(self._OWNER, root=tmp_path).exists()

    def test_a_nested_claude_points_at_its_forked_record_never_its_spawners(
        self, tmp_path: Path
    ) -> None:
        spawner_pid, nested_pid = 4_237_100, 4_237_200
        spawner_slug = 'session-cockpit-4237100'
        session_records.write_record(
            session_records.SessionRecord(
                session_slug=spawner_slug,
                status=session_records.Status.RUNNING,
                claude_session_id='uuid-spawner',
                claude_owner_pid=spawner_pid,
            ),
            root=tmp_path,
        )
        session_records.write_session_pointer(spawner_pid, spawner_slug, root=tmp_path)

        forked = sh.run_session_start(
            {'session_id': 'uuid-nested', 'cwd': _CWD},
            {'CLAUDE_SPAWN_SESSION_ID': spawner_slug},
            root=tmp_path,
            process_tree=claude_process_tree(nested_pid),
        )

        assert forked.session_slug != spawner_slug
        assert session_records.resolve_session_slug_for_pid(nested_pid, root=tmp_path) == forked.session_slug
        assert session_records.resolve_session_slug_for_pid(spawner_pid, root=tmp_path) == spawner_slug


_T3_SESSION_ID = 'sess-t3'
_T3_HOOK_INPUT = {'session_id': _T3_SESSION_ID, 'cwd': _CWD}


def _pre_pointer_record(root: Path, env: Mapping[str, str], *, owner: int = _DEAD_PID) -> str:
    """Seed *env*'s record bound to ``_T3_SESSION_ID`` by an earlier *owner*, with no pointers."""
    slug = sh.hook_session_slug(
        _T3_HOOK_INPUT, env, root=root, process_tree=claude_process_tree(None)
    )
    session_records.write_record(
        session_records.SessionRecord(
            session_slug=slug,
            status=session_records.Status.IDLE,
            cwd=_CWD,
            claude_session_id=_T3_SESSION_ID,
            claude_owner_pid=owner,
        ),
        root=root,
    )
    return slug


_DISOWNED_SPAWNER = 'session-cockpit-7614001'


def _hand_launched_env(root: Path) -> dict[str, str]:
    return {}


def _forked_inheritor_env(root: Path) -> dict[str, str]:
    """Seed a spawner bound to another session, so the inherited ``CLAUDE_SPAWN_SESSION_ID`` is disowned."""
    session_records.write_record(
        session_records.SessionRecord(
            session_slug=_DISOWNED_SPAWNER,
            status=session_records.Status.RUNNING,
            claude_session_id='uuid-spawner',
        ),
        root=root,
    )
    return {'CLAUDE_SPAWN_SESSION_ID': _DISOWNED_SPAWNER, 'CLAUDE_SPAWN_ROLE': 'watcher'}


class TestResumedSessionIdKeyedRecordIsRelinked:
    _RESUMED = 7_614_102

    @pytest.mark.parametrize(
        'lane_env',
        [_hand_launched_env, _forked_inheritor_env],
        ids=['hand-launched', 'forked-inheritor'],
    )
    @pytest.mark.parametrize(
        ('handler', 'hook_input'),
        [
            (sh.run_session_start, {**_T3_HOOK_INPUT, 'source': 'resume'}),
            (sh.run_notification, _T3_HOOK_INPUT),
            (sh.run_stop, _T3_HOOK_INPUT),
        ],
        ids=['session-start', 'notification', 'stop'],
    )
    def test_the_resumed_process_reclaims_the_dead_owner_and_gets_both_pointers(
        self,
        tmp_path: Path,
        handler: Callable[..., object],
        hook_input: Mapping[str, object],
        lane_env: Callable[[Path], Mapping[str, str]],
    ) -> None:
        env = lane_env(tmp_path)
        slug = _pre_pointer_record(tmp_path, env)
        records_before = sorted(session_records.sessions_dir(tmp_path).iterdir())

        handler(hook_input, env, root=tmp_path, process_tree=claude_process_tree(self._RESUMED))

        assert session_records.read_record(slug, root=tmp_path).claude_owner_pid == self._RESUMED
        assert session_records.resolve_session_slug_for_pid(self._RESUMED, root=tmp_path) == slug
        assert (
            session_records.resolve_session_slug_for_claude_session_id(_T3_SESSION_ID, root=tmp_path) == slug
        )
        assert sorted(session_records.sessions_dir(tmp_path).iterdir()) == records_before

    def test_a_live_recorded_owner_is_left_in_place(self, tmp_path: Path) -> None:
        slug = _pre_pointer_record(tmp_path, {}, owner=os.getpid())

        sh.run_stop(
            _T3_HOOK_INPUT,
            {},
            root=tmp_path,
            process_tree=claude_process_tree(self._RESUMED, os.getpid()),
        )

        assert session_records.read_record(slug, root=tmp_path).claude_owner_pid == os.getpid()
        assert session_records.resolve_session_slug_for_pid(self._RESUMED, root=tmp_path) is None


_T0 = datetime(2026, 9, 25, 12, 0, 0, tzinfo=UTC)


def _holder(*, pid: int = 0, record_slug: str = '', slug: str = 'watcher-df-1') -> session_leases.LeaseHolder:
    return session_leases.LeaseHolder(
        session_slug=slug,
        pid=pid or os.getpid(),
        start_ts=_T0.isoformat(),
        record_slug=record_slug,
    )


class TestLeaseHolderRecordSlug:
    def test_record_slug_round_trips(self) -> None:
        holder = _holder(record_slug='role-proj-uuid')

        assert session_leases.LeaseHolder.from_dict(holder.to_dict()) == holder
        assert session_leases.LeaseHolder.from_json(holder.to_json()) == holder
        assert holder.to_dict()['record_slug'] == 'role-proj-uuid'

    def test_a_legacy_body_parses_as_unlinked(self) -> None:
        legacy = {
            'session_slug': 'watcher-df-357458',
            'pid': 357458,
            'start_ts': '2026-08-15T00:00:00+00:00',
        }

        assert session_leases.LeaseHolder.from_dict(legacy).record_slug == ''

    def test_an_explicit_null_parses_as_unlinked(self) -> None:
        body = {'session_slug': 'watcher-df-1', 'pid': 1, 'start_ts': '', 'record_slug': None}

        assert session_leases.LeaseHolder.from_dict(body).record_slug == ''

    def test_the_field_defaults_to_unlinked(self) -> None:
        holder = session_leases.LeaseHolder(session_slug='watcher-df-1', pid=1, start_ts='')

        assert holder.record_slug == ''

    def test_claim_lease_writes_it_and_a_contender_reads_it_back(self, tmp_path: Path) -> None:
        session_leases.claim_lease('watcher-df', holder=_holder(record_slug='role-proj-uuid'), root=tmp_path)
        body = json.loads(session_leases.lease_path_for_name('watcher-df', root=tmp_path).read_text())

        contended = session_leases.claim_lease('watcher-df', holder=_holder(slug='watcher-df-2'), root=tmp_path)

        assert body['record_slug'] == 'role-proj-uuid'
        assert contended.acquired is False
        assert contended.holder is not None
        assert contended.holder.record_slug == 'role-proj-uuid'


class TestHolderRecordState:
    _SLUG = 'role-proj-uuid'

    def test_no_holder_is_unlinked(self, tmp_path: Path) -> None:
        assert session_leases.holder_record_state(None, root=tmp_path) is session_leases.HolderRecordState.UNLINKED

    def test_a_holder_without_a_record_slug_is_unlinked(self, tmp_path: Path) -> None:
        state = session_leases.holder_record_state(_holder(record_slug=''), root=tmp_path)

        assert state is session_leases.HolderRecordState.UNLINKED

    def test_a_record_slug_that_is_not_a_record_key_is_unreadable(self, tmp_path: Path) -> None:
        state = session_leases.holder_record_state(_holder(record_slug='../x'), root=tmp_path)

        assert state is session_leases.HolderRecordState.UNREADABLE

    def test_a_reaped_record_is_absent(self, tmp_path: Path) -> None:
        state = session_leases.holder_record_state(_holder(record_slug=self._SLUG), root=tmp_path)

        assert state is session_leases.HolderRecordState.ABSENT

    @pytest.mark.parametrize('status', sorted(set(session_records.Status) - session_records.TERMINAL_STATUSES))
    def test_a_non_terminal_record_is_active(self, tmp_path: Path, status: session_records.Status) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=1, status=status), root=tmp_path)

        state = session_leases.holder_record_state(_holder(record_slug=self._SLUG), root=tmp_path)

        assert state is session_leases.HolderRecordState.ACTIVE

    @pytest.mark.parametrize('status', sorted(session_records.TERMINAL_STATUSES))
    def test_a_terminal_record_is_exited(self, tmp_path: Path, status: session_records.Status) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=1, status=status), root=tmp_path)

        state = session_leases.holder_record_state(_holder(record_slug=self._SLUG), root=tmp_path)

        assert state is session_leases.HolderRecordState.EXITED

    def test_a_corrupt_record_is_unreadable(self, tmp_path: Path) -> None:
        path = session_records.record_path_for_slug(self._SLUG, root=tmp_path)
        path.parent.mkdir(parents=True)
        path.write_text('{not json', encoding='utf-8')

        state = session_leases.holder_record_state(_holder(record_slug=self._SLUG), root=tmp_path)

        assert state is session_leases.HolderRecordState.UNREADABLE

    def test_the_printed_values(self) -> None:
        assert [state.value for state in session_leases.HolderRecordState] == [
            'unlinked',
            'absent',
            'unreadable',
            'active',
            'exited',
        ]


_LEASE = 'watcher-df'


def _seed_lease(root: Path, body: str | session_leases.LeaseHolder, *, age_secs: float = 60.0) -> None:
    path = session_leases.lease_path_for_name(_LEASE, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body if isinstance(body, str) else body.to_json(), encoding='utf-8')
    ts = (_T0 - timedelta(seconds=age_secs)).timestamp()
    os.utime(path, (ts, ts))


def _contend(root: Path, *, record_slug: str = '') -> session_leases.LeaseClaim:
    contender = _holder(slug='watcher-df-contender', record_slug=record_slug)
    return session_leases.claim_lease(_LEASE, holder=contender, root=root, now=_T0)


class TestLeaseClaimHolderRecordState:
    _SLUG = 'role-proj-uuid'

    def test_an_acquired_claim_reports_the_claimants_own_linked_record(
        self, tmp_path: Path
    ) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=os.getpid()), root=tmp_path)

        claim = session_leases.claim_lease(_LEASE, holder=_holder(record_slug=self._SLUG), root=tmp_path)

        assert claim.acquired is True
        assert claim.holder_record_state is session_leases.HolderRecordState.ACTIVE

    def test_an_acquired_unlinked_claim_is_unlinked(self, tmp_path: Path) -> None:
        claim = session_leases.claim_lease(_LEASE, holder=_holder(), root=tmp_path)

        assert claim.holder_record_state is session_leases.HolderRecordState.UNLINKED

    def test_a_contended_claim_reports_the_existing_holders_record(
        self, tmp_path: Path
    ) -> None:
        session_records.write_record(
            _record(self._SLUG, owner_pid=1, status=session_records.Status.EXITED), root=tmp_path
        )
        _seed_lease(tmp_path, _holder(record_slug=self._SLUG))

        claim = _contend(tmp_path)

        assert claim.acquired is False
        assert claim.holder_record_state is session_leases.HolderRecordState.EXITED

    def test_a_legacy_body_is_unlinked(self, tmp_path: Path) -> None:
        legacy = {'session_slug': 'watcher-df-1', 'pid': os.getpid(), 'start_ts': ''}
        _seed_lease(tmp_path, json.dumps(legacy))

        assert _contend(tmp_path).holder_record_state is session_leases.HolderRecordState.UNLINKED

    def test_an_unreadable_body_is_unlinked(self, tmp_path: Path) -> None:
        _seed_lease(tmp_path, '{not json')

        claim = _contend(tmp_path)

        assert claim.holder is None
        assert claim.holder_record_state is session_leases.HolderRecordState.UNLINKED


class TestHolderRecordIsAnAdditiveAxis:
    _SLUG = 'role-proj-uuid'

    @staticmethod
    def _verdict(claim: session_leases.LeaseClaim) -> tuple[object, ...]:
        return (claim.decision, claim.acquired, claim.holder_alive, claim.message)

    @pytest.mark.parametrize('existing', ['live', 'dead', 'unreadable'])
    def test_the_claim_verdict_ignores_record_slug(self, tmp_path: Path, existing: str) -> None:
        verdicts = []
        for record_slug in ('', self._SLUG):
            root = tmp_path / (record_slug or 'unlinked')
            session_records.write_record(
                _record(self._SLUG, owner_pid=1, status=session_records.Status.EXITED), root=root
            )
            if existing == 'unreadable':
                _seed_lease(root, '{not json')
            else:
                pid = os.getpid() if existing == 'live' else _DEAD_PID
                _seed_lease(root, _holder(pid=pid, record_slug=record_slug))
            verdicts.append(self._verdict(_contend(root, record_slug=record_slug)))

        assert verdicts[0] == verdicts[1]

    def test_a_dead_holder_whose_record_exited_still_stands_down_on_a_fresh_heartbeat(
        self, tmp_path: Path
    ) -> None:
        session_records.write_record(
            _record(self._SLUG, owner_pid=_DEAD_PID, status=session_records.Status.EXITED), root=tmp_path
        )
        _seed_lease(tmp_path, _holder(pid=_DEAD_PID, record_slug=self._SLUG))

        claim = _contend(tmp_path)

        assert claim.decision is session_leases.LeaseDecision.STAND_DOWN
        assert claim.holder_alive is False
        assert claim.holder_record_state is session_leases.HolderRecordState.EXITED


def _show(capsys: pytest.CaptureFixture[str]) -> list[str]:
    capsys.readouterr()
    assert sr.main(['lease-show', '--name', _LEASE]) == 0
    return capsys.readouterr().out.splitlines()


class TestLeaseShowHolderRecord:
    _SLUG = 'role-proj-uuid'

    def test_lease_status_carries_the_holders_record_link(self, tmp_path: Path) -> None:
        session_records.write_record(_record(self._SLUG, owner_pid=os.getpid()), root=tmp_path)
        _seed_lease(tmp_path, _holder(record_slug=self._SLUG))

        status = session_leases.lease_status(_LEASE, root=tmp_path, now=_T0)

        assert status.holder_record_slug == self._SLUG
        assert status.holder_record_state is session_leases.HolderRecordState.ACTIVE

    def test_an_absent_lease_status_is_unlinked(self, tmp_path: Path) -> None:
        status = session_leases.lease_status(_LEASE, root=tmp_path, now=_T0)

        assert status.holder_record_slug is None
        assert status.holder_record_state is session_leases.HolderRecordState.UNLINKED

    def test_an_unreadable_lease_status_is_unlinked(self, tmp_path: Path) -> None:
        _seed_lease(tmp_path, '{not json')

        status = session_leases.lease_status(_LEASE, root=tmp_path, now=_T0)

        assert status.holder_record_slug is None
        assert status.holder_record_state is session_leases.HolderRecordState.UNLINKED

    def test_an_absent_lease_still_prints_only_name_and_state(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _show(capsys) == [f'name={_LEASE}', 'state=absent']

    def test_a_linked_lease_appends_both_keys_after_the_existing_ones(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        session_records.write_record(
            _record(self._SLUG, owner_pid=1, status=session_records.Status.EXITED), root=tmp_path
        )
        _seed_lease(tmp_path, _holder(record_slug=self._SLUG))

        lines = _show(capsys)

        assert [line.split('=', 1)[0] for line in lines] == [
            'name',
            'state',
            'holder_slug',
            'holder_pid',
            'holder_pid_alive',
            'heartbeat_ts',
            'heartbeat_age_secs',
            'reclaimable',
            'holder_record',
            'holder_record_slug',
        ]
        assert lines[-2:] == ['holder_record=exited', f'holder_record_slug={self._SLUG}']

    def test_an_unlinked_lease_prints_holder_record_but_no_slug(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _seed_lease(tmp_path, _holder())

        lines = _show(capsys)

        assert lines[-1] == 'holder_record=unlinked'
        assert not any(line.startswith('holder_record_slug=') for line in lines)

    def test_an_unreadable_lease_prints_holder_record_unlinked_and_no_slug(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _seed_lease(tmp_path, '{not json')

        lines = _show(capsys)

        assert 'state=unreadable' in lines
        assert lines[-1] == 'holder_record=unlinked'
        assert not any(line.startswith('holder_record_slug=') for line in lines)


def _link_pid(pid: int, slug: str, root: Path) -> None:
    session_records.write_record(_record(slug, owner_pid=pid), root=root)
    session_records.write_session_pointer(pid, slug, root=root)


def _lease_body(root: Path) -> session_leases.LeaseHolder:
    return session_leases.LeaseHolder.from_json(session_leases.lease_path_for_name(_LEASE, root=root).read_text())


class TestLeaseClaimCliRecordSlug:
    _PID = 4_237_300
    _OTHER_PID = 4_237_400

    def test_a_bare_claim_links_the_claimants_own_record(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _link_pid(self._PID, 'watcher-own-record', tmp_path)
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))

        assert sr.main(['lease-claim', '--name', _LEASE]) == 0

        assert _lease_body(tmp_path).record_slug == 'watcher-own-record'

    def test_an_explicit_pid_links_that_pids_record(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _link_pid(self._PID, 'the-env-pids-record', tmp_path)
        _link_pid(self._OTHER_PID, 'the-body-pids-record', tmp_path)
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))

        sr.main(['lease-claim', '--name', _LEASE, '--slug', 'X', '--pid', str(self._OTHER_PID)])

        body = _lease_body(tmp_path)
        assert body.pid == self._OTHER_PID
        assert body.record_slug == 'the-body-pids-record'

    def test_an_unresolvable_record_slug_is_blank_quiet_and_never_blocks(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))
        caplog.set_level(logging.DEBUG)

        assert sr.main(['lease-claim', '--name', _LEASE]) == 0

        assert _lease_body(tmp_path).record_slug == ''
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

        monkeypatch.delenv('CLAUDE_PID')
        with pytest.raises(SystemExit) as excinfo:
            sr.main(['lease-claim', '--name', 'another-lease'])
        assert excinfo.value.code == 2

    @pytest.mark.parametrize(
        ('argv', 'expected_calls', 'expected_body_pid'),
        [
            (['lease-claim', '--name', _LEASE], 1, _PID),
            (
                ['lease-claim', '--name', _LEASE, '--slug', 'X', '--pid', str(_OTHER_PID)],
                0,
                _OTHER_PID,
            ),
        ],
        ids=['bare', 'explicit-slug-and-pid'],
    )
    def test_the_session_identity_is_resolved_at_most_once_and_only_on_demand(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        argv: list[str],
        expected_calls: int,
        expected_body_pid: int,
    ) -> None:
        _link_pid(self._PID, 'watcher-own-record', tmp_path)
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))
        calls: list[object] = []
        real = session_identity.resolve_session_identity

        def counting(env: Mapping[str, str] | None = None) -> session_identity.SessionIdentity:
            calls.append(env)
            return real(env)

        monkeypatch.setattr(session_identity, 'resolve_session_identity', counting)

        assert sr.main(argv) == 0

        assert len(calls) == expected_calls
        assert _lease_body(tmp_path).pid == expected_body_pid


_REMINT_OWNER = 5_918_001
_REMINT_OWNER_PARENT = 5_918_000
_REMINT_SPAWN_SLUG = 'session-cockpit-5918000'


def _spawned_by_remint_owner_parent_env(root: Path) -> dict[str, str]:
    """Seed the spawn-claude.sh LAUNCHING record that a claude parented by ``_REMINT_OWNER_PARENT`` binds."""
    launching_record(_REMINT_SPAWN_SLUG, root, pid=_REMINT_OWNER_PARENT)
    return owner_ppid_env(_REMINT_SPAWN_SLUG, _REMINT_OWNER_PARENT)


class TestALeaseFollowsItsHoldersRecordAcrossARemint:
    @pytest.mark.parametrize(
        'lane',
        [_hand_launched_env, _spawned_by_remint_owner_parent_env],
        ids=['hand-launched', 'spawned'],
    )
    @pytest.mark.parametrize('source', ['clear', 'compact'])
    def test_a_lease_claimed_before_a_remint_names_the_live_record(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        source: str,
        lane: Callable[[Path], Mapping[str, str]],
    ) -> None:
        tree = claude_process_tree(_REMINT_OWNER, _REMINT_OWNER_PARENT)
        env = lane(tmp_path)
        first = sh.run_session_start(
            {'session_id': 'sid-before', 'cwd': _CWD, 'source': 'startup'},
            env,
            root=tmp_path,
            process_tree=tree,
        )
        monkeypatch.setenv('CLAUDE_PID', str(_REMINT_OWNER))
        assert sr.main(['lease-claim', '--name', _LEASE]) == 0
        assert _lease_body(tmp_path).record_slug == first.session_slug

        sh.run_session_start(
            {'session_id': 'sid-after', 'cwd': _CWD, 'source': source},
            env,
            root=tmp_path,
            process_tree=tree,
        )
        sh.run_stop({'session_id': 'sid-after', 'cwd': _CWD}, env, root=tmp_path, process_tree=tree)

        live = session_records.resolve_session_slug_for_claude_session_id('sid-after', root=tmp_path)
        assert live is not None
        status = session_leases.lease_status(_LEASE, root=tmp_path)
        assert (status.holder_record_slug, status.holder_record_state) == (
            live,
            session_leases.HolderRecordState.ACTIVE,
        )
        assert session_records.resolve_session_slug_for_pid(_REMINT_OWNER, root=tmp_path) == live
        record = session_records.read_record(live, root=tmp_path)
        assert (record.claude_session_id, record.status) == ('sid-after', session_records.Status.IDLE)


def _claim_lines(capsys: pytest.CaptureFixture[str], *extra: str) -> list[str]:
    capsys.readouterr()
    assert sr.main(['lease-claim', '--name', _LEASE, *extra]) == 0
    return capsys.readouterr().out.splitlines()


def _seed_fresh_lease(root: Path, holder: session_leases.LeaseHolder) -> None:
    path = session_leases.lease_path_for_name(_LEASE, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(holder.to_json(), encoding='utf-8')


class TestLeaseClaimPrintsHolderRecordLast:
    _PID = 4_237_500
    _OWN_SLUG = 'watcher-own-record'
    _HOLDER_SLUG = 'the-holders-record'

    def test_an_acquired_claim_prints_the_claimants_own_state_as_line_five(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _link_pid(self._PID, self._OWN_SLUG, tmp_path)
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))

        lines = _claim_lines(capsys)

        assert len(lines) == 5
        assert lines[0] == 'decision=acquired'
        assert lines[2:] == [
            'holder_liveness=none',
            f'slug={_LEASE}-{self._PID}',
            'holder_record=active',
        ]

    def test_an_acquired_unlinked_claim_prints_unlinked(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))

        assert _claim_lines(capsys)[-1] == 'holder_record=unlinked'

    @pytest.mark.parametrize(
        ('holder_pid', 'liveness'),
        [(os.getpid(), 'held'), (_DEAD_PID, 'orphaned')],
        ids=['held', 'orphaned'],
    )
    def test_a_contended_claim_prints_the_existing_holders_state_not_the_callers(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        holder_pid: int,
        liveness: str,
    ) -> None:
        session_records.write_record(
            _record(self._HOLDER_SLUG, owner_pid=holder_pid, status=session_records.Status.EXITED),
            root=tmp_path,
        )
        _seed_fresh_lease(tmp_path, _holder(pid=holder_pid, record_slug=self._HOLDER_SLUG))
        _link_pid(self._PID, self._OWN_SLUG, tmp_path)
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))

        lines = _claim_lines(capsys)

        assert len(lines) == 5
        assert lines[0] == 'decision=stand-down'
        assert lines[2:] == [
            f'holder_liveness={liveness}',
            f'slug={_LEASE}-{self._PID}',
            'holder_record=exited',
        ]

    def test_the_fail_open_path_prints_no_holder_record_line(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _link_pid(self._PID, self._OWN_SLUG, tmp_path)
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))

        def _boom(*_args: object, **_kwargs: object) -> session_leases.LeaseClaim:
            raise OSError('lease substrate on fire')

        monkeypatch.setattr(session_leases, 'claim_lease', _boom)

        lines = _claim_lines(capsys)

        assert lines[0] == 'decision=proceed'
        assert lines[2:] == [f'slug={_LEASE}-{self._PID}']


def _decision(**overrides: object) -> dr.DecisionRecord:
    base = dr.DecisionRecord(
        id='esc-4237-1',
        project='dark_factory',
        text='Adopt the plan?',
        filed_at='2026-09-25T12:00:00+00:00',
        escalations_dir='/queues/orch',
    )
    return dataclasses.replace(base, **overrides)


def _write_decision_raw(root: Path, body: dict[str, object]) -> None:
    path = dr.decision_path_for_id(str(body['id']), root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding='utf-8')


class TestDecisionRecordSlug:
    _SLUG = 'role-proj-uuid'

    def test_record_slug_round_trips(self) -> None:
        decision = _decision(session_id='watcher-df-51795', record_slug=self._SLUG)

        assert decision.to_dict()['record_slug'] == self._SLUG
        assert dr.DecisionRecord.from_dict(decision.to_dict()) == decision
        assert dr.DecisionRecord.from_json(decision.to_json()) == decision

    def test_record_slug_survives_the_registry(self, tmp_path: Path) -> None:
        dr.write_decision(_decision(record_slug=self._SLUG), root=tmp_path)

        [listed] = dr.list_decisions(root=tmp_path)

        assert listed.record_slug == self._SLUG

    def test_the_field_defaults_to_blank(self) -> None:
        assert _decision().record_slug == ''

    def test_a_legacy_body_parses_blank_and_keeps_its_session_id(self, tmp_path: Path) -> None:
        _write_decision_raw(
            tmp_path,
            {
                'id': 'esc-4237-1',
                'project': 'dark_factory',
                'text': 'Adopt the plan?',
                'filed_at': '2026-09-12T00:00:00+00:00',
                'session_id': 'watcher-df-51795',
                'escalations_dir': '/home/leo/src/dark-factory/data/escalations',
            },
        )

        [listed] = dr.list_decisions(root=tmp_path)

        assert listed.record_slug == ''
        assert listed.session_id == 'watcher-df-51795'

    def test_an_explicit_null_parses_blank(self) -> None:
        body = {**_decision().to_dict(), 'record_slug': None}

        assert dr.DecisionRecord.from_dict(body).record_slug == ''

    @pytest.mark.parametrize(
        ('record_slug', 'session_id', 'expected'),
        [
            (_SLUG, 'watcher-df-51795', _SLUG),
            ('', 'watcher-df-51795', 'watcher-df-51795'),
            ('', '', None),
            ('', None, None),
        ],
        ids=['record-slug-wins', 'session-id-fallback', 'both-blank', 'blank-and-none'],
    )
    def test_linked_session_slug(
        self, record_slug: str, session_id: str | None, expected: str | None
    ) -> None:
        decision = _decision(record_slug=record_slug, session_id=session_id)

        assert decision.linked_session_slug == expected

    def test_enrichment_keeps_an_existing_record_slug(self) -> None:
        existing = _decision(record_slug=self._SLUG)
        incoming = _decision(record_slug='the-second-filers-record')

        merged = dr.merge_decision_enrichment(existing, incoming)

        assert merged.record_slug == self._SLUG

    def test_enrichment_fills_a_blank_record_slug_like_session_id(self) -> None:
        existing = _decision(session_id=None, record_slug='')
        incoming = _decision(session_id='watcher-recon-2', record_slug=self._SLUG)

        merged = dr.merge_decision_enrichment(existing, incoming)

        assert merged.session_id == 'watcher-recon-2'
        assert merged.record_slug == self._SLUG

    @pytest.mark.parametrize('incoming_slug', ['the-restarted-watchers-record', ''])
    def test_a_same_queue_refile_takes_record_slug_verbatim(self, incoming_slug: str) -> None:
        existing = _decision(
            record_slug=self._SLUG,
            filed_at='2026-07-07T00:00:00+00:00',
            state=dr.DecisionState.DROPPED,
            manual_boost=7,
        )
        incoming = _decision(record_slug=incoming_slug, filed_at='2026-09-25T00:00:00+00:00')

        merged = dr.merge_same_queue_refile(existing, incoming)

        assert merged.record_slug == incoming_slug
        assert merged.filed_at == '2026-07-07T00:00:00+00:00'
        assert merged.state == dr.DecisionState.DROPPED
        assert merged.manual_boost == 7


def _registry(root: Path) -> dict[str, session_records.SessionRecord]:
    records = (session_records.read_record(d.name, root=root) for d in session_records.sessions_dir(root).iterdir())
    return {record.session_slug: record for record in records}


def _leave_claude_pid_unset(monkeypatch: pytest.MonkeyPatch, root: Path, pid: int) -> None:
    monkeypatch.delenv('CLAUDE_PID', raising=False)


def _set_claude_pid_without_a_pointer(monkeypatch: pytest.MonkeyPatch, root: Path, pid: int) -> None:
    monkeypatch.setenv('CLAUDE_PID', str(pid))


def _set_claude_pid_with_an_unvouched_pointer(
    monkeypatch: pytest.MonkeyPatch, root: Path, pid: int
) -> None:
    monkeypatch.setenv('CLAUDE_PID', str(pid))
    session_records.write_record(_record('another-sessions-record', owner_pid=pid + 1), root=root)
    session_records.write_session_pointer(pid, 'another-sessions-record', root=root)


class TestWriteDecisionRecordSlug:
    _PID = 4_237_600
    _RESTARTED_PID = 4_237_700
    _RESUMED = 7_614_700
    _ID = 'esc-4237-1'
    _FILED_ID = dr.qualify_decision_id('dark_factory', _ID)

    def _file(
        self,
        root: Path,
        capsys: pytest.CaptureFixture[str],
        *,
        queue: str = 'queue-a',
        session_id: str = f'watcher-df-{_PID}',
    ) -> tuple[str, dr.DecisionRecord]:
        capsys.readouterr()
        rc = sr.main(
            [
                'write-decision',
                '--id', self._ID,
                '--project', 'dark_factory',
                '--text', 'Adopt the plan?',
                '--session-id', session_id,
                '--escalations-dir', str(root / queue),
            ]
        )
        assert rc == 0
        path = dr.decision_path_for_id(self._FILED_ID, root=root)
        return capsys.readouterr().out, dr.DecisionRecord.from_json(path.read_text())

    def test_the_filers_own_record_is_stamped_beside_its_session_id(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        _link_pid(self._PID, 'watcher-own-record', tmp_path)
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))
        caplog.set_level(logging.DEBUG)

        _, decision = self._file(tmp_path, capsys)

        assert decision.record_slug == 'watcher-own-record'
        assert decision.session_id == f'watcher-df-{self._PID}'
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    @pytest.mark.parametrize(
        ('arrange', 'names_the_pid'),
        [
            (_leave_claude_pid_unset, False),
            (_set_claude_pid_without_a_pointer, True),
            (_set_claude_pid_with_an_unvouched_pointer, True),
        ],
        ids=['unset', 'no-pointer', 'unvouched-pointer'],
    )
    def test_an_unresolvable_record_slug_still_files_blank_and_warns(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        caplog: pytest.LogCaptureFixture,
        arrange: Callable[[pytest.MonkeyPatch, Path, int], None],
        names_the_pid: bool,
    ) -> None:
        arrange(monkeypatch, tmp_path, self._PID)
        caplog.set_level(logging.DEBUG)

        out, decision = self._file(tmp_path, capsys)

        assert out == f'{self._FILED_ID}\n'
        assert decision.record_slug == ''
        [warning] = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert warning.name == sr.logger.name
        message = warning.getMessage()
        assert message.startswith(f'write-decision --id {self._ID} ')
        assert 'BLANK record_slug' in message
        assert session_identity.SESSION_PID_ENV in message
        assert str(self._PID) in message or not names_the_pid

    def test_a_hand_launched_watchers_decision_links_to_its_registry_record(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        sh.run_session_start(
            {'session_id': 'sess-watcher', 'cwd': _CWD},
            {},
            root=tmp_path,
            process_tree=claude_process_tree(self._PID),
        )
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))

        _, decision = self._file(tmp_path, capsys, session_id=f'watcher-df-{self._PID}')
        sessions_by_slug = _registry(tmp_path)

        assert decision.linked_session_slug in sessions_by_slug
        assert decision.session_id not in sessions_by_slug

    def test_a_resumed_hand_launched_watchers_decision_links_to_its_registry_record(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        slug = _pre_pointer_record(tmp_path, {})
        sh.run_stop(
            _T3_HOOK_INPUT, {}, root=tmp_path, process_tree=claude_process_tree(self._RESUMED)
        )
        monkeypatch.setenv('CLAUDE_PID', str(self._RESUMED))

        _, decision = self._file(tmp_path, capsys, session_id=f'watcher-df-{self._RESUMED}')

        assert decision.record_slug == slug
        assert decision.linked_session_slug in _registry(tmp_path)

    def test_a_cross_queue_filing_fills_a_blank_record_slug(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.delenv('CLAUDE_PID', raising=False)
        _, first = self._file(tmp_path, capsys, queue='queue-a')
        _link_pid(self._PID, 'the-second-filers-record', tmp_path)
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))

        _, enriched = self._file(tmp_path, capsys, queue='queue-b')

        assert first.record_slug == ''
        assert enriched.record_slug == 'the-second-filers-record'

    def test_a_same_queue_refile_after_a_restart_links_the_restarted_session(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _link_pid(self._PID, 'the-old-watchers-record', tmp_path)
        _link_pid(self._RESTARTED_PID, 'the-restarted-watchers-record', tmp_path)
        monkeypatch.setenv('CLAUDE_PID', str(self._PID))
        _, first = self._file(tmp_path, capsys)
        monkeypatch.setenv('CLAUDE_PID', str(self._RESTARTED_PID))

        _, refiled = self._file(
            tmp_path, capsys, session_id=f'watcher-df-{self._RESTARTED_PID}'
        )

        assert first.record_slug == 'the-old-watchers-record'
        assert refiled.record_slug == 'the-restarted-watchers-record'
