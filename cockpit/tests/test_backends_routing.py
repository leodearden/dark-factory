"""Tests for cockpit.backends.routing — which focus/arrange backend serves a display kind.

Imports go through the cockpit.backends package, the one surface the app
consumes, inline per test as the other backend test files do.
"""

from __future__ import annotations

import logging

import pytest


class TestBackendRouter:
    @pytest.mark.parametrize(
        ('kind', 'backend_name'),
        [('wm', 'WmBackend'), ('tmux', 'TmuxBackend'), ('t3', 'T3Backend')],
    )
    def test_each_routed_kind_gets_its_backend(self, kind, backend_name):
        import cockpit.backends as backends_pkg
        from cockpit.backends import BackendRouter

        router = BackendRouter()

        assert isinstance(router.backend_for(kind), getattr(backends_pkg, backend_name))

    def test_repeat_calls_for_a_kind_return_the_same_instance(self):
        from cockpit.backends import BackendRouter

        router = BackendRouter()

        for kind in ('wm', 'tmux', 't3', 'weird'):
            assert router.backend_for(kind) is router.backend_for(kind)

    def test_an_unrouted_kind_gets_the_unsupported_backend(self):
        from cockpit.backends import BackendRouter, UnsupportedKindBackend

        assert isinstance(BackendRouter().backend_for('weird'), UnsupportedKindBackend)


class TestUnsupportedKindBackend:
    def test_focus_is_an_explicit_failure_naming_the_kind(self, caplog):
        from cockpit.backends import DisplayTarget, UnsupportedKindBackend

        with caplog.at_level(logging.WARNING, logger='cockpit.backends.routing'):
            result = UnsupportedKindBackend().focus(DisplayTarget(kind='weird', wm_title='t'))

        assert result.ok is False
        assert 'weird' in result.note
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings
        assert all('weird' in r.getMessage() for r in warnings)

    def test_the_arrange_ops_are_quiet_no_ops(self, caplog):
        from cockpit.backends import DisplayTarget, UnsupportedKindBackend, Zone

        backend = UnsupportedKindBackend()
        target = DisplayTarget(kind='weird', wm_title='t')

        with caplog.at_level(logging.WARNING):
            backend.set_urgency(target, True)
            backend.reorder([target])
            backend.tile([target], Zone(x=0, y=0, width=100, height=100))

        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    def test_is_alive_is_false(self):
        from cockpit.backends import DisplayTarget, UnsupportedKindBackend

        assert UnsupportedKindBackend().is_alive(DisplayTarget(kind='weird', wm_title='t')) is False


class TestIsRoutedKind:
    @pytest.mark.parametrize(('kind', 'routed'), [('wm', True), ('tmux', True), ('t3', True), ('weird', False), ('', False)])
    def test_routed_kinds(self, kind, routed):
        from cockpit.backends import is_routed_kind

        assert is_routed_kind(kind) is routed

    def test_the_routed_kinds_are_exactly_the_registry_display_kinds(self):
        """A DisplayKind member added without a cockpit backend fails here, not at Enter."""
        from orchestrator.session_records import DisplayKind

        from cockpit.backends import is_routed_kind

        wire_kinds = {kind.value for kind in DisplayKind}
        candidates = {'wm', 'tmux', 't3', 'weird'} | wire_kinds

        assert {kind for kind in candidates if is_routed_kind(kind)} == wire_kinds
