"""Tests for orchestrator.mcp.host_config_paths (task 4573).

The module finds the host configuration paths (``~/.config`` and ``/etc``) a
plan's prose names, which no task lane can write.
"""
from __future__ import annotations

import pytest

from orchestrator.mcp.host_config_paths import host_config_paths


class TestHostConfigPaths:
    def test_an_install_onto_a_user_unit_dir_is_reported_as_written(self):
        text = 'install -m 0644 scripts/x.service ~/.config/systemd/user/x.service'
        assert host_config_paths(text) == ('~/.config/systemd/user/x.service',)

    @pytest.mark.parametrize('path', [
        '$HOME/.config/systemd/user/x.service',
        '${HOME}/.config/systemd/user/',
        '/home/leo/.config/systemd/user/x.service',
    ])
    def test_every_spelling_of_home_is_reported_as_written(self, path: str):
        assert host_config_paths(path) == (path,)

    def test_the_xdg_default_expansion_reports_its_home_config(self):
        text = '${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user'
        assert host_config_paths(text) == ('$HOME/.config',)

    def test_a_system_etc_path_is_reported_as_written(self):
        text = 'sudo cp unit /etc/systemd/system/x.service'
        assert host_config_paths(text) == ('/etc/systemd/system/x.service',)

    def test_a_backticked_path_is_reported_without_its_backticks(self):
        text = 'copy it to `~/.config/systemd/user/x.service` and reload'
        assert host_config_paths(text) == ('~/.config/systemd/user/x.service',)

    @pytest.mark.parametrize('punctuation', ['.', ':', '!', '?'])
    def test_trailing_sentence_punctuation_is_stripped(self, punctuation: str):
        text = f'Then write ~/.config/systemd/user/x.service{punctuation}'
        assert host_config_paths(text) == ('~/.config/systemd/user/x.service',)

    def test_distinct_paths_are_reported_once_each_in_first_seen_order(self):
        unit = '~/.config/systemd/user/x.service'
        conf = '/etc/x.conf'
        text = f'write {unit}, then {conf}, then reload {unit}'
        assert host_config_paths(text) == (unit, conf)

    def test_an_in_repo_unit_template_edit_is_not_reported(self):
        """Task 4510's worked example of an in-repo template edit."""
        text = (
            'Edit scripts/legibility-trickle@.service to add '
            'Environment=LEGIBILITY_CLAUDE_BIN=/home/leo/.local/bin/claude'
        )
        assert host_config_paths(text) == ()

    @pytest.mark.parametrize('text', [
        '~/.local/bin/uv',
        '~/.cache/uv',
        '~/.claude/fleet/x',
        '/home/leo/src/dark-factory/.config/x',
        'docker/etc/app.conf',
        '/etcd/data',
        '~/.configure',
    ])
    def test_paths_outside_the_two_host_roots_are_not_reported(self, text: str):
        assert host_config_paths(text) == ()

    def test_empty_text_reports_nothing(self):
        assert host_config_paths('') == ()
