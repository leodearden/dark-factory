"""Tests for orchestrator.mcp.host_config_paths (task 4573).

The module finds the host configuration paths (``~/.config`` and ``/etc``) a
plan's prose names, which no task lane can write.
"""
from __future__ import annotations

import pytest

from orchestrator.mcp.host_config_paths import (
    HOST_CONFIG_PATHS_KEY,
    HOST_CONFIG_PATHS_NOTE,
    annotate,
    host_config_paths,
    step_findings,
)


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


class TestStepFindingsAndAnnotate:
    _UNIT = '~/.config/systemd/user/x.service'

    def test_each_entry_id_maps_to_the_paths_its_description_names(self):
        entries = [
            {'id': 'pre-1', 'description': f'read {self._UNIT}'},
            {'id': 'step-1', 'description': f'install x {self._UNIT} and /etc/x.conf'},
        ]
        assert step_findings(entries) == {
            'pre-1': [self._UNIT],
            'step-1': [self._UNIT, '/etc/x.conf'],
        }

    def test_clean_non_dict_and_descriptionless_entries_are_absent(self):
        entries = [
            {'id': 'step-1', 'description': 'edit mod/a.py'},
            'not-a-dict',
            {'id': 'step-2', 'description': None},
            {'id': 'step-3'},
        ]
        assert step_findings(entries) == {}

    def test_findings_attach_the_paths_and_the_note_and_keep_other_keys(self):
        response = {'status': 'ok', 'step_id': 'step-1'}
        findings = {'step-1': [self._UNIT]}

        result = annotate(response, findings)

        assert result is response
        assert result == {
            'status': 'ok',
            'step_id': 'step-1',
            HOST_CONFIG_PATHS_KEY: {'paths': findings, 'note': HOST_CONFIG_PATHS_NOTE},
        }

    def test_no_findings_leaves_the_response_without_the_key(self):
        assert annotate({'status': 'ok'}, {}) == {'status': 'ok'}

    def test_the_wire_key_is_the_name_the_doc_gives(self):
        assert HOST_CONFIG_PATHS_KEY == 'host_config_paths'
