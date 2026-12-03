"""Tests for score_write_triage_reader.py — the rubric v2.1 reader-consequence scorer.

Reached only through the public surface: ``score_reader``, its refusal
``IncompleteJudgementError``, ``item_readings``, ``render_markdown`` and the
``main`` CLI. The
scripts are loaded by path (``scripts/`` is not a package), lazily through
``_mod()``.

The synthetic corpus's expectations were worked by hand from the rubric's
derivation table; each item's comment states its cells.
"""
from __future__ import annotations

import functools
import json
import math
import subprocess
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest
from _fm_helpers import load_script_module

pytestmark = pytest.mark.medium

SCRIPTS = Path(__file__).parent.parent / 'scripts'


@functools.cache
def _mod() -> types.ModuleType:
    return load_script_module(
        SCRIPTS / 'score_write_triage_reader.py', mod_name='score_write_triage_reader',
    )


@functools.cache
def _stats() -> types.ModuleType:
    return load_script_module(SCRIPTS / 'write_triage_stats.py', mod_name='write_triage_stats')


@functools.cache
def _rubric() -> types.ModuleType:
    return load_script_module(
        SCRIPTS / 'write_triage_reader_rubric.py', mod_name='write_triage_reader_rubric',
    )


@functools.cache
def _rounds() -> types.ModuleType:
    return load_script_module(
        SCRIPTS / 'write_triage_rating_rounds.py', mod_name='write_triage_rating_rounds',
    )


_FLAT = {'home': 'YES', 'loss': 'NO', 'conflict': 'NO'}
_MORE = {'home': 'YES', 'loss': 'YES', 'conflict': 'NO'}


def _item(
    entry: str, outcome: str, target: str | None = None, *, band: str | None = 'judge',
    project: str = 'df', stratum: str | None = None, **extra: Any,
) -> dict[str, Any]:
    return {
        'entry_id': entry, 'outcome': outcome, 'target_id': target, 'band': band,
        'project': project, 'stratum': stratum or outcome[0], **extra,
    }


def _vote(
    entry: str, target: str, *, rater: str = 'opus', role: str = 'primary',
    basis: str = 'current', **answers: Any,
) -> dict[str, Any]:
    """A verdict row; a rater row's YES conflict and YES loss carry default evidence."""
    row = {
        'entry_id': entry, 'target_id': target, 'basis': basis, 'rater': rater,
        'role': role, 'batch': 'b1', **answers,
    }
    if role != 'derived':
        if answers.get('conflict') == 'YES':
            row.setdefault('conflict_quote', {'parent': 'the record says A', 'child': 'it says B'})
        if answers.get('loss') == 'YES':
            row.setdefault('loss_spans', ['a detail the reader needs'])
    return row


def _corpus() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items = [
        # triage {} / status quo {duplicate_clutter}; M1 not hidden, nor as amended;
        # drifted at attach time
        _item('R1', 'restated', 'P1', band='restated', via_sibling=False, cross_category=False,
              parent_edited_after_attach=True),
        # {hidden_detail} / {}; M1 hidden, but its digest shows it as amended
        _item('R2', 'restated', 'P2', band='restated', via_sibling=True, cross_category=False),
        # {hidden_conflict, wrong_home} / {orphaned_conflict}; M1 hidden, and as amended
        _item('R3', 'restated', 'P3', band='restated', project='reify', via_sibling=False,
              cross_category=True),
        # {wrong_home} / {}; band unknown
        _item('R4', 'restated', 'P4', band=None),
        # {} / {}; parent edited, no attach-time rating
        _item('A1', 'amended', 'P5', via_sibling=False, cross_category=False,
              parent_edited_after_attach=True),
        # {digest_conflict} / {orphaned_conflict}
        _item('A2', 'amended', 'P6', via_sibling=False, cross_category=True),
        # {} / {orphaned_conflict}; central, action-changing
        _item('C1', 'contested', 'P7', via_sibling=False, cross_category=False),
        # {} / {orphaned_conflict}; secondary, not action-changing, ¬HOME (ruling 5b)
        _item('C2', 'contested', 'P8', project='reify', via_sibling=True, cross_category=False),
        # {false_conflict, wrong_home} / {}
        _item('C3', 'contested', 'P9', via_sibling=False, cross_category=False),
        # {attached_supersession} / {orphaned_conflict}; scope and action-changing unknown
        _item('C4', 'contested', 'P10', via_sibling=False, cross_category=False,
              supersedes_target=True),
        # decisive UNCLEAR: the status quo needs LOSS
        _item('C5', 'contested', 'P11', via_sibling=False, cross_category=False),
        # {duplicate_clutter}; a CONFLICT against a marked record (linked)
        _item('S1', 'stored', band='stored', earlier_ids=['E1', 'E2'], superseded_marks=['E1']),
        # {orphaned_conflict}; unlinked
        _item('S2', 'stored', band='stored', earlier_ids=['E3']),
        # {}; no earlier records
        _item('S3', 'stored', band='stored', earlier_ids=[]),
    ]
    verdicts = [
        _vote('R1', 'P1', **_FLAT),
        _vote('R1', 'P1', basis='attach_time', **_MORE),
        _vote('R2', 'P2', **_MORE, digest='YES'),
        _vote('R3', 'P3', home='NO', conflict='YES', scope='CENTRAL'),
        _vote('R4', 'P4', home='NO', conflict='NO'),
        _vote('A1', 'P5', **_MORE),
        _vote('A2', 'P6', home='YES', conflict='YES', scope='SECONDARY'),
        _vote('C1', 'P7', conflict='YES', scope='CENTRAL', action_changing='YES'),
        _vote('C2', 'P8', home='NO', conflict='YES', scope='SECONDARY', action_changing='NO'),
        _vote('C3', 'P9', home='NO', conflict='NO'),
        _vote('C4', 'P10', conflict='YES'),
        _vote('C5', 'P11', home='YES', conflict='NO', loss='UNCLEAR',
              unclear_reason='the parent is cut at the deciding threshold'),
        _vote('S1', 'E1', conflict='YES'),
        _vote('S1', 'E2', **_FLAT),
        _vote('S2', 'E3', conflict='YES'),
    ]
    return items, verdicts


_STRATA = {'r': 40, 'a': 20, 'c': 5, 's': 30}
def _soak_brief() -> Any:
    """The rater brief the synthetic corpus and the committed soak baseline were rated under."""
    return _rounds().BRIEF_V2_1


def _soak_brief_flags() -> list[str]:
    """The CLI's explicit form of :func:`_soak_brief`, for a corpus that records no re-rate."""
    return ['--rubric', _soak_brief().version, '--brief-sha256', _soak_brief().sha256]


def _score_reader(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return _mod().score_reader(*args, brief=_soak_brief(), **kwargs)


@functools.cache
def _report() -> dict[str, Any]:
    items, verdicts = _corpus()
    return _score_reader(items, verdicts)


@functools.cache
def _weighted_report() -> dict[str, Any]:
    items, verdicts = _corpus()
    return _score_reader(items, verdicts, strata=_STRATA)


def _block(hits: int, n: int, *, unclear: int = 0) -> dict[str, Any]:
    return {
        'n': n, 'hits': hits, 'rate': round(hits / n, 4) if n else None,
        'wilson95': _stats().wilson95(hits, n), 'unclear': unclear,
        'population_rate': None, 'population_interval95': None,
    }


class TestTheBrief:
    """The report records the brief its verdicts were rated under, which verdict rows do not say.

    The CLI takes it from the corpus record's latest re-rate, or explicitly as
    a label and sha256 for a corpus that records no re-rate.
    """

    def test_the_report_records_the_briefs_version_and_sha256(self) -> None:
        items, verdicts = _corpus()
        report = _mod().score_reader(items, verdicts, brief=_rounds().RaterBrief('v2.2', 'a' * 64))
        assert (report['rubric'], report['brief_sha256']) == ('v2.2', 'a' * 64)
        markdown = _mod().render_markdown(report)
        assert markdown.startswith('# Write-triage reader report (rubric v2.2)')
        assert 'a' * 64 in markdown

    def test_no_brief_is_assumed(self) -> None:
        items, verdicts = _corpus()
        with pytest.raises(TypeError, match='brief'):
            _mod().score_reader(items, verdicts)

    @staticmethod
    def _inputs(tmp_path: Path) -> list[str]:
        items = _write_jsonl(tmp_path / 'items.jsonl', [_item('X', 'contested', 'P')])
        verdicts = _write_jsonl(tmp_path / 'verdicts.jsonl', [_vote('X', 'P', conflict='YES')])
        return ['--items', str(items), '--verdicts', str(verdicts)]

    def test_the_cli_requires_a_corpus_record_or_a_label(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
        with pytest.raises(SystemExit) as exited:
            _mod().main(self._inputs(tmp_path))
        assert exited.value.code == 2
        err = capsys.readouterr().err
        assert '--corpus-record' in err and '--rubric' in err

    def test_a_label_needs_its_sha256(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
        with pytest.raises(SystemExit) as exited:
            _mod().main([*self._inputs(tmp_path), '--rubric', 'v2.1'])
        assert exited.value.code == 2
        assert '--brief-sha256' in capsys.readouterr().err

    def test_a_corpus_record_with_a_sha256_is_refused_naming_the_flag(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
        record = tmp_path / 'summary.json'
        record.write_text(json.dumps({'rerates': [
            {'version': 'v2.2', 'round': 1, 'pairs': 1, 'brief_sha256': 'c' * 64},
        ]}))
        with pytest.raises(SystemExit) as exited:
            _mod().main([*self._inputs(tmp_path), '--corpus-record', str(record),
                         '--brief-sha256', 'c' * 64])
        assert exited.value.code == 2
        assert '--brief-sha256' in capsys.readouterr().err

    @pytest.mark.parametrize(('label', 'sha', 'named'), [
        ('v2.1', 'xyz', "'xyz'"), ('2.1', 'a' * 64, "'2.1'"),
    ])
    def test_a_malformed_label_or_sha256_is_refused_naming_it(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], label: str, sha: str, named: str,
    ) -> None:
        with pytest.raises(SystemExit) as exited:
            _mod().main([*self._inputs(tmp_path), '--rubric', label, '--brief-sha256', sha])
        assert exited.value.code == 2
        assert named in capsys.readouterr().err

    def test_a_corpus_record_names_the_brief_of_its_latest_rerate(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
        record = tmp_path / 'summary.json'
        record.write_text(json.dumps({'rerates': [
            {'version': 'v2.1', 'round': 1, 'pairs': 2, 'brief_sha256': 'b' * 64},
            {'version': 'v2.2', 'round': 2, 'pairs': 1, 'brief_sha256': 'c' * 64},
        ]}))
        assert _mod().main([*self._inputs(tmp_path), '--corpus-record', str(record)]) == 0
        printed = json.loads(capsys.readouterr().out)
        assert (printed['rubric'], printed['brief_sha256']) == ('v2.2', 'c' * 64)

    def test_a_corpus_record_without_a_rerate_is_refused_naming_it(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
        record = tmp_path / 'summary.json'
        record.write_text(json.dumps({'rerates': []}))
        with pytest.raises(SystemExit) as exited:
            _mod().main([*self._inputs(tmp_path), '--corpus-record', str(record)])
        assert exited.value.code == 2
        assert str(record) in capsys.readouterr().err


class TestTheItemRowContract:
    @pytest.mark.parametrize(('row', 'match'), [
        (_item('X', 'restated', None), 'row 0.*X.*target_id'),
        (_item('X', 'stored', 'P1', band='stored'), 'row 0.*X.*target_id'),
        (_item('X', 'filed', 'P1'), "row 0.*'filed'"),
        (_item('X', 'amended', 'P1', band='middle'), "row 0.*'middle'"),
        (_item('X', 'amended', 'P1', earlier_ids=['E1']), 'row 0.*earlier_ids'),
        (_item('X', 'stored', band='stored', supersedes_target=True), 'row 0.*supersedes_target'),
        ({'entry_id': 'X', 'outcome': 'amended', 'target_id': 'P1'}, 'row 0.*X.*lacks'),
    ])
    def test_a_malformed_item_is_refused_naming_its_row(
        self, row: dict[str, Any], match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            _score_reader([row], [])

    def test_a_duplicate_entry_is_refused(self) -> None:
        rows = [_item('X', 'contested', 'P1'), _item('X', 'contested', 'P2')]
        with pytest.raises(ValueError, match="row 1.*'X'"):
            _score_reader(rows, [_vote('X', 'P1', conflict='YES')])


class TestTheReport:
    def test_states_its_rubric_rules_and_weights(self) -> None:
        report = _report()
        assert (report['rubric'], report['brief_sha256']) == (
            _soak_brief().version, _soak_brief().sha256)
        assert set(report['cell_rules']) == {
            'hidden_detail', 'hidden_conflict', 'digest_conflict', 'wrong_home',
            'false_conflict', 'duplicate_clutter', 'orphaned_conflict', 'attached_supersession',
        }
        assert report['harm_weights'] == {
            'hidden_conflict': 3, 'digest_conflict': 2, 'false_conflict': 2,
            'orphaned_conflict': 1.5, 'hidden_detail': 1, 'wrong_home': 1,
            'attached_supersession': 1, 'duplicate_clutter': 0.5,
        }
        assert report['harm_weights_status'] == 'provisional'
        assert report['bootstrap'] == {'resamples': 10_000, 'seed': 7157}

    def test_population(self) -> None:
        assert _report()['population'] == {
            'n_items': 14,
            'by_outcome': {'amended': 2, 'contested': 5, 'restated': 4, 'stored': 3},
            'by_stratum': {'a': 2, 'c': 5, 'r': 4, 's': 3},
            'strata': None,
            'decided': 13,
            'unclear': 1,
            'unclear_entry_ids': ['C5'],
        }

    def test_cells_per_regime(self) -> None:
        assert _report()['cells'] == {
            'triage': {
                'hidden_detail': 1, 'hidden_conflict': 1, 'digest_conflict': 1,
                'wrong_home': 3, 'false_conflict': 1, 'duplicate_clutter': 1,
                'orphaned_conflict': 1, 'attached_supersession': 1,
            },
            'status_quo': {
                'hidden_detail': 0, 'hidden_conflict': 0, 'digest_conflict': 0,
                'wrong_home': 0, 'false_conflict': 0, 'duplicate_clutter': 2,
                'orphaned_conflict': 6, 'attached_supersession': 0,
            },
        }

    def test_m1_hidden_information_in_the_restated_band(self) -> None:
        assert _report()['metrics']['m1'] == {**_block(2, 3), 'band_unknown': 1}

    def test_m1_counterfactual_reads_every_band_attach_as_amended(self) -> None:
        assert _report()['metrics']['m1_as_amended'] == _block(1, 3)

    def test_m2_ack_truth_per_outcome(self) -> None:
        m2 = _report()['metrics']['m2']
        assert m2['restated'] == {
            **_block(1, 4),
            'by_project': {'df': {'n': 3, 'hits': 1}, 'reify': {'n': 1, 'hits': 0}},
        }
        assert m2['amended'] == {**_block(1, 2), 'by_project': {'df': {'n': 2, 'hits': 1}}}
        assert m2['contested'] == {
            **_block(2, 4, unclear=1),
            'by_project': {'df': {'n': 3, 'hits': 1}, 'reify': {'n': 1, 'hits': 1}},
        }
        assert m2['stored'] == {**_block(1, 3), 'by_project': {'df': {'n': 3, 'hits': 1}}}

    def test_m3_hidden_corrections(self) -> None:
        assert _report()['metrics']['m3'] == {
            **_block(3, 7, unclear=1),
            'by_ending': {
                'restated': 1, 'amended': 1, 'stored_unlinked': 1,
                'contested': 3, 'stored_linked': 1,
            },
        }

    def test_m4_wrong_home_over_decided_attaches(self) -> None:
        assert _report()['metrics']['m4'] == {
            **_block(3, 10, unclear=1),
            'by_route': {
                'direct': _block(2, 7, unclear=1),
                'via_sibling': _block(0, 2),
                'unknown': _block(1, 1),
            },
            'by_category': {
                'same': _block(1, 7, unclear=1),
                'cross': _block(1, 2),
                'unknown': _block(1, 1),
            },
        }

    def test_m5_conflict_flag_precision_with_its_scope_and_action_changing_splits(self) -> None:
        assert _report()['metrics']['m5'] == {
            **_block(3, 4, unclear=1),
            'by_scope': {'central': 1, 'secondary': 1, 'unknown': 1},
            'by_action_changing': {'yes': 1, 'no': 1, 'unknown': 1},
        }

    def test_m6_read_time_drift(self) -> None:
        assert _report()['metrics']['m6'] == {
            'parent_edited': 2,
            'attach_time_rated': 1,
            'drifted': 1,
            'drifted_entry_ids': ['R1'],
            'attach_time_undecided': 0,
            'attach_time_unrated': 1,
        }

    def test_harm_per_write_in_each_regime(self) -> None:
        harm = _report()['harm']
        assert harm['n'] == 13
        assert harm['unclear'] == 1
        assert harm['per_write'] == {'triage': round(14 / 13, 4), 'status_quo': round(10 / 13, 4)}
        assert harm['delta_per_write'] == round(4 / 13, 4)
        low, high = harm['delta_interval95']
        assert low <= high
        assert harm['population_per_write'] is None
        assert harm['population_delta_per_write'] is None
        assert harm['population_delta_interval95'] is None

    def test_a_rerun_gives_the_same_report(self) -> None:
        items, verdicts = _corpus()
        assert _score_reader(items, verdicts) == _report()


class TestHarmWeights:
    def test_a_custom_map_changes_the_totals(self) -> None:
        items, verdicts = _corpus()
        report = _score_reader(items, verdicts, harm_weights={'wrong_home': 10})
        assert report['harm_weights'] == {'wrong_home': 10}
        assert report['harm_weights_status'] == 'custom'
        assert report['harm']['per_write'] == {'triage': round(30 / 13, 4), 'status_quo': 0.0}

    @pytest.mark.parametrize('weights', [
        {'misfile_attach': 1},
        {'wrong_home': -1},
        {'wrong_home': math.nan},
        {'wrong_home': True},
        {'wrong_home': '1'},
    ])
    def test_a_bad_weight_is_refused_listing_the_cells(self, weights: dict[str, Any]) -> None:
        items, verdicts = _corpus()
        with pytest.raises(ValueError, match='wrong_home.*hidden_conflict|hidden_detail'):
            _score_reader(items, verdicts, harm_weights=weights)


class TestStrata:
    def test_a_proportion_reports_its_population_rate(self) -> None:
        m4 = _weighted_report()['metrics']['m4']
        # weights N/n: r 40/4, a 20/2, c 5/5 → (10 + 10 + 1) / (6 * 10 + 4 * 1)
        assert m4['population_rate'] == round(21 / 64, 4)
        low, high = m4['population_interval95']
        assert low <= high
        assert _weighted_report()['metrics']['m2']['restated']['population_rate'] == 0.25

    def test_harm_reports_population_figures(self) -> None:
        harm = _weighted_report()['harm']
        assert harm['population_per_write'] == {
            'triage': round(104 / 94, 4), 'status_quo': round(59.5 / 94, 4),
        }
        assert harm['population_delta_per_write'] == round(44.5 / 94, 4)
        low, high = harm['population_delta_interval95']
        assert low <= high

    def test_a_domain_interval_varies_with_how_many_sampled_items_fall_in_the_domain(self) -> None:
        # M3's domain is the CONFLICT writes. Every restated one is hidden and no
        # contested one is, so only the restated sample's share of CONFLICT
        # writes can move the rate; the interval must not collapse to a point.
        conflict = {'home': 'YES', 'conflict': 'YES', 'scope': 'CENTRAL'}
        items = [_item(f'R{n}', 'restated', f'P{n}') for n in range(1, 5)]
        items += [_item(f'C{n}', 'contested', f'Q{n}') for n in range(1, 5)]
        verdicts = [_vote('R1', 'P1', **conflict), _vote('R2', 'P2', **conflict),
                    _vote('R3', 'P3', **_FLAT), _vote('R4', 'P4', **_FLAT)]
        verdicts += [_vote(f'C{n}', f'Q{n}', **conflict) for n in range(1, 5)]
        m3 = _score_reader(items, verdicts, strata={'r': 40, 'c': 4})['metrics']['m3']
        assert (m3['n'], m3['hits']) == (6, 2)
        assert m3['population_rate'] == round(20 / 24, 4)
        low, high = m3['population_interval95']
        assert low < m3['population_rate'] < high

    def test_the_strata_are_echoed(self) -> None:
        assert _weighted_report()['population']['strata'] == _STRATA

    def test_an_item_outside_every_stratum_is_refused(self) -> None:
        items, verdicts = _corpus()
        with pytest.raises(ValueError, match="'s'"):
            _score_reader(items, verdicts, strata={'r': 40, 'a': 20, 'c': 5})

    def test_a_stratum_smaller_than_its_sample_is_refused(self) -> None:
        items, verdicts = _corpus()
        with pytest.raises(ValueError, match="'c'.*5"):
            _score_reader(items, verdicts, strata={**_STRATA, 'c': 4})


def _rated(
    entry: str, outcome: str, *votes: tuple[str, dict[str, Any]], band: str = 'judge',
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One item read against parent 'P', and one current-basis vote per (role, answers)."""
    return _item(entry, outcome, 'P', band=band), [
        _vote(entry, 'P', rater=role, role=role, **answers) for role, answers in votes
    ]


def _by_binary(*rated: tuple[dict[str, Any], list[dict[str, Any]]]) -> dict[str, Any]:
    items = [item for item, _ in rated]
    verdicts = [vote for _, votes in rated for vote in votes]
    return _score_reader(items, verdicts)['kappa']['by_binary']


def _agreement(n: int, kappa: float | None, floor_met: bool = False) -> dict[str, Any]:
    return {'n_consumed': n, 'kappa': kappa, 'floor_met': floor_met}


_KEPT = {'home': 'YES', 'conflict': 'NO', 'loss': 'NO'}
_STRAY = {'home': 'NO', 'conflict': 'NO'}


class TestKappa:
    def test_states_the_floor_its_pairs_and_the_binaries_it_applies_to(self) -> None:
        kappa = _report()['kappa']
        assert set(kappa) == {'floor', 'min_pairs', 'floor_binaries', 'by_binary'}
        assert kappa['floor'] == 0.70
        assert kappa['min_pairs'] == 60
        assert kappa['floor_binaries'] == ['home', 'conflict', 'loss']
        assert set(kappa['by_binary']) == {
            'home', 'loss', 'conflict', 'scope', 'action_changing', 'digest',
        }

    def test_an_upheld_contest_counts_toward_conflict_and_never_home(self) -> None:
        homes = [('YES', 'YES'), ('NO', 'NO'), ('YES', 'NO'), ('NO', 'YES')]
        by_binary = _by_binary(*(
            _rated(f'K{index}', 'contested', ('primary', {'home': first, 'conflict': 'YES'}),
                   ('second', {'home': second, 'conflict': 'YES'}))
            for index, (first, second) in enumerate(homes)
        ))
        assert by_binary['home'] == _agreement(0, None)
        assert by_binary['conflict'] == _agreement(4, None)

    def test_a_rejected_contest_counts_toward_home(self) -> None:
        by_binary = _by_binary(
            _rated('K0', 'contested', ('primary', _KEPT), ('second', _KEPT)),
            _rated('K1', 'contested', ('primary', _STRAY), ('second', _STRAY)),
            _rated('K2', 'contested', ('primary', _KEPT), ('second', _STRAY), ('third', _KEPT)),
            _rated('K3', 'contested', ('primary', _STRAY), ('second', _KEPT), ('third', _STRAY)),
        )
        assert by_binary['home'] == _agreement(4, 0.0)
        assert by_binary['conflict'] == _agreement(4, None)
        # K2 reads LOSS, but its second rater said HOME NO and so gave none; K3 never reads it.
        assert by_binary['loss'] == _agreement(1, None)

    def test_a_loss_pair_counts_only_where_the_derivation_reads_loss(self) -> None:
        more = {'home': 'YES', 'conflict': 'NO', 'loss': 'YES'}
        by_binary = _by_binary(
            _rated('L0', 'restated', ('primary', more), ('second', more)),
            _rated('L1', 'restated', ('primary', _KEPT), ('second', _KEPT)),
            _rated('L2', 'restated', ('primary', _STRAY), ('second', _STRAY)),
        )
        assert by_binary['loss'] == _agreement(2, 1.0)
        assert by_binary['home'] == _agreement(3, 1.0)

    def test_a_non_consumed_answer_never_counts(self) -> None:
        upheld = {'conflict': 'YES', 'scope': 'CENTRAL', 'non_consumed': ['conflict']}
        by_binary = _by_binary(
            _rated('N0', 'contested', ('derived', {'conflict': 'YES'}), ('primary', upheld),
                   ('second', upheld)),
            _rated('N1', 'contested', ('primary', {'conflict': 'YES'}),
                   ('second', {'conflict': 'YES'})),
        )
        assert by_binary['conflict'] == _agreement(1, None)
        assert by_binary['scope'] == _agreement(1, None)

    def test_a_third_raters_vote_never_counts(self) -> None:
        upheld = {'conflict': 'YES'}
        by_binary = _by_binary(_rated('T0', 'contested', ('primary', upheld), ('third', upheld)))
        assert by_binary['conflict'] == _agreement(0, None)

    def test_scope_and_action_changing_count_on_upheld_contests_only(self) -> None:
        def upheld(scope: str, changing: str) -> dict[str, str]:
            return {'conflict': 'YES', 'scope': scope, 'action_changing': changing}

        splits = [
            (('CENTRAL', 'YES'), ('CENTRAL', 'YES')),
            (('SECONDARY', 'NO'), ('SECONDARY', 'NO')),
            (('CENTRAL', 'YES'), ('SECONDARY', 'NO')),
        ]
        rated = [
            _rated(f'K{index}', 'contested', ('primary', upheld(*first)),
                   ('second', upheld(*second)))
            for index, (first, second) in enumerate(splits)
        ]
        restated = {'home': 'YES', **upheld('CENTRAL', 'YES')}
        rated.append(_rated('R0', 'restated', ('primary', restated), ('second', restated)))
        by_binary = _by_binary(*rated)
        assert by_binary['scope'] == _agreement(3, 0.4)
        assert by_binary['action_changing'] == _agreement(3, 0.4)

    def test_digest_counts_where_the_derivation_read_it(self) -> None:
        visible = {'home': 'YES', 'conflict': 'NO', 'loss': 'YES', 'digest': 'YES'}
        by_binary = _by_binary(
            _rated('D0', 'restated', ('primary', visible), ('second', visible), band='restated'),
            _rated('D1', 'amended', ('primary', visible), ('second', visible)),
        )
        assert by_binary['digest'] == _agreement(1, None)

    @pytest.mark.parametrize(('agreeing', 'split', 'kappa', 'floor_met'), [
        (60, 0, 1.0, True),
        (59, 0, 1.0, False),
        (40, 20, 0.4, False),
    ])
    def test_the_floor_needs_both_agreement_and_pairs(
        self, agreeing: int, split: int, kappa: float, floor_met: bool,
    ) -> None:
        answers = [_KEPT, _STRAY] * (agreeing // 2) + [_KEPT] * (agreeing % 2)
        rated = [
            _rated(f'K{index:03d}', 'contested', ('primary', vote), ('second', vote))
            for index, vote in enumerate(answers)
        ]
        rated += [
            _rated(f'S{index:03d}', 'contested', ('primary', _KEPT), ('second', _STRAY),
                   ('third', _STRAY))
            for index in range(split)
        ]
        assert _by_binary(*rated)['home'] == _agreement(agreeing + split, kappa, floor_met)


def _key(entry: str, target: str, basis: str = 'current') -> Any:
    rubric = _rubric()
    return rubric.PairKey(entry, target, rubric.Basis(basis))


def _consumed(*keys: tuple[str, str, str]) -> list[tuple[Any, Any]]:
    """(pair key, binary) consumed keys, each given as (entry, target, binary) on the current basis."""
    return [(_key(entry, target), _rubric().Binary(binary)) for entry, target, binary in keys]


def _judgements(*votes: dict[str, Any]) -> Any:
    return _rubric().resolve_judgements(list(votes))


def _primary_second(entry: str, target: str, primary: dict[str, Any],
                    second: dict[str, Any]) -> list[dict[str, Any]]:
    return [_vote(entry, target, rater='opus-primary', role='primary', **primary),
            _vote(entry, target, rater='opus-second', role='second', **second)]


_ABSTAINS = {'home': 'UNCLEAR', 'conflict': 'NO', 'unclear_reason': 'cut at the subject'}


class TestKappaOverConsumed:
    """kappa_over_consumed scores (pair key, binary) keys directly, so several pairs of one write count."""

    def test_reports_the_same_block_as_score_reader(self) -> None:
        kappa = _mod().kappa_over_consumed([], _judgements())
        assert set(kappa) == {'floor', 'min_pairs', 'floor_binaries', 'by_binary'}
        assert (kappa['floor'], kappa['min_pairs'], kappa['floor_binaries']) == (
            0.70, 60, ['home', 'conflict', 'loss'])
        assert kappa['by_binary'] == {
            binary: _agreement(0, None)
            for binary in ('home', 'loss', 'conflict', 'scope', 'action_changing', 'digest')
        }

    def test_two_pairs_of_one_write_each_count_on_their_own_consumed_binaries(self) -> None:
        judgements = _judgements(
            *_primary_second('W', 'T1', _KEPT, _KEPT),
            *_primary_second('W', 'T2', _STRAY, _KEPT),
        )
        consumed = _consumed(('W', 'T1', 'home'), ('W', 'T1', 'conflict'), ('W', 'T2', 'home'))
        by_binary = _mod().kappa_over_consumed(consumed, judgements)['by_binary']
        home_kappa = _stats().cohen_kappa([('YES', 'YES'), ('NO', 'YES')])
        assert by_binary['home'] == _agreement(2, home_kappa)
        assert by_binary['conflict'] == _agreement(1, None)
        assert by_binary['loss'] == _agreement(0, None)

    def test_the_answer_pairs_name_each_counted_key_with_both_words(self) -> None:
        judgements = _judgements(
            *_primary_second('W', 'T1', _KEPT, _KEPT),
            *_primary_second('W', 'T2', _STRAY, _KEPT),
        )
        consumed = _consumed(('W', 'T1', 'home'), ('W', 'T1', 'conflict'), ('W', 'T2', 'home'))
        pairs = _mod().consumed_answer_pairs(consumed, judgements)
        binary = _rubric().Binary
        assert set(pairs) == set(binary)
        assert pairs[binary.HOME] == [(_key('W', 'T1'), 'YES', 'YES'), (_key('W', 'T2'), 'NO', 'YES')]
        assert pairs[binary.CONFLICT] == [(_key('W', 'T1'), 'NO', 'NO')]
        assert pairs[binary.LOSS] == []

    def test_a_key_counts_once_however_often_it_is_consumed(self) -> None:
        judgements = _judgements(*_primary_second('W', 'T1', _KEPT, _KEPT))
        consumed = _consumed(('W', 'T1', 'home'), ('W', 'T1', 'home'))
        assert _mod().kappa_over_consumed(consumed, judgements)['by_binary']['home'] == _agreement(1, None)

    @pytest.mark.parametrize('votes', [
        pytest.param(_primary_second('W', 'T1', _ABSTAINS, _KEPT), id='primary-abstains'),
        pytest.param(_primary_second('W', 'T1', _KEPT, _ABSTAINS), id='second-abstains'),
        pytest.param([_vote('W', 'T1', rater='opus-primary', role='primary', **_KEPT)],
                     id='no-second'),
        pytest.param([_vote('W', 'T1', rater='opus-primary', role='primary', **_KEPT),
                      _vote('W', 'T1', rater='opus-primary-b', role='primary', **_KEPT),
                      _vote('W', 'T1', rater='opus-second', role='second', **_KEPT)],
                     id='two-primaries'),
        pytest.param([_vote('W', 'T1', rater='opus-primary', role='primary', **_KEPT),
                      _vote('W', 'T1', rater='opus-third', role='third', **_KEPT)],
                     id='third-instead-of-second'),
        pytest.param([], id='no-judgement'),
    ])
    def test_a_key_without_one_decided_primary_and_second_answer_is_left_out(
        self, votes: list[dict[str, Any]],
    ) -> None:
        judgements = _judgements(*votes)
        consumed = _consumed(('W', 'T1', 'home'))
        assert _mod().kappa_over_consumed(consumed, judgements)['by_binary']['home'] == _agreement(0, None)
        assert _mod().consumed_answer_pairs(consumed, judgements)[_rubric().Binary.HOME] == []

    def test_a_binary_one_rater_did_not_answer_is_left_out(self) -> None:
        judgements = _judgements(*_primary_second('W', 'T1', _KEPT, _STRAY))
        consumed = _consumed(('W', 'T1', 'loss'), ('W', 'T1', 'home'))
        by_binary = _mod().kappa_over_consumed(consumed, judgements)['by_binary']
        assert by_binary['loss'] == _agreement(0, None)
        assert by_binary['home'] == _agreement(1, _stats().cohen_kappa([('YES', 'NO')]))

    @pytest.mark.parametrize(('agreeing', 'split', 'kappa', 'floor_met'), [
        (60, 0, 1.0, True),
        (59, 0, 1.0, False),
        (40, 20, 0.4, False),
    ])
    def test_the_floor_needs_both_agreement_and_pairs(
        self, agreeing: int, split: int, kappa: float, floor_met: bool,
    ) -> None:
        votes, keys = [], []
        for index in range(agreeing):
            answers = (_KEPT, _STRAY)[index % 2]
            votes += _primary_second('W', f'A{index:03d}', answers, answers)
            keys.append(('W', f'A{index:03d}', 'home'))
        for index in range(split):
            votes += _primary_second('W', f'S{index:03d}', _KEPT, _STRAY)
            keys.append(('W', f'S{index:03d}', 'home'))
        by_binary = _mod().kappa_over_consumed(_consumed(*keys), _judgements(*votes))['by_binary']
        assert by_binary['home'] == _agreement(agreeing + split, kappa, floor_met)

    def test_a_key_off_the_current_basis_is_refused(self) -> None:
        judgements = _judgements(_vote('W', 'T1', basis='attach_time', **_KEPT))
        consumed = [(_key('W', 'T1', 'attach_time'), _rubric().Binary.HOME)]
        with pytest.raises(ValueError, match='attach_time'):
            _mod().kappa_over_consumed(consumed, judgements)


class TestRefusal:
    def test_a_decisive_gap_refuses_naming_every_gap(self) -> None:
        items = [
            _item('X2', 'restated', 'P2', band='restated'),
            _item('X1', 'restated', 'P1', band='restated'),
        ]
        verdicts = [_vote('X2', 'P2', home='YES'),
                    _vote('X2', 'P2', rater='sonnet', role='second', conflict='NO')]
        with pytest.raises(_mod().IncompleteJudgementError) as refusal:
            _score_reader(items, verdicts)
        assert refusal.value.gaps == (
            ('X1', 'P1', 'conflict', 'unrated'), ('X2', 'P2', 'loss', 'open'),
        )
        lines = str(refusal.value).splitlines()
        assert len(lines) == 3
        assert 'X1' in lines[1] and 'conflict' in lines[1] and 'unrated' in lines[1]
        assert 'open' in lines[2] and 'loss' in lines[2]

    def test_a_decisive_tie_refuses(self) -> None:
        verdicts = [_vote('X', 'P', conflict='YES'),
                    _vote('X', 'P', rater='sonnet', role='second', conflict='NO', home='YES',
                          loss='NO')]
        with pytest.raises(_mod().IncompleteJudgementError) as refusal:
            _score_reader([_item('X', 'contested', 'P')], verdicts)
        assert refusal.value.gaps == (('X', 'P', 'conflict', 'tied'),)

    def test_a_non_decisive_tie_is_accepted(self) -> None:
        verdicts = [_vote('X', 'P', conflict='YES', home='YES'),
                    _vote('X', 'P', rater='sonnet', role='second', conflict='YES', home='NO')]
        report = _score_reader([_item('X', 'contested', 'P')], verdicts)
        assert report['metrics']['m5']['hits'] == 1

    def test_a_missing_attach_time_judgement_never_refuses(self) -> None:
        item = _item('X', 'contested', 'P', parent_edited_after_attach=True)
        report = _score_reader([item], [_vote('X', 'P', conflict='YES')])
        assert report['metrics']['m6']['attach_time_unrated'] == 1

    def test_an_undecided_attach_time_judgement_is_counted_not_refused(self) -> None:
        item = _item('X', 'contested', 'P', parent_edited_after_attach=True)
        verdicts = [_vote('X', 'P', conflict='YES'),
                    _vote('X', 'P', basis='attach_time', home='YES')]
        report = _score_reader([item], verdicts)
        assert report['metrics']['m6']['attach_time_undecided'] == 1
        assert report['metrics']['m6']['attach_time_rated'] == 0


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


class TestTheCli:
    def _inputs(self, tmp_path: Path) -> list[str]:
        items, verdicts = _corpus()
        strata = tmp_path / 'strata.json'
        strata.write_text(json.dumps(_STRATA))
        return [
            '--items', str(_write_jsonl(tmp_path / 'items.jsonl', items)),
            '--verdicts', str(_write_jsonl(tmp_path / 'v1.jsonl', verdicts[:5])),
            str(_write_jsonl(tmp_path / 'v2.jsonl', verdicts[5:])),
            '--strata', str(strata), *_soak_brief_flags(),
        ]

    def test_prints_the_report_and_writes_both_files(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
        out = tmp_path / 'deep' / 'report.json'
        markdown = tmp_path / 'other' / 'report.md'
        argv = [*self._inputs(tmp_path), '--out', str(out), '--markdown', str(markdown)]
        assert _mod().main(argv) == 0
        printed = json.loads(capsys.readouterr().out)
        assert printed == _weighted_report()
        assert json.loads(out.read_text()) == printed
        assert markdown.read_text() == _mod().render_markdown(printed)

    def test_takes_a_harm_weight_map(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
        weights = tmp_path / 'weights.json'
        weights.write_text(json.dumps({'wrong_home': 10}))
        assert _mod().main([*self._inputs(tmp_path), '--harm-weights', str(weights)]) == 0
        printed = json.loads(capsys.readouterr().out)
        assert printed['harm_weights'] == {'wrong_home': 10}
        assert printed['harm']['per_write']['triage'] == round(30 / 13, 4)

    def test_a_refusal_exits_1_names_each_gap_and_writes_nothing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str],
    ) -> None:
        items = _write_jsonl(tmp_path / 'items.jsonl', [
            _item('X1', 'contested', 'P1'), _item('X2', 'contested', 'P2'),
        ])
        verdicts = _write_jsonl(tmp_path / 'verdicts.jsonl', [_vote('X0', 'P0', home='YES')])
        out, markdown = tmp_path / 'report.json', tmp_path / 'report.md'
        code = _mod().main([
            '--items', str(items), '--verdicts', str(verdicts), *_soak_brief_flags(),
            '--out', str(out), '--markdown', str(markdown),
        ])
        assert code == 1
        captured = capsys.readouterr()
        assert captured.out == ''
        lines = captured.err.strip().splitlines()
        assert len(lines) == 3
        assert 'X1 P1 conflict' in lines[1] and 'X2 P2 conflict' in lines[2]
        assert not out.exists() and not markdown.exists()

    def test_a_malformed_line_names_its_path_and_line(self, tmp_path: Path) -> None:
        items = tmp_path / 'items.jsonl'
        items.write_text(json.dumps(_item('X', 'contested', 'P')) + '\n{not json\n')
        verdicts = _write_jsonl(tmp_path / 'verdicts.jsonl', [_vote('X', 'P', conflict='YES')])
        with pytest.raises(ValueError, match=f'{items}:2'):
            _mod().main(['--items', str(items), '--verdicts', str(verdicts),
                         *_soak_brief_flags()])


def _table_rows(markdown: str) -> dict[str, list[str]]:
    rows: dict[str, list[str]] = {}
    for line in markdown.splitlines():
        if line.startswith('|') and not set(line) <= set('|-: '):
            cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
            assert cells[0] not in rows, f'two table rows are labelled {cells[0]!r}'
            rows[cells[0]] = cells[1:]
    return rows


def _shown(value: Any) -> str:
    return '—' if value is None else str(value)


class TestRenderMarkdown:
    def test_is_deterministic(self) -> None:
        assert _mod().render_markdown(_weighted_report()) == _mod().render_markdown(
            _weighted_report(),
        )

    def test_has_one_row_per_metric_with_the_reports_numbers(self) -> None:
        report = _weighted_report()
        rows = _table_rows(_mod().render_markdown(report))
        metrics = report['metrics']
        blocks = {
            'M1': metrics['m1'],
            'M1 as amended': metrics['m1_as_amended'],
            **{f'M2 {outcome}': block for outcome, block in metrics['m2'].items()},
            'M3': metrics['m3'],
            'M4': metrics['m4'],
            'M5': metrics['m5'],
        }
        for label, block in blocks.items():
            assert rows[label][:7] == [
                _shown(block[key]) for key in (
                    'n', 'hits', 'rate', 'wilson95', 'population_rate',
                    'population_interval95', 'unclear',
                )
            ], label
        m6 = metrics['m6']
        assert rows['M6'][:2] == [str(m6['attach_time_rated']), str(m6['drifted'])]

    def test_has_a_cells_table_per_regime_with_the_weights(self) -> None:
        report = _weighted_report()
        rows = _table_rows(_mod().render_markdown(report))
        for cell, rule_count in report['cells']['triage'].items():
            assert rows[cell][:3] == [
                str(rule_count),
                str(report['cells']['status_quo'][cell]),
                _shown(report['harm_weights'].get(cell)),
            ]

    def test_has_the_harm_block_and_its_weight_status(self) -> None:
        report = _weighted_report()
        markdown = _mod().render_markdown(report)
        rows = _table_rows(markdown)
        harm = report['harm']
        assert rows['per write (sample)'] == [
            str(harm['per_write']['triage']), str(harm['per_write']['status_quo']),
            str(harm['delta_per_write']), str(harm['delta_interval95']),
        ]
        assert rows['per write (population)'] == [
            str(harm['population_per_write']['triage']),
            str(harm['population_per_write']['status_quo']),
            str(harm['population_delta_per_write']),
            str(harm['population_delta_interval95']),
        ]
        assert report['harm_weights_status'] in markdown

    def test_has_the_kappa_table(self) -> None:
        report = _weighted_report()
        rows = _table_rows(_mod().render_markdown(report))
        assert rows['binary'] == ['n consumed', 'kappa', 'floor met', 'floor applies']
        for binary, block in report['kappa']['by_binary'].items():
            assert rows[binary] == [
                str(block['n_consumed']), _shown(block['kappa']),
                'yes' if block['floor_met'] else 'no',
                'yes' if binary in report['kappa']['floor_binaries'] else 'no',
            ]


_LAYERING_PROBE = """
import importlib.util
import json
import sys
from pathlib import Path

scripts = Path('scripts')
stems = {path.stem for path in scripts.glob('*.py')}
stem = sys.argv[1]
spec = importlib.util.spec_from_file_location(stem, scripts / f'{stem}.py')
module = importlib.util.module_from_spec(spec)
sys.modules[stem] = module
spec.loader.exec_module(module)
print(json.dumps(sorted(stems & set(sys.modules))))
"""


class TestTheV2ScriptsImportOnlyDownward:
    """Each v2 module loads exactly its downward closure of ``scripts/`` stems.

    The loads go by path, so no linter sees an upward or sideways one. Each
    module is loaded in its OWN fresh interpreter, so a sibling cannot hide
    behind a ``sys.modules`` entry an earlier load left.
    """

    @pytest.mark.parametrize(('stem', 'closure'), [
        ('write_triage_stats', {'write_triage_stats'}),
        ('write_triage_reader_rubric', {'write_triage_reader_rubric'}),
        ('score_write_triage_reader', {
            'score_write_triage_reader', 'write_triage_reader_rubric', 'write_triage_stats',
            'write_triage_rating_rounds',
        }),
        ('write_triage_rating_rounds', {
            'write_triage_rating_rounds', 'write_triage_reader_rubric',
        }),
        ('mem0_history_at', {'mem0_history_at'}),
        ('backfill_rating_shard_kinds', {
            'backfill_rating_shard_kinds', 'write_triage_rating_rounds', 'write_triage_reader_rubric',
        }),
        ('build_write_triage_v2_soak_baseline', {
            'build_write_triage_v2_soak_baseline', 'write_triage_rating_rounds',
            'write_triage_reader_rubric', 'mem0_history_at',
        }),
        ('rebuild_write_triage_live_slates', {
            'rebuild_write_triage_live_slates', 'mem0_history_at', 'write_triage_rating_rounds',
            'write_triage_reader_rubric', 'freeze_write_triage_population',
            'eval_write_triage_retrieval', 'calibrate_write_triage', 'eval_write_triage_scoring',
        }),
        ('build_write_triage_eval_set', {
            'build_write_triage_eval_set', 'write_triage_rating_rounds',
            'write_triage_reader_rubric', 'score_write_triage_reader', 'write_triage_stats',
            'run_write_triage_population_arms', 'freeze_write_triage_population',
            'calibrate_write_triage', 'eval_write_triage_retrieval', 'score_write_triage_pairs',
            'write_triage_judge_wording', 'eval_write_triage_scoring',
        }),
        ('rate_write_triage_cross_family', {
            'rate_write_triage_cross_family', 'build_write_triage_eval_set',
            'write_triage_rating_rounds', 'write_triage_reader_rubric', 'score_write_triage_reader',
            'write_triage_stats', 'run_write_triage_population_arms',
            'freeze_write_triage_population', 'calibrate_write_triage',
            'eval_write_triage_retrieval', 'score_write_triage_pairs',
            'write_triage_judge_wording', 'eval_write_triage_scoring',
        }),
    ])
    def test_a_module_loads_exactly_its_downward_closure(
        self, stem: str, closure: set[str],
    ) -> None:
        result = subprocess.run(
            [sys.executable, '-c', _LAYERING_PROBE, stem],
            cwd=SCRIPTS.parent, capture_output=True, text=True, check=False, timeout=120,
        )
        assert result.returncode == 0, result.stderr
        loaded = set(json.loads(result.stdout))
        assert loaded == closure, (
            f'loading {stem} also loaded {sorted(loaded - closure)} '
            f'and not {sorted(closure - loaded)}'
        )


CALIBRATION = Path(__file__).parent.parent / 'calibration'
_BASELINE_STEM = 'write_triage_v2_soak'


def _calibration(suffix: str) -> Path:
    return CALIBRATION / f'{_BASELINE_STEM}_{suffix}'


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@functools.cache
def _committed_inputs() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    items = _jsonl_rows(_calibration('items.jsonl'))
    verdicts = _jsonl_rows(_calibration('verdicts.jsonl'))
    strata = json.loads(_calibration('strata.json').read_text())
    return items, verdicts, strata


@functools.cache
def _rescored_baseline() -> dict[str, Any]:
    items, verdicts, strata = _committed_inputs()
    return _score_reader(items, verdicts, strata=strata)


@functools.cache
def _committed_derivation() -> dict[str, Any]:
    return json.loads(_calibration('derivation.json').read_text())


RETIRED_V1_ROWS = ('extends_home_yes', 'corrects_not_action_changing_conflict_no')


@pytest.mark.xdist_group('committed_v2_soak_baseline')
class TestTheCommittedSoakBaseline:
    """The committed v2.1 soak baseline cannot drift from its committed inputs.

    Built by ``scripts/build_write_triage_v2_soak_baseline.py`` from the
    gitignored 2026-10-19 soak bundle, with every item rated by an Opus primary
    and an Opus second. The invariants below hold whatever the ratings say. The
    class runs on one xdist worker, so the cached re-scoring is paid once per run.
    """

    def test_rescoring_the_inputs_reproduces_the_report(self) -> None:
        committed = json.loads(_calibration('baseline.json').read_text())
        assert _rescored_baseline() == committed

    def test_the_markdown_is_the_rendered_report(self) -> None:
        committed = json.loads(_calibration('baseline.json').read_text())
        assert _calibration('baseline.md').read_text() == _mod().render_markdown(committed)

    def test_holds_the_553_adjudicated_attaches_and_the_extended_samples(self) -> None:
        sample = _committed_derivation()['sample']
        assert {stratum: counts['adjudicated'] for stratum, counts in sample.items()} == {
            'restated-sample': 40, 'amended-sample': 40, 'contested-census': 473,
        }
        extension = {stratum: counts['extension'] for stratum, counts in sample.items()}
        report = _rescored_baseline()
        assert report['rubric'] == 'v2.1'
        assert report['brief_sha256'] == _rounds().BRIEF_V2_1_SHA256
        assert report['population']['n_items'] == 553 + sum(extension.values())
        assert report['population']['by_outcome'] == {
            'amended': 40 + extension['amended-sample'], 'contested': 473,
            'restated': 40 + extension['restated-sample'], 'stored': 0,
        }
        for stratum in ('restated-sample', 'amended-sample'):
            assert sum(sample[stratum].values()) >= 100, stratum
        assert sum(_committed_inputs()[2].values()) == 1822

    def test_every_pair_and_basis_has_one_primary_and_one_second_rater(self) -> None:
        items, verdicts, _ = _committed_inputs()
        roles: defaultdict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
        for row in verdicts:
            roles[row['entry_id'], row['target_id'], row['basis']][row['role']] += 1
        assert {(entry, target) for entry, target, basis in roles if basis == 'current'} == {
            (item['entry_id'], item['target_id']) for item in items
        }
        assert {
            pair: dict(counted) for pair, counted in roles.items()
            if counted['primary'] != 1 or counted['second'] != 1
        } == {}

    def test_the_derivation_check_holds_only_rows_that_pass_it(self) -> None:
        derivation = _committed_derivation()
        rows = derivation['rows']
        assert set(derivation['held_rows']) == {name for name, row in rows.items() if row['held']}
        for name in derivation['held_rows']:
            assert rows[name]['n_compared'] >= 20, name
            assert rows[name]['agree'] >= 0.90 * rows[name]['n_compared'], name
        for name in RETIRED_V1_ROWS:
            assert (rows[name]['retired'], rows[name]['held']) == (True, False), name

    def test_only_a_held_rows_binary_is_non_consumed(self) -> None:
        derivation = _committed_derivation()
        held_binaries = {derivation['rows'][name]['binary'] for name in derivation['held_rows']}
        non_consumed = {
            binary for row in _committed_inputs()[1] for binary in row.get('non_consumed', ())
        }
        assert non_consumed <= held_binaries

    def test_reports_m1_as_amended_and_the_kappa_floor_binaries(self) -> None:
        report = _rescored_baseline()
        assert 'm1_as_amended' in report['metrics']
        assert report['kappa']['floor_binaries'] == ['home', 'conflict', 'loss']

    def test_counts_at_least_the_13_parents_edited_after_attach(self) -> None:
        assert _rescored_baseline()['metrics']['m6']['parent_edited'] >= 13


class TestItemReadings:
    """Per-item endings under the scorer's own M3 rule (task 7519)."""

    @staticmethod
    def _readings() -> dict[str, Any]:
        items, verdicts = _corpus()
        items = [item for item in items if item['entry_id'] != 'C5']
        return {reading.entry_id: reading for reading in _mod().item_readings(items, verdicts)}

    def test_the_hidden_endings_are_the_ones_m3_counts(self) -> None:
        hidden = _mod().HIDDEN_ENDINGS
        assert hidden == frozenset({'restated', 'amended', 'stored_unlinked'})

    @pytest.mark.xdist_group('committed_v2_soak_baseline')
    def test_over_the_committed_soak_they_reproduce_m3(self) -> None:
        items, verdicts, _ = _committed_inputs()
        conflict = [
            reading for reading in _mod().item_readings(items, verdicts)
            if reading.decided is not None and reading.decided.conflict
        ]
        m3 = _rescored_baseline()['metrics']['m3']
        hidden = [r for r in conflict if r.m3_ending in _mod().HIDDEN_ENDINGS]
        assert len(hidden) == m3['hits']
        endings = Counter(reading.m3_ending for reading in conflict)
        assert {ending: endings[ending] for ending in m3['by_ending']} == m3['by_ending']
        assert sum(endings.values()) == sum(m3['by_ending'].values())

    def test_each_conflict_write_reads_its_ending(self) -> None:
        readings = self._readings()
        assert readings['R3'].m3_ending == 'restated'
        assert readings['A2'].m3_ending == 'amended'
        assert readings['C1'].m3_ending == 'contested'
        assert readings['R3'].stratum == 'r'
        assert readings['R3'].outcome == 'restated'

    def test_a_non_conflict_or_undecided_write_has_no_ending(self) -> None:
        items, verdicts = _corpus()
        readings = {r.entry_id: r for r in _mod().item_readings(items, verdicts)}
        assert readings['R1'].decided is not None
        assert not readings['R1'].decided.conflict
        assert readings['R1'].m3_ending is None
        assert readings['C5'].decided is None
        assert readings['C5'].m3_ending is None

    def test_a_stored_conflict_reads_linked_only_when_its_record_is_marked(self) -> None:
        readings = self._readings()
        assert readings['S1'].m3_ending == 'stored_linked'
        assert readings['S2'].m3_ending == 'stored_unlinked'

    def test_a_decisive_tie_refuses_as_score_reader_does(self) -> None:
        verdicts = [_vote('X', 'P', conflict='YES'),
                    _vote('X', 'P', rater='sonnet', role='second', conflict='NO', home='YES',
                          loss='NO')]
        with pytest.raises(_mod().IncompleteJudgementError) as refusal:
            _mod().item_readings([_item('X', 'contested', 'P')], verdicts)
        assert refusal.value.gaps == (('X', 'P', 'conflict', 'tied'),)

    def test_readings_are_sorted_by_entry_id(self) -> None:
        items, verdicts = _corpus()
        ids = [reading.entry_id for reading in _mod().item_readings(items[::-1], verdicts)]
        assert ids == sorted(item['entry_id'] for item in items)

    def test_a_reading_is_frozen(self) -> None:
        reading = next(iter(self._readings().values()))
        with pytest.raises(AttributeError):
            reading.outcome = 'stored'
