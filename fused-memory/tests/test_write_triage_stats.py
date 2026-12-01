"""Tests for write_triage_stats.py — the write-triage reader scorer's interval statistics.

The script is loaded by path (``scripts/`` is not a package), lazily through
``_mod()``. The Wilson and kappa expectations are literal oracle values,
computed independently with the textbook formulas (z = 1.96, four places).
"""
from __future__ import annotations

import functools
import math
import random
import types
from pathlib import Path
from typing import Any

import pytest
from _fm_helpers import load_script_module

SCRIPT_PATH = Path(__file__).parent.parent / 'scripts' / 'write_triage_stats.py'


@functools.cache
def _mod() -> types.ModuleType:
    return load_script_module(SCRIPT_PATH, mod_name='write_triage_stats')


def _unit(stratum: str, numerator: float, denominator: float = 1.0) -> Any:
    return _mod().StratumUnit(stratum=stratum, numerator=numerator, denominator=denominator)


def _oracle_interval95(
    units: list[Any], weights: dict[str, float], *, resamples: int, seed: int,
) -> list[float]:
    names = sorted({unit.stratum for unit in units})
    members = {name: [unit for unit in units if unit.stratum == name] for name in names}
    draws = random.Random(seed)
    ratios = []
    for _ in range(resamples):
        picked = [
            unit for name in names
            for unit in draws.choices(members[name], k=len(members[name]))
        ]
        ratios.append(
            sum(weights[unit.stratum] * unit.numerator for unit in picked)
            / sum(weights[unit.stratum] * unit.denominator for unit in picked)
        )
    ratios.sort()
    return [round(ratios[math.ceil(percent * resamples / 100) - 1], 4) for percent in (2.5, 97.5)]


class TestRate:
    def test_is_hits_over_total_to_four_places(self) -> None:
        assert _mod().rate(1, 3) == 0.3333

    def test_an_empty_sample_has_no_rate(self) -> None:
        assert _mod().rate(0, 0) is None


class TestWilson95:
    @pytest.mark.parametrize(('hits', 'total', 'expected'), [
        (19, 38, [0.3485, 0.6515]),
        (0, 10, [0.0, 0.2775]),
        (52, 372, [0.1082, 0.1787]),
        (10, 10, [0.7225, 1.0]),
    ])
    def test_matches_the_textbook_interval(
        self, hits: int, total: int, expected: list[float],
    ) -> None:
        assert _mod().wilson95(hits, total) == expected

    def test_an_empty_sample_has_no_interval(self) -> None:
        assert _mod().wilson95(0, 0) is None


class TestWilsonBounds:
    @pytest.mark.parametrize(('share', 'n', 'expected'), [
        (9 / 15, 15, (0.357464427565077, 0.8017577191740534)),
        (13 / 15, 15, (0.6211750079348376, 0.9626395301086407)),
    ])
    def test_is_the_unrounded_textbook_interval(
        self, share: float, n: int, expected: tuple[float, float],
    ) -> None:
        assert _mod().wilson_bounds(share, n) == expected

    def test_is_a_pair_of_floats(self) -> None:
        bounds = _mod().wilson_bounds(0.5, 10)
        assert isinstance(bounds, tuple)
        assert [type(bound) for bound in bounds] == [float, float]

    def test_is_clamped_to_the_unit_interval(self) -> None:
        assert _mod().wilson_bounds(0.0, 20)[0] == 0.0
        assert _mod().wilson_bounds(1.0, 10)[1] == 1.0

    def test_takes_a_non_integer_n_and_an_explicit_z(self) -> None:
        low, high = _mod().wilson_bounds(0.125, 6.4, z=1.959963984540054)
        assert (round(low, 4), round(high, 4)) == (0.0191, 0.5123)

    @pytest.mark.parametrize(('share', 'n'), [(0.0, 0), (0.5, -1)])
    def test_a_non_positive_n_is_refused(self, share: float, n: int) -> None:
        with pytest.raises(ValueError, match=f'n={n}'):
            _mod().wilson_bounds(share, n)

    @pytest.mark.parametrize('share', [-0.1, 1.5])
    def test_a_share_outside_the_unit_interval_is_refused(self, share: float) -> None:
        with pytest.raises(ValueError, match=f'share={share}, n=10'):
            _mod().wilson_bounds(share, 10)


class TestNearestRank95:
    def test_is_the_2_5th_and_97_5th_nearest_rank_to_four_places(self) -> None:
        assert _mod().nearest_rank95([k / 7 for k in range(40)]) == [0.0, 5.4286]

    def test_an_empty_input_is_refused(self) -> None:
        with pytest.raises(ValueError):
            _mod().nearest_rank95([])


class TestNearestRank:
    @pytest.mark.parametrize(('percent', 'expected'), [(50, 2), (95, 4), (100, 4), (25, 1)])
    def test_is_the_smallest_value_with_percent_at_or_below_it(
        self, percent: float, expected: int,
    ) -> None:
        assert _mod().nearest_rank([1, 2, 3, 4], percent) == expected

    def test_percent_zero_is_the_smallest_value(self) -> None:
        assert _mod().nearest_rank([1, 2, 3, 4], 0) == 1


class TestCohenKappa:
    def test_matches_the_textbook_kappa(self) -> None:
        pairs = (
            [(True, True)] * 20 + [(True, False)] * 5
            + [(False, True)] * 10 + [(False, False)] * 15
        )
        assert _mod().cohen_kappa(pairs) == 0.4

    def test_perfect_agreement_on_mixed_labels_is_one(self) -> None:
        assert _mod().cohen_kappa([(True, True), (False, False), (True, True)]) == 1.0

    def test_no_pairs_has_no_kappa(self) -> None:
        assert _mod().cohen_kappa([]) is None

    def test_a_single_shared_label_has_no_kappa(self) -> None:
        assert _mod().cohen_kappa([(True, True)] * 7) is None


class TestStratifiedRatio:
    def test_weights_each_stratum_by_its_weight(self) -> None:
        units = [_unit('a', 1), _unit('a', 0), _unit('b', 1), _unit('b', 1)]
        # (3 * 1 + 1 * 2) / (3 * 2 + 1 * 2)
        assert _mod().stratified_ratio(units, {'a': 3.0, 'b': 1.0}) == 0.625

    def test_a_zero_weighted_denominator_has_no_ratio(self) -> None:
        assert _mod().stratified_ratio([_unit('a', 0, 0)], {'a': 1.0}) is None

    def test_no_units_has_no_ratio(self) -> None:
        assert _mod().stratified_ratio([], {'a': 1.0}) is None

    def test_a_stratum_without_a_weight_is_refused(self) -> None:
        with pytest.raises(ValueError, match='z'):
            _mod().stratified_ratio([_unit('z', 1)], {'a': 1.0})


class TestStratifiedBootstrap95:
    _UNITS = (
        [('a', 1)] * 15 + [('a', 0)] * 5
        + [('b', 1)] * 5 + [('b', 0)] * 15
    )

    def _units(self) -> list[Any]:
        return [_unit(stratum, num) for stratum, num in self._UNITS]

    def test_the_same_seed_gives_the_same_interval(self) -> None:
        stats = _mod()
        first = stats.stratified_bootstrap95(
            self._units(), {'a': 1.0, 'b': 1.0}, resamples=500, seed=11,
        )
        second = stats.stratified_bootstrap95(
            self._units(), {'a': 1.0, 'b': 1.0}, resamples=500, seed=11,
        )
        assert first == second
        assert first is not None and first[0] <= first[1]

    def test_identical_units_give_a_point_interval(self) -> None:
        units = [_unit('a', 1, 2) for _ in range(5)] + [_unit('b', 2, 4) for _ in range(3)]
        assert _mod().stratified_bootstrap95(
            units, {'a': 1.0, 'b': 4.0}, resamples=200, seed=1,
        ) == [0.5, 0.5]

    def test_a_heavier_stratum_pulls_the_interval_towards_it(self) -> None:
        stats = _mod()
        even = stats.stratified_bootstrap95(
            self._units(), {'a': 1.0, 'b': 1.0}, resamples=2000, seed=3,
        )
        heavy_a = stats.stratified_bootstrap95(
            self._units(), {'a': 10.0, 'b': 1.0}, resamples=2000, seed=3,
        )
        assert even is not None and heavy_a is not None
        assert heavy_a[0] > even[0]
        assert heavy_a[1] > even[1]

    def test_resampling_stays_within_each_stratum(self) -> None:
        units = [_unit('a', 1) for _ in range(4)] + [_unit('b', 0) for _ in range(4)]
        assert _mod().stratified_bootstrap95(
            units, {'a': 1.0, 'b': 3.0}, resamples=300, seed=5,
        ) == [0.25, 0.25]

    def test_draws_each_stratum_in_name_order_from_one_seeded_generator(self) -> None:
        units = self._units()
        weights = {'a': 2.0, 'b': 1.0}
        expected = _oracle_interval95(units, weights, resamples=400, seed=9)
        assert _mod().stratified_bootstrap95(units, weights, resamples=400, seed=9) == expected

    def test_a_second_interval_over_a_drawn_layout_draws_nothing_more(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        stats = _mod()
        draws = 0
        original = random.Random.random

        def counting(generator: random.Random) -> float:
            nonlocal draws
            draws += 1
            return original(generator)

        monkeypatch.setattr(random.Random, 'random', counting)
        random.Random(1).choices(range(3), k=3)
        assert draws == 3

        weights = {'a': 1.0, 'b': 2.0}
        first = (
            [_unit('a', num) for num in (1, 0, 1, 1, 0, 0, 1)]
            + [_unit('b', num) for num in (0, 1, 1, 0)]
        )
        second = (
            [_unit('a', num) for num in (0, 0, 1, 0, 1, 0, 0)]
            + [_unit('b', 1) for _ in range(4)]
        )
        stats.stratified_bootstrap95(first, weights, resamples=50, seed=20261128)
        draws = 0
        stats.stratified_bootstrap95(second, weights, resamples=50, seed=20261128)
        assert draws == 0

    def test_another_seed_over_a_drawn_layout_gives_that_seeds_interval(self) -> None:
        stats = _mod()
        units = self._units()
        weights = {'a': 1.0, 'b': 2.0}
        expected = {
            seed: _oracle_interval95(units, weights, resamples=300, seed=seed)
            for seed in (17, 18)
        }
        assert expected[17] != expected[18]

        for seed in (17, 18):
            assert stats.stratified_bootstrap95(
                units, weights, resamples=300, seed=seed,
            ) == expected[seed]

    def test_a_second_interval_over_a_drawn_layout_reads_its_own_terms(self) -> None:
        stats = _mod()
        weights = {'a': 1.0, 'b': 3.0}
        first = (
            [_unit('a', num) for num in (1, 0, 1, 0, 1, 1, 0, 0, 1)]
            + [_unit('b', num) for num in (1, 0, 0, 0, 1, 0)]
        )
        second = (
            [_unit('a', num, 2) for num in (2, 0, 0, 1, 0, 0, 2, 1, 0)]
            + [_unit('b', num) for num in (0, 1, 0, 1, 0, 1)]
        )
        first_expected = _oracle_interval95(first, weights, resamples=300, seed=13)
        second_expected = _oracle_interval95(second, weights, resamples=300, seed=13)
        assert first_expected != second_expected

        assert stats.stratified_bootstrap95(first, weights, resamples=300, seed=13) == first_expected
        assert stats.stratified_bootstrap95(second, weights, resamples=300, seed=13) == second_expected

    def test_a_single_unit_has_a_point_interval(self) -> None:
        assert _mod().stratified_bootstrap95(
            [_unit('a', 1, 2)], {'a': 1.0}, resamples=50, seed=1,
        ) == [0.5, 0.5]

    def test_no_units_has_no_interval(self) -> None:
        assert _mod().stratified_bootstrap95([], {'a': 1.0}, resamples=100, seed=1) is None

    def test_a_zero_weighted_denominator_in_every_draw_has_no_interval(self) -> None:
        units = [_unit('a', 0, 0), _unit('a', 0, 0)]
        assert _mod().stratified_bootstrap95(
            units, {'a': 1.0}, resamples=100, seed=1,
        ) is None
