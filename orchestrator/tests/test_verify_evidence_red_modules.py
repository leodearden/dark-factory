"""Which modules a verify's units show red, as candidates for a narrowed main probe (task 12047)."""

from __future__ import annotations

from orchestrator.verify_evidence import (
    UnitOutcome,
    UnitTier,
    VerifyUnit,
    module_leg_unit,
    red_module_legs,
    red_modules,
)

_PREFIXES = frozenset({'A', 'B'})


def test_the_red_module_is_named_and_the_green_one_is_not():
    units = (module_leg_unit('A', 'test', 1), module_leg_unit('B', 'test', 0))

    assert red_modules(units, _PREFIXES) == frozenset({'A'})


def test_a_red_leg_of_every_kind_names_its_module():
    units = (module_leg_unit('A', 'lint', 1), module_leg_unit('B', 'type', 1))

    assert red_modules(units, _PREFIXES) == frozenset({'A', 'B'})


def test_all_green_outcomes_leave_nothing_to_narrow_to():
    units = (
        module_leg_unit('A', 'test', 0),
        VerifyUnit(unit='module:A:lint', tier=UnitTier.MODULE, key='k1', outcome=UnitOutcome.CACHE_HIT),
        VerifyUnit(unit='module:B:test', tier=UnitTier.MODULE, key='k2', outcome=UnitOutcome.WOULD_HIT),
        VerifyUnit(unit='module:B:type', tier=UnitTier.MODULE, key=None, outcome=UnitOutcome.UNAVAILABLE),
    )

    assert red_modules(units, _PREFIXES) is None


def test_no_units_leave_nothing_to_narrow_to():
    assert red_modules((), _PREFIXES) is None


def test_a_red_leg_of_a_module_outside_the_candidates_falls_back_to_the_full_plan():
    units = (module_leg_unit('A', 'test', 1), module_leg_unit('C', 'test', 1))

    assert red_modules(units, _PREFIXES) is None


def test_a_red_leg_of_the_global_commands_falls_back_to_the_full_plan():
    units = (module_leg_unit('A', 'test', 1), module_leg_unit(None, 'test', 1))

    assert red_modules(units, _PREFIXES) is None


def test_the_cache_trees_red_summary_names_no_module():
    tree = VerifyUnit(unit='tree', tier=UnitTier.TREE, key=None, outcome=UnitOutcome.RAN_RED)
    units = (module_leg_unit('A', 'test', 1), tree)

    assert red_modules(units, _PREFIXES) == frozenset({'A'})


def test_a_red_test_tier_unit_alone_names_no_module():
    test_unit = VerifyUnit(
        unit='A/tests/test_a.py::test_x', tier=UnitTier.TEST, key=None, outcome=UnitOutcome.RAN_RED,
    )

    assert red_modules((test_unit,), _PREFIXES) is None


def test_red_module_legs_names_only_the_red_module_tier_units():
    tree = VerifyUnit(unit='tree', tier=UnitTier.TREE, key=None, outcome=UnitOutcome.RAN_RED)
    units = (module_leg_unit('A', 'test', 1), module_leg_unit(None, 'lint', 1), module_leg_unit('B', 'test', 0), tree)

    assert red_module_legs(units) == frozenset({'module:A:test', module_leg_unit(None, 'lint', 1).unit})
