"""``shared.spawned_from``: the one reading of which parent a stored ``metadata.spawned_from`` names."""

from __future__ import annotations

import pytest

from shared.spawned_from import spawned_from_id


@pytest.mark.parametrize(('stored', 'canonical'), [
    (6592, '6592'),
    ('6592', '6592'),
    (' 6592 ', '6592'),
    ('task-x', 'task-x'),
    ('', None),
    ('   ', None),
    (None, None),
    (True, None),
    (False, None),
    ({'id': 6592}, None),
    (['6592'], None),
])
def test_spawned_from_id_maps_each_stored_shape_to_its_canonical_text(stored, canonical):
    assert spawned_from_id(stored) == canonical
