"""``config/checkout_anchor.py::resolve_data_dir`` is the one place the server and ``maintenance_service`` name the data dir.

Task 5462.  Every server-side store lives under the directory it returns, so
it must be absolute and anchored at the checkout, never the process CWD.
"""

from pathlib import Path
from unittest.mock import MagicMock

from _fm_helpers import pydantic_spec

from fused_memory.config.checkout_anchor import CHECKOUT_ROOT, resolve_data_dir
from fused_memory.config.schema import FusedMemoryConfig, ReconciliationConfig


def _config(reconciliation) -> MagicMock:
    config = MagicMock(spec_set=pydantic_spec(FusedMemoryConfig))
    config.reconciliation = reconciliation
    return config


def test_the_configured_data_dir_is_returned_as_a_path(tmp_path):
    resolved = resolve_data_dir(_config(ReconciliationConfig(data_dir=str(tmp_path))))

    assert isinstance(resolved, Path)
    assert resolved == tmp_path


def test_a_relative_value_that_bypassed_the_validator_is_anchored_at_use(
    monkeypatch, tmp_path
):
    """An in-place mutation or a hand-built double never met the schema validator."""
    monkeypatch.chdir(tmp_path)

    assert resolve_data_dir(_config(MagicMock(data_dir='rel/recon'))) == CHECKOUT_ROOT / 'rel' / 'recon'


def test_the_default_config_resolves_to_a_reconciliation_subdir_of_data():
    """The fallback branch once resolved to ``data/``, disagreeing with the schema default."""
    resolved = resolve_data_dir(FusedMemoryConfig())

    assert resolved.is_absolute()
    assert resolved.parts[-2:] == ('data', 'reconciliation')
