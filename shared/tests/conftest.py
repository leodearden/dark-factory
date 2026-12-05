"""pytest configuration — ensure local src takes precedence over installed package."""
import importlib
import sys
from pathlib import Path
from types import ModuleType

# Suite-wide git isolation (task 3355, incident esc-3072-3).  The verify lane
# runs `cd shared && uv run pytest tests/`, which makes rootdir the SUBPROJECT —
# the repo-root conftest.py is never loaded, so each test-root conftest wires
# the defence itself.  APPEND the repo root, never insert(0, ...): at sys.path[0]
# it would make the subproject directories resolve as namespace packages
# pointing at the project folder instead of src/<pkg>/, beating the inserts below.
if str(REPO_ROOT := Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from df_pytest_cost_class import arm_cost_class_enforcement
from df_pytest_isolation import (
    arm_leaked_drain_process_guard,
    arm_test_root_isolation,
    arm_usage_gate_sweep_confinement,
    reject_unsafe_basetemp,
)
from df_verify_cache_plugin import arm_verify_cache_plugin

# Insert this worktree's src directory at the front of sys.path so that
# `import shared` loads the local (possibly modified) code rather than
# whatever editable install the shared .venv has pinned to the main tree.
_SRC = Path(__file__).parent.parent / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_TESTS_DIR = Path(__file__).parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))
# Helpers this suite shares with tests/repo_guards/, which inserts the same
# directory (the orchestrator/tests/cross_suite_helpers precedent, task 8507).
_CROSS_SUITE_HELPERS_DIR = _TESTS_DIR / 'cross_suite_helpers'
if str(_CROSS_SUITE_HELPERS_DIR) not in sys.path:
    sys.path.insert(0, str(_CROSS_SUITE_HELPERS_DIR))

import pytest  # noqa: E402
from _cross_account_evidence import PAIR_OVERRIDE_VAR  # noqa: E402
from _oauth_accounts import ALL_TOKEN_LETTERS  # noqa: E402

from shared import usage_gate  # noqa: E402
from shared.pytest_fake_clock import (  # noqa: E402  # debt: ticket tkt_0RX7VH710F56TR7A4GHW9M6WNK
    fake_clock as fake_clock,
)
from shared.pytest_secret_env import (  # noqa: E402  # debt: ticket tkt_0RX7VH710F56TR7A4GHW9M6WNK
    scrub_secret_env as scrub_secret_env,
)


def pytest_configure(config):
    """Refuse an unsafe --basetemp (esc-3072-3); arm the suite-wide defences and UsageGate sweep confinement."""
    reject_unsafe_basetemp(config)
    arm_test_root_isolation(config)
    arm_cost_class_enforcement(config)
    arm_verify_cache_plugin(config)
    arm_leaked_drain_process_guard(config)
    arm_usage_gate_sweep_confinement(config, usage_gate)


@pytest.fixture
def reload_module_under_env(monkeypatch):
    """Reload a consumer module under a controlled fake environ.

    Yields ``reload(module_name, **tokens)`` -> the reloaded module.  Every
    ``CLAUDE_OAUTH_TOKEN_*`` letter and the pair-override var are cleared first,
    so the machine's real ``.env`` (which has A..G all set) cannot leak in and
    make these assertions environment-dependent.  Neither the letter set nor the
    override var name is restated here: both are imported from the module that
    owns them, so this fixture cannot become the next drifting copy.

    That clearing happens BEFORE ``import_module``, not merely before ``reload``,
    and the order is load-bearing: even the module's FIRST — cold — import
    already runs under the fake environ, so no import-time side effect (a
    ``warnings.warn``, a module-level pair resolution) can escape into a caller's
    ``catch_warnings`` / ``pytest.warns`` region.  This matters because ``_reload``
    is called from inside the test body, where such a region is already open —
    unlike the pre-consolidation ``reload_integration_module``, which imported
    during fixture SETUP and so dodged the hazard only by accident.

    Shared by every test module in this directory (visible via ``conftest.py``):
    ``test_cli_invoke_integration`` and
    ``test_startup_completion_fixtures`` via ``test_oauth_accounts.py``, and
    ``test_cli_invoke_integration`` via ``test_cross_account_evidence.py``.

    Reloading mutates the module object other collected items may hold, so on
    teardown the real environment is restored (``monkeypatch.undo()`` FIRST,
    since this fixture finalises BEFORE monkeypatch's own teardown) and every
    module touched is reloaded once more under it — no reload side effect
    escapes to other collected items.
    """
    reloaded: list[ModuleType] = []

    def _reload(module_name: str, **tokens: str) -> ModuleType:
        for ch in ALL_TOKEN_LETTERS:
            monkeypatch.delenv(f'CLAUDE_OAUTH_TOKEN_{ch}', raising=False)
        monkeypatch.delenv(PAIR_OVERRIDE_VAR, raising=False)
        for name, value in tokens.items():
            monkeypatch.setenv(name, value)
        module = importlib.import_module(module_name)
        if module not in reloaded:
            reloaded.append(module)
        return importlib.reload(module)

    try:
        yield _reload
    finally:
        monkeypatch.undo()
        for module in reloaded:
            importlib.reload(module)
