"""This repo's own ``dark-factory-orchestrator.yaml``, loaded for tests that pin to the shipped config.

Tests asserting that the shipped modules, manifests or plans agree with the
config read it through :func:`shipped_config`, so how the shipped config is
discovered has one home.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from orchestrator.config import OrchestratorConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def shipped_config(monkeypatch: pytest.MonkeyPatch) -> OrchestratorConfig:
    monkeypatch.setenv('ORCH_PROJECT_ROOT', str(REPO_ROOT))
    return load_config(REPO_ROOT / 'dark-factory-orchestrator.yaml')
