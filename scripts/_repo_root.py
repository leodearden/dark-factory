"""Put this checkout's root on ``sys.path``, where the repo-root test plugins live.

``scripts/``, a script's own directory, is the only path entry Python adds for
it. A script that imports a repo-root module such as ``df_pytest_cost_class``
binds the root first with ``import _repo_root as _repo_root``, the shape of
``_checkout``'s binding.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
