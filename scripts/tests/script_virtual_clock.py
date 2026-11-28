"""A virtual clock for restart-all-orchestrators.sh, whose deadlines read the
file ORCH_RESTART_MONOTONIC_CLOCK names and whose waits are `sleep`, so
virtual time advances only through the script's own sleeps.

A plain module like ``fake_systemctl``: conftest appends this directory to
``sys.path``, so consumers import it by bare name.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

MONOTONIC_CLOCK_KNOB = "ORCH_RESTART_MONOTONIC_CLOCK"

_SLEEP_SHIM_BODY = '''
import json
import os
import re
import sys
import tempfile


def _write_atomically(path, text):
    fd, tmp_name = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".virtual-clock.")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp_name, path)


def main(argv):
    if len(argv) != 2 or not re.fullmatch(r"[0-9]+", argv[1]):
        print(f"virtual sleep: expected one whole-seconds argument, got {argv[1:]!r}", file=sys.stderr)
        return 2
    with open(CLOCK_PATH) as f:
        now = int(f.read().split()[0]) + int(argv[1])
    with open(SCHEDULE_PATH) as f:
        schedule = json.load(f)
    for entry in schedule:
        if entry["at"] <= now and os.path.exists(entry["staged"]):
            os.replace(entry["staged"], entry["dest"])
    _write_atomically(CLOCK_PATH, f"{now}\\n")
    return 0


sys.exit(main(sys.argv))
'''


def _write_atomically(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".virtual-clock.")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp_name, path)


@dataclass(frozen=True)
class VirtualClock:
    clock_path: Path
    schedule_path: Path

    @property
    def env(self) -> dict[str, str]:
        """The script env that puts its deadlines on this clock."""
        return {MONOTONIC_CLOCK_KNOB: str(self.clock_path)}

    def now(self) -> int:
        return int(self.clock_path.read_text().split()[0])

    def replace_at(self, at_secs: int, staged: Path, dest: Path) -> None:
        """Move *staged* onto *dest* inside the first `sleep` whose new
        reading is at least *at_secs*, before that sleep returns."""
        if isinstance(at_secs, bool) or not isinstance(at_secs, int) or at_secs < 0:
            raise ValueError(f"replace_at needs a non-negative whole second, got {at_secs!r}")
        if not staged.exists():
            raise ValueError(f"replace_at has nothing to move: staged file {staged} does not exist")
        schedule = json.loads(self.schedule_path.read_text())
        schedule.append({"at": at_secs, "staged": str(staged), "dest": str(dest)})
        _write_atomically(self.schedule_path, json.dumps(schedule))


def install_virtual_clock(bin_dir: Path, state_dir: Path) -> VirtualClock:
    """Write a clock reading 0 under *state_dir*, and a `sleep` into *bin_dir*
    that advances it instead of sleeping. *bin_dir* must be first on the
    script's PATH; the script reads the clock only once given ``clock.env``."""
    state_dir.mkdir(parents=True, exist_ok=True)
    clock = VirtualClock(state_dir / "monotonic-clock", state_dir / "replacements.json")
    _write_atomically(clock.clock_path, "0\n")
    _write_atomically(clock.schedule_path, "[]")
    shim = bin_dir / "sleep"
    shim.write_text(
        f"#!{sys.executable}\n"
        f"CLOCK_PATH = {str(clock.clock_path)!r}\n"
        f"SCHEDULE_PATH = {str(clock.schedule_path)!r}\n"
        + _SLEEP_SHIM_BODY
    )
    shim.chmod(0o755)
    return clock
