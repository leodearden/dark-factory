"""Give this orchestrator's project slice its CPUWeight (the cross-project
split) and its orchestrator service its CPUWeight (inside the slice, beside the
verify scopes) at startup, when the daemon runs in a service directly under
that slice, or in that service's daemon subgroup.

The placement check establishes the unit's placement, not the caller's identity;
the caller opts in through ``Harness.run``'s ``apply_project_slice_weight``.
Contract: docs/cgroup-slice-topology.md (§Slice weight for the opt-in).
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import logging
import shutil
from pathlib import PurePosixPath

from shared.cgroup_slice import DAEMON_SUBGROUP, project_slice_name

logger = logging.getLogger(__name__)

__all__ = ['SliceWeightOutcome', 'ensure_project_slice_weight']


class SliceWeightOutcome(enum.Enum):
    APPLIED = 'applied'
    UNIT_NOT_IN_SLICE = 'unit_not_in_slice'
    FAILED = 'failed'


async def ensure_project_slice_weight(
    project_id: str,
    own_cgroup_path: str,
    *,
    slice_cpu_weight: int,
    service_cpu_weight: int,
    set_property_timeout_secs: float = 30.0,
) -> SliceWeightOutcome:
    """Set ``CPUWeight`` on the project slice and on the service directly under
    it, when *own_cgroup_path* (the process's raw leaf unified cgroup) is that
    service or its daemon subgroup.

    The two ``set-property`` calls run concurrently, so a hung user manager
    delays startup by one *set_property_timeout_secs*, not two.

    A placement or systemctl failure never raises: every outcome is logged and
    returned, and one unit's failure does not skip the other. Only an empty
    *project_id* raises, from the shared name rule."""
    slice_name = project_slice_name(project_id)
    service_name = _service_directly_under(slice_name, own_cgroup_path)
    if service_name is None:
        logger.warning(
            'orchestrator own cgroup %r is neither a service unit directly under its '
            'project slice %s nor that service\'s %s/ subgroup; if it runs as a systemd '
            'unit, reinstall the unit so Slice= applies (docs/cgroup-slice-topology.md)',
            own_cgroup_path, slice_name, DAEMON_SUBGROUP,
        )
        return SliceWeightOutcome.UNIT_NOT_IN_SLICE
    unit_weights = ((slice_name, slice_cpu_weight), (service_name, service_cpu_weight))
    failures = await asyncio.gather(*(
        _set_cpu_weight(unit, weight, set_property_timeout_secs)
        for unit, weight in unit_weights
    ))
    any_failed = False
    for (unit, weight), failure in zip(unit_weights, failures, strict=True):
        if failure is not None:
            logger.warning('could not set CPUWeight=%d on %s: %s', weight, unit, failure)
            any_failed = True
    if any_failed:
        return SliceWeightOutcome.FAILED
    logger.info(
        'project slice %s has CPUWeight=%d; its service %s has CPUWeight=%d',
        slice_name, slice_cpu_weight, service_name, service_cpu_weight,
    )
    return SliceWeightOutcome.APPLIED


def _service_directly_under(slice_name: str, own_cgroup_path: str) -> str | None:
    """The service unit *own_cgroup_path* is, or whose daemon subgroup it is,
    when that service sits directly under *slice_name*; else None."""
    own = PurePosixPath(own_cgroup_path)
    service = own.parent if own.name == DAEMON_SUBGROUP else own
    if service.name.endswith('.service') and service.parent.name == slice_name:
        return service.name
    return None


async def _set_cpu_weight(unit: str, weight: int, timeout_secs: float) -> str | None:
    """Run ``systemctl --user set-property --runtime``; the failure cause, or None."""
    if shutil.which('systemctl') is None:
        return 'systemctl not found on PATH'
    try:
        proc = await asyncio.create_subprocess_exec(
            'systemctl', '--user', 'set-property', '--runtime', unit, f'CPUWeight={weight}',
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        return f'spawn failed: {exc}'
    try:
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout_secs)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()
        return f'timed out after {timeout_secs:g}s'
    if proc.returncode != 0:
        return f'rc={proc.returncode}: {stderr.decode(errors="replace").strip()}'
    return None
