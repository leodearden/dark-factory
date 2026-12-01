"""Tests for fused_memory.maintenance._utils: override_config_path and maintenance_service."""

import asyncio
import functools
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from _fm_helpers import seed_queue_store
from _fm_polling import poll_until_stable

from fused_memory.config.checkout_anchor import resolve_data_dir
from fused_memory.maintenance._utils import override_config_path
from fused_memory.models.scope import configured_known_projects_map
from fused_memory.services.memory_service import MemoryService
from fused_memory.services.write_journal import WriteJournal

SERVICE_CLASS = 'fused_memory.services.memory_service.MemoryService'


class TestOverrideConfigPath:
    """override_config_path sets/restores CONFIG_PATH env var around a block."""

    def test_sets_config_path(self, monkeypatch):
        """Sets CONFIG_PATH when config_path is provided and it was previously unset."""
        monkeypatch.delenv('CONFIG_PATH', raising=False)

        with override_config_path('/some/path/config.yaml'):
            assert os.environ.get('CONFIG_PATH') == '/some/path/config.yaml'

    def test_restores_original_value(self, monkeypatch):
        """Restores the previous CONFIG_PATH value after the block exits."""
        monkeypatch.setenv('CONFIG_PATH', '/original/config.yaml')

        with override_config_path('/new/path/config.yaml'):
            assert os.environ.get('CONFIG_PATH') == '/new/path/config.yaml'

        assert os.environ.get('CONFIG_PATH') == '/original/config.yaml'

    def test_removes_env_var_when_previously_unset(self, monkeypatch):
        """Removes CONFIG_PATH after block when it was not set before entry."""
        monkeypatch.delenv('CONFIG_PATH', raising=False)

        with override_config_path('/some/path/config.yaml'):
            pass  # set during block

        assert 'CONFIG_PATH' not in os.environ

    def test_noop_when_config_path_is_none(self, monkeypatch):
        """Does not touch CONFIG_PATH at all when config_path is None."""
        # Case 1: env var already set — should remain unchanged
        monkeypatch.setenv('CONFIG_PATH', '/existing/config.yaml')
        with override_config_path(None):
            assert os.environ.get('CONFIG_PATH') == '/existing/config.yaml'
        assert os.environ.get('CONFIG_PATH') == '/existing/config.yaml'

        # Case 2: env var not set — should remain absent
        monkeypatch.delenv('CONFIG_PATH', raising=False)
        with override_config_path(None):
            assert 'CONFIG_PATH' not in os.environ
        assert 'CONFIG_PATH' not in os.environ

    def test_restores_on_exception(self, monkeypatch):
        """Restores CONFIG_PATH even when the body raises an exception."""
        monkeypatch.delenv('CONFIG_PATH', raising=False)

        with pytest.raises(RuntimeError, match='boom'), override_config_path('/some/path/config.yaml'):
            raise RuntimeError('boom')

        assert 'CONFIG_PATH' not in os.environ

    def test_restores_prior_value_on_exception(self, monkeypatch):
        """Restores previous CONFIG_PATH value when the body raises an exception."""
        monkeypatch.setenv('CONFIG_PATH', '/original/config.yaml')

        with pytest.raises(RuntimeError, match='boom'), override_config_path('/new/path/config.yaml'):
            raise RuntimeError('boom')

        assert os.environ.get('CONFIG_PATH') == '/original/config.yaml'


def _service_class(service: AsyncMock) -> MagicMock:
    """A MemoryService class double whose one instance is *service*.

    The instance closes the journal it was constructed with before its own
    close runs, as MemoryService.close() does, so an opened journal is never
    leaked.
    """
    def construct(config, *, write_journal, **_collaborators):
        own_close = service.close

        async def close():
            await write_journal.close()
            await own_close()

        service.close = AsyncMock(side_effect=close)
        return service

    return MagicMock(side_effect=construct)


def _service_class_patch(service: AsyncMock):
    return patch(SERVICE_CLASS, _service_class(service))


# ---------------------------------------------------------------------------
# TestMaintenanceService: maintenance_service async context manager
# ---------------------------------------------------------------------------

class TestMaintenanceService:
    """maintenance_service encapsulates the full service lifecycle as an async context manager."""

    @pytest.mark.asyncio
    async def test_yields_config_and_service_tuple(self, mock_config):
        """maintenance_service yields a (FusedMemoryConfig, MemoryService) tuple."""
        from fused_memory.maintenance._utils import maintenance_service

        mock_cfg = mock_config
        mock_service = AsyncMock()

        with (
            patch('fused_memory.maintenance._utils.FusedMemoryConfig', return_value=mock_cfg),
            _service_class_patch(mock_service),
        ):
            async with maintenance_service(None) as (cfg, svc):
                assert cfg is mock_cfg
                assert svc is mock_service

    @pytest.mark.asyncio
    async def test_calls_initialize_before_yield(self, mock_config):
        """maintenance_service calls service.initialize() before yielding."""
        from fused_memory.maintenance._utils import maintenance_service

        call_order = []
        mock_cfg = mock_config
        mock_service = AsyncMock()
        mock_service.initialize = AsyncMock(side_effect=lambda: call_order.append('initialize'))

        with (
            patch('fused_memory.maintenance._utils.FusedMemoryConfig', return_value=mock_cfg),
            _service_class_patch(mock_service),
        ):
            async with maintenance_service(None):
                call_order.append('body')

        assert call_order == ['initialize', 'body']

    @pytest.mark.asyncio
    async def test_calls_close_on_normal_exit(self, mock_config):
        """maintenance_service calls service.close() when the body exits normally."""
        from fused_memory.maintenance._utils import maintenance_service

        mock_cfg = mock_config
        mock_service = AsyncMock()

        with (
            patch('fused_memory.maintenance._utils.FusedMemoryConfig', return_value=mock_cfg),
            _service_class_patch(mock_service),
        ):
            async with maintenance_service(None):
                pass

        mock_service.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_calls_close_on_exception(self, mock_config):
        """maintenance_service calls service.close() even when the body raises."""
        from fused_memory.maintenance._utils import maintenance_service

        mock_cfg = mock_config
        mock_service = AsyncMock()

        with (
            patch('fused_memory.maintenance._utils.FusedMemoryConfig', return_value=mock_cfg),
            _service_class_patch(mock_service),
            pytest.raises(RuntimeError, match='body error'),
        ):
            async with maintenance_service(None):
                raise RuntimeError('body error')

        mock_service.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_close_exception_does_not_mask_original_error(self, mock_config):
        """When both the body and close() raise, the original body error propagates."""
        from fused_memory.maintenance._utils import maintenance_service

        mock_cfg = mock_config
        mock_service = AsyncMock()
        mock_service.close = AsyncMock(side_effect=RuntimeError('close error'))

        with (
            patch('fused_memory.maintenance._utils.FusedMemoryConfig', return_value=mock_cfg),
            _service_class_patch(mock_service),
            pytest.raises(RuntimeError, match='original'),
        ):
            async with maintenance_service(None):
                raise RuntimeError('original')

    @pytest.mark.asyncio
    async def test_skips_close_when_config_fails(self):
        """When FusedMemoryConfig raises, service is never created and close() is not called."""
        from fused_memory.maintenance._utils import maintenance_service

        with (
            patch(
                'fused_memory.maintenance._utils.FusedMemoryConfig',
                side_effect=RuntimeError('config failed'),
            ),
            patch(SERVICE_CLASS) as mock_svc_cls,
            pytest.raises(RuntimeError, match='config failed'),
        ):
            async with maintenance_service(None):
                pass  # pragma: no cover

        mock_svc_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_config_path_set_during_config_construction(self, mock_config, monkeypatch):
        """FusedMemoryConfig is called with CONFIG_PATH set to config_path."""
        from fused_memory.maintenance._utils import maintenance_service

        monkeypatch.delenv('CONFIG_PATH', raising=False)
        captured: dict[str, str | None] = {}

        def capture_config(*args, **kwargs):
            captured['value'] = os.environ.get('CONFIG_PATH')
            return mock_config

        mock_service = AsyncMock()

        with (
            patch('fused_memory.maintenance._utils.FusedMemoryConfig', side_effect=capture_config),
            _service_class_patch(mock_service),
        ):
            async with maintenance_service('/tmp/custom.yaml'):
                pass

        assert captured['value'] == '/tmp/custom.yaml'

    @pytest.mark.asyncio
    async def test_config_path_restored_on_normal_exit(self, mock_config, monkeypatch):
        """CONFIG_PATH is restored to its original value after the context manager exits."""
        from fused_memory.maintenance._utils import maintenance_service

        monkeypatch.delenv('CONFIG_PATH', raising=False)
        mock_service = AsyncMock()

        with (
            patch('fused_memory.maintenance._utils.FusedMemoryConfig', return_value=mock_config),
            _service_class_patch(mock_service),
        ):
            async with maintenance_service('/tmp/custom.yaml'):
                pass

        assert 'CONFIG_PATH' not in os.environ

    @pytest.mark.asyncio
    async def test_config_path_none_does_not_touch_env(self, mock_config, monkeypatch):
        """When config_path is None, CONFIG_PATH is not modified."""
        from fused_memory.maintenance._utils import maintenance_service

        monkeypatch.setenv('CONFIG_PATH', '/existing/config.yaml')
        mock_service = AsyncMock()

        with (
            patch('fused_memory.maintenance._utils.FusedMemoryConfig', return_value=mock_config),
            _service_class_patch(mock_service),
        ):
            async with maintenance_service(None):
                assert os.environ.get('CONFIG_PATH') == '/existing/config.yaml'

        assert os.environ.get('CONFIG_PATH') == '/existing/config.yaml'


# ---------------------------------------------------------------------------
# TestServiceOpen: the opening modes and the config= overload
# ---------------------------------------------------------------------------


def _recording_service(calls: list[str], *, failing: str | None = None) -> AsyncMock:
    """An AsyncMock service recording initialize / initialize_for_reads / close in *calls*.

    When *failing* names an opening method, that method records itself and raises.
    """
    service = AsyncMock()

    def recorder(name: str):
        def record(*args, **kwargs):
            calls.append(name)
            if name == failing:
                raise RuntimeError(f'{name} failed')

        return record

    for name in ('initialize', 'initialize_for_reads', 'close'):
        setattr(service, name, AsyncMock(side_effect=recorder(name)))
    return service


def _as_an_unchecked_caller(**kwargs):
    """Enter maintenance_service the way a caller outside pyright's gate can."""
    from fused_memory.maintenance._utils import maintenance_service

    return maintenance_service(**kwargs)


def _assert_built_with_the_live_collaborators(service_cls, config, *, recon_ledger=None):
    """The service is built with the server's journal location and project registry (S26-4)."""
    ((args, kwargs),) = service_cls.call_args_list
    assert args == (config,)
    journal = kwargs.pop('write_journal')
    assert isinstance(journal, WriteJournal)
    assert journal.data_dir == resolve_data_dir(config)
    assert kwargs == {
        'known_projects': configured_known_projects_map(config.taskmaster),
        'recon_ledger': recon_ledger,
    }


class TestServiceOpen:
    """maintenance_service opens the service as its open_as mode says, and closes it once."""

    @pytest.mark.asyncio
    async def test_default_opening_awaits_initialize_only(self, mock_config):
        from fused_memory.maintenance._utils import maintenance_service

        calls: list[str] = []
        service = _recording_service(calls)

        with _service_class_patch(service):
            async with maintenance_service(config=mock_config):
                assert calls == ['initialize']

        service.initialize.assert_awaited_once_with()
        service.initialize_for_reads.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_reads_opening_awaits_initialize_for_reads_only(self, mock_config):
        from fused_memory.maintenance._utils import ServiceOpen, maintenance_service

        calls: list[str] = []
        service = _recording_service(calls)

        with _service_class_patch(service):
            async with maintenance_service(config=mock_config, open_as=ServiceOpen.READS):
                assert calls == ['initialize_for_reads']

        service.initialize_for_reads.assert_awaited_once_with()
        service.initialize.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_none_opening_awaits_nothing_and_yields_the_constructed_service(self, mock_config):
        from fused_memory.maintenance._utils import ServiceOpen, maintenance_service

        calls: list[str] = []
        service = _recording_service(calls)

        with patch(SERVICE_CLASS, _service_class(service)) as service_cls:
            async with maintenance_service(config=mock_config, open_as=ServiceOpen.NONE) as (_, svc):
                assert calls == []
                assert svc is service

        _assert_built_with_the_live_collaborators(service_cls, mock_config)
        service.initialize.assert_not_awaited()
        service.initialize_for_reads.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize('open_as', ['full', 'reads', 'none'])
    async def test_close_is_awaited_once_on_a_normal_exit(self, mock_config, open_as):
        from fused_memory.maintenance._utils import ServiceOpen, maintenance_service

        calls: list[str] = []
        service = _recording_service(calls)

        with _service_class_patch(service):
            async with maintenance_service(config=mock_config, open_as=ServiceOpen(open_as)):
                pass

        service.close.assert_awaited_once_with()
        assert calls[-1] == 'close'

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ('open_as', 'opening'),
        [('full', 'initialize'), ('reads', 'initialize_for_reads')],
    )
    async def test_a_failed_opening_still_closes_and_propagates_its_own_error(
        self, mock_config, open_as, opening,
    ):
        from fused_memory.maintenance._utils import ServiceOpen, maintenance_service

        calls: list[str] = []
        service = _recording_service(calls, failing=opening)

        with (
            _service_class_patch(service),
            pytest.raises(RuntimeError, match=f'{opening} failed'),
        ):
            async with maintenance_service(config=mock_config, open_as=ServiceOpen(open_as)):
                calls.append('body')

        assert calls == [opening, 'close']

    @pytest.mark.asyncio
    async def test_a_given_config_is_used_untouched(self, mock_config, monkeypatch):
        from fused_memory.maintenance._utils import maintenance_service

        monkeypatch.setenv('CONFIG_PATH', '/existing/config.yaml')
        service = _recording_service([])

        with (
            patch('fused_memory.maintenance._utils.FusedMemoryConfig') as config_cls,
            patch(SERVICE_CLASS, _service_class(service)) as service_cls,
        ):
            async with maintenance_service(config=mock_config) as (cfg, svc):
                assert cfg is mock_config
                assert svc is service
                assert os.environ.get('CONFIG_PATH') == '/existing/config.yaml'

        config_cls.assert_not_called()
        _assert_built_with_the_live_collaborators(service_cls, mock_config)
        assert os.environ.get('CONFIG_PATH') == '/existing/config.yaml'

    @pytest.mark.asyncio
    async def test_both_config_sources_are_rejected_before_construction(self):
        from fused_memory.maintenance._utils import maintenance_service

        with (
            patch(SERVICE_CLASS) as service_cls,
            pytest.raises(ValueError, match='config_path') as excinfo,
        ):
            async with maintenance_service('/tmp/custom.yaml', config=MagicMock()):
                pytest.fail('the body must not run')

        assert 'config=' in str(excinfo.value)
        assert '/tmp/custom.yaml' in str(excinfo.value)
        service_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_an_unknown_opening_mode_is_rejected_before_construction(self):

        with (
            patch('fused_memory.maintenance._utils.FusedMemoryConfig') as config_cls,
            patch(SERVICE_CLASS) as service_cls,
            pytest.raises(ValueError, match='write'),
        ):
            async with _as_an_unchecked_caller(open_as='write'):
                pytest.fail('the body must not run')

        config_cls.assert_not_called()
        service_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_given_recon_ledger_reaches_the_constructor(self, mock_config):
        from fused_memory.maintenance._utils import ServiceOpen, maintenance_service

        ledger = MagicMock()

        with patch(SERVICE_CLASS, _service_class(_recording_service([]))) as service_cls:
            async with maintenance_service(
                config=mock_config, open_as=ServiceOpen.NONE, recon_ledger=ledger,
            ):
                pass

        _assert_built_with_the_live_collaborators(service_cls, mock_config, recon_ledger=ledger)


# ---------------------------------------------------------------------------
# Boundary row 5c: what each opening opens, on a REAL service over doubles
# ---------------------------------------------------------------------------


def _worker_tasks() -> list[asyncio.Task]:
    return [t for t in asyncio.all_tasks() if t.get_name().startswith('dq-worker-')]


def _journal_db(config) -> bool:
    return (resolve_data_dir(config) / 'write_journal.db').exists()


async def _queue_counts(service) -> dict[str, int]:
    return (await service.durable_queue.get_stats())['counts']


@pytest.fixture
def graphiti(monkeypatch) -> AsyncMock:
    """maintenance_service builds a real MemoryService whose backends are doubles."""
    graphiti = AsyncMock()
    monkeypatch.setattr(
        SERVICE_CLASS, functools.partial(MemoryService, graphiti=graphiti, mem0=AsyncMock()),
    )
    return graphiti


class TestEachOpeningOnARealService:
    """FULL opens the journal and the queue store; READS and NONE open no queue store."""

    @pytest.mark.asyncio
    async def test_full_opens_the_journal_and_the_queue_store_and_runs_no_worker(
        self, graphiti, mock_config,
    ):
        from fused_memory.maintenance._utils import maintenance_service

        await seed_queue_store(mock_config.queue.data_dir, pending=2)

        async with maintenance_service(config=mock_config) as (_, service):
            assert _journal_db(mock_config)
            graphiti.initialize.assert_awaited_once()
            counts = await poll_until_stable(lambda: _queue_counts(service), settle=0.3)
            assert counts == {'pending': 2}
            assert _worker_tasks() == []

    @pytest.mark.asyncio
    async def test_reads_opens_no_queue_store_and_cannot_start(self, graphiti, mock_config):
        from fused_memory.maintenance._utils import ServiceOpen, maintenance_service

        async with maintenance_service(
            config=mock_config, open_as=ServiceOpen.READS,
        ) as (_, service):
            graphiti.initialize.assert_awaited_once_with(skip_maintenance=True)
            with pytest.raises(RuntimeError):
                await service.durable_queue.get_stats()
            with pytest.raises(RuntimeError):
                await service.start()
            assert _worker_tasks() == []

    @pytest.mark.asyncio
    async def test_none_opens_nothing_and_cannot_start(self, graphiti, mock_config):
        from fused_memory.maintenance._utils import ServiceOpen, maintenance_service

        async with maintenance_service(
            config=mock_config, open_as=ServiceOpen.NONE,
        ) as (_, service):
            graphiti.initialize.assert_not_awaited()
            assert not _journal_db(mock_config)
            with pytest.raises(RuntimeError):
                await service.start()
