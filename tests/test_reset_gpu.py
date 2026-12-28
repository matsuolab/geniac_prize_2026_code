"""``reset``'s ``gpu``: which GPU an episode's simulator runs on.

Backends stand in for each GPU as fakes over Unix sockets, so a test can see which
one built the env.
"""

from __future__ import annotations

import pytest

from capx.gateway import EnforcementMode, Gateway
from capx.gateway.env_backend import (
    BackendAddress,
    EnvBackendServer,
    RemoteEnvFactory,
    parse_backend_routes,
)
from capx.protocol import EnvClient, InProcessTransport
from capx.protocol.env_protocol import dispatch_to_wire
from socket_paths import fresh_socket_path
from test_env_backend import _task
from test_gateway import FakeFactory, make_tasks


class _Backend:
    def __init__(self, gpu: int) -> None:
        self.factory = FakeFactory()
        self.server = EnvBackendServer(self.factory, fresh_socket_path()).start_background()
        self.address = BackendAddress(self.server.address.path, gpu)

    def close(self) -> None:
        self.server.close()


@pytest.fixture
def two_gpus():
    backends = [_Backend(0), _Backend(1)]
    yield backends
    for backend in backends:
        backend.close()


def _client(gateway: Gateway) -> EnvClient:
    return EnvClient(InProcessTransport(gateway.acquire()))


def test_parse_backend_routes_reads_the_gpu() -> None:
    routes = parse_backend_routes(
        ["robosuite=unix:/run/a.sock", "robosuite:1=unix:/run/b.sock", "behavior=unix:/run/c.sock"]
    )
    assert routes == {
        "robosuite": [BackendAddress("/run/a.sock", 0), BackendAddress("/run/b.sock", 1)],
        "behavior": [BackendAddress("/run/c.sock", 0)],
    }
    with pytest.raises(ValueError, match="must be a number"):
        parse_backend_routes(["robosuite:x=unix:/run/a.sock"])


def test_backends_must_be_numbered_from_gpu_0() -> None:
    with pytest.raises(ValueError, match="numbered from 0"):
        RemoteEnvFactory({"robosuite": [BackendAddress("/run/a.sock", 1)]})


def test_an_episode_runs_on_the_gpu_it_asks_for(two_gpus) -> None:
    gpu0, gpu1 = two_gpus
    factory = RemoteEnvFactory({"robosuite": [gpu0.address, gpu1.address]})
    gateway = Gateway(make_tasks(), factory, EnforcementMode.DEV)
    client = _client(gateway)

    client.reset("t", gpu=1)
    assert (len(gpu0.factory.built), len(gpu1.factory.built)) == (0, 1)
    client.reset("t", gpu=1)  # the same task on the same GPU keeps its env
    assert (len(gpu0.factory.built), len(gpu1.factory.built)) == (0, 1)
    client.reset("t")  # GPU 0 when not given
    assert (len(gpu0.factory.built), len(gpu1.factory.built)) == (1, 1)
    assert gpu1.factory.built[0].closed  # the env on GPU 1 was given back


def test_a_gpu_out_of_range_is_refused_without_a_trial(two_gpus) -> None:
    gpu0, gpu1 = two_gpus
    factory = RemoteEnvFactory({"robosuite": [gpu0.address, gpu1.address]})
    gateway = Gateway(make_tasks(), factory, EnforcementMode.OFFICIAL)
    client = _client(gateway)
    for gpu in (2, -1):
        with pytest.raises(RuntimeError, match="gpu must be from 0 to 1"):
            client.reset("t", gpu=gpu)
    assert gateway.trials_used("t") == 0
    client.reset("t", gpu=1)
    assert gateway.trials_used("t") == 1


def test_a_simulator_on_one_gpu_ignores_the_gpu(two_gpus) -> None:
    gpu0, gpu1 = two_gpus
    single = _Backend(0)
    try:
        factory = RemoteEnvFactory(
            {"robosuite": [gpu0.address, gpu1.address], "behavior": [single.address]}
        )
        tasks = {"r": _task("r", "robosuite"), "b": _task("b", "behavior")}
        gateway = Gateway(tasks, factory, EnforcementMode.DEV)
        client = _client(gateway)
        client.reset("b", gpu=1)
        client.reset("b", gpu=0)  # still the same env: the GPU does not matter here
        assert len(single.factory.built) == 1
    finally:
        single.close()


def test_an_in_process_factory_has_gpu_0_only() -> None:
    gateway = Gateway(make_tasks(), FakeFactory(), EnforcementMode.DEV)
    client = _client(gateway)
    with pytest.raises(RuntimeError, match="gpu must be from 0 to 0"):
        client.reset("t", gpu=1)
    client.reset("t", gpu=0)


@pytest.mark.parametrize("gpu", ["1", 1.0, True])
def test_a_gpu_that_is_not_an_integer_is_refused(gpu: object) -> None:
    gateway = Gateway(make_tasks(), FakeFactory(), EnforcementMode.DEV)
    reply = dispatch_to_wire(gateway.acquire(), "reset", {"task_id": "t", "gpu": gpu})
    assert reply["ok"] is False and reply["error"] is None
    assert gateway.trials_used("t") == 0
