"""A spawned gateway worker serves with the configuration its parent built, and never reads the environment again."""
import argparse
import multiprocessing
import os
import socket

from training import config as config_module
from training.config import TrainingConfig, load_config
from training.gateway import serve as serve_module


def _worker(config, sdk, control, serving, parent, supervisor, report) -> None:
    """The spawned worker's entry as `supervise` starts it, with serving replaced by a report of what it got."""
    async def report_config(config, *_, **__) -> None:
        report.put({"port": config_module.get_config().server.port,
                    "source": config_module.get_config().server.source_of("port"),
                    "env_port": TrainingConfig.from_env().server.port})
    serve_module.serve = report_config   # this spawned process's own module
    serve_module.run_worker(config, sdk, control, serving, parent, supervisor)


def test_a_spawned_worker_keeps_the_flag_though_its_environment_says_otherwise(monkeypatch):
    """Catches a worker that rebuilds its configuration from the environment it inherits: `--port 9123` would read
    back as TRAINING_PORT's 7001 in every worker, while each test of the parent's configuration passes."""
    monkeypatch.setenv("TRAINING_PORT", "7001")
    config, _ = load_config(argparse.ArgumentParser(), ["server", "gateway"], ["--port", "9123"])
    ctx = multiprocessing.get_context("spawn")
    report = ctx.Queue()
    stop_reader, stop_writer = ctx.Pipe(duplex=False)
    sdk, control = socket.socketpair()
    serving = ctx.Event()   # held here: the child unpickles it after start() returns
    worker = ctx.Process(target=_worker, args=(config, sdk, control, serving, os.getpid(), stop_reader, report))
    worker.start()
    try:
        got = report.get(timeout=60)
        worker.join(timeout=30)
        assert worker.exitcode == 0, worker.exitcode
    finally:
        stop_writer.close()
        if worker.is_alive():
            worker.kill()
        sdk.close()
        control.close()
    assert got["env_port"] == 7001   # the worker's environment does hold another value
    assert (got["port"], got["source"]) == (9123, "flag --port")
