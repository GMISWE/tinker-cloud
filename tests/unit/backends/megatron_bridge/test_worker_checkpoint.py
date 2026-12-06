"""MegatronBridgeWorker keeps each checkpoint in the directory the store names for it.

Megatron-Bridge 0.4.1 (the version scripts/deploy_tinkercloud.sh builds) takes no directory in
save_checkpoint or load_checkpoint: a save writes iter_<step:07d>/ and the tracker files under
cfg.checkpoint.save, a load reads cfg.checkpoint.load (megatron/bridge/training/checkpointing.py:777,
:819, :1032, :1615). The fake module below does the same on the same layout, so a worker that does not
point those fields at the store's directory leaves that directory empty, as on a pod.
"""
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

import tinkercloud.training.backends.megatron_bridge as megatron_bridge_package

WORKER_PY = Path(megatron_bridge_package.__file__).with_name("worker.py")
TRACKER = "latest_checkpointed_iteration.txt"


def _worker_class():
    """The class as written: worker.py loaded under a `ray` whose remote() returns it unchanged."""
    fake_ray = ModuleType("ray")
    fake_ray.remote = lambda **_: (lambda cls: cls)
    spec = importlib.util.spec_from_file_location("megatron_bridge_worker_under_test", WORKER_PY)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"ray": fake_ray}):
        spec.loader.exec_module(module)
    return module.MegatronBridgeWorker


class FakeCheckpointing:
    """megatron.bridge.training.checkpointing as the worker calls it, with 0.4.1's signatures."""

    def __init__(self, writes: bool = True, raises: bool = False):
        self.writes, self.raises = writes, raises
        self.loads = []   # (cfg.checkpoint.load, the tracker's iteration, optimizer passed)

    def save_checkpoint(self, state, model, optimizer, opt_param_scheduler, num_floating_point_operations_so_far):
        if self.raises:
            raise RuntimeError("disk full")
        if self.writes:
            save = Path(state.cfg.checkpoint.save)
            (save / f"iter_{state.train_state.step:07d}").mkdir(parents=True)
            (save / TRACKER).write_text(str(state.train_state.step))

    def load_checkpoint(self, state, model, optimizer, opt_param_scheduler):
        load = state.cfg.checkpoint.load
        self.loads.append((load, int((Path(load) / TRACKER).read_text()), optimizer))
        return 0, 0

    @staticmethod
    def checkpoint_exists(path):
        return path is not None and (Path(path) / TRACKER).is_file()


def _megatron(fake: FakeCheckpointing):
    names = ["megatron", "megatron.bridge", "megatron.bridge.training"]
    modules = {name: ModuleType(name) for name in names}
    checkpointing = ModuleType("megatron.bridge.training.checkpointing")
    for name in ("save_checkpoint", "load_checkpoint", "checkpoint_exists"):
        setattr(checkpointing, name, getattr(fake, name))
    modules["megatron.bridge.training.checkpointing"] = checkpointing
    return patch.dict(sys.modules, modules)


class FakeOptimizer:
    param_groups = [{"lr": 1e-4}]

    def step(self):
        return True, 0.5, 0   # Megatron's (update_successful, grad_norm, num_zeros)


class FakeScheduler:
    def step(self, increment):
        assert increment == 1


def _worker(recipe_dir: Path):
    cls = _worker_class()
    worker = cls.__new__(cls)   # __init__ builds the recipe on a GPU
    worker.state = SimpleNamespace(
        cfg=SimpleNamespace(checkpoint=SimpleNamespace(save=str(recipe_dir), load=None)),
        train_state=SimpleNamespace(step=0))
    worker.model, worker.optimizer, worker.scheduler = [], FakeOptimizer(), FakeScheduler()
    worker.needs_zero = False
    return worker


def test_a_save_lands_in_the_directory_the_store_named(tmp_path):
    """The worker called save_checkpoint with no directory, so the checkpoint went to the recipe's
    cfg.checkpoint.save and the store completed an empty directory."""
    worker = _worker(tmp_path / "recipe")
    store_dir = tmp_path / "store" / "weights" / "latest"
    store_dir.mkdir(parents=True)
    with _megatron(FakeCheckpointing()):
        worker.save_checkpoint(str(store_dir))
    assert (store_dir / TRACKER).read_text() == "0"
    assert (store_dir / "iter_0000000").is_dir()
    assert not (tmp_path / "recipe").exists()
    assert worker.state.cfg.checkpoint.save == str(tmp_path / "recipe")   # the recipe's own value is back


def test_each_optimizer_step_makes_the_next_save_a_new_iteration(tmp_path):
    """apply_optimizer_step never advanced train_state.step, so every save was iteration 0."""
    worker = _worker(tmp_path / "recipe")
    with _megatron(FakeCheckpointing()):
        for step in (1, 2):
            worker.apply_optimizer_step(1e-4)
            assert worker.state.train_state.step == step
            store_dir = tmp_path / f"save-{step}"
            store_dir.mkdir()
            worker.save_checkpoint(str(store_dir))
            assert (store_dir / TRACKER).read_text() == str(step)


def test_a_load_reads_the_directory_the_store_named(tmp_path):
    """The worker passed checkpoint_path=, which Megatron-Bridge 0.4.1's load_checkpoint does not take:
    every load raised TypeError instead of reading the store's directory."""
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    (store_dir / TRACKER).write_text("3")
    worker = _worker(tmp_path / "recipe")
    fake = FakeCheckpointing()
    with _megatron(fake):
        worker.load_checkpoint(str(store_dir), optimizer=True)
        worker.load_checkpoint(str(store_dir), optimizer=False)
    assert fake.loads == [(str(store_dir), 3, worker.optimizer), (str(store_dir), 3, None)]
    assert worker.state.cfg.checkpoint.load is None   # the recipe's own value is back


def test_a_save_that_leaves_no_checkpoint_raises(tmp_path):
    """save_checkpoint returned its path whatever Megatron-Bridge wrote, so the store completed a checkpoint
    with nothing in it (an async save, or a save that went elsewhere, looks the same)."""
    worker = _worker(tmp_path / "recipe")
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    with _megatron(FakeCheckpointing(writes=False)):
        with pytest.raises(RuntimeError, match="no checkpoint"):
            worker.save_checkpoint(str(store_dir))
    assert not any(store_dir.iterdir())


def test_a_load_of_a_directory_without_a_checkpoint_raises_before_megatron_reads_it(tmp_path):
    """Megatron-Bridge loads nothing and returns (0, 0) for a directory with no tracker, or falls back to
    cfg.checkpoint.pretrained_checkpoint (megatron/bridge/training/checkpointing.py:1615-1626, :1708,
    :1943), so such a load must be refused before it is handed over."""
    worker = _worker(tmp_path / "recipe")
    empty = tmp_path / "empty"
    empty.mkdir()
    fake = FakeCheckpointing()
    with _megatron(fake):
        with pytest.raises(FileNotFoundError, match="no Megatron-Bridge checkpoint"):
            worker.load_checkpoint(str(empty), optimizer=False)
    assert fake.loads == []


def test_a_failed_save_leaves_the_recipe_pointing_at_its_own_directory(tmp_path):
    """A restore outside `finally` would leave cfg.checkpoint.save on the store's directory after a save that
    raised, and the recipe would write its own saves into a checkpoint the store owns."""
    worker = _worker(tmp_path / "recipe")
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    with _megatron(FakeCheckpointing(raises=True)):
        with pytest.raises(RuntimeError, match="disk full"):
            worker.save_checkpoint(str(store_dir))
    assert worker.state.cfg.checkpoint.save == str(tmp_path / "recipe")
