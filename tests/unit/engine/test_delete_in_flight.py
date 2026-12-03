"""One delete per model at a time on the engine: a second delete of a model whose backend delete is
still running is answered 409 and never reaches the backend, whose teardown would run twice. So is a delete
of a model whose create is still running: the gateway reads a 404 as a confirmed delete."""
import queue
import threading

import httpx

from .support import SOURCE, client, done, engine, engine_socket, traced


def test_a_second_delete_while_the_first_runs_is_409_and_the_backend_deletes_once(tmp_path):
    with engine(tmp_path) as (c, _):
        (tmp_path / "gate" / f"{SOURCE}.delete.hold").touch()
        answers: "queue.Queue[httpx.Response]" = queue.Queue()

        def delete() -> None:
            with client(engine_socket(tmp_path, "t")) as own:
                answers.put(own.post("/api/v1/delete_model", json={"model_id": SOURCE}))

        threads = [threading.Thread(target=delete) for _ in range(2)]
        for t in threads:
            t.start()
        # one delete is held inside the backend; the other must not wait for it
        refused = answers.get(timeout=10)
        assert refused.status_code == 409 and "delete is in progress" in refused.json()["error"], refused.text
        (tmp_path / "gate" / f"{SOURCE}.delete.hold").unlink()
        finished = answers.get(timeout=30)
        assert finished.status_code == 200, finished.text
        for t in threads:
            t.join(timeout=30)
        after = c.post("/api/v1/delete_model", json={"model_id": SOURCE})
        assert after.status_code == 404, after.text
    assert traced(tmp_path, "delete_model") == [SOURCE]


def test_a_delete_while_the_create_runs_is_409_and_the_model_is_freed_after(tmp_path):
    model_id = "model_t_fedcba9876543210"
    create = {"session_id": "s", "model_seq_id": 1, "base_model": "fake/tiny", "lora_config": {"rank": 2}, "optimizer_config": {"type": "adamw"}}
    with engine(tmp_path) as (c, _):
        hold = tmp_path / "gate" / f"{model_id}.hold"
        hold.touch()
        submitted = c.post("/api/v1/create_model", json=create, headers={"X-Model-Id": model_id})
        refused = c.post("/api/v1/delete_model", json={"model_id": model_id})
        assert refused.status_code == 409 and "a create is in progress" in refused.json()["error"], refused.text
        hold.unlink()
        done(c, submitted)
        freed = c.post("/api/v1/delete_model", json={"model_id": model_id})
        assert freed.status_code == 200, freed.text
    assert traced(tmp_path, "delete_model") == [model_id, SOURCE]


def test_a_delete_while_a_create_via_load_runs_is_409(tmp_path):
    hold = tmp_path / "gate" / "s:train:1.hold"
    with engine(tmp_path) as (c, path):
        hold.touch()
        submitted = c.post("/api/v1/load_weights", json={"session_id": "s", "model_seq_id": 1, "path": path, "optimizer": False})
        refused = c.post("/api/v1/delete_model", json={"model_id": "s:train:1"})
        assert refused.status_code == 409 and "a create is in progress" in refused.json()["error"], refused.text
        hold.unlink()
        done(c, submitted)
