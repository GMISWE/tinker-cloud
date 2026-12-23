"""Checkpoint listing, typed delete, and load_weights as a first request only."""
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests
import tinker
from tinker import types

from training.config import TrainingConfig
from training.gateway.app import build_faces
from training.gateway.registry import Registry

from .conftest import API_KEY, make_datum, run_cli, wait_until_gone


def _delete(server, model_id, checkpoint_id, **q):
    return requests.delete(f"{server.base_url}/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_id}",
                           headers={"X-API-Key": API_KEY}, params=q or None, timeout=30)


def test_list_and_delete(service_client, server):
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    p = tc.save_state("c1").result().path
    sp = tc.save_weights_for_sampler("c1").result().path  # same id, other kind
    rest = service_client.create_rest_client()
    listed = rest.list_checkpoints(tc.model_id).result().checkpoints
    assert {(c.checkpoint_id, c.checkpoint_type, c.tinker_path) for c in listed} == {
        ("weights/c1", "training", p), ("sampler_weights/c1", "sampler", sp)}
    assert all(c.size_bytes and c.size_bytes > 0 for c in listed)

    # bare id is ambiguous -> 400; the SDK's own delete sends the typed form
    assert _delete(server, tc.model_id, "c1").status_code == 400
    rest.delete_checkpoint_from_tinker_path(sp).result()
    remaining = rest.list_checkpoints(tc.model_id).result().checkpoints
    assert [c.checkpoint_id for c in remaining] == ["weights/c1"]
    assert server.post("/api/v1/weights_info", {"tinker_path": sp}).status_code == 404
    assert server.post("/api/v1/weights_info", {"tinker_path": p}).status_code == 200
    # bytes go for the deleted kind only, a few seconds after the record
    weights, sampler = (Path(t["root"]) for t in server.trace() if t["op"] == "save_checkpoint" and t["model_id"] == tc.model_id)
    wait_until_gone(sampler)
    assert weights.exists()

    assert _delete(server, tc.model_id, "c1", checkpoint_type="training").status_code == 204
    assert rest.list_checkpoints(tc.model_id).result().checkpoints == []
    assert _delete(server, tc.model_id, "weights/c1").status_code == 404


def test_save_options(service_client):
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    path = tc.save_state("latest", ttl_seconds=3600, user_metadata={"run": "first"}).result().path
    rest = service_client.create_rest_client()
    saved = next(c for c in rest.list_checkpoints(tc.model_id).result().checkpoints if c.tinker_path == path)
    assert saved.user_metadata == {"run": "first"}
    assert 3500 < saved.expires_at.timestamp() - time.time() <= 3600

    with pytest.raises(ValueError, match="already exists"):
        tc.save_state("latest").result()
    assert tc.save_state("latest", overwrite=True, user_metadata={"run": "second"}).result().path == path
    saved = next(c for c in rest.list_checkpoints(tc.model_id).result().checkpoints if c.tinker_path == path)
    assert saved.user_metadata == {"run": "second"} and saved.expires_at is None
    tc.save_state("latest", overwrite=True).result()
    saved = next(c for c in rest.list_checkpoints(tc.model_id).result().checkpoints if c.tinker_path == path)
    assert saved.user_metadata is None

    sampler = tc.save_weights_for_sampler(
        "eval", ttl_seconds=3600, user_metadata={"split": "test"}).result().path
    saved = next(c for c in rest.list_checkpoints(tc.model_id).result().checkpoints if c.tinker_path == sampler)
    assert saved.user_metadata == {"split": "test"}
    assert 3500 < saved.expires_at.timestamp() - time.time() <= 3600


def test_a_failed_checkpoint_is_refused_at_once(service_client):
    """Catches a status the SDK sends again: the caller waits for minutes and the answer stays the same."""
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    with pytest.raises(ValueError, match="save failed by its name"):
        tc.save_state("fail-c1").result()
    [saved] = service_client.create_rest_client().list_checkpoints(tc.model_id).result().checkpoints
    started = time.monotonic()
    with pytest.raises(tinker.BadRequestError, match="Checkpoint creation failed.*save failed by its name"):
        service_client.create_training_client_from_state(saved.tinker_path).result()
    assert time.monotonic() - started < 10


def test_save_ttl_bounds(service_client, server):
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    routes = (
        ("/api/v1/save_weights", {"model_id": tc.model_id, "path": "training"}),
        ("/api/v1/save_weights_for_sampler", {"model_id": tc.model_id, "path": "sampler"}),
    )
    for route, body in routes:
        for ttl_seconds in (3599, 10 * 365 * 24 * 3600 + 1):
            r = server.post(route, {**body, "ttl_seconds": ttl_seconds})
            assert r.status_code == 422, (route, ttl_seconds, r.text)


def test_load_weights_first_request_rule(service_client, server):
    src = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    src.forward_backward([make_datum([1, 2, 3])], "cross_entropy")
    src.optim_step(types.AdamParams(learning_rate=0.5)).result()
    p = src.save_state("w").result().path

    fresh = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    r = server.post("/api/v1/load_weights", {"model_id": fresh.model_id, "path": p, "optimizer": False, "seq_id": 1001})
    assert r.status_code == 200, r.text
    fut = server.post("/api/v1/retrieve_future", {"request_id": r.json()["request_id"]}, timeout=60)
    assert fut.status_code == 200 and fut.json()["path"] == p, fut.text
    # the loaded weights carry: w was 0.5 after src's step
    op = fresh.optim_step(types.AdamParams(learning_rate=0.0)).result()
    assert op.metrics["fake_w"] == 0.5

    r = server.post("/api/v1/load_weights", {"model_id": fresh.model_id, "path": p, "optimizer": False, "seq_id": 1003})
    assert r.status_code == 400 and "not permitted" in r.json()["error"], r.text

    trained = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    trained.forward_backward([make_datum([1, 2, 3])], "cross_entropy").result()
    r = server.post("/api/v1/load_weights", {"model_id": trained.model_id, "path": p, "optimizer": False})
    assert r.status_code == 400
    r = server.post("/api/v1/load_weights", {"model_id": fresh.model_id, "path": "tinker://nope/weights/x", "optimizer": False})
    assert r.status_code in (400, 404)
    r = server.post("/api/v1/load_weights", {"model_id": "model_missing", "path": p, "optimizer": False})
    assert r.status_code == 404


def test_a_lora_sampler_checkpoint_loads_into_a_model_weights_only(service_client, server):
    """A weights-only load of a LoRA sampler checkpoint into a model that has not trained, as the create-via-load
    route takes it (Tinker's docs). It was refused with 400 "weights required"; a load that took no weights
    leaves w at 0."""
    src = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    src.forward_backward([make_datum([1, 2, 3])], "cross_entropy")
    src.optim_step(types.AdamParams(learning_rate=0.5)).result()
    sp = src.save_weights_for_sampler("s").result().path

    fresh = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    r = server.post("/api/v1/load_weights", {"model_id": fresh.model_id, "path": sp, "optimizer": False, "seq_id": 1001})
    assert r.status_code == 200, r.text
    fut = server.post("/api/v1/retrieve_future", {"request_id": r.json()["request_id"]}, timeout=60)
    assert fut.status_code == 200 and fut.json()["path"] == sp, fut.text
    assert fresh.optim_step(types.AdamParams(learning_rate=0.0)).result().metrics["fake_w"] == 0.5


def test_load_weights_honours_the_optimizer_flag(service_client, server):
    """weights-only leaves the optimizer fresh; with-optimizer restores it; a
    checkpoint without optimizer state refuses rather than partially resumes.
    The fake backend's optimizer state is its step counter, reported as grad_norm."""
    src = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    for _ in range(2):
        src.forward_backward([make_datum([1, 2, 3])], "cross_entropy")
        src.optim_step(types.AdamParams(learning_rate=0.5)).result()
    p = src.save_state("opt").result().path  # w = 1.0, step_count = 2

    def load(model_id, optimizer, seq_id=1001):  # clear of the SDK's own seq_ids
        r = server.post("/api/v1/load_weights", {"model_id": model_id, "path": p, "optimizer": optimizer, "seq_id": seq_id})
        assert r.status_code == 200, r.text
        return server.post("/api/v1/retrieve_future", {"request_id": r.json()["request_id"]}, timeout=60)

    weights_only = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    assert load(weights_only.model_id, False).status_code == 200
    op = weights_only.optim_step(types.AdamParams(learning_rate=0.0)).result()
    assert op.metrics["fake_w"] == 1.0 and op.metrics["grad_norm"] == 1.0  # first step of a fresh optimizer

    resumed = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    assert load(resumed.model_id, True).status_code == 200
    op = resumed.optim_step(types.AdamParams(learning_rate=0.0)).result()
    assert op.metrics["fake_w"] == 1.0 and op.metrics["grad_norm"] == 3.0  # continues from step 2

    # the SDK's two resume constructors map onto the two flags
    assert service_client.create_training_client_from_state(p).optim_step(
        types.AdamParams(learning_rate=0.0)).result().metrics["grad_norm"] == 1.0
    assert service_client.create_training_client_from_state_with_optimizer(p).optim_step(
        types.AdamParams(learning_rate=0.0)).result().metrics["grad_norm"] == 3.0

    # a checkpoint that carries no optimizer state: weights-only fine, with-optimizer refused
    import json
    [state] = (server.checkpoint_base / src.model_id).glob("saves/*/opt/fake_state.json")
    st = json.loads(state.read_text())
    st.pop("optimizer")
    state.write_text(json.dumps(st))
    fresh = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    fut = load(fresh.model_id, True)
    assert fut.status_code == 400 and "no optimizer state" in fut.text, fut.text
    fresh2 = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    assert load(fresh2.model_id, False).status_code == 200


def test_a_save_in_flight_is_pending_not_missing(service_client, server):
    """weights_info / load_weights on a checkpoint whose save has not returned
    answer 425, never 404; the record exists before the bytes do."""
    import time
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    fut = tc.save_state("slow-one")                       # the fake writes slow-* after a delay
    p = f"tinker://{tc.model_id}/weights/slow-one"
    seen = None
    for _ in range(40):
        seen = server.post("/api/v1/weights_info", {"tinker_path": p}).status_code
        if seen == 425:
            break
        time.sleep(0.05)
    assert seen == 425
    assert fut.result().path == p
    assert server.post("/api/v1/weights_info", {"tinker_path": p}).status_code == 200


def test_kind_and_shape_are_checked_at_admission(service_client, server):
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    sp = tc.save_weights_for_sampler("k1").result().path
    fresh = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    # a sampler checkpoint loads weights only: its optimizer state is not a training resume
    r = server.post("/api/v1/load_weights", {"model_id": fresh.model_id, "path": sp, "optimizer": True, "seq_id": 1001})
    assert r.status_code == 400 and "loads weights only" in r.json()["error"], r.text
    # only the tinker://<model>/<kind>/<name> grammar exists
    for bad in ("/data/checkpoints/x", f"tinker://{tc.model_id}", f"tinker://{tc.model_id}/weights/a/b",
                f"tinker://{tc.model_id}/native/x"):
        assert server.post("/api/v1/weights_info", {"tinker_path": bad}).status_code == 400, bad
        r = server.post("/api/v1/load_weights", {"model_id": fresh.model_id, "path": bad, "optimizer": False})
        assert r.status_code == 400, (bad, r.text)


def test_sampler_from_a_checkpoint_path_is_pinned_to_its_version(service_client, server):
    """A sampling client built from a sampler_weights path serves the weight
    version that checkpoint was saved at, not the live weights."""
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    tc.forward_backward([make_datum([1, 2, 3])], "cross_entropy")
    tc.optim_step(types.AdamParams(learning_rate=0.5)).result()          # version 1
    sp = tc.save_weights_for_sampler("v1").result().path
    tc.forward_backward([make_datum([1, 2, 3])], "cross_entropy")
    tc.optim_step(types.AdamParams(learning_rate=0.5)).result()          # live is version 2
    sc = service_client.create_sampling_client(model_path=sp)
    sc.sample(prompt=types.ModelInput.from_ints([1, 2]), num_samples=1,
              sampling_params=types.SamplingParams(max_tokens=2)).result()
    pinned = [t["pinned_version"] for t in server.trace() if t["op"] == "sample" and t["model_id"] == tc.model_id]
    assert pinned and pinned[-1] == 1, pinned


def test_list_user_checkpoints_pages_every_run(service_client, server, rest):
    a = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    b = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    pa = a.save_state("u1").result().path
    pb = b.save_weights_for_sampler("u2").result().path

    first = rest.list_user_checkpoints(limit=2).result()
    assert [c.tinker_path for c in first.checkpoints] == [pb, pa]   # newest first, across runs
    assert first.cursor.total_count >= 2 and all(c.size_bytes for c in first.checkpoints)

    seen, offset = [], 0
    while offset < first.cursor.total_count:
        page = rest.list_user_checkpoints(limit=3, offset=offset).result()
        seen += [c.tinker_path for c in page.checkpoints]
        offset += 3
    assert len(seen) == first.cursor.total_count == len(set(seen))
    for q in ({"limit": 0}, {"limit": 1001}, {"offset": -1}):
        r = requests.get(f"{server.base_url}/api/v1/checkpoints", params=q, headers={"X-API-Key": API_KEY}, timeout=30)
        assert r.status_code == 422, (q, r.text)


def test_set_checkpoint_ttl(service_client, server, rest):
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    p = tc.save_state("t1").result().path

    def expires():
        [c] = [c for c in rest.list_checkpoints(tc.model_id).result().checkpoints if c.tinker_path == p]
        return c.expires_at

    assert expires() is None
    rest.set_checkpoint_ttl_from_tinker_path(p, 7200).result()
    assert 7100 < expires().timestamp() - time.time() <= 7200
    rest.set_checkpoint_ttl_from_tinker_path(p, None).result()
    assert expires() is None

    url = f"{server.base_url}/api/v1/training_runs/{tc.model_id}/checkpoints"

    def put(path, body):
        return requests.put(f"{url}/{path}/ttl", json=body, headers={"X-API-Key": API_KEY}, timeout=30)

    for bad in (3599, 10 * 365 * 24 * 3600 + 1):   # one below each bound
        assert put("weights/t1", {"ttl_seconds": bad}).status_code == 422, bad
    for ok in (3600, 10 * 365 * 24 * 3600):
        assert put("weights/t1", {"ttl_seconds": ok}).status_code == 204, ok
    assert put("weights/nope", {"ttl_seconds": 3600}).status_code == 404
    assert put("sampler_weights/t1", {"ttl_seconds": 3600}).status_code == 404   # the kinds are separate ids
    assert put("bogus/t1", {"ttl_seconds": 3600}).status_code == 400

    out = run_cli(server, "checkpoint", "set-ttl", p, "--ttl", "3600")
    assert out.returncode == 0, out.stderr
    assert 3500 < expires().timestamp() - time.time() <= 3600


def test_tinker_cli_checkpoint_list_and_download(service_client, server, rest, tmp_path):
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    p = tc.save_state("dl").result().path

    out = run_cli(server, "checkpoint", "list", "--limit", "0")
    assert out.returncode == 0, out.stderr
    assert p in {c["tinker_path"] for c in json.loads(out.stdout)["checkpoints"]}

    # a training checkpoint downloads through a temporary external export whose ttl the CLI renews
    out = run_cli(server, "checkpoint", "download", p, "--output", str(tmp_path / "out"))
    assert out.returncode == 0, out.stderr
    assert any(f.is_file() for f in (tmp_path / "out").rglob("*"))
    left = rest.list_user_checkpoints(limit=1000).result().checkpoints
    assert not [c for c in left if c.checkpoint_type == "external" and c.tinker_path.endswith("/download")]


def test_every_route_reports_one_checkpoint_shape(service_client, server, rest):
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    p = tc.save_state("shape").result().path

    def get(path):
        return requests.get(server.base_url + path, headers={"X-API-Key": API_KEY}, timeout=30).json()

    [own] = [c for c in get(f"/api/v1/training_runs/{tc.model_id}/checkpoints")["checkpoints"] if c["tinker_path"] == p]
    [every] = [c for c in get("/api/v1/checkpoints?limit=1000")["checkpoints"] if c["tinker_path"] == p]
    last = get(f"/api/v1/training_runs/{tc.model_id}")["last_checkpoint"]
    assert own == every == last   # one model: status and size on the run's last_checkpoint too
    assert own["status"] == "completed" and own["size_bytes"] and own["time"]
    [typed] = [c for c in rest.list_checkpoints(tc.model_id).result().checkpoints if c.tinker_path == p]
    assert typed.time.tzinfo is not None   # the CLI compares it with aware dates


def test_checkpoint_schema_is_one_model_with_a_required_time(tmp_path):
    config = TrainingConfig.from_env({"external_weights": {"url_signing_key": "k"}},
                                     environ={"METADATA_DIR": str(tmp_path), "TINKERCLOUD_STATE_URL": "redis+unix:///unused"})
    spec = build_faces(config, Registry()).sdk.openapi()
    schemas = spec["components"]["schemas"]

    def body(path):
        return spec["paths"][path]["get"]["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]

    one = "#/components/schemas/CheckpointsListResponse"
    assert body("/api/v1/checkpoints") == body("/api/v1/training_runs/{model_id}/checkpoints") == one
    assert schemas["CheckpointsListResponse"]["properties"]["checkpoints"]["items"] == {"$ref": "#/components/schemas/Checkpoint"}
    run = schemas["TrainingRunResponse"]["properties"]
    for field in ("last_checkpoint", "last_sampler_checkpoint"):
        assert {"$ref": "#/components/schemas/Checkpoint"} in run[field]["anyOf"]
    checkpoint = schemas["Checkpoint"]
    assert "time" in checkpoint["required"]
    assert checkpoint["properties"]["checkpoint_type"]["enum"] == ["training", "sampler", "external"]


def test_tinker_cli_deletes_checkpoints_before_a_date(service_client, server, rest):
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2)
    tc.save_state("old").result()
    tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    # the CLI compares each checkpoint's time with an aware date: a time without an offset is a TypeError
    out = run_cli(server, "checkpoint", "delete", "--run-id", tc.model_id, "--before", tomorrow, "--yes")
    assert out.returncode == 0, out.stderr
    assert rest.list_checkpoints(tc.model_id).result().checkpoints == []
