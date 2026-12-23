"""The checkpoint lists: SDK search filters and stable cursor paging over real stored records."""
import asyncio
import json
from datetime import datetime, timedelta
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from tinkercloud.training.checkpoints import CheckpointKind, CheckpointRef, CheckpointSaveOptions
from tinkercloud.training.models.requests import LOCAL_OWNER
from training.gateway import records as gateway_records
from training.gateway.app import build_faces
from training.gateway.registry import Registry
from training.gateway.sessions import SessionStore

from .support import API_KEY, config

PATH = "/api/v1/checkpoints/search"
KEY = {"X-API-Key": API_KEY}
W, S, E = CheckpointKind.WEIGHTS, CheckpointKind.SAMPLER_WEIGHTS, CheckpointKind.EXTERNAL_WEIGHTS


@pytest.fixture
def client(store):
    faces = build_faces(config(storage={"checkpoint_base": str(store.base), "metadata_dir": str(store.base / "meta")}), Registry(), SessionStore(None))
    return TestClient(faces.sdk, raise_server_exceptions=False)


def _set_created_at(store, ref, time):
    async def change():
        text = await store.record_store.entry(ref.model_id, ref.record_key)
        entry = {which: rec and {**rec, "created_at": time} for which, rec in json.loads(text).items()}
        assert await store.record_store.replace_entry(ref.model_id, ref.record_key, text, json.dumps(entry), engine=store.engine)
    asyncio.run(change())


def _save(store, model_id, kind, name, time, metadata=None, base_model="org/model-a", persist=True, status="completed"):
    if base_model is not None:
        store.save_run(model_id, {"base_model": base_model})
    ticket = store.begin_save(model_id, kind, name,
        options=CheckpointSaveOptions(ttl_seconds=None, overwrite=False, user_metadata=metadata),
        persist=persist, optimizer_config={"type": "adamw"})
    if persist:
        (ticket.root / "weights.bin").write_bytes(name.encode())
    if status == "completed":
        store.complete(ticket)
    elif status == "failed":
        store.fail(ticket, "test failure")
    _set_created_at(store, ticket.ref, time)
    return ticket.ref.uri


@pytest.fixture
def seeded(store):
    return [
        _save(store, "run_a", W, "a", "2026-01-01T00:00:01", {"experiment": "nightly", "candidate": "best"}),
        _save(store, "run_a", S, "s", "2026-01-01T00:00:02", {"experiment": "nightly"}),
        _save(store, "run_b", W, "b", "2026-01-01T00:00:03", {"experiment": "other", "candidate": "best"}, "org/model-b"),
        _save(store, "run_b", E, "e", "2026-01-01T00:00:04", {"experiment": "nightly", "candidate": "best"}, "org/model-b"),
    ]


def _search(client, body):
    response = client.post(PATH, json=body, headers=KEY)
    assert response.status_code == 200, response.text
    return response.json()


def test_filters_compose_before_the_page_is_selected(client, seeded):
    response = _search(client, {"user_metadata": {"experiment": "nightly", "candidate": "best"},
        "checkpoint_type": "training", "base_models": ["org/model-a"], "limit": 1})
    assert [c["tinker_path"] for c in response["checkpoints"]] == [seeded[0]]
    assert response["checkpoints"][0]["base_model"] == "org/model-a"
    assert response["next_cursor"] is None


@pytest.mark.parametrize("metadata, indices", [
    ({"experiment": "nightly", "candidate": "best"}, [3, 0]),
    ({"experiment": "Nightly"}, []),
    ({"experiment": "night"}, []),
    ({"missing": ""}, []),
])
def test_every_metadata_pair_must_match_exactly(client, seeded, metadata, indices):
    response = _search(client, {"user_metadata": metadata})
    assert [c["tinker_path"] for c in response["checkpoints"]] == [seeded[i] for i in indices]


@pytest.mark.parametrize("kind, indices", [("training", [2, 0]), ("sampler", [1]), ("external", [3])])
def test_the_sdk_checkpoint_types_are_searchable(client, seeded, kind, indices):
    response = _search(client, {"checkpoint_type": kind})
    assert [c["tinker_path"] for c in response["checkpoints"]] == [seeded[i] for i in indices]


@pytest.mark.parametrize("models, indices", [(None, [3, 2, 1, 0]),
    (["org/model-a", "org/model-b"], [3, 2, 1, 0]), (["org/model-a"], [1, 0]), ([], []), (["missing"], [])])
def test_base_model_matching_is_any_of_and_an_empty_list_matches_none(client, seeded, models, indices):
    response = _search(client, {"base_models": models})
    assert [c["tinker_path"] for c in response["checkpoints"]] == [seeded[i] for i in indices]


@pytest.mark.parametrize("owner", [{"type": "own"}, {"type": "accessible"},
    {"type": "user", "owner_urns": [LOCAL_OWNER]}, {"type": "user", "owner_urns": ["other", LOCAL_OWNER]}])
def test_the_local_owner_is_searchable(client, seeded, owner):
    response = _search(client, {"owner": owner})
    assert [c["tinker_path"] for c in response["checkpoints"]] == list(reversed(seeded))


def test_another_owner_has_no_results(client, seeded):
    assert _search(client, {"owner": {"type": "user", "owner_urns": ["another-owner"]}}) == {
        "checkpoints": [], "next_cursor": None}


@pytest.mark.parametrize("projects", [None, ["default"]])
def test_projects_follow_the_existing_session_search_policy(client, seeded, projects):
    response = _search(client, {"project_ids": projects})
    assert [c["tinker_path"] for c in response["checkpoints"]] == list(reversed(seeded))


def test_an_empty_project_list_matches_no_checkpoints(client, seeded):
    """Catches `[]` read as `None`: the SDK takes None as every listable project, and `[]` names none, as an empty
    `base_models` matches nothing by the SDK's own text. The two lists must read alike."""
    assert _search(client, {"project_ids": []}) == {"checkpoints": [], "next_cursor": None}


@pytest.mark.parametrize("projects", [["missing-project"], ["default", "missing-project"]])
def test_an_unknown_project_is_a_named_404(client, seeded, projects):
    response = client.post(PATH, json={"project_ids": projects}, headers=KEY)
    assert response.status_code == 404 and "missing-project" in response.text


@pytest.mark.parametrize("limit", [1, 2, 3, 50, 200])
def test_tied_timestamps_across_runs_and_kinds_page_exactly_once(client, store, limit):
    expected = [_save(store, f"run_{i % 2}", kind, f"c{i}", "2026-01-01T00:00:00")
                for i, kind in enumerate([W, S, E, W, S, E])]
    seen, cursor = [], None
    for _ in range(len(expected) + 1):
        response = _search(client, {"limit": limit, "cursor": cursor})
        seen.extend(c["tinker_path"] for c in response["checkpoints"])
        cursor = response["next_cursor"]
        if cursor is None:
            break
        assert UUID(cursor["last_checkpoint_uuid"]).version == 5
        assert datetime.fromisoformat(cursor["last_created_at"].replace("Z", "+00:00")).utcoffset() == timedelta(0)
    else:
        pytest.fail("cursor did not reach the end")
    assert len(seen) == len(set(seen)) == len(expected)
    assert set(seen) == set(expected)


def test_a_newer_insert_and_an_older_delete_do_not_repeat_the_first_page(client, store):
    paths = [_save(store, "run", W, f"c{i}", f"2026-01-01T00:00:0{i}") for i in range(1, 5)]
    first = _search(client, {"limit": 2})
    assert [c["tinker_path"] for c in first["checkpoints"]] == paths[:1:-1]
    _save(store, "run", W, "new", "2026-01-01T00:00:05")
    store.delete(CheckpointRef.parse(paths[0]))
    second = _search(client, {"limit": 2, "cursor": first["next_cursor"]})
    assert [c["tinker_path"] for c in second["checkpoints"]] == [paths[1]]
    assert second["next_cursor"] is None


def test_search_and_existing_lists_share_one_checkpoint_shape(client, store):
    _save(store, "run", W, "c", "2026-01-01T00:00:00")
    searched = _search(client, {})["checkpoints"][0]
    all_runs = client.get("/api/v1/checkpoints", headers=KEY).json()["checkpoints"][0]
    one_run = client.get("/api/v1/training_runs/run/checkpoints", headers=KEY).json()["checkpoints"][0]
    assert searched == all_runs == one_run
    schema = client.app.openapi()["components"]["schemas"]
    assert schema["CheckpointSearchResponse"]["properties"]["checkpoints"]["items"]["$ref"].endswith("/Checkpoint")
    assert schema["CheckpointSearchRequest"]["properties"]["limit"] == {
        "type": "integer", "maximum": 200, "minimum": 1, "title": "Limit", "default": 50}


@pytest.mark.parametrize("body", [
    {"limit": 0}, {"limit": 201}, {"limit": None}, {"checkpoint_type": "weights"},
    {"user_metadata": {"number": 1}}, {"unexpected": "ignored"},
    {"owner": {"type": "user"}}, {"owner": {"type": "own", "owner_urns": [LOCAL_OWNER]}},
    {"owner": {"type": "user", "owner_urns": ["user"] * 11}},
    {"cursor": {"last_created_at": "2026-01-01T00:00:00", "last_checkpoint_uuid": "x"}},
    {"cursor": {"last_created_at": "2026-01-01T00:00:00Z"}},
])
def test_invalid_search_input_is_rejected(client, seeded, body):
    response = client.post(PATH, json=body, headers=KEY)
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_auth_is_checked_before_project_details_are_exposed(client, seeded, headers):
    response = client.post(PATH, json={"project_ids": ["private-project"]}, headers=headers)
    assert response.status_code == 401 and "private-project" not in response.text


def test_search_uses_the_same_persistent_record_set_as_the_existing_list(client, store):
    paths = [_save(store, "run", W, status, f"2026-01-01T00:00:0{i}", status=status)
             for i, status in enumerate(["pending", "completed", "failed"])]
    _save(store, "run", S, "ephemeral", "2026-01-01T00:00:09", persist=False)
    response = _search(client, {})
    assert [c["tinker_path"] for c in response["checkpoints"]] == list(reversed(paths))
    assert [c["status"] for c in response["checkpoints"]] == ["failed", "completed", "pending"]


def test_legacy_records_without_metadata_or_a_training_run_are_searchable(client, store):
    path = _save(store, "orphan", W, "legacy", "2026-01-01T00:00:00", base_model=None)
    response = _search(client, {})
    assert response["checkpoints"][0]["tinker_path"] == path
    assert response["checkpoints"][0]["base_model"] is None
    assert _search(client, {"user_metadata": {"missing": ""}})["checkpoints"] == []
    assert _search(client, {"base_models": ["org/model-a"]})["checkpoints"] == []


def _count_run_reads(monkeypatch):
    reads = []
    original = gateway_records.Records.run

    async def run(self, run_id):
        reads.append(run_id)
        return await original(self, run_id)
    monkeypatch.setattr(gateway_records.Records, "run", run)
    return reads


def test_a_listing_reads_each_runs_record_once_not_once_per_checkpoint(client, store, monkeypatch):
    """Catches a base model looked up per checkpoint: a run with K checkpoints would read its record K times on every
    listing of the existing routes, not only on a search."""
    for i in range(5):
        _save(store, "run_a", W, f"a{i}", f"2026-01-01T00:00:0{i}")
    for i in range(3):
        _save(store, "run_b", W, f"b{i}", f"2026-01-02T00:00:0{i}", base_model="org/model-b")
    reads = _count_run_reads(monkeypatch)
    assert len(client.get("/api/v1/training_runs/run_a/checkpoints", headers=KEY).json()["checkpoints"]) == 5
    assert reads == ["run_a"]
    reads.clear()
    assert len(client.get("/api/v1/checkpoints?limit=100", headers=KEY).json()["checkpoints"]) == 8
    assert sorted(reads) == ["run_a", "run_b"]
    reads.clear()
    assert len(_search(client, {})["checkpoints"]) == 8
    assert sorted(reads) == ["run_a", "run_b"]
    reads.clear()
    assert len(_search(client, {"base_models": ["org/model-b"]})["checkpoints"]) == 3
    assert sorted(reads) == ["run_a", "run_b"]            # the filter reads each run once, a match does not read again


def test_a_listing_names_the_base_model_of_every_checkpoint_it_reads_once(client, store):
    """Catches a base model passed to the wrong run's checkpoints once it is read per run, not per checkpoint."""
    _save(store, "run_a", W, "a", "2026-01-01T00:00:01")
    _save(store, "run_b", W, "b", "2026-01-01T00:00:02", base_model="org/model-b")
    _save(store, "run_c", W, "c", "2026-01-01T00:00:03", base_model=None)          # a legacy checkpoint with no run record
    listed = {c["tinker_path"].rsplit("/", 1)[-1]: c["base_model"] for c in client.get("/api/v1/checkpoints", headers=KEY).json()["checkpoints"]}
    assert listed == {"a": "org/model-a", "b": "org/model-b", "c": None}
    assert {c["tinker_path"].rsplit("/", 1)[-1]: c["base_model"] for c in _search(client, {})["checkpoints"]} == listed


def test_empty_search_has_no_next_cursor(client):
    assert _search(client, {}) == {"checkpoints": [], "next_cursor": None}


def test_a_cursor_stays_valid_at_another_worker(client, store, seeded):
    first = _search(client, {"limit": 2})
    faces = build_faces(config(storage={"checkpoint_base": str(store.base), "metadata_dir": str(store.base / "meta")}), Registry(), SessionStore(None))
    other = TestClient(faces.sdk, raise_server_exceptions=False)
    second = _search(other, {"limit": 2, "cursor": first["next_cursor"]})
    assert [c["tinker_path"] for c in second["checkpoints"]] == list(reversed(seeded[:2]))
    assert _search(client, {"limit": 2})["next_cursor"] == first["next_cursor"]


def test_expired_checkpoints_are_in_no_list_or_total(client, store):
    kept = [_save(store, "run_a", W, "a1", "2026-01-01T00:00:01"), _save(store, "run_b", S, "b1", "2026-01-01T00:00:02")]
    gone = _save(store, "run_a", W, "expired", "2026-01-01T00:00:03")
    assert store.set_ttl(CheckpointRef.parse(gone), 0)
    listed = client.get("/api/v1/checkpoints?limit=1", headers=KEY).json()
    assert [c["tinker_path"] for c in listed["checkpoints"]] == kept[1:] and listed["cursor"]["total_count"] == 2
    assert [c["tinker_path"] for c in client.get("/api/v1/training_runs/run_a/checkpoints", headers=KEY).json()["checkpoints"]] == kept[:1]


def test_a_runs_last_checkpoints_are_the_newest_loadable_ones(client, store):
    """Catches a pending, failed or expired checkpoint, or an export, shown as the one to resume from."""
    run = {"is_lora": True, "lora_rank": 2, "last_request_time": "2026-01-01T00:00:00", "model_owner": "o", "corrupted": False}
    ok = _save(store, "run", W, "ok", "2026-01-01T00:00:01")
    sampler = _save(store, "run", S, "s1", "2026-01-01T00:00:02")
    _save(store, "run", W, "pending", "2026-01-01T00:00:03", status="pending")
    _save(store, "run", W, "failed", "2026-01-01T00:00:04", status="failed")
    assert store.set_ttl(CheckpointRef.parse(_save(store, "run", W, "old", "2026-01-01T00:00:05")), 0)
    _save(store, "run", E, "hf", "2026-01-01T00:00:06")
    store.save_run("run", {"base_model": "org/model-a", **run})
    shown = client.get("/api/v1/training_runs/run", headers=KEY).json()
    assert shown["last_checkpoint"]["tinker_path"] == ok and shown["last_checkpoint"]["checkpoint_type"] == "training"
    assert shown["last_sampler_checkpoint"]["tinker_path"] == sampler
