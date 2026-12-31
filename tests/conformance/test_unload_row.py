"""While unload_model is in flight the session still lists the model: the engine holds it until the future completes."""
import requests

from .conftest import API_KEY


def test_an_accepted_unload_keeps_the_session_listing_until_the_future_completes(service_client, server):
    """Catches the gateway dropping the row on unload's 200. The session then lists no model, health still names it,
    and get_info still answers 200."""
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).result()
    session_id = service_client.holder.get_session_id()
    model_id = tc.model_id
    hold = server.gate / f"{model_id}.delete.hold"
    hold.touch()
    try:
        unload = server.post("/api/v1/unload_model", {"model_id": model_id})
        assert unload.status_code == 200, unload.text
        session = requests.get(f"{server.base_url}/api/v1/sessions/{session_id}",
                               headers={"X-API-Key": API_KEY}, timeout=30)
        assert session.status_code == 200, session.text
        assert model_id in session.json()["training_run_ids"], session.text
        health = requests.get(f"{server.base_url}/health", headers={"X-API-Key": API_KEY}, timeout=30)
        assert model_id in health.json()["model_ids"], health.text
        assert server.post("/api/v1/get_info", {"model_id": model_id}).status_code == 200
    finally:
        hold.unlink()
    done = server.post("/api/v1/retrieve_future", {"request_id": unload.json()["request_id"]}, timeout=60)
    assert done.status_code == 200, done.text
    session = requests.get(f"{server.base_url}/api/v1/sessions/{session_id}",
                           headers={"X-API-Key": API_KEY}, timeout=30)
    assert model_id not in session.json()["training_run_ids"], session.text
    assert server.post("/api/v1/get_info", {"model_id": model_id}).status_code == 404
