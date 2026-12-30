"""unload_model of a model the engine does not hold is 404 at submit, as delete_model is: the gateway reads that
404 as the model gone, and a 200 with a future that later fails would leave its row behind. The poll of a completed
unload names the model in a header, so the gateway drops the row then and not when the unload is accepted."""
from training.utils.helpers import MODEL_UNLOADED_HEADER

from .support import KEY, SOURCE, engine


def test_unload_of_an_unknown_model_is_404_at_submit_and_of_a_held_one_a_future(tmp_path):
    """Catches unload answering 200 for an unknown model and failing only in its future (400 'not found')."""
    with engine(tmp_path) as (c, _):
        r = c.post("/api/v1/unload_model", json={"model_id": "model_t_ffffffffffffffff"}, headers=KEY)
        assert r.status_code == 404 and "model_t_ffffffffffffffff" in r.json()["error"], r.text
        submitted = c.post("/api/v1/unload_model", json={"model_id": SOURCE, "seq_id": 2}, headers=KEY)
        assert submitted.status_code == 200, submitted.text
        rid = submitted.json()["request_id"]
        polled = c.post(f"/api/v1/retrieve_future/{rid}", json={"request_id": rid})
        assert polled.status_code == 200, polled.text
        assert polled.json()["model_id"] == SOURCE
        # Catches a completed unload whose poll does not name the model: the gateway would keep the row after the
        # engine had released it, and the session would still list a model get_info answers 404 for.
        assert polled.headers[MODEL_UNLOADED_HEADER] == SOURCE
        r = c.post("/api/v1/unload_model", json={"model_id": SOURCE}, headers=KEY)
        assert r.status_code == 404, r.text
