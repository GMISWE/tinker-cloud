"""unload_model of a model the engine does not hold is 404 at submit, as delete_model is: the gateway reads that
404 as the model gone, and a 200 with a future that later fails would leave its row behind."""
from .support import KEY, SOURCE, done, engine


def test_unload_of_an_unknown_model_is_404_at_submit_and_of_a_held_one_a_future(tmp_path):
    """Catches unload answering 200 for an unknown model and failing only in its future (400 'not found')."""
    with engine(tmp_path) as (c, _):
        r = c.post("/api/v1/unload_model", json={"model_id": "model_t_ffffffffffffffff"}, headers=KEY)
        assert r.status_code == 404 and "model_t_ffffffffffffffff" in r.json()["error"], r.text
        assert done(c, c.post("/api/v1/unload_model", json={"model_id": SOURCE, "seq_id": 2}, headers=KEY))["model_id"] == SOURCE
        r = c.post("/api/v1/unload_model", json={"model_id": SOURCE}, headers=KEY)
        assert r.status_code == 404, r.text
