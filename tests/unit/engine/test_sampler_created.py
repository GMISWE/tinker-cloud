"""What the engine tells the gateway of a new sampler, on the answer to the poll of its save."""
import json

import pytest

from training.utils.helpers import SAMPLER_CREATED_HEADER

from .support import SOURCE, engine


@pytest.mark.parametrize("kind", ["snapshot", "inflight"])
def test_an_ephemeral_save_names_its_sampler_in_the_header_only(tmp_path, kind):
    """Catches a sampler pinned to no version, an inflight one pinned to the version of its save, and a client that is given
    the gateway's fields."""
    with engine(tmp_path) as (c, _path):
        step = c.post("/api/v1/optim_step", json={"model_id": SOURCE, "seq_id": 2, "adam_params": {}}).json()["request_id"]
        assert c.post("/api/v1/retrieve_future", json={"request_id": step}).status_code == 200
        saved = c.post("/api/v1/save_weights_for_sampler", json={
            "model_id": SOURCE, "seq_id": 3, "sampling_session_seq_id": 0, "kind": kind}).json()
        r = c.post("/api/v1/retrieve_future", json={"request_id": saved["request_id"]})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body.keys() == {"path", "sampling_session_id", "uri", "type"}
        created = json.loads(r.headers[SAMPLER_CREATED_HEADER])
        version = created.pop("pinned_version")
        assert version is None if kind == "inflight" else version >= 1
        assert created == {"sampler_id": body["sampling_session_id"], "model_id": SOURCE, "model_path": body["uri"],
                           "base_model": "fake/tiny"}
        named = c.post("/api/v1/save_weights_for_sampler", json={"model_id": SOURCE, "seq_id": 4, "path": "n"}).json()
        assert SAMPLER_CREATED_HEADER not in c.post("/api/v1/retrieve_future", json={"request_id": named["request_id"]}).headers
