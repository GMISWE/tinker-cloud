"""A taken optimizer step remains retrievable when an allowed metric overflows."""
import math

from tinker import types

from .conftest import make_datum


def test_a_completed_step_with_an_infinite_metric_is_retrieved_without_reexecution(service_client, server):
    """Two finite learning rates overflow fake_w; raw retries and SDK reads must not fail or retake the step."""
    client = service_client.create_lora_training_client(base_model="fake/tiny", rank=2).result()
    client.forward_backward([make_datum([1, 2, 3, 4])], "cross_entropy").result()
    first = client.optim_step(types.AdamParams(learning_rate=1e308)).result()
    assert first.metrics["fake_w"] == 1e308 and first.metrics["grad_norm"] == 1.0
    client.forward_backward([make_datum([1, 2, 3, 4])], "cross_entropy").result()
    submitted = server.post("/api/v1/optim_step", {
        "model_id": client.model_id, "adam_params": {"learning_rate": 1e308}})
    assert submitted.status_code == 200, submitted.text
    for _ in range(2):
        response = server.post("/api/v1/retrieve_future", {"request_id": submitted.json()["request_id"]})
        assert response.status_code == 200, (response.status_code, response.text)
        assert response.json()["metrics"]["fake_w"] == "inf"
        assert response.json()["metrics"]["grad_norm"] == 2.0
    assert len([entry for entry in server.trace()
                if entry["model_id"] == client.model_id and entry["op"] == "apply_optimizer_step"]) == 2
    parsed = client.optim_step(types.AdamParams(learning_rate=0.0)).result(timeout=10)
    assert parsed.metrics["fake_w"] == math.inf and parsed.metrics["grad_norm"] == 3.0
    assert len([entry for entry in server.trace()
                if entry["model_id"] == client.model_id and entry["op"] == "apply_optimizer_step"]) == 3
