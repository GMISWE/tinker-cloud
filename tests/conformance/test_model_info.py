"""LoRA info comes from the stored lora_config; a failed create leaves no session link."""
import asyncio
import json

import requests

from tinkercloud.training.state.connection import StateConnection

from .conftest import API_KEY


def test_get_info_and_weights_info_report_lora(service_client, server):
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=16)
    info = server.post("/api/v1/get_info", {"model_id": tc.model_id}).json()
    assert info["is_lora"] is True and info["lora_rank"] == 16

    path = tc.save_state("info").result().path
    wi = server.post("/api/v1/weights_info", {"tinker_path": path}).json()
    assert wi == {"base_model": "fake/tiny", "is_lora": True, "lora_rank": 16,
                  "train_unembed": True, "train_mlp": True, "train_attn": True, "optimizer_config": {"type": "adamw"}}

    spath = tc.save_weights_for_sampler("sinfo").result().path
    assert spath == f"tinker://{tc.model_id}/sampler_weights/sinfo"
    wi = server.post("/api/v1/weights_info", {"tinker_path": spath}).json()
    assert wi["is_lora"] is True and wi["lora_rank"] == 16
    saved = [t for t in server.trace() if t["op"] == "save_checkpoint" and t["model_id"] == tc.model_id
             and t["root"].endswith("/sinfo")]
    assert saved and saved[0]["persist"] is True and saved[0]["step"] == 2


def test_weights_info_names_the_modules_the_lora_trains(service_client):
    """Catches a checkpoint's `train_*` flags left out of the answer, or one flag answered for another: the SDK reads a
    missing flag as None, and `tinker checkpoint push-hf` then leaves the trained modules out of the model card."""
    rest = service_client.create_rest_client()
    for off in ("train_unembed", "train_mlp", "train_attn"):
        flags = {"train_unembed": True, "train_mlp": True, "train_attn": True, off: False}
        tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=8, **flags)
        info = rest.get_weights_info_by_tinker_path(tc.save_state("flags").result().path).result()
        assert {name: getattr(info, name) for name in flags} == flags


def test_full_param_model_reports_no_lora(service_client, server):
    tc = service_client.create_lora_training_client(base_model="fake/tiny", rank=0)
    info = server.post("/api/v1/get_info", {"model_id": tc.model_id}).json()
    assert info["is_lora"] is False and info["lora_rank"] is None


def test_failed_create_leaves_no_session_link(server, tmp_path):
    sess = server.post("/api/v1/create_session", {"tags": [], "user_metadata": {}, "sdk_version": "t"}).json()
    session_id = sess["session_id"]
    # a model whose config.json declares a classification head: the fake backend
    # is language-modeling only, so this create fails inside the task
    model_dir = tmp_path / "fake-cls"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(
        {"architectures": ["FakeForSequenceClassification"], "num_labels": 3, "max_position_embeddings": 2048}))
    r = server.post("/api/v1/create_model", {
        "session_id": session_id, "model_seq_id": 1, "base_model": str(model_dir),
        "lora_config": {"rank": 8},
    })
    assert r.status_code == 200, r.text
    fut = server.post("/api/v1/retrieve_future", {"request_id": r.json()["request_id"]}, timeout=60)
    assert fut.status_code == 400, fut.text  # failed future
    summary = requests.get(f"{server.base_url}/api/v1/sessions/{session_id}",
                           headers={"X-API-Key": API_KEY}, timeout=10)
    assert summary.status_code == 200, summary.text
    assert summary.json()["training_run_ids"] == []
    left = asyncio.run(_model_keys(server.state_url, session_id, r.json()["model_id"]))
    assert left == (0, 0)   # the session's link, and the model's own row


async def _model_keys(state_url, session_id, model_id):
    state = StateConnection(state_url)
    return (await state.command(b"EXISTS", f"session_models:{{{session_id}}}".encode()),
            await state.command(b"EXISTS", f"model:{{{model_id}}}".encode()))
