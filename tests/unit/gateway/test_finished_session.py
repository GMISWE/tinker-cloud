"""A finished session takes no new sampler; the samplers it made before stay usable."""
import pytest

from .support import MODEL, Harness, run, serve_uds
from .test_hot_path import PROMPT

MODEL_PATH = f"tinker://{MODEL}/sampler_weights/s"


async def _finish(h: Harness, sid: str, reason: str = "success") -> None:
    finished = await h.post_json(f"/api/v1/sessions/{sid}/finish", {"reason": {"type": reason}})
    assert finished.status_code == 200, finished.text


@pytest.mark.parametrize("names", [{"base_model": "fake/tiny"}, {"model_path": MODEL_PATH}])
def test_a_finished_session_gets_no_new_sampler(tmp_path, names):
    """Without the check, a sampler is made after /finish: on a session the client has closed."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register(base_model_sampling=True)
                sid = await h.create_session()
                await _finish(h, sid, "errored")
                r = await h.post_json("/api/v1/create_sampling_session", {"session_id": sid, "sampling_session_seq_id": 0, **names})
                assert r.status_code == 410 and r.json()["error"] == f"Session finished (errored): {sid}", r.text
                assert h.engine.requests == []
                unknown = await h.post_json("/api/v1/create_sampling_session", {"session_id": "nope", "sampling_session_seq_id": 0, **names})
                assert unknown.status_code == 404 and unknown.json()["error"] == "Session not found: nope", unknown.text
        finally:
            await h.close()
    run(main())


def test_a_sampler_made_before_finish_still_samples_and_takes_joiners(tmp_path):
    """A session check on the sampling or join path would end the samplers /finish leaves alone."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                made = await h.post_json("/api/v1/create_sampling_session", {"session_id": sid, "sampling_session_seq_id": 0, "model_path": MODEL_PATH})
                assert made.status_code == 200, made.text
                sampler_id = made.json()["sampling_session_id"]
                await _finish(h, sid)
                sampled = await h.post_json("/api/v1/asample", {**PROMPT, "sampling_session_id": sampler_id})
                assert sampled.status_code == 200, sampled.text
                assert h.engine.requests[-1]["path"] == "/api/v1/asample"
                joined = await h.post_json("/api/v1/join_sampling_session", {"sampling_session_id": sampler_id})
                assert joined.status_code == 200 and joined.json()["client_counter"] == 1, joined.text
        finally:
            await h.close()
    run(main())
