"""A held sampler sequence is answered before target resolution, but after session liveness."""
import pytest

from .support import MODEL, Harness, run, serve_uds


@pytest.mark.parametrize("changed", [False, True], ids=["same-body", "other-body"])
def test_a_held_sampler_sequence_needs_no_running_engine(tmp_path, changed):
    """Catches success/refusal that still contacts the engine: its closed socket must cause neither 503 nor a new sampler."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                body = {"session_id": sid, "sampling_session_seq_id": 0,
                        "model_path": f"tinker://{MODEL}/sampler_weights/s"}
                first = await h.post_json("/api/v1/create_sampling_session", body)
                assert first.status_code == 200, first.text
            retry = await h.post_json("/api/v1/create_sampling_session", {**body, "base_model": "other"} if changed else body)
            assert retry.status_code == (409 if changed else 200), retry.text
            if changed:
                assert "sampling_session_seq_id 0" in retry.json()["error"]
            else:
                assert retry.json() == first.json()
            assert (await h.get(f"/api/v1/sessions/{sid}")).json()["sampler_ids"] == [first.json()["sampling_session_id"]]
            assert [q["path"] for q in h.engine.requests] == ["/api/v1/resolve_sampler_target"]
            unreserved = await h.post_json("/api/v1/create_sampling_session", {**body, "sampling_session_seq_id": 1})
            assert unreserved.status_code == 503, unreserved.text
        finally:
            await h.close()
    run(main())


def test_a_held_sampler_sequence_does_not_bypass_session_finish_or_expiry(tmp_path):
    """Catches dedup placed before inactive_session: a finished session must return 410 even for a held or conflicting body."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            async with serve_uds(h.engine, h.engine_socket):
                await h.register()
                sid = await h.create_session()
                body = {"session_id": sid, "sampling_session_seq_id": 0,
                        "model_path": f"tinker://{MODEL}/sampler_weights/s"}
                first = await h.post_json("/api/v1/create_sampling_session", body)
                assert first.status_code == 200, first.text
                finished = await h.post_json(f"/api/v1/sessions/{sid}/finish", {"reason": {"type": "success"}})
                assert finished.status_code == 200, finished.text
                for retry in (body, {**body, "base_model": "other"}):
                    refused = await h.post_json("/api/v1/create_sampling_session", retry)
                    assert refused.status_code == 410, refused.text
                await h.gateway.store.claim_expired(-1)
                gone = await h.post_json("/api/v1/create_sampling_session", body)
                assert gone.status_code == 404 and gone.json()["error"] == f"Session not found: {sid}", gone.text
                assert [q["path"] for q in h.engine.requests] == ["/api/v1/resolve_sampler_target"]
        finally:
            await h.close()
    run(main())
