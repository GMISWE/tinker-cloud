"""Session display names and search (SDK >= 0.38), with one implicit owner and project."""
import uuid

import pytest
import requests
from tinker import types

from .conftest import API_KEY

OWNER = "urn:tinkercloud:owner:local"


@pytest.fixture(scope="module")
def run_tag():
    return uuid.uuid4().hex


def _session(server, run_tag, display_name=None, **metadata):
    import tinker
    sc = tinker.ServiceClient(base_url=server.base_url, api_key=API_KEY, display_name=display_name,
                              user_metadata={"run": run_tag, **metadata})
    return sc, sc.holder.get_session_id()


def _search(service_client, **fields):
    return service_client.create_rest_client().search_sessions(types.SessionSearchRequest(**fields)).result()


def _get(server, path):
    return requests.get(server.base_url + path, headers={"X-API-Key": API_KEY}, timeout=30)


def test_display_name_is_stored_and_echoed(server, run_tag):
    _, named = _session(server, run_tag, display_name="Run Alpha")
    _, plain = _session(server, run_tag)
    assert _get(server, f"/api/v1/sessions/{named}").json()["display_name"] == "Run Alpha"
    assert _get(server, f"/api/v1/sessions/{plain}").json()["display_name"] is None


def test_search_filters_as_documented(service_client, server, run_tag):
    tag = {"run": run_tag}
    _, alpha = _session(server, run_tag, display_name="Nightly Run Alpha", kind="a")
    _, beta = _session(server, run_tag, display_name="nightly beta", kind="b")
    sc_done, done = _session(server, run_tag, display_name="finished one", kind="a")
    sc_done.close("success", detail="t").result()

    names = lambda page: {s.session_id for s in page.sessions}   # noqa: E731
    assert names(_search(service_client, user_metadata=tag, display_name="alpha NIGHTLY")) == {alpha}
    assert names(_search(service_client, user_metadata=tag, display_name="nightly")) == {alpha, beta}
    assert names(_search(service_client, user_metadata=tag, session_id=beta, display_name="nightly alpha")) == {alpha, beta}
    assert names(_search(service_client, user_metadata={**tag, "kind": "a"})) == {alpha, done}
    active = _search(service_client, user_metadata=tag, statuses=[types.ActiveSessionStatusQuery()])
    assert done not in names(active) and {alpha, beta} <= names(active)
    finished = _search(service_client, user_metadata=tag, statuses=[types.ClientFinishedSessionStatusQuery(reasons=["success"])])
    assert names(finished) == {done}
    s = finished.sessions[0]
    assert s.owner == OWNER and s.project_id == "default" and s.display_name == "finished one"
    assert s.status.type == "client_finished" and s.status.reason.type == "success"
    assert names(_search(service_client, user_metadata=tag, owner=types.UserSearchOwner(owner_urns=["urn:x"]))) == set()
    assert {alpha, beta, done} <= names(_search(service_client, user_metadata=tag, owner=types.AccessibleSearchOwner()))


@pytest.mark.parametrize("display_name", [
    " ",        # catches a check for the empty string alone
    "\x1c",     # catches pydantic's strip_whitespace or a \S pattern, which do not take it as whitespace; str.split() does
    "\u3000",   # catches a check for ASCII whitespace alone
])
def test_a_display_name_of_whitespace_is_422_naming_the_field(server, run_tag, display_name):
    """It holds no word, so every session with a name matched, a search for one session_id included."""
    _, sid = _session(server, run_tag, display_name="named")
    r = server.post("/api/v1/sessions/search", {"session_id": sid, "display_name": display_name})
    assert r.status_code == 422, r.text
    (error,) = r.json()["detail"]
    assert (error["loc"], error["type"], error["input"]) == (["body", "display_name"], "value_error", display_name)
    assert error["msg"] == "Value error, display_name is all whitespace: it holds no word to search for"


def test_whitespace_around_the_words_of_a_display_name_is_still_searched(server, run_tag):
    """Catches a refusal of any display_name that starts or ends with whitespace."""
    _, sid = _session(server, run_tag, display_name="Padded Name")
    r = server.post("/api/v1/sessions/search", {"user_metadata": {"run": run_tag}, "display_name": " name\tPADDED\n"})
    assert r.status_code == 200, r.text
    assert [s["session_id"] for s in r.json()["sessions"]] == [sid]


def test_a_null_display_name_is_no_filter(server, run_tag):
    """Catches a whitespace check that reads the null as a string, a 500."""
    _, sid = _session(server, run_tag)
    r = server.post("/api/v1/sessions/search", {"session_id": sid, "display_name": None})
    assert r.status_code == 200, r.text
    assert [s["session_id"] for s in r.json()["sessions"]] == [sid]


def test_search_pages_newest_first_with_a_cursor(service_client, server, run_tag):
    tag = {"run": run_tag, "page": "yes"}
    made = [_session(server, run_tag, page="yes")[1] for _ in range(7)]
    seen, cursor = [], None
    while True:
        page = _search(service_client, user_metadata=tag, limit=3, cursor=cursor)
        seen += [s.session_id for s in page.sessions]
        created = [s.created_at for s in page.sessions]
        assert created == sorted(created, reverse=True)
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    assert sorted(seen) == sorted(made) and len(seen) == 7
    assert seen[0] == made[-1]   # newest first


def test_search_refuses_an_unknown_project(server):
    r = server.post("/api/v1/sessions/search", {"project_ids": ["p1"]})
    assert r.status_code == 404, r.text
    assert "p1" in r.text
    assert server.post("/api/v1/sessions/search", {"project_ids": ["default"]}).status_code == 200
    assert server.post("/api/v1/sessions/search", {"limit": 0}).status_code == 422
    assert server.post("/api/v1/sessions/search", {"limit": 201}).status_code == 422


def test_search_counts_the_sessions_checkpoints(service_client, server, run_tag):
    sc, sid = _session(server, run_tag, display_name="with checkpoints")
    tc = sc.create_lora_training_client(base_model="fake/tiny", rank=2)
    tc.save_state("one").result()
    tc.save_state("two").result()
    page = _search(service_client, session_id=sid)
    assert [s.checkpoints_count for s in page.sessions] == [2]
