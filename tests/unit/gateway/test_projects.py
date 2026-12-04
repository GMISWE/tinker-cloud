"""The server has one project, `default`: a session asked for another is refused by name, not filed under it."""
from .support import Harness, run

SESSION = {"tags": [], "user_metadata": {}, "sdk_version": "t"}


def test_a_session_for_another_project_is_404_and_names_the_variable_the_sdk_reads(tmp_path):
    """Catches create_session dropping project_id: a session asked for project p1 landed in `default` without a word,
    and a user who carries hosted Tinker's TINKER_PROJECT_ID could not tell why every session failed."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            r = await h.post_json("/api/v1/create_session", {**SESSION, "project_id": "p1"})
            assert r.status_code == 404, r.text
            assert "p1" in r.json()["error"] and "TINKER_PROJECT_ID" in r.json()["error"], r.text
            for doc in ({**SESSION, "project_id": "default"}, {**SESSION, "project_id": None}, SESSION):
                r = await h.post_json("/api/v1/create_session", doc)
                assert r.status_code == 200, (doc, r.text)
        finally:
            await h.close()
    run(main())


def test_session_search_answers_an_unknown_project_with_the_same_404(tmp_path):
    """Catches session search and create_session answering one unknown project two ways (a status or a body the
    other route does not give)."""
    async def main():
        h = Harness(str(tmp_path))
        try:
            created = await h.post_json("/api/v1/create_session", {**SESSION, "project_id": "p1"})
            searched = await h.post_json("/api/v1/sessions/search", {"project_ids": ["p1"]})
            assert searched.status_code == created.status_code == 404, searched.text
            assert searched.json()["error"] == created.json()["error"], (searched.text, created.text)
        finally:
            await h.close()
    run(main())
