"""One owner rule for every search: this server has one owner, LOCAL_OWNER."""
import pytest

from tinkercloud.training.models.requests import LOCAL_OWNER, SearchOwner, owner_is_local


@pytest.mark.parametrize("owner, expected", [
    ({"type": "own"}, True),
    ({"type": "accessible"}, True),
    ({"type": "user", "owner_urns": [LOCAL_OWNER]}, True),
    ({"type": "user", "owner_urns": ["urn:other", LOCAL_OWNER]}, True),
    ({"type": "user", "owner_urns": ["urn:other"]}, False),
])
def test_only_the_local_owner_is_searchable(owner, expected):
    """Catches the rule written twice and drifting. The session search and the checkpoint search must answer alike
    for every owner. A search for another user's records matches none."""
    assert owner_is_local(SearchOwner(**owner)) is expected
