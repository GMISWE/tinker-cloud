import hmac

import pytest


@pytest.fixture
def compared_keys(monkeypatch):
    """The second argument of every hmac.compare_digest call, in call order; the real comparison still runs."""
    compared = []
    real = hmac.compare_digest
    monkeypatch.setattr(hmac, "compare_digest", lambda a, b: compared.append(b) or real(a, b))
    return compared
