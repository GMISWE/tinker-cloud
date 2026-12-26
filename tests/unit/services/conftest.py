from datetime import datetime, timedelta, timezone

import pytest


@pytest.fixture
def utc_run_clock(monkeypatch):
    """A host at UTC+05:30, even when the test runner's local timezone is UTC."""
    utc = datetime(2026, 1, 2, 3, 4, 5, 678901)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return utc + timedelta(hours=5, minutes=30)
            return utc.replace(tzinfo=timezone.utc).astimezone(tz)

        @classmethod
        def utcnow(cls):
            return utc

    for module in ("model_service", "checkpoint_service"):
        monkeypatch.setattr(f"tinkercloud.training.services.{module}.datetime", Clock)
    return utc.isoformat()
