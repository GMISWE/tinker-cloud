"""The conformance suite drives the tinker SDK releases the server declares support for: every release from
SDK_MIN (the one line of tests/conformance/SDK_MIN) up to the newest upstream release.

The lower bound is the oldest release the suite can judge: on 0.37.0 and 0.36.0, 41 tests call SDK API those
releases lack. CI runs the suite on the lower bound and on the newest release (.github/workflows/lint.yml)."""
from pathlib import Path

import tinker
from packaging.version import Version

SDK_MIN = Version((Path(__file__).parent / "SDK_MIN").read_text().strip())


def test_the_sdk_is_within_the_declared_range():
    assert Version(tinker.__version__) >= SDK_MIN, (
        f"tinker {tinker.__version__} is older than the declared lower bound {SDK_MIN} (tests/conformance/SDK_MIN)")
