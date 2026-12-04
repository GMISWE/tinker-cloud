"""NeMo RL stand-ins around the clusters a model holds: a cluster that records its shutdowns, and the
argument builder that create_model calls before it builds them."""
from types import SimpleNamespace


class Cluster:
    """A RayVirtualCluster stand-in that records its name in `calls` on each shutdown."""

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def shutdown(self):
        self.calls.append(self.name)


def stub_builder():
    """An argument builder whose config holds only the keys create_model reads itself."""
    return SimpleNamespace(build_args=lambda **_: ({"policy": {"max_total_sequence_length": 8}}, "fake/tiny"))
