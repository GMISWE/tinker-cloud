"""The state server (Valkey) every process of a deployment shares. The server's processes only connect to it;
`scripts/lib/state_server.sh` starts it."""
import sys

from ..config import StorageConfig


def require_state(storage: StorageConfig, process: str) -> None:
    """Exit with status 1 and a message that starts with `process` unless a state server answers at `state_url`."""
    how = "`scripts/lib/state_server.sh start <dir>` starts one and prints its URL"
    if storage.state_url is None:
        print(f"{process}: TINKERCLOUD_STATE_URL is unset: it names the state server; {how}", file=sys.stderr)
        sys.exit(1)
    # imported here: the entry points' modules, and so their tests, also load where the package has no build
    from tinkercloud_state_client import StateClient, StateRefused, StateUnavailable
    try:
        StateClient(storage.state_url)
    except ValueError:   # its text quotes parts of the URL, which may hold a password
        print(f"{process}: TINKERCLOUD_STATE_URL is not a URL of a state server (`redis+unix://<socket>` or "
              f"`redis://<host>:<port>`, database 0, RESP2); {how}", file=sys.stderr)
        sys.exit(1)
    except (StateUnavailable, StateRefused) as exc:
        reason = " ".join(str(exc).split())   # one line: the error for an answer that is not Redis has several
        print(f"{process}: no state server answers at TINKERCLOUD_STATE_URL: {reason}; {how}", file=sys.stderr)
        sys.exit(1)
