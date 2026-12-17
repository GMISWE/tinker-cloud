"""scripts/lib/pinned_checkout.sh moves an image's source checkout (the automodel image's Automodel) to the pinned fork
commit. It fails the deploy, leaving HEAD where it was, when the image's commit is not the pin's IMAGE, the
pinned commit cannot be fetched, or it does not descend from IMAGE. Each test builds an image checkout and a
fork in git on local disk."""
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts/lib/pinned_checkout.sh"
PIN = REPO / "training/backends/automodel/docker/automodel.pin"
# where the checkout script records the image's commit, relative to the checkout (read from the script)
_RECORD_LINE = re.search(r'^record="\$repo/(\S+)"$', SCRIPT.read_text(), re.M)
assert _RECORD_LINE, f"{SCRIPT} sets no record path"
RECORD = _RECORD_LINE.group(1)


def _git(cwd: Path, *args: str) -> str:
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "PATH": "/usr/bin:/bin", "HOME": str(cwd)}
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True,
                          env=env).stdout.strip()


def _commit(repo: Path, name: str, text: str) -> str:
    (repo / name).write_text(text)
    _git(repo, "add", name)
    _git(repo, "commit", "-q", "-m", name)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def image_and_fork(tmp_path):
    """(image checkout, fork, image commit, fork commit on top of it)."""
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q")
    image_commit = _commit(upstream, "a.py", "x = 1\n")
    fork = tmp_path / "fork"
    _git(tmp_path, "clone", "-q", str(upstream), str(fork))
    fork_commit = _commit(fork, "a.py", "x = 2\n")
    image = tmp_path / "image"
    _git(tmp_path, "clone", "-q", str(upstream), str(image))
    return image, fork, image_commit, fork_commit


def _run(image: Path, fork: str, image_commit: str, commit: str, tmp_path: Path) -> subprocess.CompletedProcess:
    pin = tmp_path / "test.pin"
    pin.write_text(f"FORK={fork}\nIMAGE={image_commit}\nCOMMIT={commit}\n")
    return subprocess.run(["bash", str(SCRIPT), str(image), str(pin)], capture_output=True, text=True)


def test_pinned_commit_is_checked_out_and_a_redeploy_with_head_moved_passes_again(image_and_fork, tmp_path):
    """HEAD and the tracked files become the pinned commit's, on a first deploy and on a redeploy. Guards a
    redeploy that compares the moved HEAD (not the recorded image commit) with IMAGE and fails."""
    image, fork, image_commit, fork_commit = image_and_fork
    (image / "a.py").write_text("x = 3\n")   # a tracked file an earlier deploy left changed
    for _ in range(2):   # the second run finds HEAD at the fork commit and checks the recorded image commit
        out = _run(image, f"file://{fork}", image_commit, fork_commit, tmp_path)
        assert out.returncode == 0, out.stderr
        assert _git(image, "rev-parse", "HEAD") == fork_commit
        assert (image / "a.py").read_text() == "x = 2\n"
        assert _git(image, "status", "--porcelain", "--untracked-files=no") == ""
    assert (image / RECORD).read_text().strip() == image_commit


def test_a_commit_that_cannot_be_fetched_fails_and_leaves_head(image_and_fork, tmp_path):
    """A pin naming a commit the fork does not hold fails the deploy. Guards a fallback to the image's tree."""
    image, fork, image_commit, _ = image_and_fork
    elsewhere = tmp_path / "elsewhere"
    _git(tmp_path, "clone", "-q", str(fork), str(elsewhere))
    unpushed = _commit(elsewhere, "a.py", "x = 4\n")   # a commit the fork does not hold
    out = _run(image, f"file://{fork}", image_commit, unpushed, tmp_path)
    assert out.returncode != 0
    assert "cannot fetch" in out.stderr and unpushed in out.stderr
    assert _git(image, "rev-parse", "HEAD") == image_commit


def test_a_commit_not_descending_from_the_image_commit_fails_and_leaves_head(image_and_fork, tmp_path):
    """A pinned commit off the image's history fails the deploy. Guards running a fork built on another base."""
    image, fork, image_commit, _ = image_and_fork
    _git(fork, "checkout", "-q", "--orphan", "other")
    other = _commit(fork, "b.py", "y = 1\n")
    out = _run(image, f"file://{fork}", image_commit, other, tmp_path)
    assert out.returncode != 0
    assert "does not descend" in out.stderr
    assert _git(image, "rev-parse", "HEAD") == image_commit


def test_a_first_run_where_the_image_head_differs_from_the_pins_image_fails_and_leaves_head(image_and_fork, tmp_path):
    """A changed image, or a HEAD moved by hand, fails the first deploy and records nothing. Guards recording
    whatever HEAD the checkout has as the image's commit."""
    image, fork, image_commit, fork_commit = image_and_fork
    moved = _commit(image, "c.py", "z = 1\n")   # a changed image, or a HEAD moved by hand
    out = _run(image, f"file://{fork}", image_commit, fork_commit, tmp_path)
    assert out.returncode != 0
    assert image_commit in out.stderr and moved in out.stderr
    assert _git(image, "rev-parse", "HEAD") == moved
    assert not (image / RECORD).exists()


def test_the_deploy_pin_names_a_fork_the_image_commit_and_a_full_commit():
    """The pin the deploy reads sets FORK, IMAGE and COMMIT, the two commits as full shas. Guards an abbreviated
    sha, which the fetch of one commit by sha refuses."""
    values = dict(line.split("=", 1) for line in PIN.read_text().splitlines() if line and not line.startswith("#"))
    assert set(values) == {"FORK", "IMAGE", "COMMIT"}
    assert values["FORK"].startswith("https://")
    for key in ("IMAGE", "COMMIT"):
        assert re.fullmatch("[0-9a-f]{40}", values[key]), values[key]
