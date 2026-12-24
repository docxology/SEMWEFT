"""The archive's documented change list must match the diff from the prior release."""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def documented_changes():
    body = (ROOT / "SANITIZATION.md").read_text()
    section = re.search(r"## Changes after `(v[\w.]+)`.*?```text\n(.*?)\n```", body, re.S)
    assert section, "SANITIZATION.md must list the post-release changes in a text block"
    return section[1], [line for line in section[2].splitlines() if line.strip()]


def normalized(line):
    status, path = line.split(None, 1)
    return status, path.strip()


def test_documented_change_list_matches_the_previous_release_diff():
    previous, listed = documented_changes()
    result = subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--name-status", f"{previous}..HEAD"],
        check=True, capture_output=True, text=True,
    )
    actual = [line for line in result.stdout.splitlines() if line.strip()]
    assert sorted(map(normalized, listed)) == sorted(map(normalized, actual))