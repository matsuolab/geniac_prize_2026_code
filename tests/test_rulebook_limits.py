"""The rulebooks publish the public pack's limits; the pack is where they take effect."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from capx.protocol.taskpack import load_pack

ROOT = Path(__file__).resolve().parents[1]
ROW = re.compile(
    r"^\| `(?P<pack>[^`]+)` \| (?P<tasks>\d+) \| (?P<trials>\d+) \| (?P<job>\d+) "
    r"\| (?P<steps>\d+) \|$"
)


RULEBOOKS = ("PRELIM_RULEBOOK.md", "FINAL_RULEBOOK.md")


def _rows(rulebook: str) -> list[dict[str, str]]:
    lines = (ROOT / rulebook).read_text().splitlines()
    return [match.groupdict() for line in lines if (match := ROW.match(line))]


@pytest.mark.parametrize("rulebook", RULEBOOKS)
def test_the_rulebook_lists_the_public_pack(rulebook: str) -> None:
    assert "taskpacks/original" in {row["pack"] for row in _rows(rulebook)}


@pytest.mark.parametrize(
    "row", [row for rulebook in RULEBOOKS for row in _rows(rulebook)], ids=lambda row: row["pack"]
)
def test_the_rulebook_matches_the_pack(row: dict[str, str]) -> None:
    pack = ROOT / row["pack"]
    if not (pack / "pack.yaml").exists():
        pytest.skip(f"{row['pack']} is not checked out")
    manifest, _ = load_pack(pack)
    assert len(manifest.tasks) == int(row["tasks"])
    assert sum(task.n_trials for task in manifest.tasks) == int(row["trials"])
    assert manifest.job_timeout_s() == float(row["job"])
    assert manifest.limits.trial_steplimit == int(row["steps"])
