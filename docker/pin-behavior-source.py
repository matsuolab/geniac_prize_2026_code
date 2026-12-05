"""Pin upstream's moving Git requirement before setup.sh installs OmniGibson."""

import argparse
import re
from pathlib import Path

LEROBOT_COMMIT = "436812bd8ee39b768c645c248c91f1330834e687"
LEROBOT_REQUIREMENT = (
    "lerobot[dataset] @ git+https://github.com/wensi-ai/lerobot@" + LEROBOT_COMMIT
)
REQUIREMENT_FILES = (
    "OmniGibson/setup.py",
    "bddl3/setup.py",
    "joylo/pyproject.toml",
    "asset_pipeline/requirements.txt",
)


def pin_source(root: Path) -> None:
    setup = root / "OmniGibson/setup.py"
    original = setup.read_text()
    moving = "lerobot[dataset] @ git+https://github.com/wensi-ai/lerobot@release/b1k"
    if original.count(moving) != 1:
        raise ValueError("Expected exactly one upstream lerobot requirement; review source pins")
    pinned = original.replace(moving, LEROBOT_REQUIREMENT)
    for relative in REQUIREMENT_FILES:
        text = pinned if relative == "OmniGibson/setup.py" else (root / relative).read_text()
        for url in re.findall(r"git\+https://[^\s\"'\],]+", text):
            revision = url.rsplit("@", 1)[-1].split("#", 1)[0]
            if not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError(f"Unpinned Git requirement in {relative}: {url}")
    setup.write_text(pinned)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    pin_source(parser.parse_args().source)
