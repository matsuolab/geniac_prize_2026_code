"""Videos are written without fork(), which can freeze a multithreaded process."""

import io
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from capx.gateway.recording import write_mp4

FRAME = np.zeros((32, 32, 3), np.uint8)


def _interaction_video(directory: Path) -> Path:
    pytest.importorskip("cv2")
    from capx.utils.video_utils import _write_video

    _write_video([FRAME] * 3, str(directory), suffix="t")
    return directory / "video_t.mp4"


def _recording(directory: Path) -> Path:
    jpeg = io.BytesIO()
    Image.fromarray(FRAME).save(jpeg, "JPEG")
    write_mp4(directory / "r.mp4", [jpeg.getvalue()] * 3, 10.0)
    return directory / "r.mp4"


@pytest.mark.parametrize("write", [_interaction_video, _recording])
def test_ffmpeg_starts_without_a_preexec_fn(write, tmp_path, monkeypatch) -> None:
    started = []
    popen = subprocess.Popen

    def spy(*args, **kwargs):
        started.append(kwargs.get("preexec_fn"))
        return popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy)
    assert write(tmp_path).stat().st_size > 0
    assert started and set(started) == {None}
