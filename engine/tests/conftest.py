import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def fixtures_dir(tmp_path_factory) -> Path:
    """Genera el material sintético con referencias conocidas (una sola vez)."""
    from instanttabs.fixtures import generate_all

    d = tmp_path_factory.mktemp("fixtures")
    generate_all(d)
    return d


@pytest.fixture(scope="session")
def video_fixture(fixtures_dir) -> Path:
    """Video MP4 (H.264 + AAC) con el riff de referencia, para probar la ruta de video."""
    out = fixtures_dir / "riff_am_video.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30",
                    "-i", str(fixtures_dir / "riff_am.wav"), "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", str(out)], check=True)
    return out


@pytest.fixture(scope="session")
def silent_video(fixtures_dir) -> Path:
    out = fixtures_dir / "sin_audio.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30", "-t", "2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


@pytest.fixture()
def app_home(tmp_path, monkeypatch):
    monkeypatch.setenv("INSTANTTABS_HOME", str(tmp_path / "home"))
    return tmp_path / "home"
