"""
Shared test fixtures for Muse backend tests.

Generates synthetic audio files and temporary directories
so tests don't depend on real audio or model weights.
"""

import os
import json
import shutil
import tempfile
import uuid

import numpy as np
import pytest
import soundfile as sf


# ---------------------------------------------------------------------------
# Synthetic audio helpers
# ---------------------------------------------------------------------------

def _generate_sine_wav(path: str, freq: float = 440.0, duration: float = 2.0,
                       sr: int = 22050, amplitude: float = 0.5):
    """Write a mono sine-wave WAV file."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(path, audio, sr)
    return path


def _generate_silent_wav(path: str, duration: float = 2.0, sr: int = 22050):
    """Write a silent WAV file (all zeros)."""
    audio = np.zeros(int(sr * duration), dtype=np.float32)
    sf.write(path, audio, sr)
    return path


def _generate_stereo_wav(path: str, freq: float = 440.0, duration: float = 2.0,
                         sr: int = 22050):
    """Write a stereo sine-wave WAV file."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    left = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    right = (0.5 * np.sin(2 * np.pi * (freq * 1.5) * t)).astype(np.float32)
    audio = np.column_stack([left, right])
    sf.write(path, audio, sr)
    return path


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_dir():
    """Provide a fresh temporary directory, cleaned up after the test."""
    d = tempfile.mkdtemp(prefix="muse_test_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def sine_wav(tmp_dir):
    """A short mono 440 Hz sine wave at 22050 Hz."""
    return _generate_sine_wav(os.path.join(tmp_dir, "sine.wav"))


@pytest.fixture
def silent_wav(tmp_dir):
    """A silent WAV file (all zeros)."""
    return _generate_silent_wav(os.path.join(tmp_dir, "silent.wav"))


@pytest.fixture
def stereo_wav(tmp_dir):
    """A short stereo WAV file."""
    return _generate_stereo_wav(os.path.join(tmp_dir, "stereo.wav"))


@pytest.fixture
def long_sine_wav(tmp_dir):
    """A 5-second mono sine wave (for pipeline tests that need more data)."""
    return _generate_sine_wav(
        os.path.join(tmp_dir, "long_sine.wav"),
        freq=220.0, duration=5.0, sr=22050,
    )


@pytest.fixture
def fake_job_dir(tmp_dir):
    """
    A pre-populated job directory with a status.json and a dummy file,
    mimicking what the pipeline would produce.
    """
    job_id = str(uuid.uuid4())
    job_dir = os.path.join(tmp_dir, "jobs", job_id)
    os.makedirs(job_dir)

    # Write a completed status.json
    status = {
        "status": "completed",
        "progress": 1.0,
        "files": ["drums.mid", "bass.mid"],
        "summary": {
            "stems": ["drums", "bass", "vocals", "other"],
            "tempo": 120,
            "transcriptions": {
                "drums": {"method": "custom_model", "has_midi": True,
                          "has_xml": False, "has_pdf": False, "error": None},
                "bass": {"method": "basic_pitch", "has_midi": True,
                         "has_xml": False, "has_pdf": False, "error": None},
            },
        },
    }
    with open(os.path.join(job_dir, "status.json"), "w") as f:
        json.dump(status, f)

    # Write a tiny dummy MIDI-like file for download tests
    with open(os.path.join(job_dir, "drums.mid"), "wb") as f:
        f.write(b"MThd" + b"\x00" * 50)

    return job_id, job_dir, tmp_dir


@pytest.fixture
def dummy_midi_bytes():
    """Minimal valid-ish MIDI header bytes for file-existence checks."""
    return b"MThd" + b"\x00" * 50
