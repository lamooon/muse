"""
Tests for the audio processing pipeline (api/tasks.py).

Covers:
  - Audio file validation (size, duration, silence)
  - Transcription dispatch / fallback chain
  - MIDI → MusicXML export
  - Status file updates
  - End-to-end pipeline with mocked separation & transcription

Run:
    cd backend
    python -m pytest tests/test_pipeline.py -v
"""

import json
import os
import sys
import types
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import soundfile as sf
import pytest

# Ensure backend is on sys.path
BACKEND_DIR = Path(__file__).parent.parent.resolve()
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "muse_backend.settings")

# ---------------------------------------------------------------------------
# Stub out heavy optional dependencies before importing tasks.
# This lets the test suite run without demucs, basic_pitch, celery, etc.
# ---------------------------------------------------------------------------
_STUBS = {}
for mod_name in [
    "demucs", "demucs.pretrained", "demucs.apply",
    "basic_pitch", "basic_pitch.inference",
    "celery", "celery.result",
    "madmom", "madmom.features", "madmom.features.beats",
]:
    if mod_name not in sys.modules:
        _STUBS[mod_name] = types.ModuleType(mod_name)
        sys.modules[mod_name] = _STUBS[mod_name]

# Give the stubs the attributes tasks.py expects at import time
sys.modules["demucs.pretrained"].get_model = MagicMock()
sys.modules["demucs.apply"].apply_model = MagicMock()

import django
django.setup()

from api.tasks import (
    validate_audio_file,
    transcribe_stem,
    midi_to_musicxml,
    process_audio,
)


# ===========================================================================
# Audio validation
# ===========================================================================

class TestValidateAudioFile:

    def test_valid_wav(self, sine_wav):
        """A normal WAV file should pass validation."""
        assert validate_audio_file(sine_wav) is True

    def test_nonexistent_file(self):
        """A missing file should fail validation."""
        assert validate_audio_file("/nonexistent/audio.wav") is False

    def test_silent_wav_still_valid(self, silent_wav):
        """Silent audio should warn but still pass (returns True)."""
        assert validate_audio_file(silent_wav) is True

    def test_stereo_wav_valid(self, stereo_wav):
        """Stereo files should be accepted."""
        assert validate_audio_file(stereo_wav) is True

    def test_oversized_file_rejected(self, tmp_dir):
        """Files > 500 MB should be rejected."""
        big_file = os.path.join(tmp_dir, "big.wav")
        # Create a sparse file that reports > 500 MB
        with open(big_file, "wb") as f:
            f.seek(501 * 1024 * 1024)
            f.write(b"\x00")

        assert validate_audio_file(big_file) is False

    def test_corrupted_file_rejected(self, tmp_dir):
        """A file with garbage bytes should fail validation."""
        bad_file = os.path.join(tmp_dir, "corrupt.wav")
        with open(bad_file, "wb") as f:
            f.write(b"not a real audio file at all")

        assert validate_audio_file(bad_file) is False


# ===========================================================================
# Transcription dispatch
# ===========================================================================

class TestTranscribeStem:

    @patch("api.tasks.HAS_CUSTOM_MODELS", False)
    @patch("api.tasks.HAS_BASIC_PITCH", False)
    def test_no_methods_available(self, sine_wav, tmp_dir):
        """When no transcription methods exist, result should have no MIDI."""
        result = transcribe_stem(sine_wav, "bass", tmp_dir)
        assert result["midi"] is None
        assert result["method"] is None

    @patch("api.tasks.HAS_BASIC_PITCH", False)
    @patch("api.tasks.HAS_CUSTOM_MODELS", True)
    @patch("api.tasks.transcribe_with_custom_model")
    def test_custom_model_success(self, mock_custom, sine_wav, tmp_dir):
        """When the custom model succeeds, it should be used."""
        fake_midi = os.path.join(tmp_dir, "bass.mid")
        with open(fake_midi, "wb") as f:
            f.write(b"MThd" + b"\x00" * 50)
        mock_custom.return_value = fake_midi

        result = transcribe_stem(sine_wav, "bass", tmp_dir)
        assert result["midi"] == fake_midi
        assert result["method"] == "custom_model"

    @patch("api.tasks.HAS_CUSTOM_MODELS", True)
    @patch("api.tasks.HAS_BASIC_PITCH", True)
    @patch("api.tasks.transcribe_with_custom_model", return_value=None)
    @patch("api.tasks.transcribe_with_basic_pitch")
    def test_fallback_to_basic_pitch(self, mock_bp, mock_custom, sine_wav, tmp_dir):
        """When custom model returns None, BasicPitch should be tried."""
        fake_midi = os.path.join(tmp_dir, "drums.mid")
        with open(fake_midi, "wb") as f:
            f.write(b"MThd" + b"\x00" * 50)
        mock_bp.return_value = fake_midi

        result = transcribe_stem(sine_wav, "drums", tmp_dir)
        assert result["midi"] == fake_midi
        assert result["method"] == "basic_pitch"

    @patch("api.tasks.HAS_CUSTOM_MODELS", True)
    @patch("api.tasks.HAS_BASIC_PITCH", True)
    @patch("api.tasks.transcribe_with_custom_model", side_effect=Exception("boom"))
    @patch("api.tasks.transcribe_with_basic_pitch", return_value=None)
    def test_both_methods_fail(self, mock_bp, mock_custom, sine_wav, tmp_dir):
        """When both methods fail, result should have error info."""
        result = transcribe_stem(sine_wav, "drums", tmp_dir)
        assert result["midi"] is None
        assert result["error"] is not None


# ===========================================================================
# MIDI → MusicXML export
# ===========================================================================

class TestMidiToMusicXml:

    def test_invalid_midi_returns_none(self, tmp_dir):
        """A garbage MIDI file should not crash, just return None."""
        bad_midi = os.path.join(tmp_dir, "bad.mid")
        with open(bad_midi, "wb") as f:
            f.write(b"not midi data")

        result = midi_to_musicxml(bad_midi, tmp_dir, "test_stem")
        assert result is None


# ===========================================================================
# Full pipeline (mocked heavy deps)
# ===========================================================================

class TestProcessAudioPipeline:

    @patch("api.tasks.run_demucs")
    @patch("api.tasks.transcribe_stem")
    @patch("api.tasks.midi_to_musicxml", return_value=None)
    @patch("api.tasks.musicxml_to_pdf", return_value=None)
    def test_pipeline_creates_status_and_zip(
        self, mock_pdf, mock_xml, mock_transcribe, mock_demucs, sine_wav, tmp_dir
    ):
        """
        Full pipeline with mocked separation and transcription
        should produce status.json and a zip file.
        """
        job_id = "test-job-001"
        job_dir = os.path.join(tmp_dir, "jobs", job_id)
        os.makedirs(job_dir, exist_ok=True)

        # Mock Demucs to return fake stem paths
        stem_wavs = {}
        for stem in ["drums", "bass", "vocals", "other"]:
            p = os.path.join(job_dir, f"{stem}.wav")
            sf.write(p, np.zeros(22050, dtype=np.float32), 22050)
            stem_wavs[stem] = p
        mock_demucs.return_value = stem_wavs

        # Mock transcription to return a fake MIDI for each stem
        def fake_transcribe(wav, name, out, **kw):
            midi_path = os.path.join(out, f"{name}.mid")
            with open(midi_path, "wb") as f:
                f.write(b"MThd" + b"\x00" * 50)
            return {"midi": midi_path, "xml": None, "pdf": None,
                    "method": "mock", "error": None}

        mock_transcribe.side_effect = fake_transcribe

        with patch("api.tasks.settings") as mock_settings:
            mock_settings.MEDIA_ROOT = tmp_dir
            result = process_audio(sine_wav, job_id)

        # Status file should exist and be completed
        status_file = os.path.join(job_dir, "status.json")
        assert os.path.exists(status_file)
        with open(status_file) as f:
            status = json.load(f)
        assert status["status"] == "completed"
        assert status["progress"] == 1.0

        # Zip should exist
        zip_path = os.path.join(job_dir, f"{job_id}.zip")
        assert os.path.exists(zip_path)

    @patch("api.tasks.validate_audio_file", return_value=False)
    def test_pipeline_invalid_audio_fails(self, mock_validate, tmp_dir):
        """Pipeline should fail gracefully if input audio is invalid."""
        job_id = "test-job-fail"
        job_dir = os.path.join(tmp_dir, "jobs", job_id)
        os.makedirs(job_dir, exist_ok=True)

        with patch("api.tasks.settings") as mock_settings:
            mock_settings.MEDIA_ROOT = tmp_dir
            result = process_audio("/fake/audio.wav", job_id)

        assert result is None

        status_file = os.path.join(job_dir, "status.json")
        assert os.path.exists(status_file)
        with open(status_file) as f:
            status = json.load(f)
        assert status["status"] == "failed"

    @patch("api.tasks.run_demucs")
    @patch("api.tasks.transcribe_stem")
    def test_pipeline_handles_transcription_failure(
        self, mock_transcribe, mock_demucs, sine_wav, tmp_dir
    ):
        """Pipeline should complete even if all transcriptions fail."""
        job_id = "test-job-partial"
        job_dir = os.path.join(tmp_dir, "jobs", job_id)
        os.makedirs(job_dir, exist_ok=True)

        stem_wavs = {}
        for stem in ["drums", "bass", "vocals", "other"]:
            p = os.path.join(job_dir, f"{stem}.wav")
            sf.write(p, np.zeros(22050, dtype=np.float32), 22050)
            stem_wavs[stem] = p
        mock_demucs.return_value = stem_wavs

        # All transcriptions fail
        mock_transcribe.return_value = {
            "midi": None, "xml": None, "pdf": None,
            "method": None, "error": "no model"
        }

        with patch("api.tasks.settings") as mock_settings:
            mock_settings.MEDIA_ROOT = tmp_dir
            result = process_audio(sine_wav, job_id)

        # Should still complete (not crash)
        status_file = os.path.join(job_dir, "status.json")
        assert os.path.exists(status_file)
        with open(status_file) as f:
            status = json.load(f)
        assert status["status"] == "completed"
