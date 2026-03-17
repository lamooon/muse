"""
Tests for the Django REST API endpoints.

Covers:
  - POST /api/upload/      (UploadAudioView)
  - GET  /api/status/<id>/ (JobStatusView)
  - GET  /api/download/<id>/<file> (DownloadResultView)

Run:
    cd backend
    python -m pytest tests/test_api.py -v
"""

import io
import json
import os
import sys
import types
import shutil
import uuid
from unittest.mock import patch, MagicMock

import numpy as np
import soundfile as sf
import pytest

# ---------------------------------------------------------------------------
# Stub heavy optional deps before Django touches them via URL resolution
# ---------------------------------------------------------------------------
for mod_name in [
    "demucs", "demucs.pretrained", "demucs.apply",
    "basic_pitch", "basic_pitch.inference",
    "celery", "celery.result",
    "madmom", "madmom.features", "madmom.features.beats",
]:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = types.ModuleType(mod_name)

sys.modules["demucs.pretrained"].get_model = MagicMock()
sys.modules["demucs.apply"].apply_model = MagicMock()

# Django setup ---------------------------------------------------------------
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "muse_backend.settings")

import django
django.setup()

from django.conf import settings
from django.test.utils import override_settings
from rest_framework.test import APIClient


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_wav_bytes(freq=440.0, duration=1.0, sr=22050):
    """Return in-memory WAV bytes for uploading."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    buf.seek(0)
    buf.name = "test.wav"
    return buf


@pytest.fixture
def api_client():
    return APIClient()


# ---------------------------------------------------------------------------
# Upload endpoint tests
# ---------------------------------------------------------------------------

class TestUploadEndpoint:
    """POST /api/upload/"""

    def test_upload_no_file_returns_400(self, api_client, tmp_dir):
        """Uploading without a file should return 400."""
        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=tmp_dir):
            resp = api_client.post("/api/upload/", {}, format="multipart")
        assert resp.status_code == 400
        assert "No file provided" in resp.data["error"]

    def test_upload_invalid_extension_returns_400(self, api_client, tmp_dir):
        """Uploading an unsupported file type should return 400."""
        buf = io.BytesIO(b"fake data")
        buf.name = "song.m4a"
        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=tmp_dir):
            resp = api_client.post("/api/upload/", {"file": buf}, format="multipart")
        assert resp.status_code == 400
        assert "Invalid file type" in resp.data["error"]

    def test_upload_ogg_rejected(self, api_client, tmp_dir):
        """OGG files are not in the allowed list."""
        buf = io.BytesIO(b"OggS" + b"\x00" * 100)
        buf.name = "track.ogg"
        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=tmp_dir):
            resp = api_client.post("/api/upload/", {"file": buf}, format="multipart")
        assert resp.status_code == 400

    @patch("api.views.process_audio")
    @patch("api.views.process_audio_sync")
    def test_upload_valid_wav_returns_202(self, mock_sync, mock_async, api_client, tmp_dir):
        """A valid WAV upload should return 202 with job_id."""
        mock_async.delay.side_effect = Exception("no celery")
        mock_sync.return_value = None

        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=tmp_dir):
            wav = _make_wav_bytes()
            resp = api_client.post("/api/upload/", {"file": wav}, format="multipart")

        assert resp.status_code == 202
        assert "job_id" in resp.data
        assert resp.data["status"] == "queued"

    @patch("api.views.process_audio")
    @patch("api.views.process_audio_sync")
    def test_upload_creates_job_directory(self, mock_sync, mock_async, api_client, tmp_dir):
        """Upload should create media/jobs/<job_id>/ and save the file."""
        mock_async.delay.side_effect = Exception("no celery")
        mock_sync.return_value = None

        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=tmp_dir):
            wav = _make_wav_bytes()
            resp = api_client.post("/api/upload/", {"file": wav}, format="multipart")

        job_id = resp.data["job_id"]
        job_dir = os.path.join(tmp_dir, "jobs", job_id)
        assert os.path.isdir(job_dir)
        assert os.path.exists(os.path.join(job_dir, "input.wav"))

    @patch("api.views.process_audio")
    @patch("api.views.process_audio_sync")
    def test_upload_flac_accepted(self, mock_sync, mock_async, api_client, tmp_dir):
        """FLAC extension should be accepted."""
        mock_async.delay.side_effect = Exception("no celery")
        mock_sync.return_value = None

        buf = io.BytesIO(b"fLaC" + b"\x00" * 100)
        buf.name = "song.flac"

        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=tmp_dir):
            resp = api_client.post("/api/upload/", {"file": buf}, format="multipart")
        assert resp.status_code == 202


# ---------------------------------------------------------------------------
# Status endpoint tests
# ---------------------------------------------------------------------------

class TestStatusEndpoint:
    """GET /api/status/<job_id>/"""

    def test_status_unknown_job_returns_404(self, api_client, tmp_dir):
        """Requesting status of a nonexistent job should return 404."""
        fake_id = str(uuid.uuid4())
        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=tmp_dir):
            resp = api_client.get(f"/api/status/{fake_id}/")
        assert resp.status_code == 404

    def test_status_completed_job_returns_json(self, api_client, fake_job_dir):
        """A completed job with status.json should return its contents."""
        job_id, job_dir, media_root = fake_job_dir
        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=media_root):
            resp = api_client.get(f"/api/status/{job_id}/")
        assert resp.status_code == 200
        assert resp.data["status"] == "completed"
        assert resp.data["progress"] == 1.0

    def test_status_processing_job_without_status_file(self, api_client, tmp_dir):
        """A job directory without status.json should return processing/unknown."""
        job_id = str(uuid.uuid4())
        os.makedirs(os.path.join(tmp_dir, "jobs", job_id))

        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=tmp_dir):
            resp = api_client.get(f"/api/status/{job_id}/")
        assert resp.status_code == 200
        assert resp.data["status"] in ("processing", "unknown")


# ---------------------------------------------------------------------------
# Download endpoint tests
# ---------------------------------------------------------------------------

class TestDownloadEndpoint:
    """GET /api/download/<job_id>/<filename>"""

    def test_download_nonexistent_file_returns_404(self, api_client, tmp_dir):
        """Requesting a file that doesn't exist should 404."""
        job_id = str(uuid.uuid4())
        os.makedirs(os.path.join(tmp_dir, "jobs", job_id))

        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=tmp_dir):
            resp = api_client.get(f"/api/download/{job_id}/missing.mid")
        assert resp.status_code == 404

    def test_download_existing_file(self, api_client, fake_job_dir):
        """Downloading an existing file should return 200 with correct content type."""
        job_id, job_dir, media_root = fake_job_dir

        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=media_root):
            resp = api_client.get(f"/api/download/{job_id}/drums.mid")
        assert resp.status_code == 200
        assert resp["Content-Type"] == "audio/midi"

    def test_download_directory_traversal_blocked(self, api_client, fake_job_dir):
        """Path traversal attempts should be blocked."""
        job_id, job_dir, media_root = fake_job_dir

        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=media_root):
            resp = api_client.get(f"/api/download/{job_id}/../../../etc/passwd")
        assert resp.status_code == 404

    def test_download_inline_disposition(self, api_client, fake_job_dir):
        """?disposition=inline should set CSP headers for iframe embedding."""
        job_id, job_dir, media_root = fake_job_dir

        # Create a dummy PDF in the job dir
        with open(os.path.join(job_dir, "drums.pdf"), "wb") as f:
            f.write(b"%PDF-1.4 fake")

        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=media_root):
            resp = api_client.get(f"/api/download/{job_id}/drums.pdf?disposition=inline")
        assert resp.status_code == 200
        assert "Content-Security-Policy" in resp
        assert "frame-ancestors" in resp["Content-Security-Policy"]

    def test_download_nonexistent_job_returns_404(self, api_client, tmp_dir):
        """Requesting from a nonexistent job should 404."""
        fake_id = str(uuid.uuid4())
        with override_settings(ALLOWED_HOSTS=["*"], MEDIA_ROOT=tmp_dir):
            resp = api_client.get(f"/api/download/{fake_id}/drums.mid")
        assert resp.status_code == 404
