# api/views.py
"""
API views for audio upload and transcription.
"""

import os
import json
import shutil
import tempfile
import time as time_mod
import uuid
import threading
import urllib.request
from pathlib import Path

import pretty_midi
from music21 import converter

from django.conf import settings
from django.http import FileResponse, Http404
from rest_framework import status
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser

from ml_models.prod.postprocess import musicxml_to_pdf as _musicxml_to_pdf

from .tasks import process_audio, process_audio_sync, midi_to_musicxml
from .models import Correction
from .serializers import CorrectionRequestSerializer, ExportCorrectedRequestSerializer

# Thread registry: job_id -> Thread
_active_jobs = {}

HEARTBEAT_STALE_SECONDS = 300  # 5 minutes


class UploadAudioView(APIView):
    """Handle audio file uploads and start processing."""

    parser_classes = (MultiPartParser, FormParser)

    def post(self, request, *args, **kwargs):
        if 'file' not in request.FILES:
            return Response(
                {"error": "No file provided"},
                status=status.HTTP_400_BAD_REQUEST
            )

        audio_file = request.FILES['file']

        # Validate file type
        allowed_extensions = ['.mp3', '.wav', '.flac']
        ext = Path(audio_file.name).suffix.lower()
        if ext not in allowed_extensions:
            return Response(
                {"error": f"Invalid file type. Allowed: {allowed_extensions}"},
                status=status.HTTP_400_BAD_REQUEST
            )

        # Create job directory
        job_id = str(uuid.uuid4())
        job_dir = Path(settings.MEDIA_ROOT) / 'jobs' / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        # Save uploaded file
        input_path = job_dir / f"input{ext}"
        with open(input_path, 'wb') as f:
            for chunk in audio_file.chunks():
                f.write(chunk)

        # Store original filename for score titles
        with open(job_dir / "status.json", 'w') as f:
            json.dump({"status": "queued", "original_filename": audio_file.name}, f)

        # Start async processing (if Celery is available)
        try:
            task = process_audio.delay(str(input_path), job_id)
            task_id = task.id
        except Exception:
            # Fallback to sync processing for development
            task_id = job_id

            # Start sync processing in a background thread
            thread = threading.Thread(
                target=process_audio_sync,
                args=(str(input_path), job_id),
                daemon=True
            )
            thread.start()
            _active_jobs[job_id] = thread
            print(f"Started background thread for job {job_id}")

        return Response({
            "job_id": job_id,
            "task_id": task_id,
            "status": "queued",
            "message": "Audio uploaded successfully. Processing started."
        }, status=status.HTTP_202_ACCEPTED)


class JobStatusView(APIView):
    """Check status of a processing job."""

    def get(self, request, job_id, *args, **kwargs):
        job_dir = Path(settings.MEDIA_ROOT) / 'jobs' / job_id

        if not job_dir.exists():
            return Response(
                {"error": "Job not found"},
                status=status.HTTP_404_NOT_FOUND
            )

        status_file = job_dir / "status.json"
        if not status_file.exists():
            return Response({
                "job_id": job_id,
                "status": "unknown",
                "message": "Unable to determine job status"
            })

        with open(status_file) as f:
            results = json.load(f)

        job_status = results.get("status", "unknown")

        # Clean up _active_jobs on terminal statuses
        if job_status in ("completed", "completed_partial", "failed"):
            _active_jobs.pop(job_id, None)
            return Response(results)

        # Lazy health check for non-terminal statuses
        if job_status in ("processing", "queued"):
            thread = _active_jobs.get(job_id)

            if thread is not None and not thread.is_alive():
                # Thread crashed — mark as failed
                _active_jobs.pop(job_id, None)
                results["status"] = "failed"
                results["error"] = "Processing thread died unexpectedly"
                with open(status_file, 'w') as f:
                    json.dump(results, f, indent=2)
                return Response(results)

            # Check heartbeat staleness (backup for frozen threads)
            heartbeat = results.get("last_heartbeat")
            if heartbeat is not None:
                age = time_mod.time() - heartbeat
                if age > HEARTBEAT_STALE_SECONDS:
                    _active_jobs.pop(job_id, None)
                    results["status"] = "failed"
                    results["error"] = f"Processing thread appears frozen (no heartbeat for {int(age)}s)"
                    with open(status_file, 'w') as f:
                        json.dump(results, f, indent=2)
                    return Response(results)

            # If no thread in registry and no heartbeat, check if stale
            if thread is None and heartbeat is None:
                # No thread, no heartbeat — possibly server restarted
                results["status"] = "failed"
                results["error"] = "Processing thread not found (server may have restarted)"
                with open(status_file, 'w') as f:
                    json.dump(results, f, indent=2)
                return Response(results)

        return Response(results)


class DownloadResultView(APIView):
    """Download processed results (MIDI files, etc.)."""

    def get(self, request, job_id, filename, *args, **kwargs):
        job_dir = Path(settings.MEDIA_ROOT) / 'jobs' / job_id

        # Security: prevent directory traversal
        file_path = (job_dir / filename).resolve()
        if not str(file_path).startswith(str(job_dir.resolve())):
            raise Http404("File not found")

        if not file_path.exists():
            raise Http404("File not found")

        # Determine content type
        content_types = {
            '.mid': 'audio/midi',
            '.midi': 'audio/midi',
            '.wav': 'audio/wav',
            '.mp3': 'audio/mpeg',
            '.pdf': 'application/pdf',
            '.musicxml': 'application/vnd.recordare.musicxml+xml',
            '.xml': 'application/xml',
            '.json': 'application/json',
            '.zip': 'application/zip',
        }
        content_type = content_types.get(file_path.suffix.lower(), 'application/octet-stream')

        # Check for inline request (for PDF viewing)
        as_attachment = True
        disposition = request.GET.get('disposition', 'attachment')
        if disposition == 'inline':
            as_attachment = False

        response = FileResponse(
            open(file_path, 'rb'),
            content_type=content_type,
            as_attachment=as_attachment,
            filename=filename
        )
        
        # Allow embedding in frontend
        if not as_attachment:
            # CSP: allow iframe embedding from frontend ports
            response['Content-Security-Policy'] = "frame-ancestors 'self' http://localhost:3000 http://localhost:3001 http://127.0.0.1:3000 http://127.0.0.1:3001;"
            response['X-Frame-Options'] = 'ALLOWALL'

        return response


# ---------------------------------------------------------------------------
# GitHub Actions refinement trigger
# ---------------------------------------------------------------------------
_GH_REFINEMENT_REPO = os.environ.get("GH_REFINEMENT_REPO", "")
_GH_REFINEMENT_TOKEN = os.environ.get("GH_REFINEMENT_TOKEN", "")
_CORRECTIONS_TRIGGER_THRESHOLD = 10


def _trigger_gh_refinement(job_id: str, stem: str) -> None:
    """Fire GitHub Actions workflow_dispatch if token is configured.

    Non-critical: any exception is swallowed.
    """
    if not _GH_REFINEMENT_TOKEN or not _GH_REFINEMENT_REPO:
        return
    try:
        url = f"https://api.github.com/repos/{_GH_REFINEMENT_REPO}/dispatches"
        payload = json.dumps({
            "event_type": "refinement-trigger",
            "client_payload": {"job_id": job_id, "stem": stem},
        }).encode()
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"token {_GH_REFINEMENT_TOKEN}",
                "Accept": "application/vnd.github.v3+json",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        urllib.request.urlopen(req, timeout=10)
    except Exception as exc:  # noqa: BLE001
        print(f"[refinement-trigger] non-critical error: {exc}")


# ---------------------------------------------------------------------------
# Corrections views
# ---------------------------------------------------------------------------

class SaveCorrectionsView(APIView):
    """POST /api/jobs/<job_id>/corrections/  — save edits for a stem.
    GET  /api/jobs/<job_id>/corrections/  — retrieve saved corrections.
    """

    def post(self, request, job_id, *args, **kwargs):
        serializer = CorrectionRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        stem = serializer.validated_data["stem"]
        edits = serializer.validated_data["edits"]

        # Overwrite semantics: delete previous corrections for this job+stem
        Correction.objects.filter(job_id=job_id, stem=stem).delete()

        # Bulk-create new corrections
        corrections = [
            Correction(
                job_id=job_id,
                stem=stem,
                edit_type=edit["type"],
                original_note=edit.get("original"),
                corrected_note=edit.get("edited"),
            )
            for edit in edits
        ]
        Correction.objects.bulk_create(corrections)

        # Auto-trigger GH Actions if total corrections for this job >= threshold
        total = Correction.objects.filter(job_id=job_id).count()
        if total >= _CORRECTIONS_TRIGGER_THRESHOLD:
            _trigger_gh_refinement(job_id, stem)

        return Response(
            {"saved": len(corrections), "total_for_job": total},
            status=status.HTTP_201_CREATED,
        )

    def get(self, request, job_id, *args, **kwargs):
        stem_filter = request.query_params.get("stem")
        qs = Correction.objects.filter(job_id=job_id)
        if stem_filter:
            qs = qs.filter(stem=stem_filter)

        data = list(qs.values(
            "id", "stem", "edit_type", "original_note", "corrected_note", "created_at"
        ))
        return Response(data)


class ExportCorrectedView(APIView):
    """POST /api/jobs/<job_id>/export-corrected/

    Accepts a full list of corrected notes, rebuilds MIDI/MusicXML/PDF and
    returns download URLs for each artifact.
    """

    def post(self, request, job_id, *args, **kwargs):
        serializer = ExportCorrectedRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        stem = serializer.validated_data["stem"]
        notes = serializer.validated_data["notes"]
        bpm = serializer.validated_data.get("bpm", 120)
        # MIDI stores tempo as integer microseconds-per-quarter, so a
        # write/read round-trip drifts a clean 144 BPM into 144.00023…
        # The frontend reads the drifted value back from MIDI and posts
        # it here. Snap near-integer BPMs to match detect_bpm()'s rounding.
        if abs(bpm - round(bpm)) < 0.01:
            bpm = float(round(bpm))
        title = serializer.validated_data.get("title", "")

        job_dir = os.path.join(settings.MEDIA_ROOT, "jobs", job_id)
        if not os.path.isdir(job_dir):
            return Response({"error": "Job not found"}, status=status.HTTP_404_NOT_FOUND)

        # Prefer the original song title recorded at upload time so edits
        # don't reduce "Bohemian Rhapsody - Vocals" to "vocals - Vocals".
        song_title = None
        try:
            with open(os.path.join(job_dir, "status.json")) as f:
                orig = json.load(f).get("original_filename", "")
            if orig:
                song_title = os.path.splitext(orig)[0]
        except Exception:
            pass
        if not song_title and title and title.lower() != stem.lower():
            song_title = title

        # --- Build MIDI from corrected notes ---
        midi_path = os.path.join(job_dir, f"{stem}_corrected.mid")
        try:
            pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
            # Mark drum instruments so the renderer routes through
            # _build_drum_part (PercussionChord, voices, x-noteheads)
            # instead of treating GM drum pitches as pitched Notes.
            instrument = pretty_midi.Instrument(
                program=0, name=stem, is_drum=(stem == "drums"),
            )
            for note in notes:
                instrument.notes.append(
                    pretty_midi.Note(
                        velocity=note.get("velocity", 100),
                        pitch=note["pitch"],
                        start=note["start"],
                        end=note["end"],
                    )
                )
            pm.instruments.append(instrument)
            pm.write(midi_path)
        except Exception as exc:
            return Response(
                {"error": f"MIDI export failed: {exc}"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        # --- Build MusicXML via midi_to_musicxml (preserves BPM, title, clef) ---
        # midi_to_musicxml hardcodes its output filename to {stem}.musicxml.
        # Writing into job_dir directly would clobber the original
        # bass.musicxml / vocals.musicxml that the frontend still requests
        # when switching tabs. Render into a temp dir first, then copy out
        # to {stem}_corrected.musicxml so the original is preserved.
        corrected_xml = os.path.join(job_dir, f"{stem}_corrected.musicxml")
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_xml = midi_to_musicxml(
                    midi_path, tmp_dir, stem,
                    song_title=song_title,
                    tempo_bpm=bpm,
                )
                if not tmp_xml or not os.path.exists(tmp_xml):
                    raise RuntimeError("midi_to_musicxml returned no file")
                shutil.copy2(tmp_xml, corrected_xml)
            xml_path = corrected_xml
        except Exception as exc:
            return Response(
                {"error": f"MusicXML export failed: {exc}"},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        # --- Build PDF via postprocess.musicxml_to_pdf ---
        pdf_path = os.path.join(job_dir, f"{stem}_corrected.pdf")
        pdf_ok = False
        try:
            result = _musicxml_to_pdf(xml_path, pdf_path)
            pdf_ok = bool(result and os.path.exists(pdf_path))
        except Exception as exc:
            print(f"[export-corrected] PDF generation failed (non-fatal): {exc}")

        base_url = f"/api/download/{job_id}"

        # --- Re-merge full score with updated stem ---
        full_score_urls = {}
        try:
            from ml_models.prod.postprocess import merge_full_score
            full_score_files = merge_full_score(job_dir, song_title=song_title)
            if full_score_files:
                if "midi" in full_score_files:
                    full_score_urls["midi"] = f"{base_url}/full_score.mid"
                if "musicxml" in full_score_files:
                    full_score_urls["musicxml"] = f"{base_url}/full_score.musicxml"
                if "pdf" in full_score_files:
                    full_score_urls["pdf"] = f"{base_url}/full_score.pdf"
        except Exception as exc:
            print(f"[export-corrected] Full score re-merge failed (non-fatal): {exc}")

        response_data = {
            "midi": f"{base_url}/{stem}_corrected.mid",
            "musicxml": f"{base_url}/{stem}_corrected.musicxml",
        }
        if pdf_ok:
            response_data["pdf"] = f"{base_url}/{stem}_corrected.pdf"

        if full_score_urls:
            response_data["full_score"] = full_score_urls

        return Response(response_data, status=status.HTTP_200_OK)