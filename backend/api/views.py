# api/views.py
"""
API views for audio upload and transcription.
"""

import os
import uuid
from pathlib import Path

from django.conf import settings
from django.http import FileResponse, Http404
from rest_framework import status
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser

from .tasks import process_audio, process_audio_sync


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
        allowed_extensions = ['.mp3', '.wav', '.flac', '.m4a', '.ogg']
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

        # Start async processing (if Celery is available)
        try:
            task = process_audio.delay(str(input_path), job_id)
            task_id = task.id
        except Exception:
            # Fallback to sync processing for development
            import threading
            task_id = job_id
            
            # Start sync processing in a background thread
            thread = threading.Thread(
                target=process_audio_sync,
                args=(str(input_path), job_id),
                daemon=True
            )
            thread.start()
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

        # Check if results exist
        status_file = job_dir / "status.json"
        if status_file.exists():
            import json
            with open(status_file) as f:
                results = json.load(f)
            return Response(results)

        # Check Celery task status if available
        try:
            from celery.result import AsyncResult
            from .tasks import process_audio

            # Try to find task result
            # This is simplified - you'd need to store task_id -> job_id mapping
            return Response({
                "job_id": job_id,
                "status": "processing",
                "message": "Job is still processing"
            })
        except Exception:
            pass

        return Response({
            "job_id": job_id,
            "status": "unknown",
            "message": "Unable to determine job status"
        })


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
            '.json': 'application/json',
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