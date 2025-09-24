import os
import uuid
from rest_framework.views import APIView
from rest_framework.response import Response
from django.http import FileResponse, Http404
from django.conf import settings

from .tasks import process_audio


class UploadAudioView(APIView):
    def post(self, request, *args, **kwargs):
        file_obj = request.FILES.get('file')
        if not file_obj:
            return Response({"error": "No file uploaded"}, status=400)

        job_id = str(uuid.uuid4())
        upload_dir = os.path.join(settings.MEDIA_ROOT, 'uploads')
        os.makedirs(upload_dir, exist_ok=True)
        upload_path = os.path.join(upload_dir, f"{job_id}.wav")

        with open(upload_path, 'wb+') as dest:
            for chunk in file_obj.chunks():
                dest.write(chunk)

        # Run full pipeline
        process_audio(upload_path, job_id)

        return Response({
            "job_id": job_id,
            "download_url": f"/download/{job_id}/"
        })


class DownloadResultView(APIView):
    def get(self, request, job_id, *args, **kwargs):
        output_path = os.path.join(settings.MEDIA_ROOT, 'outputs', f"{job_id}.zip")
        if not os.path.exists(output_path):
            raise Http404("Results not found")
        return FileResponse(open(output_path, 'rb'), as_attachment=True, filename=f"{job_id}.zip")


class JobStatusView(APIView):
    """
    Return job status and URLs for generated files (per stem).
    """
    def get(self, request, job_id, *args, **kwargs):
        output_dir = os.path.join(settings.MEDIA_ROOT, "outputs", job_id)

        if not os.path.exists(output_dir):
            return Response({"status": "pending"})

        stems = {}
        for stem in ["bass", "drums", "vocals", "other"]:
            pdf_path = os.path.join(output_dir, f"{stem}.pdf")
            midi_path = os.path.join(output_dir, f"{stem}.mid")
            xml_path = os.path.join(output_dir, f"{stem}.musicxml")

            stem_files = {}
            if os.path.exists(pdf_path):
                stem_files["pdf"] = request.build_absolute_uri(
                    os.path.join(settings.MEDIA_URL, "outputs", job_id, f"{stem}.pdf")
                )
            if os.path.exists(midi_path):
                stem_files["midi"] = request.build_absolute_uri(
                    os.path.join(settings.MEDIA_URL, "outputs", job_id, f"{stem}.mid")
                )
            if os.path.exists(xml_path):
                stem_files["musicxml"] = request.build_absolute_uri(
                    os.path.join(settings.MEDIA_URL, "outputs", job_id, f"{stem}.musicxml")
                )

            if stem_files:
                stems[stem] = stem_files

        if stems:
            return Response({"status": "done", "stems": stems})
        return Response({"status": "pending"})