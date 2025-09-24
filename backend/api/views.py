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