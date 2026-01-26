# api/urls.py
from django.urls import path
from .views import UploadAudioView, DownloadResultView, JobStatusView

urlpatterns = [
    path('upload/', UploadAudioView.as_view(), name='upload-audio'),
    path('status/<str:job_id>/', JobStatusView.as_view(), name='job-status'),
    path('download/<str:job_id>/<str:filename>', DownloadResultView.as_view(), name='download-result'),
]