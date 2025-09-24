from django.urls import path
from .views import UploadAudioView, DownloadResultView

urlpatterns = [
    path('upload/', UploadAudioView.as_view(), name='upload'),
    path('download/<str:job_id>/', DownloadResultView.as_view(), name='download'),
]