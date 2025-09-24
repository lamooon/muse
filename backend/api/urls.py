from django.urls import path
from .views import UploadAudioView, DownloadResultView, JobStatusView
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [
    path('upload/', UploadAudioView.as_view(), name='upload'),
    path('download/<str:job_id>/', DownloadResultView.as_view(), name='download'),
    path('status/<str:job_id>/', JobStatusView.as_view(), name='status'),
] + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)