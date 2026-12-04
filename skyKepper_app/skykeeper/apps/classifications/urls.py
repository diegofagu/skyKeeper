from django.urls import path

from . import views

app_name = "classifications"
urlpatterns = [
    path("", views.upload, name="upload"),
    path("solicitudes/<uuid:pk>/", views.detail, name="detail"),
    path("solicitudes/<uuid:pk>/imagen/", views.image, name="image"),
    path("api/solicitudes/", views.api_submit, name="api-submit"),
    path("api/solicitudes/<uuid:pk>/", views.api_detail, name="api-detail"),
]
