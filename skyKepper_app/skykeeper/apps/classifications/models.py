from pathlib import Path
from uuid import uuid4

from django.db import models

CLASSES = ("AGN", "SN", "VS", "Asteroids", "Bogus")
CLASS_CHOICES = [(label, label) for label in CLASSES]


def image_path(instance, filename):
    return f"requests/{instance.id}/{uuid4().hex}{Path(filename).suffix.lower()}"


class ClassificationRequest(models.Model):
    """Conserva el estado de la solicitud y la respuesta que entrega el modelo."""

    class Status(models.TextChoices):
        PROCESSING = "processing", "Procesando"
        COMPLETED = "completed", "Clasificación recibida"
        UNAVAILABLE = "unavailable", "Modelo no disponible"
        FAILED = "failed", "No se pudo completar la clasificación"

    id = models.UUIDField(primary_key=True, default=uuid4, editable=False)
    created_at = models.DateTimeField(auto_now_add=True)
    status = models.CharField(
        max_length=12, choices=Status.choices, default=Status.PROCESSING
    )
    retain_input = models.BooleanField(default=False)
    image = models.ImageField(upload_to=image_path, blank=True)
    observed_on = models.DateField(null=True, blank=True)
    instrument = models.CharField(max_length=150, blank=True)
    source = models.CharField(max_length=150, blank=True)
    predicted_class = models.CharField(max_length=12, choices=CLASS_CHOICES, blank=True)
    model_version = models.CharField(max_length=100, blank=True)
    elapsed_ms = models.PositiveIntegerField(default=0)
    error_code = models.CharField(max_length=40, blank=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(
                    status__in=["processing", "completed", "unavailable", "failed"]
                ),
                name="valid_request_status",
            ),
            models.CheckConstraint(
                condition=models.Q(
                    predicted_class__in=["", "AGN", "SN", "VS", "Asteroids", "Bogus"]
                ),
                name="valid_predicted_class",
            ),
        ]


class ClassificationScore(models.Model):
    """Guarda la puntuación que el modelo asigna a una clase de la solicitud."""

    request = models.ForeignKey(
        ClassificationRequest, on_delete=models.CASCADE, related_name="scores"
    )
    label = models.CharField(max_length=12, choices=CLASS_CHOICES)
    value = models.FloatField()

    class Meta:
        ordering = ["label"]
        constraints = [
            models.UniqueConstraint(
                fields=["request", "label"], name="unique_request_label"
            ),
            models.CheckConstraint(
                condition=models.Q(value__gte=0, value__lte=1), name="score_range"
            ),
            models.CheckConstraint(
                condition=models.Q(label__in=CLASSES), name="valid_score_label"
            ),
        ]
